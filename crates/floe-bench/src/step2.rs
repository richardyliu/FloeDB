use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use floe_core::{
    score_vector, AttrValue, ConsistencyLevel, DistanceMetric, DocId, Document, NamespaceSchema,
    QueryRequest, Result,
};
use floe_index_vec::IvfBuildConfig;
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore};
use floe_wal::ManifestStore;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::step1::{compute_recall_at_k, generate_unit_vector, percentile_ms};
use crate::step5::{measure_index_storage_sizes, KeyTrackingObjectStore};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step2BenchConfig {
    pub seed: u64,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub num_modes: usize,
    pub cluster_count: Option<u32>,
    pub max_iters: usize,
    pub batch_size: usize,
    pub queries: usize,
    pub top_k: usize,
    pub synthetic_rtt_ms: u64,
    pub n_probe_values: Vec<usize>,
}

impl Default for Step2BenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026120602,
            doc_count: 100_000,
            vector_dim: 128,
            num_modes: 1200,
            cluster_count: None,
            max_iters: 12,
            batch_size: 2_500,
            queries: 25,
            top_k: 10,
            synthetic_rtt_ms: 40,
            n_probe_values: vec![4, 8, 16, 32],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step2CurvePoint {
    pub n_probe: usize,
    pub recall_at_10: f64,
    pub cold_p50_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p99_ms: f64,
    pub avg_rtts: f64,
    pub get_count: f64,
    pub get_range_count: f64,
    pub bytes_read: u64,
    pub postings_bytes_read: u64,
    pub postings_total_bytes: u64,
    pub postings_pct_read: f64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step2Report {
    pub config: Step2BenchConfig,
    pub index_build_ms: f64,
    pub actual_clusters: u32,
    pub centroids_bytes: u64,
    pub postings_total_bytes: u64,
    pub curve: Vec<Step2CurvePoint>,
}

pub fn generate_clustered_docs_and_queries(
    doc_count: usize,
    dim: usize,
    num_modes: usize,
    num_queries: usize,
    seed: u64,
) -> (Vec<Document>, Vec<Vec<f32>>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut modes = Vec::with_capacity(num_modes);
    for _ in 0..num_modes {
        modes.push(generate_unit_vector(&mut rng, dim));
    }

    let mut docs = Vec::with_capacity(doc_count);
    for i in 0..doc_count {
        let mode = &modes[i % num_modes];
        let mut vec = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for &m in mode {
            let x = m + rng.random_range(-0.14f32..0.14f32);
            norm_sq += x * x;
            vec.push(x);
        }
        let inv = if norm_sq > 0.0 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        for x in &mut vec {
            *x *= inv;
        }
        let mut attributes = BTreeMap::new();
        attributes.insert("mode".to_string(), AttrValue::Int((i % num_modes) as i64));
        docs.push(Document {
            id: format!("doc-{i:06}"),
            vector: vec,
            attributes,
        });
    }

    let mut queries = Vec::with_capacity(num_queries);
    for q_idx in 0..num_queries {
        let pick = ((q_idx * 9973) + 17) % doc_count;
        let base = &docs[pick].vector;
        let mut qv = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for &b in base {
            let x = b + rng.random_range(-0.11f32..0.11f32);
            norm_sq += x * x;
            qv.push(x);
        }
        let inv = if norm_sq > 0.0 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        for x in &mut qv {
            *x *= inv;
        }
        queries.push(qv);
    }

    (docs, queries)
}

pub fn exact_top_k_slice(
    docs: &[Document],
    metric: DistanceMetric,
    qvec: &[f32],
    top_k: usize,
) -> Vec<DocId> {
    let mut scored: Vec<(usize, f32)> = docs
        .par_iter()
        .enumerate()
        .map(|(idx, d)| (idx, score_vector(metric, qvec, &d.vector)))
        .collect();
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
    });
    scored.truncate(top_k);
    scored
        .into_iter()
        .map(|(idx, _)| docs[idx].id.clone())
        .collect()
}

pub async fn run_step2_benchmark(config: Step2BenchConfig) -> Result<Step2Report> {
    let dir = tempdir()?;
    let ns = "bench_step2_ivf";

    let (docs, queries) = generate_clustered_docs_and_queries(
        config.doc_count,
        config.vector_dim,
        config.num_modes,
        config.queries,
        config.seed,
    );

    let ground_truth: Vec<Vec<DocId>> = queries
        .iter()
        .map(|qv| exact_top_k_slice(&docs, DistanceMetric::Cosine, qv, config.top_k))
        .collect();

    let (index_build_ms, actual_clusters, centroids_bytes, postings_total_bytes) = {
        let fs_store = LocalFsObjectStore::new(dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(
                ns,
                NamespaceSchema {
                    vector_dim: config.vector_dim,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await?;

        for chunk in docs.chunks(config.batch_size) {
            engine.upsert(ns, chunk.to_vec()).await?;
        }

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: config.cluster_count,
                    max_iters: config.max_iters,
                    seed: config.seed,
                },
                ..Default::default()
            },
        );
        let build_start = Instant::now();
        let ptr = indexer
            .index_namespace(ns)
            .await?
            .expect("indexer should publish IVF index");
        let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

        let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;
        (
            build_ms,
            ptr.cluster_count,
            sizes.centroids_bytes,
            sizes.postings_total_bytes,
        )
    };

    let fs_store = LocalFsObjectStore::new(dir.path())?;
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let latency = LatencyProfile::new(
        Duration::from_millis(config.synthetic_rtt_ms),
        Duration::ZERO,
    );
    let store = Arc::new(InstrumentedObjectStore::with_latency(tracked, latency));
    let engine = FloeQueryEngine::new(Arc::clone(&store));
    let _ = engine.manifest_store().load(ns).await?;

    let mut curve = Vec::with_capacity(config.n_probe_values.len());
    for &n_probe in &config.n_probe_values {
        let mut latencies_ms = Vec::with_capacity(queries.len());
        let mut recall_sum = 0.0f64;
        let mut rtts_sum = 0u64;
        let mut gets_sum = 0u64;
        let mut ranges_sum = 0u64;
        let mut bytes_sum = 0u64;
        let mut postings_bytes_sum = 0u64;

        for (q_idx, qv) in queries.iter().enumerate() {
            store.reset_metrics();
            store.inner().reset_key_stats();
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            let snap = store.snapshot();
            let pst_io = store.inner().stats_for_postings();

            let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
            recall_sum += compute_recall_at_k(&ground_truth[q_idx], &actual_ids, config.top_k);
            latencies_ms.push(resp.stats.elapsed_ms);
            rtts_sum += resp.stats.obj_store_rtts;
            gets_sum += snap.get_count;
            ranges_sum += snap.get_range_count;
            bytes_sum += snap.bytes_read;
            postings_bytes_sum += pst_io.total_bytes();
        }

        latencies_ms.sort_by(f64::total_cmp);
        let qn = queries.len() as f64;
        let avg_postings_bytes = postings_bytes_sum / queries.len() as u64;
        let postings_pct_read = if postings_total_bytes > 0 {
            (avg_postings_bytes as f64 / postings_total_bytes as f64) * 100.0
        } else {
            0.0
        };

        curve.push(Step2CurvePoint {
            n_probe,
            recall_at_10: recall_sum / qn,
            cold_p50_ms: percentile_ms(&latencies_ms, 0.50),
            cold_p95_ms: percentile_ms(&latencies_ms, 0.95),
            cold_p99_ms: percentile_ms(&latencies_ms, 0.99),
            avg_rtts: rtts_sum as f64 / qn,
            get_count: gets_sum as f64 / qn,
            get_range_count: ranges_sum as f64 / qn,
            bytes_read: bytes_sum / queries.len() as u64,
            postings_bytes_read: avg_postings_bytes,
            postings_total_bytes,
            postings_pct_read,
            immutability_violations: store.immutability_violations(),
        });
    }

    Ok(Step2Report {
        config,
        index_build_ms,
        actual_clusters,
        centroids_bytes,
        postings_total_bytes,
        curve,
    })
}

pub fn write_step2_outputs(report: &Step2Report, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("step2_ivf_curve.json");
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| floe_core::FloeError::Storage(format!("serialize step2 json: {e}")))?;
    fs::write(&json_path, json)?;

    let csv_path = output_dir.join("step2_ivf_curve.csv");
    let mut csv = String::from(
        "n_probe,recall_at_10,cold_p50_ms,cold_p95_ms,cold_p99_ms,avg_rtts,get_count,get_range_count,bytes_read,postings_total_bytes,postings_pct_read,immutability_violations\n",
    );
    for p in &report.curve {
        csv.push_str(&format!(
            "{},{:.4},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{},{},{:.4},{}\n",
            p.n_probe,
            p.recall_at_10,
            p.cold_p50_ms,
            p.cold_p95_ms,
            p.cold_p99_ms,
            p.avg_rtts,
            p.get_count,
            p.get_range_count,
            p.bytes_read,
            p.postings_total_bytes,
            p.postings_pct_read,
            p.immutability_violations,
        ));
    }
    fs::write(&csv_path, csv)?;

    Ok(())
}
