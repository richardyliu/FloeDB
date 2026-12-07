use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    ConsistencyLevel, DistanceMetric, DocId, Document, NamespaceSchema, QueryRequest, Result,
};
use floe_index_vec::{
    build_ivf_index_with_bq, padded_bits_for_dim, IndexDocument, IvfBuildConfig, SpfreshConfig,
    DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::step1::{compute_recall_at_k, generate_unit_vector, percentile_ms};
use crate::step2::{exact_top_k_slice, generate_clustered_docs_and_queries};
use crate::step5::{measure_index_storage_sizes, KeyTrackingObjectStore};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step4BenchConfig {
    pub seed: u64,
    pub oversample_doc_count: usize,
    pub oversample_dim: usize,
    pub oversample_queries: usize,
    pub oversample_factors: Vec<usize>,
    pub n_probe: usize,
    pub top_k: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    pub spfresh_initial_docs: usize,
    pub spfresh_stream_upserts: usize,
    pub spfresh_stream_deletes: usize,
    pub spfresh_rounds: usize,
}

impl Default for Step4BenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026120604,
            oversample_doc_count: 100_000,
            oversample_dim: 128,
            oversample_queries: 25,
            oversample_factors: vec![2, 4, 8, 16],
            n_probe: 16,
            top_k: 10,
            synthetic_rtt_ms: 40,
            chunk_size: 128 * 1024,
            spfresh_initial_docs: 50_000,
            spfresh_stream_upserts: 50_000,
            spfresh_stream_deletes: 10_000,
            spfresh_rounds: 5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FootprintResult {
    pub vector_dim: usize,
    pub doc_count: usize,
    pub padded_bits: u32,
    pub fp32_bytes: usize,
    pub bq_total_bytes: usize,
    pub bq_code_only_bytes: usize,
    pub total_compression_ratio: f64,
    pub code_compression_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BqOversamplePoint {
    pub oversample_factor: usize,
    pub recall_at_10: f64,
    pub cold_p50_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p99_ms: f64,
    pub warm_p50_ms: f64,
    pub hot_p50_ms: f64,
    pub avg_rtts: f64,
    pub avg_get_range_count: f64,
    pub postings_bytes_read: u64,
    pub postings_total_bytes: u64,
    pub postings_pct_read: f64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpfreshStreamResult {
    pub initial_docs: usize,
    pub streamed_upserts: usize,
    pub streamed_deletes: usize,
    pub rounds: usize,
    pub elapsed_ms: f64,
    pub global_kmeans_runs: u64,
    pub incremental_updates: u64,
    pub splits_triggered: u64,
    pub merges_triggered: u64,
    pub final_doc_count: u64,
    pub final_clusters: u32,
    pub recall_at_10: f64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step4Report {
    pub config: Step4BenchConfig,
    pub footprints: Vec<FootprintResult>,
    pub oversample_curve: Vec<BqOversamplePoint>,
    pub spfresh_stream: SpfreshStreamResult,
}

pub fn measure_bq_footprint(doc_count: usize, dim: usize, seed: u64) -> Result<FootprintResult> {
    let (docs, _) = generate_clustered_docs_and_queries(doc_count, dim, 64, 1, seed);
    let idx_docs: Vec<IndexDocument> = docs
        .into_iter()
        .enumerate()
        .map(|(i, d)| IndexDocument {
            doc_id: d.id,
            wal_seq: i as u64 + 1,
            vector: d.vector,
            attributes: d.attributes,
        })
        .collect();

    let built = build_ivf_index_with_bq(
        &idx_docs,
        dim,
        DistanceMetric::Cosine,
        IvfBuildConfig {
            cluster_count: Some(64),
            max_iters: 4,
            seed,
        },
        true,
        DEFAULT_ROTATION_SEED,
    )?;

    let bq_bytes = built
        .bq_bytes
        .as_ref()
        .ok_or_else(|| floe_core::FloeError::Storage("missing bq_bytes".into()))?;
    let padded_bits = padded_bits_for_dim(dim)?;
    let fp32_bytes = doc_count * dim * 4;
    let bq_total_bytes = bq_bytes.len();
    let bq_code_only_bytes = doc_count * (padded_bits as usize / 8);

    Ok(FootprintResult {
        vector_dim: dim,
        doc_count,
        padded_bits,
        fp32_bytes,
        bq_total_bytes,
        bq_code_only_bytes,
        total_compression_ratio: fp32_bytes as f64 / bq_total_bytes as f64,
        code_compression_ratio: fp32_bytes as f64 / bq_code_only_bytes as f64,
    })
}

async fn run_oversample_curve(config: &Step4BenchConfig) -> Result<Vec<BqOversamplePoint>> {
    let data_dir = tempdir()?;
    let nvme_dir = tempdir()?;
    let ns = "bench_step4_bq";

    let (docs, queries) = generate_clustered_docs_and_queries(
        config.oversample_doc_count,
        config.oversample_dim,
        1200,
        config.oversample_queries,
        config.seed,
    );
    let ground_truth: Vec<Vec<DocId>> = queries
        .iter()
        .map(|qv| exact_top_k_slice(&docs, DistanceMetric::Cosine, qv, config.top_k))
        .collect();

    let postings_total_bytes = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(
                ns,
                NamespaceSchema {
                    vector_dim: config.oversample_dim,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await?;

        for chunk in docs.chunks(5_000) {
            engine.upsert(ns, chunk.to_vec()).await?;
        }

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: None,
                    max_iters: 8,
                    seed: config.seed,
                },
                enable_bq: true,
                ..Default::default()
            },
        );
        let ptr = indexer
            .index_namespace(ns)
            .await?
            .expect("indexer should publish BQ index");

        measure_index_storage_sizes(store.inner(), &ptr)
            .await?
            .postings_total_bytes
    };
    drop(docs);

    let fs_store = LocalFsObjectStore::new(data_dir.path())?;
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        tracked,
        LatencyProfile::new(
            Duration::from_millis(config.synthetic_rtt_ms),
            Duration::ZERO,
        ),
    ));
    let cache = Arc::new(TieredCacheObjectStore::new(
        Arc::clone(&store),
        TieredCacheConfig {
            ram_capacity_bytes: 512 * 1024 * 1024,
            nvme_capacity_bytes: 2 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size: config.chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();

    let mut points = Vec::with_capacity(config.oversample_factors.len());
    for &oversample in &config.oversample_factors {
        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
            .with_bq_oversample(oversample);

        let mut cold_ms = Vec::with_capacity(queries.len());
        let mut recall_sum = 0.0f64;
        let mut rtts_sum = 0u64;
        let mut range_count_sum = 0u64;
        let mut postings_bytes_sum = 0u64;

        for (q_idx, qv) in queries.iter().enumerate() {
            cache.evict_all().await;
            engine.clear_manifest_cache();
            store.reset_metrics();
            store.inner().reset_key_stats();

            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(config.n_probe),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            let snap = store.snapshot();
            let pst_io = store.inner().stats_for_postings();

            let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
            recall_sum += compute_recall_at_k(&ground_truth[q_idx], &actual_ids, config.top_k);
            cold_ms.push(resp.stats.elapsed_ms);
            rtts_sum += resp.stats.obj_store_rtts;
            range_count_sum += snap.get_range_count;
            postings_bytes_sum += pst_io.total_bytes();
        }

        // Prime NVMe once for Warm pass (Eventual)
        for qv in &queries {
            let _ = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(config.n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
        }
        let mut warm_ms = Vec::with_capacity(queries.len());
        for qv in &queries {
            cache.evict_ram().await;
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(config.n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            warm_ms.push(resp.stats.elapsed_ms);
        }

        // Prime RAM once for Hot pass (Eventual)
        for qv in &queries {
            let _ = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(config.n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
        }
        let mut hot_ms = Vec::with_capacity(queries.len());
        for qv in &queries {
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(config.n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            hot_ms.push(resp.stats.elapsed_ms);
        }

        cold_ms.sort_by(f64::total_cmp);
        warm_ms.sort_by(f64::total_cmp);
        hot_ms.sort_by(f64::total_cmp);
        let qn = queries.len() as f64;
        let avg_postings = postings_bytes_sum / queries.len() as u64;

        points.push(BqOversamplePoint {
            oversample_factor: oversample,
            recall_at_10: recall_sum / qn,
            cold_p50_ms: percentile_ms(&cold_ms, 0.50),
            cold_p95_ms: percentile_ms(&cold_ms, 0.95),
            cold_p99_ms: percentile_ms(&cold_ms, 0.99),
            warm_p50_ms: percentile_ms(&warm_ms, 0.50),
            hot_p50_ms: percentile_ms(&hot_ms, 0.50),
            avg_rtts: rtts_sum as f64 / qn,
            avg_get_range_count: range_count_sum as f64 / qn,
            postings_bytes_read: avg_postings,
            postings_total_bytes,
            postings_pct_read: (avg_postings as f64 / postings_total_bytes as f64) * 100.0,
            immutability_violations: store.immutability_violations(),
        });
    }

    Ok(points)
}

#[allow(clippy::too_many_arguments)]
pub async fn run_spfresh_streaming_workload(
    initial_docs: usize,
    stream_upserts: usize,
    stream_deletes: usize,
    rounds: usize,
    dim: usize,
    initial_clusters: u32,
    spfresh_cfg: SpfreshConfig,
    seed: u64,
    query_count: usize,
    n_probe: usize,
) -> Result<SpfreshStreamResult> {
    let dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(dir.path())?;
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));
    let ns = "bench_spfresh_stream";

    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await?;

    let num_modes = initial_clusters as usize;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut modes = Vec::with_capacity(num_modes);
    for _ in 0..num_modes {
        modes.push(generate_unit_vector(&mut rng, dim));
    }

    let make_mode_vec = |mode_idx: usize, rng: &mut ChaCha8Rng| -> Vec<f32> {
        let mode = &modes[mode_idx % num_modes];
        let mut v = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for &m in mode {
            let x = m + rng.random_range(-0.08f32..0.08f32);
            norm_sq += x * x;
            v.push(x);
        }
        let inv = if norm_sq > 0.0 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        for x in &mut v {
            *x *= inv;
        }
        v
    };

    let mut oracle: HashMap<DocId, Document> =
        HashMap::with_capacity(initial_docs + stream_upserts);
    let mut mode_docs: Vec<Vec<DocId>> = vec![Vec::new(); num_modes];
    let mut init_batch = Vec::with_capacity(initial_docs);

    for i in 0..initial_docs {
        let m = i % num_modes;
        let id = format!("init-{i:06}");
        let doc = Document {
            id: id.clone(),
            vector: make_mode_vec(m, &mut rng),
            attributes: BTreeMap::new(),
        };
        oracle.insert(id.clone(), doc.clone());
        mode_docs[m].push(id);
        init_batch.push(doc);
    }

    for chunk in init_batch.chunks(5_000) {
        engine.upsert(ns, chunk.to_vec()).await?;
    }

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(initial_clusters),
                max_iters: 5,
                seed,
            },
            spfresh: spfresh_cfg,
            enable_bq: true,
            ..Default::default()
        },
    );

    let init_ptr = indexer
        .index_namespace(ns)
        .await?
        .expect("initial index pointer");
    assert_eq!(init_ptr.doc_count, initial_docs as u64);
    assert_eq!(indexer.telemetry_snapshot().global_kmeans_runs, 1);

    // Reset telemetry BEFORE streaming incremental ingestion + deletions!
    indexer.reset_telemetry();
    let stream_start = Instant::now();

    let upserts_per_round = stream_upserts / rounds.max(1);
    let upsert_rem = stream_upserts % rounds.max(1);
    let deletes_per_round = stream_deletes / rounds.max(1);
    let delete_rem = stream_deletes % rounds.max(1);
    let mut next_stream_id = 0usize;
    let mut next_delete_mode = 0usize;
    let mut latest_ptr = init_ptr;

    for round in 0..rounds.max(1) {
        let n_up = upserts_per_round + usize::from(round < upsert_rem);
        let n_del = deletes_per_round + usize::from(round < delete_rem);

        // Concentrate 80% of new upserts into a rotating hotspot of modes so clusters exceed s_max
        // and trigger localized SPFresh splits!
        let hot_start = (round * 12) % num_modes;
        let hot_span = (num_modes / 8).max(4);
        let mut round_docs = Vec::with_capacity(n_up);
        for u in 0..n_up {
            let m = if u % 5 != 0 {
                (hot_start + (u % hot_span)) % num_modes
            } else {
                (u * 31 + round) % num_modes
            };
            let id = format!("stream-{next_stream_id:06}");
            next_stream_id += 1;
            let doc = Document {
                id: id.clone(),
                vector: make_mode_vec(m, &mut rng),
                attributes: BTreeMap::new(),
            };
            oracle.insert(id.clone(), doc.clone());
            mode_docs[m].push(id);
            round_docs.push(doc);
        }
        for chunk in round_docs.chunks(5_000) {
            engine.upsert(ns, chunk.to_vec()).await?;
        }

        // Delete contiguous chunks from targeted modes so tombstone ratio > 30% / size < s_min
        // triggers localized SPFresh merges!
        let mut del_ids = Vec::with_capacity(n_del);
        while del_ids.len() < n_del {
            let m = next_delete_mode % num_modes;
            next_delete_mode += 1;
            let list = &mut mode_docs[m];
            if list.is_empty() {
                if del_ids.len() + 1 >= n_del || next_delete_mode > num_modes * (rounds + 4) {
                    break;
                }
                continue;
            }
            let take = (list.len() * 6 / 10).max(1).min(n_del - del_ids.len());
            for id in list.drain(..take) {
                oracle.remove(&id);
                del_ids.push(id);
            }
        }
        if !del_ids.is_empty() {
            engine.delete(ns, del_ids).await?;
        }

        latest_ptr = indexer
            .index_namespace(ns)
            .await?
            .expect("incremental SPFresh snapshot");
    }

    let elapsed_ms = stream_start.elapsed().as_secs_f64() * 1000.0;
    let telem = indexer.telemetry_snapshot();

    // Evaluate Recall@10 over live post-stream corpus against exact brute-force ground truth
    let live_docs: Vec<Document> = oracle.into_values().collect();
    let mut query_vecs = Vec::with_capacity(query_count);
    for q_idx in 0..query_count {
        let base = &live_docs[(q_idx * 997 + 13) % live_docs.len()].vector;
        let mut qv = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for &b in base {
            let x = b + rng.random_range(-0.05f32..0.05f32);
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
        query_vecs.push(qv);
    }

    let mut recall_sum = 0.0f64;
    for qv in &query_vecs {
        let truth = exact_top_k_slice(&live_docs, DistanceMetric::Cosine, qv, 10);
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await?;
        let actual: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
        recall_sum += compute_recall_at_k(&truth, &actual, 10);
    }

    Ok(SpfreshStreamResult {
        initial_docs,
        streamed_upserts: stream_upserts,
        streamed_deletes: stream_deletes,
        rounds,
        elapsed_ms,
        global_kmeans_runs: telem.global_kmeans_runs,
        incremental_updates: telem.incremental_updates,
        splits_triggered: telem.splits_triggered,
        merges_triggered: telem.merges_triggered,
        final_doc_count: latest_ptr.doc_count,
        final_clusters: latest_ptr.cluster_count,
        recall_at_10: recall_sum / query_count as f64,
        immutability_violations: store.immutability_violations(),
    })
}

pub async fn run_step4_benchmark(config: Step4BenchConfig) -> Result<Step4Report> {
    let footprints = vec![
        measure_bq_footprint(2_000, 128, config.seed)?,
        measure_bq_footprint(2_000, 768, config.seed ^ 0x768)?,
    ];
    let oversample_curve = run_oversample_curve(&config).await?;
    let spfresh_stream = run_spfresh_streaming_workload(
        config.spfresh_initial_docs,
        config.spfresh_stream_upserts,
        config.spfresh_stream_deletes,
        config.spfresh_rounds,
        128,
        256,
        SpfreshConfig {
            s_max: 260,
            s_min: 48,
            tombstone_ratio_threshold: 0.30,
            seed: config.seed,
        },
        config.seed ^ 0x5F5F,
        25,
        16,
    )
    .await?;

    Ok(Step4Report {
        config,
        footprints,
        oversample_curve,
        spfresh_stream,
    })
}

pub fn write_step4_outputs(report: &Step4Report, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("step4_bq_simd.json");
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| floe_core::FloeError::Storage(format!("serialize step4 json: {e}")))?;
    fs::write(&json_path, json)?;

    let csv_path = output_dir.join("step4_bq_simd.csv");
    let mut csv = String::from(
        "kind,label,dim_or_oversample,recall_at_10,cold_p50_ms,warm_p50_ms,hot_p50_ms,avg_rtts,avg_get_range_count,postings_pct_read,compression_ratio,global_kmeans_runs,splits_triggered,merges_triggered,immutability_violations\n",
    );
    for f in &report.footprints {
        csv.push_str(&format!(
            "footprint,dim_{},{},,,,,,,,{:.2},,,,0\n",
            f.vector_dim, f.vector_dim, f.total_compression_ratio,
        ));
    }
    for o in &report.oversample_curve {
        csv.push_str(&format!(
            "oversample,oversample_{},{},{:.4},{:.3},{:.3},{:.3},{:.2},{:.2},{:.4},,,,,{}\n",
            o.oversample_factor,
            o.oversample_factor,
            o.recall_at_10,
            o.cold_p50_ms,
            o.warm_p50_ms,
            o.hot_p50_ms,
            o.avg_rtts,
            o.avg_get_range_count,
            o.postings_pct_read,
            o.immutability_violations,
        ));
    }
    let s = &report.spfresh_stream;
    csv.push_str(&format!(
        "spfresh,stream_50k_up_10k_del,{},{:.4},,,,,,,,{},{},{},{}\n",
        s.final_doc_count,
        s.recall_at_10,
        s.global_kmeans_runs,
        s.splits_triggered,
        s.merges_triggered,
        s.immutability_violations,
    ));

    fs::write(&csv_path, csv)?;
    Ok(())
}
