use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use floe_core::{
    score_vector, AttrValue, ConsistencyLevel, DistanceMetric, DocId, Document, NamespaceSchema,
    QueryRequest, Result, WalSeq,
};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore};
use floe_wal::{GroupCommitWalConfig, GroupCommitWalWriter, ManifestStore};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step1BenchConfig {
    pub seed: u64,
    pub writers: usize,
    pub total_write_ops: usize,
    pub query_doc_count: usize,
    pub query_batch_size: usize,
    pub vector_dim: usize,
    pub top_k: usize,
    pub local_query_iters: usize,
    pub rtt_query_iters: usize,
    pub synthetic_rtt_ms: u64,
}

impl Default for Step1BenchConfig {
    fn default() -> Self {
        Self {
            seed: 20261206,
            writers: 64,
            total_write_ops: 10_000,
            query_doc_count: 10_000,
            query_batch_size: 1_000,
            vector_dim: 128,
            top_k: 10,
            local_query_iters: 50,
            rtt_query_iters: 20,
            synthetic_rtt_ms: 40,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteBenchResult {
    pub scenario: String,
    pub backend: String,
    pub seed: u64,
    pub writers: usize,
    pub engine_nodes: usize,
    pub total_ops: usize,
    pub upserts: usize,
    pub overwrites: usize,
    pub deletes: usize,
    pub elapsed_ms: f64,
    pub ops_per_sec: f64,
    pub wal_segments_written: usize,
    pub cas_put_count: u64,
    pub cas_conflict_count: u64,
    pub group_commit_amp_ratio: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub final_live_docs: usize,
    pub final_generation: u64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryBenchResult {
    pub scenario: String,
    pub backend: String,
    pub seed: u64,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub wal_segments: usize,
    pub synthetic_rtt_ms: u64,
    pub queries: usize,
    pub top_k: usize,
    pub recall_at_10: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub avg_rtts: f64,
    pub avg_bytes_read: u64,
    pub total_bytes_read: u64,
    pub wal_docs_scanned_per_query: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step1Report {
    pub config: Step1BenchConfig,
    pub write_results: Vec<WriteBenchResult>,
    pub query_results: Vec<QueryBenchResult>,
}

pub fn percentile_ms(sorted_ms: &[f64], p: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ms.len() - 1) as f64 * p).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)]
}

pub fn generate_unit_vector(rng: &mut ChaCha8Rng, dim: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..dim)
        .map(|_| rng.random_range(-1.0f32..1.0f32))
        .collect();
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    } else if !v.is_empty() {
        v[0] = 1.0;
    }
    v
}

pub fn exact_top_k(
    docs: &HashMap<DocId, Document>,
    metric: DistanceMetric,
    qvec: &[f32],
    top_k: usize,
) -> Vec<DocId> {
    let mut scored: Vec<(DocId, f32)> = docs
        .values()
        .map(|d| (d.id.clone(), score_vector(metric, qvec, &d.vector)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored.into_iter().map(|(id, _)| id).collect()
}

pub fn compute_recall_at_k(expected: &[DocId], actual: &[DocId], k: usize) -> f64 {
    if expected.is_empty() {
        return 1.0;
    }
    let denom = expected.len().min(k);
    let hits = actual
        .iter()
        .take(k)
        .filter(|id| expected.iter().take(k).any(|e| e == *id))
        .count();
    hits as f64 / denom as f64
}

async fn run_write_scenario(
    scenario: &str,
    config: &Step1BenchConfig,
    engine_nodes: usize,
    coalesce_window: Duration,
) -> Result<WriteBenchResult> {
    let dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(dir.path())?;
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));

    let wal_cfg = GroupCommitWalConfig {
        coalesce_window,
        ..Default::default()
    };

    let mut engines = Vec::with_capacity(engine_nodes);
    for _ in 0..engine_nodes {
        let writer = GroupCommitWalWriter::new(Arc::clone(&store), wal_cfg.clone());
        engines.push(FloeQueryEngine::with_wal_writer(Arc::clone(&store), writer));
    }

    let ns = "bench_step1_write";
    engines[0]
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: config.vector_dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await?;

    store.reset_metrics();
    let base_ops = config.total_write_ops / config.writers;
    let rem_ops = config.total_write_ops % config.writers;

    let start = Instant::now();
    let mut handles = Vec::with_capacity(config.writers);
    for writer_id in 0..config.writers {
        let engine = engines[writer_id % engine_nodes].clone();
        let n_ops = base_ops + usize::from(writer_id < rem_ops);
        let seed = config.seed ^ ((writer_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let dim = config.vector_dim;

        handles.push(tokio::spawn(async move {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut latencies_ms = Vec::with_capacity(n_ops);
            let mut upserts = 0usize;
            let mut overwrites = 0usize;
            let mut deletes = 0usize;
            let mut live_local: Vec<String> = Vec::new();
            let mut next_seq_id = 0usize;

            for op_idx in 0..n_ops {
                let roll: u8 = rng.random_range(0..100);
                let op_start = Instant::now();
                let _seq: WalSeq = if roll < 65 || live_local.is_empty() {
                    let id = format!("w{writer_id}-doc-{next_seq_id}");
                    next_seq_id += 1;
                    let vec = generate_unit_vector(&mut rng, dim);
                    let mut attrs = BTreeMap::new();
                    attrs.insert("writer".to_string(), AttrValue::Int(writer_id as i64));
                    attrs.insert("op".to_string(), AttrValue::Int(op_idx as i64));
                    let seq = engine
                        .upsert(
                            ns,
                            vec![Document {
                                id: id.clone(),
                                vector: vec,
                                attributes: attrs,
                            }],
                        )
                        .await?;
                    live_local.push(id);
                    upserts += 1;
                    seq
                } else if roll < 88 {
                    let pick = rng.random_range(0..live_local.len());
                    let id = live_local[pick].clone();
                    let vec = generate_unit_vector(&mut rng, dim);
                    let mut attrs = BTreeMap::new();
                    attrs.insert("writer".to_string(), AttrValue::Int(writer_id as i64));
                    attrs.insert("op".to_string(), AttrValue::Int(op_idx as i64));
                    let seq = engine
                        .upsert(
                            ns,
                            vec![Document {
                                id,
                                vector: vec,
                                attributes: attrs,
                            }],
                        )
                        .await?;
                    overwrites += 1;
                    seq
                } else {
                    let pick = rng.random_range(0..live_local.len());
                    let id = live_local.swap_remove(pick);
                    let seq = engine.delete(ns, vec![id]).await?;
                    deletes += 1;
                    seq
                };
                latencies_ms.push(op_start.elapsed().as_secs_f64() * 1000.0);
            }

            Ok::<_, floe_core::FloeError>((latencies_ms, upserts, overwrites, deletes))
        }));
    }

    let mut all_latencies = Vec::with_capacity(config.total_write_ops);
    let mut total_upserts = 0usize;
    let mut total_overwrites = 0usize;
    let mut total_deletes = 0usize;
    for h in handles {
        let (lats, u, o, d) = h
            .await
            .map_err(|e| floe_core::FloeError::Storage(format!("writer task panic: {e}")))??;
        all_latencies.extend(lats);
        total_upserts += u;
        total_overwrites += o;
        total_deletes += d;
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let snap = store.snapshot();
    let (manifest, _) = engines[0].manifest_store().load(ns).await?;

    let final_resp = engines[0]
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: None,
            text_query: None,
            filter: None,
            top_k: config.total_write_ops + 1,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await?;

    all_latencies.sort_by(f64::total_cmp);
    let wal_segments_written = manifest.wal_files.len();
    let total_ops = total_upserts + total_overwrites + total_deletes;
    let ops_per_sec = total_ops as f64 / (elapsed_ms / 1000.0);
    let group_commit_amp_ratio = if wal_segments_written > 0 {
        total_ops as f64 / wal_segments_written as f64
    } else {
        0.0
    };

    Ok(WriteBenchResult {
        scenario: scenario.to_string(),
        backend: "LocalFsObjectStore".to_string(),
        seed: config.seed,
        writers: config.writers,
        engine_nodes,
        total_ops,
        upserts: total_upserts,
        overwrites: total_overwrites,
        deletes: total_deletes,
        elapsed_ms,
        ops_per_sec,
        wal_segments_written,
        cas_put_count: snap.cas_put_count,
        cas_conflict_count: snap.cas_conflict_count,
        group_commit_amp_ratio,
        p50_ms: percentile_ms(&all_latencies, 0.50),
        p95_ms: percentile_ms(&all_latencies, 0.95),
        p99_ms: percentile_ms(&all_latencies, 0.99),
        final_live_docs: final_resp.hits.len(),
        final_generation: manifest.generation,
        immutability_violations: store.immutability_violations(),
    })
}

async fn run_query_scenario(config: &Step1BenchConfig) -> Result<Vec<QueryBenchResult>> {
    let dir = tempdir()?;
    let ns = "bench_step1_query";
    let mut oracle: HashMap<DocId, Document> = HashMap::with_capacity(config.query_doc_count);

    {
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

        let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0x5555_AAAA_1111_9999);
        let mut batch = Vec::with_capacity(config.query_batch_size);
        for i in 0..config.query_doc_count {
            let mut attrs = BTreeMap::new();
            attrs.insert("bucket".to_string(), AttrValue::Int((i % 100) as i64));
            let doc = Document {
                id: format!("doc-{i:06}"),
                vector: generate_unit_vector(&mut rng, config.vector_dim),
                attributes: attrs,
            };
            oracle.insert(doc.id.clone(), doc.clone());
            batch.push(doc);
            if batch.len() == config.query_batch_size || i + 1 == config.query_doc_count {
                engine.upsert(ns, std::mem::take(&mut batch)).await?;
            }
        }
    }

    let mut query_rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0xDEAD_BEEF_CAFE_0001);
    let max_iters = config.local_query_iters.max(config.rtt_query_iters);
    let mut queries = Vec::with_capacity(max_iters);
    let mut expected_top10 = Vec::with_capacity(max_iters);
    for _ in 0..max_iters {
        let qv = generate_unit_vector(&mut query_rng, config.vector_dim);
        expected_top10.push(exact_top_k(
            &oracle,
            DistanceMetric::Cosine,
            &qv,
            config.top_k,
        ));
        queries.push(qv);
    }

    let mut results = Vec::new();
    for (scenario, rtt_ms, iters) in [
        ("query_10k_wal_0ms_rtt", 0u64, config.local_query_iters),
        (
            "query_10k_wal_40ms_rtt",
            config.synthetic_rtt_ms,
            config.rtt_query_iters,
        ),
    ] {
        let fs_store = LocalFsObjectStore::new(dir.path())?;
        let latency = LatencyProfile::new(Duration::from_millis(rtt_ms), Duration::ZERO);
        let store = Arc::new(InstrumentedObjectStore::with_latency(fs_store, latency));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        let (manifest, _) = engine.manifest_store().load(ns).await?;
        let wal_segments = manifest.wal_files.len();

        store.reset_metrics();
        let mut latencies_ms = Vec::with_capacity(iters);
        let mut recall_sum = 0.0f64;
        let mut total_rtts = 0u64;
        let mut total_bytes_read = 0u64;
        let mut wal_docs_scanned = 0usize;

        for idx in 0..iters {
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(queries[idx].clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: None,
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;

            let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            recall_sum += compute_recall_at_k(&expected_top10[idx], &actual_ids, config.top_k);
            latencies_ms.push(resp.stats.elapsed_ms);
            total_rtts += resp.stats.obj_store_rtts;
            total_bytes_read += resp.stats.bytes_read;
            wal_docs_scanned = resp.stats.wal_docs_scanned;
        }

        latencies_ms.sort_by(f64::total_cmp);
        results.push(QueryBenchResult {
            scenario: scenario.to_string(),
            backend: if rtt_ms == 0 {
                "LocalFsObjectStore (0ms RTT)".to_string()
            } else {
                format!("LocalFsObjectStore (+{rtt_ms}ms synthetic RTT)")
            },
            seed: config.seed,
            doc_count: config.query_doc_count,
            vector_dim: config.vector_dim,
            wal_segments,
            synthetic_rtt_ms: rtt_ms,
            queries: iters,
            top_k: config.top_k,
            recall_at_10: recall_sum / iters as f64,
            p50_ms: percentile_ms(&latencies_ms, 0.50),
            p95_ms: percentile_ms(&latencies_ms, 0.95),
            p99_ms: percentile_ms(&latencies_ms, 0.99),
            avg_rtts: total_rtts as f64 / iters as f64,
            avg_bytes_read: total_bytes_read / iters as u64,
            total_bytes_read,
            wal_docs_scanned_per_query: wal_docs_scanned,
        });
    }

    Ok(results)
}

pub async fn run_step1_benchmark(config: Step1BenchConfig) -> Result<Step1Report> {
    // Scenario 1: Single shared engine (Group Commit coalescing across 64 concurrent writers)
    let write_gc = run_write_scenario(
        "write_64_writers_group_commit",
        &config,
        1,
        Duration::from_millis(2),
    )
    .await?;

    // Scenario 2: 8 independent engine nodes * 8 writers = 64 concurrent writers racing via CAS
    let write_cas = run_write_scenario(
        "write_64_writers_8_nodes_cas_contention",
        &config,
        8,
        Duration::from_millis(2),
    )
    .await?;

    let query_results = run_query_scenario(&config).await?;

    Ok(Step1Report {
        config,
        write_results: vec![write_gc, write_cas],
        query_results,
    })
}

pub fn write_step1_outputs(report: &Step1Report, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("step1_wal.json");
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| floe_core::FloeError::Storage(format!("serialize step1 json: {e}")))?;
    fs::write(&json_path, json)?;

    let csv_path = output_dir.join("step1_wal.csv");
    let mut csv = String::from(
        "kind,scenario,backend,seed,writers,engine_nodes,ops_or_docs,wal_segments,synthetic_rtt_ms,ops_per_sec,cas_put_count,cas_conflict_count,group_commit_amp_ratio,recall_at_10,p50_ms,p95_ms,p99_ms,avg_rtts,avg_bytes_read,immutability_violations\n",
    );

    for w in &report.write_results {
        csv.push_str(&format!(
            "write,{},{},{},{},{},{},{},0,{:.2},{},{},{:.2},,{:.3},{:.3},{:.3},,,{}\n",
            w.scenario,
            w.backend,
            w.seed,
            w.writers,
            w.engine_nodes,
            w.total_ops,
            w.wal_segments_written,
            w.ops_per_sec,
            w.cas_put_count,
            w.cas_conflict_count,
            w.group_commit_amp_ratio,
            w.p50_ms,
            w.p95_ms,
            w.p99_ms,
            w.immutability_violations,
        ));
    }

    for q in &report.query_results {
        csv.push_str(&format!(
            "query,{},{},{},1,1,{},{},{},,,,,{:.4},{:.3},{:.3},{:.3},{:.2},{},0\n",
            q.scenario,
            q.backend,
            q.seed,
            q.doc_count,
            q.wal_segments,
            q.synthetic_rtt_ms,
            q.recall_at_10,
            q.p50_ms,
            q.p95_ms,
            q.p99_ms,
            q.avg_rtts,
            q.avg_bytes_read,
        ));
    }

    fs::write(&csv_path, csv)?;
    Ok(())
}
