//! Floe v0.8 local verification benchmark suites:
//!
//! 1. [`run_v08_hedge_bench`] — Cold range-read tail hedging under 40ms synthetic RTT + straggler
//!    injection (`HedgedObjectStore` + `StragglerProfile`), measuring Cold p50/p99 reduction,
//!    extra GET overhead (`<= 10%`), and `immutability_violations == 0`.
//! 2. [`run_v08_wal_bench`] — Pipelined 1-RTT group-commit WAL vs unpipelined 2-RTT baseline across
//!    16 concurrent writers (`max_batch_ops = 2`, sequential multi-batch writes), verifying
//!    throughput speedup (`>= 1.6x`), `0` CAS conflicts, and `0` lost writes.
//! 3. [`run_v08_spfresh_bench`] — 200k SIFT (with synthetic fallback) 3-round incremental SPFresh
//!    benchmark measuring `prior_pst_bytes_read / total_pst_bytes` (`<= 15%`), write amplification
//!    (`<= 6%/round`), `global_kmeans_runs == 0`, Recall@10, and Theorem 3 `doc_locator_map.bin`
//!    GC protection & reclamation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore, DEFAULT_NVME_CHUNK_SIZE};
use floe_core::{
    index_file_key, ConsistencyLevel, DistanceMetric, DocId, Document, FloeError, NamespaceSchema,
    QueryRequest, Result, WalOp, WalSegment,
};
use floe_index_vec::{
    build_ivf_index_with_bq, IndexDocument, IvfBuildConfig, SpfreshConfig, StorageLayout,
    DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{
    HedgeConfig, HedgedObjectStore, InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore,
    ObjectStore, StragglerProfile,
};
use floe_wal::{gc_sweep, GcConfig, GroupCommitWalConfig};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;
use tokio::sync::Barrier;

use crate::datasets::{
    self, compute_exact_ground_truth, generate_hard_distribution, VectorDataset, DEFAULT_SIFT1M_DIR,
};
use crate::step1::{compute_recall_at_k, percentile_ms};
use crate::step2::generate_clustered_docs_and_queries;
use crate::step5::measure_index_storage_sizes;
use crate::v07::build_and_publish_direct_index;

pub const DEFAULT_V08_OUTPUT_DIR: &str = ".floe-data/v08_local_bench";

fn stratified_indices(total: usize, count: usize) -> Vec<usize> {
    if total == 0 || count == 0 {
        return Vec::new();
    }
    let n = count.min(total);
    (0..n).map(|i| (i * total) / n).collect()
}

fn load_sift_or_fallback(
    sift_dir: &Path,
    base_limit: usize,
    query_limit: usize,
    top_k: usize,
    seed: u64,
    allow_sift_download: bool,
) -> VectorDataset {
    let local_ready = sift_dir.join("sift_base.fvecs").is_file()
        && sift_dir.join("sift_query.fvecs").is_file()
        && sift_dir.join("sift_groundtruth.ivecs").is_file();
    if allow_sift_download || local_ready {
        match datasets::load_sift1m(sift_dir, Some(base_limit), Some(query_limit), top_k) {
            Ok(ds) => return ds,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    sift_dir = %sift_dir.display(),
                    "SIFT-1M unavailable; falling back to hard_zipf_isotropic_fallback"
                );
            }
        }
    }
    let mut ds = generate_hard_distribution(base_limit, 128, query_limit, top_k, seed);
    ds.name = "hard_zipf_isotropic_fallback".to_string();
    ds
}

// ============================================================================
// 1. v08-hedge-bench: Cold Range-Read Hedging Under Straggler Injection
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HedgeBenchConfig {
    pub output_dir: PathBuf,
    pub sift_dir: PathBuf,
    pub doc_count: usize,
    pub clusters: u32,
    pub max_iters: usize,
    pub queries: usize,
    pub top_k: usize,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub synthetic_rtt_ms: u64,
    pub jitter_ms: u64,
    pub tail_probability: f64,
    pub tail_delay_ms: u64,
    pub chunk_size: u64,
    pub seed: u64,
    pub allow_sift_download: bool,
}

impl Default for HedgeBenchConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from(DEFAULT_V08_OUTPUT_DIR),
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            doc_count: 100_000,
            clusters: 512,
            max_iters: 8,
            queries: 100,
            top_k: 10,
            n_probe: 32,
            bq_oversample: 12,
            synthetic_rtt_ms: 40,
            jitter_ms: 4,
            tail_probability: 0.06,
            tail_delay_ms: 250,
            chunk_size: DEFAULT_NVME_CHUNK_SIZE,
            seed: 2026120801,
            allow_sift_download: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HedgeModeResult {
    pub mode: String,
    pub hedged: bool,
    pub queries: usize,
    pub recall_at_10: f64,
    pub cold_p50_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p99_ms: f64,
    pub primary_requests: u64,
    pub hedges_issued: u64,
    pub hedges_won: u64,
    pub primaries_cancelled: u64,
    pub hedges_cancelled: u64,
    pub extra_get_pct: f64,
    pub rolling_p50_us: u64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HedgeBenchReport {
    pub config: HedgeBenchConfig,
    pub dataset: String,
    pub unhedged: HedgeModeResult,
    pub hedged: HedgeModeResult,
    pub p99_reduction_pct: f64,
}

pub async fn run_v08_hedge_bench(config: HedgeBenchConfig) -> Result<HedgeBenchReport> {
    fs::create_dir_all(&config.output_dir)?;

    let dataset = load_sift_or_fallback(
        &config.sift_dir,
        config.doc_count,
        config.queries.max(20),
        config.top_k,
        config.seed,
        config.allow_sift_download,
    );

    let data_dir = tempdir()?;
    let ns = "v08_hedge_ns";
    let ptr = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let (ptr, _) = build_and_publish_direct_index(
            &store,
            ns,
            "01V08HEDGE0000000000000001",
            &dataset.doc_ids,
            &dataset.base_vectors,
            dataset.dim,
            dataset.metric,
            config.clusters,
            config.max_iters,
            config.seed,
            StorageLayout::ClusterSharded,
        )
        .await?;
        ptr
    };

    let n_probe = config.n_probe.min(ptr.cluster_count as usize).max(1);
    let q_indices = stratified_indices(dataset.queries.len(), config.queries);

    let run_mode = |hedged: bool| {
        let data_path = data_dir.path().to_path_buf();
        let cfg = config.clone();
        let ds_queries = dataset.queries.clone();
        let ds_gt = dataset.ground_truth.clone();
        let indices = q_indices.clone();
        async move {
            let nvme_dir = tempdir()?;
            let fs_store = LocalFsObjectStore::new(&data_path)?;
            let inst_store = InstrumentedObjectStore::with_latency_and_stragglers(
                fs_store,
                LatencyProfile::new(
                    Duration::from_millis(cfg.synthetic_rtt_ms),
                    Duration::from_millis(cfg.jitter_ms),
                ),
                StragglerProfile::new(
                    cfg.tail_probability,
                    Duration::from_millis(cfg.tail_delay_ms),
                ),
            );
            let hedge_cfg = if hedged {
                HedgeConfig::default()
            } else {
                HedgeConfig {
                    enabled: false,
                    ..Default::default()
                }
            };
            let hedged_store = Arc::new(HedgedObjectStore::new(inst_store, hedge_cfg));
            let cache = Arc::new(TieredCacheObjectStore::new(
                Arc::clone(&hedged_store),
                TieredCacheConfig {
                    ram_capacity_bytes: 512 * 1024 * 1024,
                    nvme_capacity_bytes: 2 * 1024 * 1024 * 1024,
                    nvme_dir: Some(nvme_dir.path().to_path_buf()),
                    chunk_size: cfg.chunk_size,
                },
            )?);
            let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
            let engine = FloeQueryEngine::with_cache(Arc::clone(&hedged_store), cache_dyn)
                .with_bq_oversample(cfg.bq_oversample)
                .with_full_bq_prefetch_threshold_bytes(0);

            let mut lats = Vec::with_capacity(indices.len());
            let mut recall_sum = 0.0f64;

            for &q_idx in &indices {
                cache.evict_all().await;
                engine.clear_manifest_cache();

                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(ds_queries[q_idx].clone()),
                        text_query: None,
                        filter: None,
                        top_k: cfg.top_k,
                        n_probe: Some(n_probe),
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;
                lats.push(resp.stats.elapsed_ms);
                let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                recall_sum += compute_recall_at_k(&ds_gt[q_idx], &ids, cfg.top_k);
            }

            lats.sort_by(f64::total_cmp);
            let hstats = hedged_store.stats();
            let extra_get_pct = if hstats.primary_requests > 0 {
                (hstats.hedges_issued as f64 / hstats.primary_requests as f64) * 100.0
            } else {
                0.0
            };

            Ok::<HedgeModeResult, FloeError>(HedgeModeResult {
                mode: if hedged {
                    "hedged".to_string()
                } else {
                    "unhedged".to_string()
                },
                hedged,
                queries: indices.len(),
                recall_at_10: recall_sum / indices.len().max(1) as f64,
                cold_p50_ms: percentile_ms(&lats, 0.50),
                cold_p95_ms: percentile_ms(&lats, 0.95),
                cold_p99_ms: percentile_ms(&lats, 0.99),
                primary_requests: hstats.primary_requests,
                hedges_issued: hstats.hedges_issued,
                hedges_won: hstats.hedges_won,
                primaries_cancelled: hstats.primaries_cancelled,
                hedges_cancelled: hstats.hedges_cancelled,
                extra_get_pct,
                rolling_p50_us: hstats.rolling_p50_us,
                immutability_violations: hedged_store.inner().immutability_violations(),
            })
        }
    };

    let unhedged = run_mode(false).await?;
    let hedged = run_mode(true).await?;
    let p99_reduction_pct = if unhedged.cold_p99_ms > 0.0 {
        ((unhedged.cold_p99_ms - hedged.cold_p99_ms) / unhedged.cold_p99_ms) * 100.0
    } else {
        0.0
    };

    let report = HedgeBenchReport {
        config,
        dataset: dataset.name,
        unhedged,
        hedged,
        p99_reduction_pct,
    };

    write_v08_hedge_outputs(&report, &report.config.output_dir)?;
    Ok(report)
}

pub fn write_v08_hedge_outputs(report: &HedgeBenchReport, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| FloeError::Storage(format!("serialize v08_hedge_bench.json: {e}")))?;
    fs::write(output_dir.join("v08_hedge_bench.json"), json)?;

    let mut csv = String::from(
        "mode,dataset,hedged,queries,recall_at_10,cold_p50_ms,cold_p95_ms,cold_p99_ms,primary_requests,hedges_issued,hedges_won,primaries_cancelled,hedges_cancelled,extra_get_pct,rolling_p50_us,immutability_violations,p99_reduction_pct\n",
    );
    for r in [&report.unhedged, &report.hedged] {
        csv.push_str(&format!(
            "{},{},{},{},{:.6},{:.3},{:.3},{:.3},{},{},{},{},{},{:.4},{},{},{:.3}\n",
            r.mode,
            report.dataset,
            r.hedged,
            r.queries,
            r.recall_at_10,
            r.cold_p50_ms,
            r.cold_p95_ms,
            r.cold_p99_ms,
            r.primary_requests,
            r.hedges_issued,
            r.hedges_won,
            r.primaries_cancelled,
            r.hedges_cancelled,
            r.extra_get_pct,
            r.rolling_p50_us,
            r.immutability_violations,
            report.p99_reduction_pct,
        ));
    }
    fs::write(output_dir.join("v08_hedge_bench.csv"), csv)?;
    Ok(())
}

// ============================================================================
// 2. v08-wal-bench: Pipelined 1-RTT Group-Commit WAL vs 2-RTT Unpipelined
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalBenchConfig {
    pub output_dir: PathBuf,
    pub writers: usize,
    pub ops_per_writer: usize,
    pub max_batch_ops: usize,
    pub vector_dim: usize,
    pub synthetic_rtt_ms: u64,
    pub jitter_ms: u64,
    pub seed: u64,
}

impl Default for WalBenchConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from(DEFAULT_V08_OUTPUT_DIR),
            writers: 16,
            ops_per_writer: 16,
            max_batch_ops: 2,
            vector_dim: 128,
            synthetic_rtt_ms: 40,
            jitter_ms: 0,
            seed: 2026120802,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalModeResult {
    pub mode: String,
    pub enable_pipelining: bool,
    pub writers: usize,
    pub total_ops: usize,
    pub batches_committed: u64,
    pub pipelined_batches: u64,
    pub elapsed_ms: f64,
    pub ops_per_sec: f64,
    pub batches_per_sec: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub cas_conflicts: u64,
    pub cas_retries: u64,
    pub lost_writes: usize,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WalBenchReport {
    pub config: WalBenchConfig,
    pub unpipelined: WalModeResult,
    pub pipelined: WalModeResult,
    pub throughput_speedup: f64,
}

async fn run_wal_mode(config: &WalBenchConfig, enable_pipelining: bool) -> Result<WalModeResult> {
    let dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(dir.path())?.with_fsync(false);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        fs_store,
        LatencyProfile::new(
            Duration::from_millis(config.synthetic_rtt_ms),
            Duration::from_millis(config.jitter_ms),
        ),
    ));

    let wal_cfg = GroupCommitWalConfig {
        coalesce_window: Duration::from_millis(2),
        max_batch_ops: config.max_batch_ops.max(1),
        enable_pipelining,
        ..Default::default()
    };
    let engine = Arc::new(FloeQueryEngine::with_wal_config(
        Arc::clone(&store),
        wal_cfg,
    ));
    let ns = "v08_wal_bench";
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

    store.reset_metrics();
    let writers = config.writers.max(1);
    let ops_per_writer = config.ops_per_writer.max(1);
    let total_ops = writers * ops_per_writer;

    let mut expected_ids = HashSet::with_capacity(total_ops);
    let mut writer_docs: Vec<Vec<Document>> = Vec::with_capacity(writers);
    for w in 0..writers {
        let mut docs = Vec::with_capacity(ops_per_writer);
        for step in 0..ops_per_writer {
            let id = format!("w{w:02}-op{step:04}");
            expected_ids.insert(id.clone());
            let mut vec = vec![0.0f32; config.vector_dim];
            if !vec.is_empty() {
                vec[w % config.vector_dim] = 1.0;
                vec[(step + 1) % config.vector_dim] += 0.01 * ((step % 17) as f32);
            }
            docs.push(Document {
                id,
                vector: vec,
                attributes: BTreeMap::new(),
            });
        }
        writer_docs.push(docs);
    }

    let barrier = Arc::new(Barrier::new(writers));
    let mut handles = Vec::with_capacity(writers);
    let t0 = Instant::now();

    for docs in writer_docs {
        let eng = Arc::clone(&engine);
        let b = Arc::clone(&barrier);
        handles.push(tokio::spawn(async move {
            let mut lats = Vec::with_capacity(docs.len());
            b.wait().await;
            for doc in docs {
                let op_t0 = Instant::now();
                eng.upsert(ns, vec![doc]).await?;
                lats.push(op_t0.elapsed().as_secs_f64() * 1000.0);
            }
            Ok::<Vec<f64>, FloeError>(lats)
        }));
    }

    let mut all_lats = Vec::with_capacity(total_ops);
    for h in handles {
        let lats = h
            .await
            .map_err(|e| FloeError::Storage(format!("wal bench writer join error: {e}")))??;
        all_lats.extend(lats);
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let snap = store.snapshot();
    let wal_stats = engine.wal_writer().stats();
    let pipelined_batches = engine.wal_writer().pipelined_batches();

    // Replay WAL segments directly from manifest to guarantee zero lost writes.
    let manifest = engine.namespace_stats(ns).await?;
    let mut seen_ids = HashSet::with_capacity(total_ops);
    for wf in &manifest.wal_files {
        let raw = store.inner().get(&wf.key).await?.bytes;
        let seg = WalSegment::decode(&wf.key, &raw)?;
        for op in seg.ops {
            if let WalOp::Upsert { id, .. } = op {
                seen_ids.insert(id);
            }
        }
    }
    let lost_writes = expected_ids.difference(&seen_ids).count();

    all_lats.sort_by(f64::total_cmp);
    let elapsed_s = (elapsed_ms / 1000.0).max(1e-9);
    let batches_committed = wal_stats.group_commit_batches;

    Ok(WalModeResult {
        mode: if enable_pipelining {
            "pipelined_1rtt".to_string()
        } else {
            "unpipelined_2rtt".to_string()
        },
        enable_pipelining,
        writers,
        total_ops,
        batches_committed,
        pipelined_batches,
        elapsed_ms,
        ops_per_sec: total_ops as f64 / elapsed_s,
        batches_per_sec: batches_committed as f64 / elapsed_s,
        p50_ms: percentile_ms(&all_lats, 0.50),
        p95_ms: percentile_ms(&all_lats, 0.95),
        p99_ms: percentile_ms(&all_lats, 0.99),
        cas_conflicts: snap.cas_conflict_count,
        cas_retries: wal_stats.cas_retries,
        lost_writes,
        immutability_violations: store.immutability_violations(),
    })
}

pub async fn run_v08_wal_bench(config: WalBenchConfig) -> Result<WalBenchReport> {
    fs::create_dir_all(&config.output_dir)?;

    let unpipelined = run_wal_mode(&config, false).await?;
    let pipelined = run_wal_mode(&config, true).await?;
    let throughput_speedup = pipelined.ops_per_sec / unpipelined.ops_per_sec.max(1e-9);

    let report = WalBenchReport {
        config,
        unpipelined,
        pipelined,
        throughput_speedup,
    };
    write_v08_wal_outputs(&report, &report.config.output_dir)?;
    Ok(report)
}

pub fn write_v08_wal_outputs(report: &WalBenchReport, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| FloeError::Storage(format!("serialize v08_wal_bench.json: {e}")))?;
    fs::write(output_dir.join("v08_wal_bench.json"), json)?;

    let mut csv = String::from(
        "mode,enable_pipelining,writers,total_ops,batches_committed,pipelined_batches,elapsed_ms,ops_per_sec,batches_per_sec,p50_ms,p95_ms,p99_ms,cas_conflicts,cas_retries,lost_writes,immutability_violations,throughput_speedup\n",
    );
    for r in [&report.unpipelined, &report.pipelined] {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.3},{:.2},{:.2},{:.3},{:.3},{:.3},{},{},{},{},{:.4}\n",
            r.mode,
            r.enable_pipelining,
            r.writers,
            r.total_ops,
            r.batches_committed,
            r.pipelined_batches,
            r.elapsed_ms,
            r.ops_per_sec,
            r.batches_per_sec,
            r.p50_ms,
            r.p95_ms,
            r.p99_ms,
            r.cas_conflicts,
            r.cas_retries,
            r.lost_writes,
            r.immutability_violations,
            report.throughput_speedup,
        ));
    }
    fs::write(output_dir.join("v08_wal_bench.csv"), csv)?;
    Ok(())
}

// ============================================================================
// 3. v08-spfresh-bench: Selective SPFresh + doc_locator_map.bin GC Audit
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpfreshBenchConfig {
    pub output_dir: PathBuf,
    pub sift_dir: PathBuf,
    pub doc_count: usize,
    pub clusters: u32,
    pub max_iters: usize,
    pub rounds: usize,
    pub queries: usize,
    pub top_k: usize,
    pub n_probe: usize,
    pub seed: u64,
    pub allow_sift_download: bool,
}

impl Default for SpfreshBenchConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from(DEFAULT_V08_OUTPUT_DIR),
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            doc_count: 200_000,
            clusters: 1024,
            max_iters: 6,
            rounds: 3,
            queries: 30,
            top_k: 10,
            n_probe: 32,
            seed: 2026120803,
            allow_sift_download: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpfreshRoundResult {
    pub round: usize,
    pub upserts: usize,
    pub deletes: usize,
    pub global_kmeans_runs: u64,
    pub prior_pst_bytes_read: u64,
    pub total_pst_bytes: u64,
    pub prior_pst_read_pct: f64,
    pub bytes_written: u64,
    pub total_index_bytes: u64,
    pub write_amplification_pct: f64,
    pub clusters_reused: u64,
    pub clusters_rewritten: u64,
    pub splits_triggered: u64,
    pub merges_triggered: u64,
    pub doc_count: u64,
    pub cluster_count: u32,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpfreshGcAuditSummary {
    pub deleted_locator_map_objects: usize,
    pub deleted_index_objects: usize,
    pub deleted_cluster_objects: usize,
    pub deleted_wal_objects: usize,
    pub protected_objects: usize,
    pub branch_verified: bool,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpfreshBenchReport {
    pub config: SpfreshBenchConfig,
    pub dataset: String,
    pub initial_docs: usize,
    pub initial_clusters: u32,
    pub total_index_bytes: u64,
    pub rounds: Vec<SpfreshRoundResult>,
    pub post_update_recall_at_10: f64,
    pub gc_audit: SpfreshGcAuditSummary,
}

pub async fn run_v08_spfresh_bench(config: SpfreshBenchConfig) -> Result<SpfreshBenchReport> {
    fs::create_dir_all(&config.output_dir)?;

    let n_init = config.doc_count.max(256);
    let rounds = config.rounds.max(3);
    let queries_limit = config.queries.max(10);

    let local_sift_ready = config.sift_dir.join("sift_base.fvecs").is_file()
        && config.sift_dir.join("sift_query.fvecs").is_file()
        && config.sift_dir.join("sift_groundtruth.ivecs").is_file();

    let (dataset_label, dim, metric, init_ids, init_vecs, base_queries) = if config
        .allow_sift_download
        || local_sift_ready
    {
        match datasets::load_sift1m(
            &config.sift_dir,
            Some(n_init),
            Some(queries_limit),
            config.top_k,
        ) {
            Ok(ds) => (
                ds.name,
                ds.dim,
                ds.metric,
                ds.doc_ids,
                ds.base_vectors,
                ds.queries,
            ),
            Err(err) => {
                tracing::warn!(error = %err, "SIFT-1M unavailable; using clustered synthetic fallback");
                let init_k_hint = (config.clusters as usize).min(n_init / 8).max(16);
                let (docs, qs) = generate_clustered_docs_and_queries(
                    n_init,
                    128,
                    init_k_hint,
                    queries_limit,
                    config.seed,
                );
                let ids = docs.iter().map(|d| d.id.clone()).collect();
                let vecs = docs.into_iter().map(|d| d.vector).collect();
                (
                    "clustered_synthetic_fallback".to_string(),
                    128usize,
                    DistanceMetric::Cosine,
                    ids,
                    vecs,
                    qs,
                )
            }
        }
    } else {
        let init_k_hint = (config.clusters as usize).min(n_init / 8).max(16);
        let (docs, qs) = generate_clustered_docs_and_queries(
            n_init,
            128,
            init_k_hint,
            queries_limit,
            config.seed,
        );
        let ids = docs.iter().map(|d| d.id.clone()).collect();
        let vecs = docs.into_iter().map(|d| d.vector).collect();
        (
            "clustered_synthetic_fallback".to_string(),
            128usize,
            DistanceMetric::Cosine,
            ids,
            vecs,
            qs,
        )
    };

    let init_k = config.clusters.min((n_init / 32).max(16) as u32).max(16);

    // Reference clustering to synthesize localized incremental updates hitting ~1-2% of clusters.
    let ref_docs: Vec<IndexDocument> = init_ids
        .iter()
        .zip(init_vecs.iter())
        .map(|(id, v)| IndexDocument {
            doc_id: id.clone(),
            wal_seq: 1,
            vector: v.clone(),
            attributes: BTreeMap::new(),
        })
        .collect();
    let ref_seed = config.seed ^ 0x50F8_0001;
    let ref_built = tokio::task::spawn_blocking(move || {
        build_ivf_index_with_bq(
            &ref_docs,
            dim,
            metric,
            IvfBuildConfig {
                cluster_count: Some(init_k),
                max_iters: config.max_iters,
                seed: ref_seed,
            },
            false,
            DEFAULT_ROTATION_SEED,
        )
    })
    .await
    .map_err(|e| FloeError::Storage(format!("ref spfresh build join: {e}")))??;

    let mut size_order: Vec<(usize, usize)> = ref_built
        .blocks
        .iter()
        .enumerate()
        .map(|(cid, b)| (cid, b.doc_count()))
        .collect();
    size_order.sort_by_key(|&(_, sz)| sz);

    let max_initial_size = size_order.last().map(|&(_, s)| s).unwrap_or(200);
    let min_nonzero_size = size_order
        .iter()
        .find(|&&(_, s)| s >= 12)
        .map(|&(_, s)| s)
        .unwrap_or(16);

    let total_delta_ops = ((n_init as f64) * 0.015).round().max(48.0) as usize;
    let total_upserts = ((total_delta_ops as f64) * 0.80).round().max(36.0) as usize;
    let target_delete_budget = total_delta_ops.saturating_sub(total_upserts).max(12);

    let num_hot_clusters = ((init_k as usize) / 100).clamp(2, 10);
    let hot_clusters: Vec<usize> = size_order
        .iter()
        .rev()
        .take(num_hot_clusters)
        .map(|&(cid, _)| cid)
        .collect();

    let num_cold_clusters = ((init_k as usize) / 200).clamp(2, 5);
    let cold_clusters: Vec<usize> = size_order
        .iter()
        .filter(|&&(cid, sz)| sz >= 8 && !hot_clusters.contains(&cid))
        .take(num_cold_clusters)
        .map(|&(cid, _)| cid)
        .collect();

    let per_hot_upserts = (total_upserts / num_hot_clusters.max(1)).max(10);
    let s_max = max_initial_size + (per_hot_upserts / 3).max(8);
    let s_min = (min_nonzero_size / 2).clamp(4, (s_max / 4).max(4));

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0x50F8_9999);
    let mut all_new_docs = Vec::with_capacity(total_upserts);
    for i in 0..total_upserts {
        let cid = hot_clusters[i % hot_clusters.len()];
        let centroid = ref_built
            .centroids
            .centroid(cid)
            .ok_or_else(|| FloeError::Storage(format!("missing ref centroid {cid}")))?;
        let spread = match metric {
            DistanceMetric::L2 => 2.0f32,
            DistanceMetric::Cosine | DistanceMetric::DotProduct => 0.02f32,
        };
        let mut v = Vec::with_capacity(dim);
        for &c in centroid {
            v.push(c + rng.random_range(-spread..spread));
        }
        if metric == DistanceMetric::Cosine {
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
        }
        all_new_docs.push(Document {
            id: format!("v08-spfresh-inc-{i:07}"),
            vector: v,
            attributes: BTreeMap::new(),
        });
    }

    let mut all_delete_ids = Vec::new();
    for &cid in &cold_clusters {
        let block = &ref_built.blocks[cid];
        let keep = (s_min / 3).max(1);
        let to_del = block.doc_count().saturating_sub(keep);
        for doc_id in block.doc_ids.iter().take(to_del) {
            if all_delete_ids.len() >= target_delete_budget {
                break;
            }
            all_delete_ids.push(doc_id.clone());
        }
    }
    let actual_upserts = all_new_docs.len();
    let actual_deletes = all_delete_ids.len();

    let mut oracle_map: HashMap<DocId, Vec<f32>> = init_ids
        .iter()
        .zip(init_vecs.iter())
        .map(|(id, v)| (id.clone(), v.clone()))
        .collect();
    for d in &all_new_docs {
        oracle_map.insert(d.id.clone(), d.vector.clone());
    }
    for del in &all_delete_ids {
        oracle_map.remove(del);
    }
    let final_ids: Vec<DocId> = oracle_map.keys().cloned().collect();
    let final_vecs: Vec<Vec<f32>> = final_ids.iter().map(|id| oracle_map[id].clone()).collect();
    let post_gt =
        compute_exact_ground_truth(&final_ids, &final_vecs, &base_queries, metric, config.top_k);
    drop(oracle_map);
    drop(final_ids);
    drop(final_vecs);
    drop(ref_built);

    let data_dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(data_dir.path())?;
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let ns = "v08_spfresh_ns";
    let branch_ns = "v08_spfresh_branch_r2";

    let (init_ptr, _) = build_and_publish_direct_index(
        &store,
        ns,
        "01V08SPFRESH00000000000000",
        &init_ids,
        &init_vecs,
        dim,
        metric,
        init_k,
        config.max_iters,
        ref_seed,
        StorageLayout::ClusterSharded,
    )
    .await?;

    let init_sizes = measure_index_storage_sizes(store.inner(), &init_ptr).await?;
    let total_index_bytes =
        init_sizes.centroids_bytes + init_sizes.postings_total_bytes + init_sizes.bq_total_bytes;

    let engine = FloeQueryEngine::new(Arc::clone(&store));
    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(init_k),
                max_iters: config.max_iters,
                seed: ref_seed,
            },
            spfresh: SpfreshConfig {
                s_max,
                s_min,
                tombstone_ratio_threshold: 0.25,
                seed: config.seed ^ 0x50F8_7777,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );

    let upserts_per_round = actual_upserts.div_ceil(rounds);
    let deletes_per_round = actual_deletes.div_ceil(rounds);
    let mut round_results = Vec::with_capacity(rounds);
    let mut branch_ptr: Option<floe_core::IndexPointer> = None;

    for r in 0..rounds {
        let u_start = r * upserts_per_round;
        let u_end = (u_start + upserts_per_round).min(actual_upserts);
        let round_upserts = u_end.saturating_sub(u_start);
        if round_upserts > 0 {
            engine
                .upsert(ns, all_new_docs[u_start..u_end].to_vec())
                .await?;
        }

        let d_start = r * deletes_per_round;
        let d_end = (d_start + deletes_per_round).min(actual_deletes);
        let round_deletes = d_end.saturating_sub(d_start);
        if round_deletes > 0 {
            engine
                .delete(ns, all_delete_ids[d_start..d_end].to_vec())
                .await?;
        }

        indexer.reset_telemetry();
        store.reset_metrics();
        let ptr = indexer
            .index_namespace(ns)
            .await?
            .ok_or_else(|| FloeError::Storage(format!("spfresh round {r} produced no snapshot")))?;
        let written = store.snapshot().bytes_written;
        let telem = indexer.telemetry_snapshot();
        let wa_pct = if total_index_bytes > 0 {
            (written as f64 / total_index_bytes as f64) * 100.0
        } else {
            0.0
        };

        round_results.push(SpfreshRoundResult {
            round: r + 1,
            upserts: round_upserts,
            deletes: round_deletes,
            global_kmeans_runs: telem.global_kmeans_runs,
            prior_pst_bytes_read: telem.prior_pst_bytes_read,
            total_pst_bytes: telem.total_pst_bytes,
            prior_pst_read_pct: telem.prior_pst_read_ratio() * 100.0,
            bytes_written: written,
            total_index_bytes,
            write_amplification_pct: wa_pct,
            clusters_reused: telem.clusters_reused,
            clusters_rewritten: telem.clusters_rewritten,
            splits_triggered: telem.splits_triggered,
            merges_triggered: telem.merges_triggered,
            doc_count: ptr.doc_count,
            cluster_count: ptr.cluster_count,
            immutability_violations: store.immutability_violations(),
        });

        // Pin round-2 snapshot in a CoW branch so Theorem 3 GC protects round-2's
        // `doc_locator_map.bin` while reclaiming earlier expired snapshots.
        if r + 1 == 2 {
            engine.branch(ns, branch_ns).await?;
            branch_ptr = Some(ptr);
        }
    }

    // Measure post-update Recall@10 across `base_queries`
    let eval_n_probe = config.n_probe.min(init_k as usize).max(1);
    let mut recall_sum = 0.0f64;
    for (q_idx, qv) in base_queries.iter().enumerate() {
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: config.top_k,
                n_probe: Some(eval_n_probe),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await?;
        let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
        recall_sum += compute_recall_at_k(&post_gt[q_idx], &ids, config.top_k);
    }
    let post_update_recall_at_10 = recall_sum / base_queries.len().max(1) as f64;

    // Theorem 3 GC audit: sleep past short retention TTL, sweep, verify expired
    // `doc_locator_map.bin` objects are reclaimed while branch + active maps stay intact.
    tokio::time::sleep(Duration::from_millis(60)).await;
    let gc_report = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_millis(20),
            max_cas_retries: 32,
        },
    )
    .await?;

    let mut branch_verified = true;
    if let Some(ref bptr) = branch_ptr {
        let branch_loc_key = index_file_key(&bptr.prefix, "doc_locator_map.bin");
        if store.inner().get(&branch_loc_key).await.is_err() {
            branch_verified = false;
        }
    }
    if let Some(qv) = base_queries.first() {
        let b_resp = engine
            .query(QueryRequest {
                namespace: branch_ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: config.top_k,
                n_probe: Some(eval_n_probe),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await?;
        if b_resp.hits.is_empty() {
            branch_verified = false;
        }
    }

    let report = SpfreshBenchReport {
        config,
        dataset: dataset_label,
        initial_docs: n_init,
        initial_clusters: init_k,
        total_index_bytes,
        rounds: round_results,
        post_update_recall_at_10,
        gc_audit: SpfreshGcAuditSummary {
            deleted_locator_map_objects: gc_report.deleted_locator_map_objects,
            deleted_index_objects: gc_report.deleted_index_objects,
            deleted_cluster_objects: gc_report.deleted_cluster_objects,
            deleted_wal_objects: gc_report.deleted_wal_objects,
            protected_objects: gc_report.protected_objects,
            branch_verified,
            immutability_violations: store.immutability_violations(),
        },
    };

    write_v08_spfresh_outputs(&report, &report.config.output_dir)?;
    Ok(report)
}

pub fn write_v08_spfresh_outputs(report: &SpfreshBenchReport, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| FloeError::Storage(format!("serialize v08_spfresh_bench.json: {e}")))?;
    fs::write(output_dir.join("v08_spfresh_bench.json"), json)?;

    let mut csv = String::from(
        "round,dataset,initial_docs,initial_clusters,upserts,deletes,global_kmeans_runs,prior_pst_bytes_read,total_pst_bytes,prior_pst_read_pct,bytes_written,total_index_bytes,write_amplification_pct,clusters_reused,clusters_rewritten,splits_triggered,merges_triggered,doc_count,cluster_count,post_update_recall_at_10,deleted_locator_map_objects,branch_verified,immutability_violations\n",
    );
    for r in &report.rounds {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{:.4},{},{},{:.4},{},{},{},{},{},{},{:.6},{},{},{}\n",
            r.round,
            report.dataset,
            report.initial_docs,
            report.initial_clusters,
            r.upserts,
            r.deletes,
            r.global_kmeans_runs,
            r.prior_pst_bytes_read,
            r.total_pst_bytes,
            r.prior_pst_read_pct,
            r.bytes_written,
            r.total_index_bytes,
            r.write_amplification_pct,
            r.clusters_reused,
            r.clusters_rewritten,
            r.splits_triggered,
            r.merges_triggered,
            r.doc_count,
            r.cluster_count,
            report.post_update_recall_at_10,
            report.gc_audit.deleted_locator_map_objects,
            report.gc_audit.branch_verified,
            r.immutability_violations,
        ));
    }
    fs::write(output_dir.join("v08_spfresh_bench.csv"), csv)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn v08_smoke_all_three_suites_write_json_and_csv() {
        let out = tempdir().expect("out dir");
        let missing_sift = out.path().join("no_sift_here");

        let hedge_rep = run_v08_hedge_bench(HedgeBenchConfig {
            output_dir: out.path().to_path_buf(),
            sift_dir: missing_sift.clone(),
            doc_count: 600,
            clusters: 16,
            max_iters: 4,
            queries: 16,
            n_probe: 8,
            synthetic_rtt_ms: 8,
            jitter_ms: 1,
            tail_probability: 0.15,
            tail_delay_ms: 80,
            allow_sift_download: false,
            ..Default::default()
        })
        .await
        .expect("v08 hedge smoke");
        assert_eq!(hedge_rep.unhedged.immutability_violations, 0);
        assert_eq!(hedge_rep.hedged.immutability_violations, 0);
        assert!(hedge_rep.hedged.extra_get_pct <= 10.0 + 1e-6);
        assert!(out.path().join("v08_hedge_bench.json").is_file());
        assert!(out.path().join("v08_hedge_bench.csv").is_file());

        let wal_rep = run_v08_wal_bench(WalBenchConfig {
            output_dir: out.path().to_path_buf(),
            writers: 8,
            ops_per_writer: 6,
            max_batch_ops: 2,
            vector_dim: 16,
            synthetic_rtt_ms: 10,
            jitter_ms: 0,
            ..Default::default()
        })
        .await
        .expect("v08 wal smoke");
        assert_eq!(wal_rep.unpipelined.lost_writes, 0);
        assert_eq!(wal_rep.pipelined.lost_writes, 0);
        assert_eq!(wal_rep.pipelined.cas_conflicts, 0);
        assert!(wal_rep.pipelined.pipelined_batches > 0);
        assert!(wal_rep.throughput_speedup > 1.2);
        assert!(out.path().join("v08_wal_bench.json").is_file());
        assert!(out.path().join("v08_wal_bench.csv").is_file());

        let sp_rep = run_v08_spfresh_bench(SpfreshBenchConfig {
            output_dir: out.path().to_path_buf(),
            sift_dir: missing_sift,
            doc_count: 1_200,
            clusters: 24,
            max_iters: 4,
            rounds: 3,
            queries: 8,
            n_probe: 8,
            allow_sift_download: false,
            ..Default::default()
        })
        .await
        .expect("v08 spfresh smoke");
        assert_eq!(sp_rep.rounds.len(), 3);
        for r in &sp_rep.rounds {
            assert_eq!(r.global_kmeans_runs, 0);
            assert_eq!(r.immutability_violations, 0);
            assert!(r.prior_pst_read_pct <= 35.0);
        }
        assert!(sp_rep.gc_audit.deleted_locator_map_objects > 0);
        assert!(sp_rep.gc_audit.branch_verified);
        assert_eq!(sp_rep.gc_audit.immutability_violations, 0);
        assert!(out.path().join("v08_spfresh_bench.json").is_file());
        assert!(out.path().join("v08_spfresh_bench.csv").is_file());
    }
}
