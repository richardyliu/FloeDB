//! Milestone `v0.7-production-hardening` real-world benchmark suite:
//!
//! - **Part 1**: Real-world dataset (TEXMEX SIFT-1M 1,000,000 x 128d L2, generic `.fvecs`/JSONL/raw
//!   f32 corpora, plus adversarial Hard-Distribution 768d Cosine) Recall@10 / latency / byte-budget
//!   curves across `n_probe` and `bq_oversample` sweeps.
//! - **Part 2**: Full-BQ (`v0.6` monolithic prefetch) vs. Range-Read BQ (`v0.7` sharded) cold
//!   byte-budget and RTT A/B comparison.
//! - **Part 3**: Monolithic vs. Cluster-Sharded SPFresh incremental write-amplification comparison
//!   with localized splits and merges and `0` global K-Means rebuilds.
//! - **Part 4**: Cross-branch shared-cluster GC chaos audit under concurrent queries.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    index_file_key, index_prefix, ConsistencyLevel, DistanceMetric, DocId, Document, FloeError,
    IndexMeta, IndexPointer, Manifest, NamespaceSchema, QueryRequest, Result,
};
use floe_index_vec::spfresh::DocLocatorMap;
use floe_index_vec::{
    build_ivf_index_with_bq, build_sharded_ivf_index, CentroidsFile, IndexDocument, IvfBuildConfig,
    SpfreshConfig, StorageLayout, DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore, ObjectStore};
use floe_wal::{gc_sweep, GcConfig, ManifestStore};
use futures::stream::{self, TryStreamExt};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::datasets::{
    self, compute_exact_ground_truth, generate_hard_distribution, VectorDataset, DEFAULT_SIFT1M_DIR,
};
use crate::step1::{compute_recall_at_k, percentile_ms};
use crate::step2::generate_clustered_docs_and_queries;
use crate::step5::{measure_index_storage_sizes, KeyTrackingObjectStore};

const MAX_UPLOAD_CONCURRENCY: usize = 64;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn metric_label(metric: DistanceMetric) -> &'static str {
    match metric {
        DistanceMetric::Cosine => "cosine",
        DistanceMetric::L2 => "l2",
        DistanceMetric::DotProduct => "dot",
    }
}

/// Configuration for the `v0.7-production-hardening` real-world benchmark suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V07BenchConfig {
    pub seed: u64,
    pub sift_dir: PathBuf,
    pub dataset_fvecs: Option<PathBuf>,
    pub queries_fvecs: Option<PathBuf>,
    pub gt_ivecs: Option<PathBuf>,
    pub dataset_jsonl: Option<PathBuf>,
    pub dataset_f32_bin: Option<PathBuf>,
    pub dim: Option<usize>,
    pub metric: DistanceMetric,
    pub base_limit: Option<usize>,
    pub queries: usize,
    pub top_k: usize,
    pub clusters: u32,
    pub max_iters: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    pub skip_hard_fallback: bool,
    pub run_hard_768d: bool,
    pub hard_doc_count: usize,
    pub hard_dim: usize,
    pub hard_clusters: u32,
    pub hard_queries: usize,
    pub bq_ab_doc_count: usize,
    pub bq_ab_queries: usize,
    pub spfresh_docs: usize,
    pub spfresh_clusters: u32,
    pub spfresh_rounds: usize,
    pub n_probe_sweep: Vec<usize>,
    pub bq_oversample_sweep: Vec<usize>,
    pub default_bq_oversample: usize,
    pub oversample_sweep_n_probe: usize,
}

impl Default for V07BenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026120607,
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            dataset_fvecs: None,
            queries_fvecs: None,
            gt_ivecs: None,
            dataset_jsonl: None,
            dataset_f32_bin: None,
            dim: None,
            metric: DistanceMetric::L2,
            base_limit: None,
            queries: 100,
            top_k: 10,
            clusters: 2048,
            max_iters: 10,
            synthetic_rtt_ms: 40,
            chunk_size: 256 * 1024,
            skip_hard_fallback: false,
            run_hard_768d: true,
            hard_doc_count: 100_000,
            hard_dim: 768,
            hard_clusters: 512,
            hard_queries: 50,
            bq_ab_doc_count: 500_000,
            bq_ab_queries: 25,
            spfresh_docs: 200_000,
            spfresh_clusters: 1024,
            spfresh_rounds: 3,
            n_probe_sweep: vec![4, 8, 16, 32, 64],
            bq_oversample_sweep: vec![4, 8, 12, 16],
            default_bq_oversample: 12,
            oversample_sweep_n_probe: 64,
        }
    }
}

/// One sweep point in Part 1 (`v07_real_bench.{csv,json,md}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealBenchPoint {
    pub dataset: String,
    pub sweep_kind: String,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub metric: String,
    pub clusters: u32,
    pub index_build_ms: f64,
    pub queries: usize,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub recall_at_10: f64,
    pub cold_p50_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p99_ms: f64,
    pub warm_nvme_p50_ms: f64,
    pub warm_nvme_p95_ms: f64,
    pub warm_nvme_p99_ms: f64,
    pub hot_ram_p50_ms: f64,
    pub hot_ram_p95_ms: f64,
    pub hot_ram_p99_ms: f64,
    pub cold_avg_rtts: f64,
    pub warm_avg_rtts: f64,
    pub hot_avg_rtts: f64,
    pub bq_full_get_count: u64,
    pub postings_full_get_count: u64,
    pub bq_bytes_read: u64,
    pub bq_total_bytes: u64,
    pub bq_pct_read: f64,
    pub postings_bytes_read: u64,
    pub postings_total_bytes: u64,
    pub postings_pct_read: f64,
    pub immutability_violations: u64,
}

/// One A/B variant in Part 2 (`v07_bq_comparison.{csv,json}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BqComparisonPoint {
    pub variant: String,
    pub storage_layout: String,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub clusters: u32,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub queries: usize,
    pub recall_at_10: f64,
    pub bq_full_get_count: u64,
    pub bq_bytes_read: u64,
    pub bq_total_bytes: u64,
    pub bq_pct_read: f64,
    pub postings_bytes_read: u64,
    pub postings_total_bytes: u64,
    pub postings_pct_read: f64,
    pub cold_p50_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p99_ms: f64,
    pub warm_nvme_p50_ms: f64,
    pub hot_ram_p50_ms: f64,
    pub avg_rtts_strong: f64,
    pub avg_rtts_eventual: f64,
    pub immutability_violations: u64,
}

/// One layout result in Part 3 (`v07_spfresh_wa.{csv,json}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpfreshWaPoint {
    pub storage_layout: String,
    pub initial_docs: usize,
    pub vector_dim: usize,
    pub initial_clusters: u32,
    pub rounds: usize,
    pub incremental_upserts: usize,
    pub incremental_deletes: usize,
    pub incremental_pct: f64,
    pub global_kmeans_runs: u64,
    pub total_index_bytes: u64,
    pub bytes_written_during_incremental_index: u64,
    pub avg_bytes_written_per_round: u64,
    pub write_amplification_pct: f64,
    pub write_amplification_cumulative_pct: f64,
    pub clusters_reused: u64,
    pub clusters_rewritten: u64,
    pub splits_triggered: u64,
    pub merges_triggered: u64,
    pub final_doc_count: u64,
    pub final_clusters: u32,
    pub post_update_recall_at_10: f64,
    pub immutability_violations: u64,
}

/// Part 4 cross-branch shared-cluster GC chaos audit result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharedClusterGcAuditResult {
    pub initial_docs: usize,
    pub clusters: u32,
    pub concurrent_queries_completed: u64,
    pub deleted_cluster_objects: usize,
    pub deleted_index_objects: usize,
    pub deleted_wal_objects: usize,
    pub protected_objects: usize,
    pub missing_or_corrupt_errors: u64,
    pub immutability_violations: u64,
    pub all_branches_verified: bool,
}

/// Full `v0.7-production-hardening` benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V07BenchReport {
    pub config: V07BenchConfig,
    pub primary_dataset_name: String,
    pub real_bench: Vec<RealBenchPoint>,
    pub bq_comparison: Vec<BqComparisonPoint>,
    pub spfresh_wa: Vec<SpfreshWaPoint>,
    pub gc_audit: SharedClusterGcAuditResult,
}

/// Builds a directly-published `v2` (`ClusterSharded`) or `Monolithic` IVF+BQ index on `store`
/// without WAL fsync overhead so 1M-vector benchmark indexing completes in seconds.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn build_and_publish_direct_index<S: ObjectStore>(
    store: &Arc<S>,
    ns: &str,
    index_id: &str,
    doc_ids: &[DocId],
    vectors: &[Vec<f32>],
    dim: usize,
    metric: DistanceMetric,
    cluster_count: u32,
    max_iters: usize,
    seed: u64,
    layout: StorageLayout,
) -> Result<(IndexPointer, f64)> {
    let idx_docs: Vec<IndexDocument> = doc_ids
        .iter()
        .zip(vectors.iter())
        .map(|(id, v)| IndexDocument {
            doc_id: id.clone(),
            wal_seq: 1,
            vector: v.clone(),
            attributes: BTreeMap::new(),
        })
        .collect();

    let effective_k = (cluster_count as usize).min(idx_docs.len().max(1)) as u32;
    let ivf_cfg = IvfBuildConfig {
        cluster_count: Some(effective_k),
        max_iters,
        seed,
    };
    let prefix = index_prefix(ns, index_id);
    let ns_owned = ns.to_string();

    let t0 = Instant::now();
    let (actual_clusters, actual_docs) = match layout {
        StorageLayout::ClusterSharded => {
            let built = tokio::task::spawn_blocking(move || {
                build_sharded_ivf_index(
                    &ns_owned,
                    &idx_docs,
                    dim,
                    metric,
                    ivf_cfg,
                    true,
                    DEFAULT_ROTATION_SEED,
                )
            })
            .await
            .map_err(|e| FloeError::Storage(format!("sharded build join error: {e}")))??;

            let locator_bytes = Bytes::from(DocLocatorMap::from_blocks(&built.blocks).encode()?);
            store
                .put_if_not_exists(
                    &index_file_key(&prefix, "doc_locator_map.bin"),
                    locator_bytes,
                )
                .await?;

            store
                .put_if_not_exists(
                    &index_file_key(&prefix, "centroids.bin"),
                    built.centroids_bytes,
                )
                .await?;

            let store_ref = Arc::clone(store);
            stream::iter(built.objects_to_upload.into_iter().map(Ok))
                .try_for_each_concurrent(MAX_UPLOAD_CONCURRENCY, |obj| {
                    let s = Arc::clone(&store_ref);
                    async move {
                        s.put_if_not_exists(&obj.key, obj.bytes).await?;
                        Ok::<(), FloeError>(())
                    }
                })
                .await?;

            (built.cluster_count, built.doc_count)
        }
        StorageLayout::Monolithic => {
            let built = tokio::task::spawn_blocking(move || {
                build_ivf_index_with_bq(
                    &idx_docs,
                    dim,
                    metric,
                    ivf_cfg,
                    true,
                    DEFAULT_ROTATION_SEED,
                )
            })
            .await
            .map_err(|e| FloeError::Storage(format!("monolithic build join error: {e}")))??;

            store
                .put_if_not_exists(
                    &index_file_key(&prefix, "centroids.bin"),
                    built.centroids_bytes,
                )
                .await?;
            store
                .put_if_not_exists(
                    &index_file_key(&prefix, "postings.bin"),
                    built.postings_bytes,
                )
                .await?;
            if let Some(bq_bytes) = built.bq_bytes {
                store
                    .put_if_not_exists(&index_file_key(&prefix, "bq_codes.bin"), bq_bytes)
                    .await?;
            }

            (built.cluster_count, built.doc_count)
        }
    };

    let meta = IndexMeta {
        index_id: index_id.to_string(),
        schema_version: 2,
        indexed_wal_seq: 1,
        doc_count: actual_docs,
        cluster_count: actual_clusters,
        vector_dim: dim,
        metric,
        quantization: "rabitq_1bit".to_string(),
        storage_layout: Some(layout.as_str().to_string()),
        created_at_ms: now_ms(),
    };
    let meta_bytes = Bytes::from(
        serde_json::to_vec(&meta)
            .map_err(|e| FloeError::Storage(format!("serialize index_meta: {e}")))?,
    );
    store
        .put_if_not_exists(&index_file_key(&prefix, "index_meta.json"), meta_bytes)
        .await?;

    let ptr = IndexPointer {
        index_id: index_id.to_string(),
        prefix,
        indexed_wal_seq: 1,
        doc_count: actual_docs,
        cluster_count: actual_clusters,
    };

    let manifest = Manifest {
        schema_version: 1,
        namespace: ns.to_string(),
        generation: 1,
        latest_wal_seq: 1,
        indexed_wal_seq: 1,
        schema: NamespaceSchema {
            vector_dim: dim,
            metric,
            attributes: BTreeMap::new(),
        },
        active_index: Some(ptr.clone()),
        parent_branch: None,
        wal_files: Vec::new(),
        retained_indexes: Vec::new(),
        retained_wals: Vec::new(),
    };

    let engine = FloeQueryEngine::new(Arc::clone(store));
    engine.manifest_store().create_if_absent(&manifest).await?;

    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((ptr, build_ms))
}

type QueriesWithGroundTruth = (Vec<Vec<f32>>, Vec<Vec<DocId>>);

fn select_queries_from_corpus(
    doc_ids: &[DocId],
    vectors: &[Vec<f32>],
    queries_fvecs: Option<&Path>,
    num_queries: usize,
    metric: DistanceMetric,
    top_k: usize,
    seed: u64,
) -> Result<QueriesWithGroundTruth> {
    let queries = if let Some(qpath) = queries_fvecs {
        let (_qdim, qs) = datasets::read_fvecs(qpath, Some(num_queries))?;
        qs
    } else {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);
        let n = vectors.len();
        let count = num_queries.min(n);
        let stride = (n / count.max(1)).max(1);
        let mut qs = Vec::with_capacity(count);
        for i in 0..count {
            let base = &vectors[(i * stride) % n];
            let mut q = base.clone();
            for x in &mut q {
                *x += rng.random_range(-0.02f32..0.02f32);
            }
            qs.push(q);
        }
        qs
    };
    let gt = compute_exact_ground_truth(doc_ids, vectors, &queries, metric, top_k);
    Ok((queries, gt))
}

/// Loads the primary real-world dataset according to `config`:
/// 1. Custom `--dataset-fvecs`, `--dataset-jsonl`, or `--dataset-f32-bin` if supplied.
/// 2. Otherwise official SIFT-1M from `--sift-dir` (downloading only if missing).
/// 3. If SIFT-1M is missing/unreachable, falls back cleanly to Hard-Distribution 128d
///    clearly labeled `"hard_zipf_isotropic_fallback"`.
pub fn load_primary_dataset(config: &V07BenchConfig) -> Result<VectorDataset> {
    if let Some(ref base_path) = config.dataset_fvecs {
        if let Some(ref q_path) = config.queries_fvecs {
            return datasets::load_texmex_dataset(
                "custom_fvecs",
                base_path,
                q_path,
                config.gt_ivecs.as_deref(),
                config.metric,
                config.base_limit,
                Some(config.queries),
                config.top_k,
            );
        }
        let (dim, base_vectors) = datasets::read_fvecs(base_path, config.base_limit)?;
        let doc_ids: Vec<DocId> = (0..base_vectors.len())
            .map(datasets::texmex_doc_id)
            .collect();
        let (queries, ground_truth) = select_queries_from_corpus(
            &doc_ids,
            &base_vectors,
            None,
            config.queries,
            config.metric,
            config.top_k,
            config.seed,
        )?;
        return Ok(VectorDataset {
            name: "custom_fvecs".to_string(),
            metric: config.metric,
            dim,
            doc_ids,
            base_vectors,
            queries,
            ground_truth,
        });
    }

    if let Some(ref jsonl_path) = config.dataset_jsonl {
        let (dim, doc_ids, base_vectors) =
            datasets::read_jsonl_vectors(jsonl_path, config.base_limit)?;
        let (queries, ground_truth) = select_queries_from_corpus(
            &doc_ids,
            &base_vectors,
            config.queries_fvecs.as_deref(),
            config.queries,
            config.metric,
            config.top_k,
            config.seed,
        )?;
        return Ok(VectorDataset {
            name: "custom_jsonl".to_string(),
            metric: config.metric,
            dim,
            doc_ids,
            base_vectors,
            queries,
            ground_truth,
        });
    }

    if let Some(ref bin_path) = config.dataset_f32_bin {
        let dim = config.dim.ok_or_else(|| {
            FloeError::InvalidQuery("--dim is required when using --dataset-f32-bin".to_string())
        })?;
        let base_vectors = datasets::read_raw_f32_bin(bin_path, dim, config.base_limit)?;
        let doc_ids: Vec<DocId> = (0..base_vectors.len())
            .map(datasets::texmex_doc_id)
            .collect();
        let (queries, ground_truth) = select_queries_from_corpus(
            &doc_ids,
            &base_vectors,
            config.queries_fvecs.as_deref(),
            config.queries,
            config.metric,
            config.top_k,
            config.seed,
        )?;
        return Ok(VectorDataset {
            name: "custom_f32_bin".to_string(),
            metric: config.metric,
            dim,
            doc_ids,
            base_vectors,
            queries,
            ground_truth,
        });
    }

    match datasets::load_sift1m(
        &config.sift_dir,
        config.base_limit,
        Some(config.queries),
        config.top_k,
    ) {
        Ok(ds) => Ok(ds),
        Err(err) => {
            tracing::warn!(
                error = %err,
                sift_dir = %config.sift_dir.display(),
                "SIFT-1M unavailable; falling back to hard_zipf_isotropic_fallback"
            );
            let n = config.base_limit.unwrap_or(100_000);
            let mut ds =
                generate_hard_distribution(n, 128, config.queries, config.top_k, config.seed);
            ds.name = "hard_zipf_isotropic_fallback".to_string();
            Ok(ds)
        }
    }
}

/// Evaluates Part 1 sweeps (`n_probe` and optional `bq_oversample`) on a loaded `VectorDataset`.
#[allow(clippy::too_many_arguments)]
async fn evaluate_dataset_sweeps(
    dataset: &VectorDataset,
    dataset_label: &str,
    ns: &str,
    index_id: &str,
    clusters: u32,
    max_iters: usize,
    top_k: usize,
    synthetic_rtt_ms: u64,
    chunk_size: u64,
    n_probe_sweep: &[usize],
    bq_oversample_sweep: &[usize],
    default_bq_oversample: usize,
    oversample_sweep_n_probe: usize,
    seed: u64,
) -> Result<Vec<RealBenchPoint>> {
    let data_dir = tempdir()?;
    let nvme_dir = tempdir()?;

    let (actual_clusters, index_build_ms, postings_total_bytes, bq_total_bytes) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let (ptr, build_ms) = build_and_publish_direct_index(
            &store,
            ns,
            index_id,
            &dataset.doc_ids,
            &dataset.base_vectors,
            dataset.dim,
            dataset.metric,
            clusters,
            max_iters,
            seed,
            StorageLayout::ClusterSharded,
        )
        .await?;
        let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;
        (
            ptr.cluster_count,
            build_ms,
            sizes.postings_total_bytes,
            sizes.bq_total_bytes,
        )
    };

    let fs_store = LocalFsObjectStore::new(data_dir.path())?;
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        tracked,
        LatencyProfile::new(Duration::from_millis(synthetic_rtt_ms), Duration::ZERO),
    ));
    let cache = Arc::new(TieredCacheObjectStore::new(
        Arc::clone(&store),
        TieredCacheConfig {
            ram_capacity_bytes: 1024 * 1024 * 1024,
            nvme_capacity_bytes: 4 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();

    let mut sweep_plan: Vec<(&str, usize, usize)> = Vec::new();
    for &np in n_probe_sweep {
        let clamped_np = np.min(actual_clusters as usize).max(1);
        sweep_plan.push(("n_probe", clamped_np, default_bq_oversample));
    }
    let os_np = oversample_sweep_n_probe
        .min(actual_clusters as usize)
        .max(1);
    for &os in bq_oversample_sweep {
        sweep_plan.push(("bq_oversample", os_np, os));
    }

    let q_count = dataset.queries.len();
    let qn = q_count.max(1) as f64;
    let mut points = Vec::with_capacity(sweep_plan.len());

    for (sweep_kind, n_probe, bq_oversample) in sweep_plan {
        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
            .with_bq_oversample(bq_oversample)
            .with_full_bq_prefetch_threshold_bytes(0);

        // 1. Cold tier (Strong, evict_all + clear_manifest_cache per query)
        let mut cold_lats = Vec::with_capacity(q_count);
        let mut recall_sum = 0.0f64;
        let mut cold_rtts_sum = 0u64;
        let mut bq_full_gets = 0u64;
        let mut pst_full_gets = 0u64;
        let mut bq_bytes_sum = 0u64;
        let mut pst_bytes_sum = 0u64;

        for (q_idx, qv) in dataset.queries.iter().enumerate() {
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
                    top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            let bq_io = store.inner().stats_for_bq();
            let pst_io = store.inner().stats_for_postings();

            bq_full_gets += bq_io.get_count;
            pst_full_gets += pst_io.get_count;
            bq_bytes_sum += bq_io.total_bytes();
            pst_bytes_sum += pst_io.total_bytes();
            cold_rtts_sum += resp.stats.obj_store_rtts;
            cold_lats.push(resp.stats.elapsed_ms);

            let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            recall_sum += compute_recall_at_k(&dataset.ground_truth[q_idx], &actual_ids, top_k);
        }

        // Prime NVMe + eventual manifest cache once across all queries
        for qv in &dataset.queries {
            let _ = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
        }

        // 2. Warm NVMe tier (Eventual, evict_ram per query)
        let mut warm_lats = Vec::with_capacity(q_count);
        let mut warm_rtts_sum = 0u64;
        for qv in &dataset.queries {
            cache.evict_ram().await;
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            warm_rtts_sum += resp.stats.obj_store_rtts;
            warm_lats.push(resp.stats.elapsed_ms);
        }

        // Prime RAM once
        for qv in &dataset.queries {
            let _ = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
        }

        // 3. Hot RAM tier (Eventual)
        let mut hot_lats = Vec::with_capacity(q_count);
        let mut hot_rtts_sum = 0u64;
        for qv in &dataset.queries {
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            hot_rtts_sum += resp.stats.obj_store_rtts;
            hot_lats.push(resp.stats.elapsed_ms);
        }

        cold_lats.sort_by(f64::total_cmp);
        warm_lats.sort_by(f64::total_cmp);
        hot_lats.sort_by(f64::total_cmp);

        let avg_bq_bytes = bq_bytes_sum / q_count.max(1) as u64;
        let avg_pst_bytes = pst_bytes_sum / q_count.max(1) as u64;
        let bq_pct_read = if bq_total_bytes > 0 {
            (avg_bq_bytes as f64 / bq_total_bytes as f64) * 100.0
        } else {
            0.0
        };
        let postings_pct_read = if postings_total_bytes > 0 {
            (avg_pst_bytes as f64 / postings_total_bytes as f64) * 100.0
        } else {
            0.0
        };

        points.push(RealBenchPoint {
            dataset: dataset_label.to_string(),
            sweep_kind: sweep_kind.to_string(),
            doc_count: dataset.len(),
            vector_dim: dataset.dim,
            metric: metric_label(dataset.metric).to_string(),
            clusters: actual_clusters,
            index_build_ms,
            queries: q_count,
            n_probe,
            bq_oversample,
            recall_at_10: recall_sum / qn,
            cold_p50_ms: percentile_ms(&cold_lats, 0.50),
            cold_p95_ms: percentile_ms(&cold_lats, 0.95),
            cold_p99_ms: percentile_ms(&cold_lats, 0.99),
            warm_nvme_p50_ms: percentile_ms(&warm_lats, 0.50),
            warm_nvme_p95_ms: percentile_ms(&warm_lats, 0.95),
            warm_nvme_p99_ms: percentile_ms(&warm_lats, 0.99),
            hot_ram_p50_ms: percentile_ms(&hot_lats, 0.50),
            hot_ram_p95_ms: percentile_ms(&hot_lats, 0.95),
            hot_ram_p99_ms: percentile_ms(&hot_lats, 0.99),
            cold_avg_rtts: cold_rtts_sum as f64 / qn,
            warm_avg_rtts: warm_rtts_sum as f64 / qn,
            hot_avg_rtts: hot_rtts_sum as f64 / qn,
            bq_full_get_count: bq_full_gets,
            postings_full_get_count: pst_full_gets,
            bq_bytes_read: avg_bq_bytes,
            bq_total_bytes,
            bq_pct_read,
            postings_bytes_read: avg_pst_bytes,
            postings_total_bytes,
            postings_pct_read,
            immutability_violations: store.immutability_violations(),
        });
    }

    Ok(points)
}

/// Part 2: Full-BQ (`v0.6` monolithic prefetch) vs. Range-Read BQ (`v0.7` sharded) A/B comparison.
async fn run_bq_ab_comparison(
    primary: &VectorDataset,
    config: &V07BenchConfig,
) -> Result<Vec<BqComparisonPoint>> {
    let n = config.bq_ab_doc_count.min(primary.len());
    let q_count = config.bq_ab_queries.min(primary.queries.len()).max(1);
    let sub_ids = &primary.doc_ids[..n];
    let sub_vecs = &primary.base_vectors[..n];
    let sub_queries = &primary.queries[..q_count];
    let sub_gt = if n == primary.len() {
        primary.ground_truth[..q_count].to_vec()
    } else {
        compute_exact_ground_truth(sub_ids, sub_vecs, sub_queries, primary.metric, config.top_k)
    };

    let clusters = if n >= 500_000 {
        config.clusters.min(2048)
    } else {
        ((n / 256).max(16) as u32).min(config.clusters)
    };
    let n_probe = 32usize.min(clusters as usize).max(1);
    let bq_oversample = config.default_bq_oversample;

    let variants = [
        (
            "v06_full_bq_prefetch",
            StorageLayout::Monolithic,
            u64::MAX,
            "01JEX9K2M4N6P8Q0R2S4T6V8B1",
        ),
        (
            "v07_range_read_bq_sharded",
            StorageLayout::ClusterSharded,
            0u64,
            "01JEX9K2M4N6P8Q0R2S4T6V8B2",
        ),
    ];

    let mut results = Vec::with_capacity(2);
    for (variant_name, layout, prefetch_threshold, index_id) in variants {
        let data_dir = tempdir()?;
        let nvme_dir = tempdir()?;
        let ns = format!("v07_bq_ab_{variant_name}");

        let (actual_clusters, postings_total_bytes, bq_total_bytes) = {
            let fs_store = LocalFsObjectStore::new(data_dir.path())?;
            let store = Arc::new(InstrumentedObjectStore::new(fs_store));
            let (ptr, _build_ms) = build_and_publish_direct_index(
                &store,
                &ns,
                index_id,
                sub_ids,
                sub_vecs,
                primary.dim,
                primary.metric,
                clusters,
                config.max_iters,
                config.seed,
                layout,
            )
            .await?;
            let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;
            (
                ptr.cluster_count,
                sizes.postings_total_bytes,
                sizes.bq_total_bytes,
            )
        };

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
        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
            .with_bq_oversample(bq_oversample)
            .with_full_bq_prefetch_threshold_bytes(prefetch_threshold);

        // Cold Strong pass
        let mut cold_lats = Vec::with_capacity(q_count);
        let mut recall_sum = 0.0f64;
        let mut strong_rtts_sum = 0u64;
        let mut bq_full_gets = 0u64;
        let mut bq_bytes_sum = 0u64;
        let mut pst_bytes_sum = 0u64;

        for (q_idx, qv) in sub_queries.iter().enumerate() {
            cache.evict_all().await;
            engine.clear_manifest_cache();
            store.reset_metrics();
            store.inner().reset_key_stats();

            let resp = engine
                .query(QueryRequest {
                    namespace: ns.clone(),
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
            let bq_io = store.inner().stats_for_bq();
            let pst_io = store.inner().stats_for_postings();

            bq_full_gets += bq_io.get_count;
            bq_bytes_sum += bq_io.total_bytes();
            pst_bytes_sum += pst_io.total_bytes();
            strong_rtts_sum += resp.stats.obj_store_rtts;
            cold_lats.push(resp.stats.elapsed_ms);

            let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            recall_sum += compute_recall_at_k(&sub_gt[q_idx], &actual_ids, config.top_k);
        }

        // Cold Eventual RTT pass (manifest pre-cached, index data evicted)
        let _ = engine
            .query(QueryRequest {
                namespace: ns.clone(),
                vector: Some(sub_queries[0].clone()),
                text_query: None,
                filter: None,
                top_k: config.top_k,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await?;
        let mut eventual_rtts_sum = 0u64;
        for qv in sub_queries {
            cache.evict_all().await;
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.clone(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            eventual_rtts_sum += resp.stats.obj_store_rtts;
        }

        // Prime NVMe and measure Warm NVMe (Eventual)
        for qv in sub_queries {
            let _ = engine
                .query(QueryRequest {
                    namespace: ns.clone(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
        }
        let mut warm_lats = Vec::with_capacity(q_count);
        for qv in sub_queries {
            cache.evict_ram().await;
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.clone(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            warm_lats.push(resp.stats.elapsed_ms);
        }

        // Prime RAM and measure Hot RAM (Eventual)
        for qv in sub_queries {
            let _ = engine
                .query(QueryRequest {
                    namespace: ns.clone(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
        }
        let mut hot_lats = Vec::with_capacity(q_count);
        for qv in sub_queries {
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.clone(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Eventual,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            hot_lats.push(resp.stats.elapsed_ms);
        }

        cold_lats.sort_by(f64::total_cmp);
        warm_lats.sort_by(f64::total_cmp);
        hot_lats.sort_by(f64::total_cmp);

        let qn = q_count as f64;
        let avg_bq = bq_bytes_sum / q_count as u64;
        let avg_pst = pst_bytes_sum / q_count as u64;

        results.push(BqComparisonPoint {
            variant: variant_name.to_string(),
            storage_layout: layout.as_str().to_string(),
            doc_count: n,
            vector_dim: primary.dim,
            clusters: actual_clusters,
            n_probe,
            bq_oversample,
            queries: q_count,
            recall_at_10: recall_sum / qn,
            bq_full_get_count: bq_full_gets,
            bq_bytes_read: avg_bq,
            bq_total_bytes,
            bq_pct_read: if bq_total_bytes > 0 {
                (avg_bq as f64 / bq_total_bytes as f64) * 100.0
            } else {
                0.0
            },
            postings_bytes_read: avg_pst,
            postings_total_bytes,
            postings_pct_read: if postings_total_bytes > 0 {
                (avg_pst as f64 / postings_total_bytes as f64) * 100.0
            } else {
                0.0
            },
            cold_p50_ms: percentile_ms(&cold_lats, 0.50),
            cold_p95_ms: percentile_ms(&cold_lats, 0.95),
            cold_p99_ms: percentile_ms(&cold_lats, 0.99),
            warm_nvme_p50_ms: percentile_ms(&warm_lats, 0.50),
            hot_ram_p50_ms: percentile_ms(&hot_lats, 0.50),
            avg_rtts_strong: strong_rtts_sum as f64 / qn,
            avg_rtts_eventual: eventual_rtts_sum as f64 / qn,
            immutability_violations: store.immutability_violations(),
        });
    }

    Ok(results)
}

/// Part 3: Monolithic vs. Cluster-Sharded SPFresh incremental write-amplification comparison.
///
/// Builds an initial `spfresh_docs`-vector index (`K = spfresh_clusters`), then applies 1.5%
/// localized upserts + deletes across `spfresh_rounds` rounds targeting ~2% of clusters so both
/// splits and merges trigger while ~95%+ of clusters remain untouched.
async fn run_spfresh_wa_comparison(
    primary: &VectorDataset,
    config: &V07BenchConfig,
) -> Result<Vec<SpfreshWaPoint>> {
    let n_init = config.spfresh_docs;
    let (dim, metric, init_ids, init_vecs, base_queries) =
        if primary.len() >= n_init && primary.dim == 128 {
            (
                primary.dim,
                primary.metric,
                primary.doc_ids[..n_init].to_vec(),
                primary.base_vectors[..n_init].to_vec(),
                primary.queries.iter().take(25).cloned().collect::<Vec<_>>(),
            )
        } else {
            let (docs, qs) = generate_clustered_docs_and_queries(
                n_init,
                128,
                config.spfresh_clusters as usize,
                25,
                config.seed ^ 0x50F2_E541,
            );
            let ids: Vec<DocId> = docs.iter().map(|d| d.id.clone()).collect();
            let vecs: Vec<Vec<f32>> = docs.into_iter().map(|d| d.vector).collect();
            (128usize, DistanceMetric::Cosine, ids, vecs, qs)
        };

    let init_k = config
        .spfresh_clusters
        .min((n_init / 64).max(16) as u32)
        .max(16);
    let rounds = config.spfresh_rounds.max(1);

    // Pre-build a reference clustering once so we know exact initial cluster assignments,
    // centroids, and sizes to construct localized 1.5% updates that deterministically trigger
    // localized splits AND merges in ~2% of clusters!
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
    let ref_seed = config.seed ^ 0x50F2_0001;
    let ref_built = tokio::task::spawn_blocking(move || {
        build_ivf_index_with_bq(
            &ref_docs,
            dim,
            metric,
            IvfBuildConfig {
                cluster_count: Some(init_k),
                max_iters: 6,
                seed: ref_seed,
            },
            false,
            DEFAULT_ROTATION_SEED,
        )
    })
    .await
    .map_err(|e| FloeError::Storage(format!("ref spfresh build join: {e}")))??;

    // Sort clusters by size to pick:
    // - ~1.5% hot target clusters (moderate-to-large) for localized insertions -> triggers splits
    // - ~0.5% small target clusters for localized deletions -> triggers merges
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
        .find(|&&(_, s)| s >= 16)
        .map(|&(_, s)| s)
        .unwrap_or(32);

    // Total incremental ops = 1.5% of n_init (~3,000 for 200k).
    let total_delta_ops = ((n_init as f64) * 0.015).round() as usize;
    let total_upserts = ((total_delta_ops as f64) * 0.80).round().max(60.0) as usize;
    let target_delete_budget = total_delta_ops.saturating_sub(total_upserts).max(20);

    // Pick up to ~1% of clusters (e.g. 10 clusters for K=1024) for hot localized insertions.
    let num_hot_clusters = ((init_k as usize) / 100).clamp(2, 12);
    let hot_clusters: Vec<usize> = size_order
        .iter()
        .rev()
        .take(num_hot_clusters)
        .map(|&(cid, _)| cid)
        .collect();

    // Pick ~0.5% of smallest non-trivial clusters (e.g. 4-6 clusters) for localized deletions.
    let num_cold_clusters = ((init_k as usize) / 200).clamp(2, 6);
    let cold_clusters: Vec<usize> = size_order
        .iter()
        .filter(|&&(cid, sz)| sz >= 8 && !hot_clusters.contains(&cid))
        .take(num_cold_clusters)
        .map(|&(cid, _)| cid)
        .collect();

    let per_hot_upserts = (total_upserts / num_hot_clusters.max(1)).max(10);
    // Set s_max just above max_initial_size so ONLY hot clusters receiving localized insertions
    // exceed s_max and split; untouched clusters remain <= s_max and are 100% reused!
    let s_max = max_initial_size + (per_hot_upserts / 3).max(8);
    // Set s_min below min_nonzero_size so untouched clusters stay >= s_min, while cold clusters
    // after deleting 85% of their docs fall below s_min and merge!
    let s_min = (min_nonzero_size / 2).clamp(4, (s_max / 4).max(4));

    // Pre-generate the exact per-round upsert docs and delete IDs so Monolithic and ClusterSharded
    // execute the IDENTICAL localized streaming workload!
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0x50F2_9999);
    let mut all_new_docs: Vec<Document> = Vec::with_capacity(total_upserts);
    for i in 0..total_upserts {
        let cid = hot_clusters[i % hot_clusters.len()];
        let centroid = ref_built
            .centroids
            .centroid(cid)
            .expect("hot cluster centroid");
        let mut v = Vec::with_capacity(dim);
        let spread = match metric {
            DistanceMetric::L2 => 2.0f32,
            DistanceMetric::Cosine | DistanceMetric::DotProduct => 0.02f32,
        };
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
            id: format!("spfresh-inc-{i:07}"),
            vector: v,
            attributes: BTreeMap::new(),
        });
    }

    let mut all_delete_ids: Vec<DocId> = Vec::new();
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

    // Build exact post-update ground truth oracle once for post-update Recall@10 verification.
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

    // Split upserts and deletes across `rounds` rounds.
    let upserts_per_round = actual_upserts.div_ceil(rounds);
    let deletes_per_round = actual_deletes.div_ceil(rounds);

    let spfresh_cfg = SpfreshConfig {
        s_max,
        s_min,
        tombstone_ratio_threshold: 0.25,
        seed: config.seed ^ 0x50F2_7777,
    };

    let layouts = [
        (StorageLayout::Monolithic, "01JEX9K2M4N6P8Q0R2S4T6V8C1"),
        (StorageLayout::ClusterSharded, "01JEX9K2M4N6P8Q0R2S4T6V8C2"),
    ];

    let mut results = Vec::with_capacity(2);
    for (layout, index_id) in layouts {
        let data_dir = tempdir()?;
        let ns = format!("v07_spfresh_wa_{}", layout.as_str());
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));

        let (init_ptr, _) = build_and_publish_direct_index(
            &store,
            &ns,
            index_id,
            &init_ids,
            &init_vecs,
            dim,
            metric,
            init_k,
            6,
            config.seed ^ 0x50F2_0001,
            layout,
        )
        .await?;

        let init_sizes = measure_index_storage_sizes(store.inner(), &init_ptr).await?;
        let total_index_bytes = init_sizes.centroids_bytes
            + init_sizes.postings_total_bytes
            + init_sizes.bq_total_bytes;

        let engine = FloeQueryEngine::new(Arc::clone(&store));
        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(init_k),
                    max_iters: 6,
                    seed: config.seed ^ 0x50F2_0001,
                },
                spfresh: spfresh_cfg,
                enable_bq: true,
                storage_layout: layout,
                ..Default::default()
            },
        );
        indexer.reset_telemetry();

        let mut total_bytes_written = 0u64;
        let mut last_ptr = init_ptr;

        for r in 0..rounds {
            let u_start = r * upserts_per_round;
            let u_end = (u_start + upserts_per_round).min(actual_upserts);
            if u_start < u_end {
                engine
                    .upsert(&ns, all_new_docs[u_start..u_end].to_vec())
                    .await?;
            }

            let d_start = r * deletes_per_round;
            let d_end = (d_start + deletes_per_round).min(actual_deletes);
            if d_start < d_end {
                engine
                    .delete(&ns, all_delete_ids[d_start..d_end].to_vec())
                    .await?;
            }

            store.reset_metrics();
            if let Some(ptr) = indexer.index_namespace(&ns).await? {
                last_ptr = ptr;
            }
            total_bytes_written += store.snapshot().bytes_written;
        }

        let telem = indexer.telemetry_snapshot();
        let avg_bytes_per_round = total_bytes_written / rounds as u64;
        let wa_per_round_pct = if total_index_bytes > 0 {
            (avg_bytes_per_round as f64 / total_index_bytes as f64) * 100.0
        } else {
            0.0
        };
        let wa_cum_pct = if total_index_bytes > 0 {
            (total_bytes_written as f64 / total_index_bytes as f64) * 100.0
        } else {
            0.0
        };

        // Measure post-update Recall@10 across `base_queries`
        let eval_n_probe = 32usize.min(last_ptr.cluster_count as usize).max(1);
        let mut recall_sum = 0.0f64;
        for (q_idx, qv) in base_queries.iter().enumerate() {
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.clone(),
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
            let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            recall_sum += compute_recall_at_k(&post_gt[q_idx], &actual_ids, config.top_k);
        }

        results.push(SpfreshWaPoint {
            storage_layout: layout.as_str().to_string(),
            initial_docs: n_init,
            vector_dim: dim,
            initial_clusters: init_k,
            rounds,
            incremental_upserts: actual_upserts,
            incremental_deletes: actual_deletes,
            incremental_pct: ((actual_upserts + actual_deletes) as f64 / n_init as f64) * 100.0,
            global_kmeans_runs: telem.global_kmeans_runs,
            total_index_bytes,
            bytes_written_during_incremental_index: total_bytes_written,
            avg_bytes_written_per_round: avg_bytes_per_round,
            write_amplification_pct: wa_per_round_pct,
            write_amplification_cumulative_pct: wa_cum_pct,
            clusters_reused: telem.clusters_reused,
            clusters_rewritten: telem.clusters_rewritten,
            splits_triggered: telem.splits_triggered,
            merges_triggered: telem.merges_triggered,
            final_doc_count: last_ptr.doc_count,
            final_clusters: last_ptr.cluster_count,
            post_update_recall_at_10: recall_sum / base_queries.len().max(1) as f64,
            immutability_violations: store.immutability_violations(),
        });
    }

    Ok(results)
}

/// Part 4: Cross-branch shared-cluster GC chaos audit.
///
/// Exercises `parent -> child_a -> SPFresh update on parent -> child_b -> SPFresh update on parent
/// -> gc_sweep` past `retention_ttl` under concurrent queries across all 3 branches.
pub async fn run_shared_cluster_gc_audit(seed: u64) -> Result<SharedClusterGcAuditResult> {
    let dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(dir.path())?;
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = Arc::new(FloeQueryEngine::new(Arc::clone(&store)));

    let parent = "v07_gc_parent";
    let child_a = "v07_gc_child_a";
    let child_b = "v07_gc_child_b";
    let dim = 64usize;
    let initial_docs = 2_000usize;
    let init_k = 32u32;

    let (docs, queries) = generate_clustered_docs_and_queries(initial_docs, dim, 32, 8, seed);

    engine
        .create_namespace(
            parent,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await?;
    engine.upsert(parent, docs).await?;

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(init_k),
                max_iters: 8,
                seed,
            },
            spfresh: SpfreshConfig {
                s_max: 90,
                s_min: 12,
                tombstone_ratio_threshold: 0.25,
                seed,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );
    let ptr0 = indexer
        .index_namespace(parent)
        .await?
        .expect("initial sharded index");

    // 1. Branch parent -> child_a (pins ptr0's cluster .pst/.bq objects).
    engine.branch(parent, child_a).await?;

    // 2. SPFresh incremental update #1 on parent (mutates a subset of clusters, retiring ptr0).
    let cen0_bytes = store
        .inner()
        .get(&index_file_key(&ptr0.prefix, "centroids.bin"))
        .await?
        .bytes;
    let cen0 = CentroidsFile::decode("centroids.bin", &cen0_bytes)?;
    let hot_c0 = cen0.centroid(0).expect("centroid 0").to_vec();
    let mut batch1 = Vec::with_capacity(80);
    for i in 0..80 {
        let mut v = hot_c0.clone();
        v[i % dim] += 0.001 * ((i % 7) as f32);
        batch1.push(Document {
            id: format!("gc-round1-{i:04}"),
            vector: v,
            attributes: BTreeMap::new(),
        });
    }
    engine.upsert(parent, batch1).await?;
    let _ptr1 = indexer
        .index_namespace(parent)
        .await?
        .expect("spfresh round 1");

    // 3. Branch parent -> child_b (pins ptr1's cluster objects).
    engine.branch(parent, child_b).await?;

    // 4. SPFresh incremental update #2 + #3 on parent so ptr2 becomes an unreferenced intermediate
    //    snapshot whose rewritten cluster objects can be safely reclaimed by GC while ptr0 (child_a),
    //    ptr1 (child_b), and ptr3 (parent) stay 100% intact!
    let mut batch2 = Vec::with_capacity(80);
    for i in 0..80 {
        let mut v = hot_c0.clone();
        v[(i + 3) % dim] += 0.002 * ((i % 5) as f32);
        batch2.push(Document {
            id: format!("gc-round2-{i:04}"),
            vector: v,
            attributes: BTreeMap::new(),
        });
    }
    engine.upsert(parent, batch2).await?;
    let _ptr2 = indexer
        .index_namespace(parent)
        .await?
        .expect("spfresh round 2");

    let mut batch3 = Vec::with_capacity(80);
    for i in 0..80 {
        let mut v = hot_c0.clone();
        v[(i + 7) % dim] += 0.003 * ((i % 5) as f32);
        batch3.push(Document {
            id: format!("gc-round3-{i:04}"),
            vector: v,
            attributes: BTreeMap::new(),
        });
    }
    engine.upsert(parent, batch3).await?;
    let _ptr3 = indexer
        .index_namespace(parent)
        .await?
        .expect("spfresh round 3");

    // Record baseline query hits on all 3 branches before GC.
    let mut baseline_hits: HashMap<&str, Vec<Vec<DocId>>> = HashMap::new();
    for ns in [parent, child_a, child_b] {
        let mut per_q = Vec::with_capacity(queries.len());
        for qv in &queries {
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: 10,
                    n_probe: Some(8),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            per_q.push(resp.hits.into_iter().map(|h| h.id).collect());
        }
        baseline_hits.insert(ns, per_q);
    }

    // Sleep past retention TTL so expired unreferenced cluster objects are eligible for deletion.
    let retention_ttl = Duration::from_millis(50);
    tokio::time::sleep(Duration::from_millis(90)).await;

    // Launch concurrent readers across all 3 branches while gc_sweep runs!
    let stop = Arc::new(AtomicBool::new(false));
    let query_count = Arc::new(AtomicU64::new(0));
    let err_count = Arc::new(AtomicU64::new(0));
    let queries_arc = Arc::new(queries.clone());

    let mut reader_handles = Vec::new();
    for branch_ns in [parent, child_a, child_b] {
        let eng = Arc::clone(&engine);
        let stp = Arc::clone(&stop);
        let qcnt = Arc::clone(&query_count);
        let ecnt = Arc::clone(&err_count);
        let qs = Arc::clone(&queries_arc);
        let ns_str = branch_ns.to_string();
        reader_handles.push(tokio::spawn(async move {
            let mut idx = 0usize;
            while !stp.load(Ordering::Relaxed) {
                let qv = &qs[idx % qs.len()];
                idx += 1;
                match eng
                    .query(QueryRequest {
                        namespace: ns_str.clone(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: None,
                        top_k: 10,
                        n_probe: Some(8),
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await
                {
                    Ok(resp) if !resp.hits.is_empty() => {
                        qcnt.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(_) | Err(_) => {
                        ecnt.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    // Run 2 GC sweeps while readers are actively querying all 3 branches.
    let gc1 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl,
            max_cas_retries: 32,
        },
    )
    .await?;
    tokio::time::sleep(Duration::from_millis(25)).await;
    let gc2 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl,
            max_cas_retries: 32,
        },
    )
    .await?;

    stop.store(true, Ordering::Relaxed);
    for h in reader_handles {
        let _ = h.await;
    }

    // Verify all 3 branches still return identical hits post-GC!
    let mut all_branches_verified = true;
    for ns in [parent, child_a, child_b] {
        let expected = &baseline_hits[ns];
        for (q_idx, qv) in queries.iter().enumerate() {
            match engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: 10,
                    n_probe: Some(8),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await
            {
                Ok(resp) => {
                    let got: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                    if got != expected[q_idx] {
                        all_branches_verified = false;
                    }
                }
                Err(_) => {
                    err_count.fetch_add(1, Ordering::Relaxed);
                    all_branches_verified = false;
                }
            }
        }
    }

    Ok(SharedClusterGcAuditResult {
        initial_docs,
        clusters: ptr0.cluster_count,
        concurrent_queries_completed: query_count.load(Ordering::Relaxed),
        deleted_cluster_objects: gc1.deleted_cluster_objects + gc2.deleted_cluster_objects,
        deleted_index_objects: gc1.deleted_index_objects + gc2.deleted_index_objects,
        deleted_wal_objects: gc1.deleted_wal_objects + gc2.deleted_wal_objects,
        protected_objects: gc1.protected_objects.max(gc2.protected_objects),
        missing_or_corrupt_errors: err_count.load(Ordering::Relaxed),
        immutability_violations: store.immutability_violations(),
        all_branches_verified,
    })
}

/// Runs the full `v0.7-production-hardening` real-world benchmark suite (Parts 1–4).
pub async fn run_v07_real_benchmark(config: V07BenchConfig) -> Result<V07BenchReport> {
    let primary = load_primary_dataset(&config)?;
    let primary_dataset_name = primary.name.clone();

    // Part 1A: Primary dataset (SIFT-1M 1M x 128d L2 or custom real corpus)
    let mut real_bench = evaluate_dataset_sweeps(
        &primary,
        &primary.name,
        "v07_real_primary",
        "01JEX9K2M4N6P8Q0R2S4T6V8A1",
        config.clusters,
        config.max_iters,
        config.top_k,
        config.synthetic_rtt_ms,
        config.chunk_size,
        &config.n_probe_sweep,
        &config.bq_oversample_sweep,
        config.default_bq_oversample,
        config.oversample_sweep_n_probe,
        config.seed,
    )
    .await?;

    // Part 1B: Adversarial Hard-Distribution 768d Cosine (unless skipped)
    if config.run_hard_768d && !config.skip_hard_fallback {
        let hard_ds = generate_hard_distribution(
            config.hard_doc_count,
            config.hard_dim,
            config.hard_queries,
            config.top_k,
            config.seed ^ 0x4A2D_0768,
        );
        let hard_points = evaluate_dataset_sweeps(
            &hard_ds,
            "hard_zipf_isotropic_fallback",
            "v07_real_hard768",
            "01JEX9K2M4N6P8Q0R2S4T6V8A2",
            config.hard_clusters,
            8,
            config.top_k,
            config.synthetic_rtt_ms,
            config.chunk_size,
            &config.n_probe_sweep,
            &[],
            config.default_bq_oversample,
            config.oversample_sweep_n_probe,
            config.seed ^ 0x4A2D_0768,
        )
        .await?;
        real_bench.extend(hard_points);
    }

    // Part 2: Full-BQ vs Range-Read BQ A/B comparison
    let bq_comparison = run_bq_ab_comparison(&primary, &config).await?;

    // Part 3: Monolithic vs Sharded SPFresh Write Amplification comparison
    let spfresh_wa = run_spfresh_wa_comparison(&primary, &config).await?;

    // Part 4: Cross-Branch Shared-Cluster GC Chaos Audit
    let gc_audit = run_shared_cluster_gc_audit(config.seed ^ 0x6C00_A0D1).await?;

    Ok(V07BenchReport {
        config,
        primary_dataset_name,
        real_bench,
        bq_comparison,
        spfresh_wa,
        gc_audit,
    })
}

/// Writes `v07_real_bench.{csv,json,md}`, `v07_bq_comparison.{csv,json}`, and
/// `v07_spfresh_wa.{csv,json}` under `output_dir`.
pub fn write_v07_outputs(report: &V07BenchReport, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    // 1. Full JSON report
    let real_json = serde_json::to_string_pretty(report)
        .map_err(|e| FloeError::Storage(format!("serialize v07_real_bench.json: {e}")))?;
    fs::write(output_dir.join("v07_real_bench.json"), real_json)?;

    // 2. Part 1 CSV
    let mut real_csv = String::from(
        "dataset,sweep_kind,doc_count,vector_dim,metric,clusters,index_build_ms,queries,n_probe,bq_oversample,recall_at_10,cold_p50_ms,cold_p95_ms,cold_p99_ms,warm_nvme_p50_ms,warm_nvme_p95_ms,warm_nvme_p99_ms,hot_ram_p50_ms,hot_ram_p95_ms,hot_ram_p99_ms,cold_avg_rtts,warm_avg_rtts,hot_avg_rtts,bq_full_get_count,postings_full_get_count,bq_bytes_read,bq_total_bytes,bq_pct_read,postings_bytes_read,postings_total_bytes,postings_pct_read,immutability_violations\n",
    );
    for p in &report.real_bench {
        real_csv.push_str(&format!(
            "{},{},{},{},{},{},{:.2},{},{},{},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{},{},{},{},{:.4},{},{},{:.4},{}\n",
            p.dataset,
            p.sweep_kind,
            p.doc_count,
            p.vector_dim,
            p.metric,
            p.clusters,
            p.index_build_ms,
            p.queries,
            p.n_probe,
            p.bq_oversample,
            p.recall_at_10,
            p.cold_p50_ms,
            p.cold_p95_ms,
            p.cold_p99_ms,
            p.warm_nvme_p50_ms,
            p.warm_nvme_p95_ms,
            p.warm_nvme_p99_ms,
            p.hot_ram_p50_ms,
            p.hot_ram_p95_ms,
            p.hot_ram_p99_ms,
            p.cold_avg_rtts,
            p.warm_avg_rtts,
            p.hot_avg_rtts,
            p.bq_full_get_count,
            p.postings_full_get_count,
            p.bq_bytes_read,
            p.bq_total_bytes,
            p.bq_pct_read,
            p.postings_bytes_read,
            p.postings_total_bytes,
            p.postings_pct_read,
            p.immutability_violations,
        ));
    }
    fs::write(output_dir.join("v07_real_bench.csv"), real_csv)?;

    // 3. Part 2 BQ A/B Comparison JSON + CSV
    let bq_json = serde_json::to_string_pretty(&report.bq_comparison)
        .map_err(|e| FloeError::Storage(format!("serialize v07_bq_comparison.json: {e}")))?;
    fs::write(output_dir.join("v07_bq_comparison.json"), bq_json)?;

    let mut bq_csv = String::from(
        "variant,storage_layout,doc_count,vector_dim,clusters,n_probe,bq_oversample,queries,recall_at_10,bq_full_get_count,bq_bytes_read,bq_total_bytes,bq_pct_read,postings_bytes_read,postings_total_bytes,postings_pct_read,cold_p50_ms,cold_p95_ms,cold_p99_ms,warm_nvme_p50_ms,hot_ram_p50_ms,avg_rtts_strong,avg_rtts_eventual,immutability_violations\n",
    );
    for b in &report.bq_comparison {
        bq_csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{:.4},{},{},{},{:.4},{},{},{:.4},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{}\n",
            b.variant,
            b.storage_layout,
            b.doc_count,
            b.vector_dim,
            b.clusters,
            b.n_probe,
            b.bq_oversample,
            b.queries,
            b.recall_at_10,
            b.bq_full_get_count,
            b.bq_bytes_read,
            b.bq_total_bytes,
            b.bq_pct_read,
            b.postings_bytes_read,
            b.postings_total_bytes,
            b.postings_pct_read,
            b.cold_p50_ms,
            b.cold_p95_ms,
            b.cold_p99_ms,
            b.warm_nvme_p50_ms,
            b.hot_ram_p50_ms,
            b.avg_rtts_strong,
            b.avg_rtts_eventual,
            b.immutability_violations,
        ));
    }
    fs::write(output_dir.join("v07_bq_comparison.csv"), bq_csv)?;

    // 4. Part 3 SPFresh WA Comparison JSON + CSV
    let wa_json = serde_json::to_string_pretty(&report.spfresh_wa)
        .map_err(|e| FloeError::Storage(format!("serialize v07_spfresh_wa.json: {e}")))?;
    fs::write(output_dir.join("v07_spfresh_wa.json"), wa_json)?;

    let mut wa_csv = String::from(
        "storage_layout,initial_docs,vector_dim,initial_clusters,rounds,incremental_upserts,incremental_deletes,incremental_pct,global_kmeans_runs,total_index_bytes,bytes_written_during_incremental_index,avg_bytes_written_per_round,write_amplification_pct,write_amplification_cumulative_pct,clusters_reused,clusters_rewritten,splits_triggered,merges_triggered,final_doc_count,final_clusters,post_update_recall_at_10,immutability_violations\n",
    );
    for w in &report.spfresh_wa {
        wa_csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.3},{},{},{},{},{:.4},{:.4},{},{},{},{},{},{},{:.4},{}\n",
            w.storage_layout,
            w.initial_docs,
            w.vector_dim,
            w.initial_clusters,
            w.rounds,
            w.incremental_upserts,
            w.incremental_deletes,
            w.incremental_pct,
            w.global_kmeans_runs,
            w.total_index_bytes,
            w.bytes_written_during_incremental_index,
            w.avg_bytes_written_per_round,
            w.write_amplification_pct,
            w.write_amplification_cumulative_pct,
            w.clusters_reused,
            w.clusters_rewritten,
            w.splits_triggered,
            w.merges_triggered,
            w.final_doc_count,
            w.final_clusters,
            w.post_update_recall_at_10,
            w.immutability_violations,
        ));
    }
    fs::write(output_dir.join("v07_spfresh_wa.csv"), wa_csv)?;

    // 5. Markdown summary (`v07_real_bench.md`)
    let mut md = String::new();
    md.push_str("# Floe v0.7 Production Hardening — Real-World Benchmark Summary\n\n");
    md.push_str("## Part 1: Real-World Recall / Latency / Byte-Budget Curve\n\n");
    md.push_str("| Dataset | Sweep | Docs | Dim | K | `n_probe` | `bq_os` | Recall@10 | Cold p50 (ms) | Cold p95 (ms) | Warm NVMe p50 (ms) | Hot RAM p50 (ms) | Cold RTTs | BQ Full Gets | BQ % | Postings % | Viol |\n");
    md.push_str(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for p in &report.real_bench {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {:.4} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {} | {:.3}% | {:.3}% | {} |\n",
            p.dataset,
            p.sweep_kind,
            p.doc_count,
            p.vector_dim,
            p.clusters,
            p.n_probe,
            p.bq_oversample,
            p.recall_at_10,
            p.cold_p50_ms,
            p.cold_p95_ms,
            p.warm_nvme_p50_ms,
            p.hot_ram_p50_ms,
            p.cold_avg_rtts,
            p.bq_full_get_count,
            p.bq_pct_read,
            p.postings_pct_read,
            p.immutability_violations,
        ));
    }

    md.push_str("\n## Part 2: Full-BQ vs. Range-Read BQ Cold Byte-Budget A/B Comparison\n\n");
    md.push_str("| Variant | Layout | Docs | K | `n_probe` | Recall@10 | BQ Full Gets | BQ Bytes | BQ % | Postings % | Cold p50 (ms) | Warm NVMe p50 (ms) | Hot RAM p50 (ms) | RTTs (Strong/Eventual) | Viol |\n");
    md.push_str("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for b in &report.bq_comparison {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.4} | {} | {} | {:.3}% | {:.3}% | {:.2} | {:.2} | {:.2} | {:.2} / {:.2} | {} |\n",
            b.variant,
            b.storage_layout,
            b.doc_count,
            b.clusters,
            b.n_probe,
            b.recall_at_10,
            b.bq_full_get_count,
            b.bq_bytes_read,
            b.bq_pct_read,
            b.postings_pct_read,
            b.cold_p50_ms,
            b.warm_nvme_p50_ms,
            b.hot_ram_p50_ms,
            b.avg_rtts_strong,
            b.avg_rtts_eventual,
            b.immutability_violations,
        ));
    }

    md.push_str("\n## Part 3: Monolithic vs. Cluster-Sharded SPFresh Write Amplification\n\n");
    md.push_str("| Layout | Initial Docs | K | Inc Upserts | Inc Deletes | Global KMeans | Index Bytes | Bytes Written (Total) | WA / Round (%) | WA Cumulative (%) | Reused | Rewritten | Splits | Merges | Post Recall@10 | Viol |\n");
    md.push_str(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for w in &report.spfresh_wa {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {:.2}% | {:.2}% | {} | {} | {} | {} | {:.4} | {} |\n",
            w.storage_layout,
            w.initial_docs,
            w.initial_clusters,
            w.incremental_upserts,
            w.incremental_deletes,
            w.global_kmeans_runs,
            w.total_index_bytes,
            w.bytes_written_during_incremental_index,
            w.write_amplification_pct,
            w.write_amplification_cumulative_pct,
            w.clusters_reused,
            w.clusters_rewritten,
            w.splits_triggered,
            w.merges_triggered,
            w.post_update_recall_at_10,
            w.immutability_violations,
        ));
    }

    let g = &report.gc_audit;
    md.push_str("\n## Part 4: Cross-Branch Shared-Cluster GC Chaos Audit\n\n");
    md.push_str(&format!(
        "- Initial docs: `{}` across `{}` sharded clusters\n- Concurrent queries completed across 3 branches during GC: `{}`\n- Deleted cluster objects (`.pst`/`.bq`): `{}`\n- Deleted index objects: `{}` | Deleted WAL objects: `{}`\n- Protected live/shared objects: `{}`\n- Missing or corrupt errors: `{}`\n- Immutability violations: `{}`\n- All 3 branches verified post-GC: `{}`\n",
        g.initial_docs,
        g.clusters,
        g.concurrent_queries_completed,
        g.deleted_cluster_objects,
        g.deleted_index_objects,
        g.deleted_wal_objects,
        g.protected_objects,
        g.missing_or_corrupt_errors,
        g.immutability_violations,
        g.all_branches_verified,
    ));

    fs::write(output_dir.join("v07_real_bench.md"), md)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn v07_shared_cluster_gc_chaos_audit_zero_errors() {
        let audit = run_shared_cluster_gc_audit(2026120607)
            .await
            .expect("gc chaos audit");
        assert!(
            audit.deleted_cluster_objects > 0,
            "expected reclaimed cluster objects > 0, got {:?}",
            audit
        );
        assert!(
            audit.protected_objects > 0,
            "expected protected shared objects > 0, got {:?}",
            audit
        );
        assert_eq!(audit.missing_or_corrupt_errors, 0);
        assert_eq!(audit.immutability_violations, 0);
        assert!(audit.all_branches_verified);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn v07_mini_end_to_end_pipeline_and_exports() {
        let out_dir = tempdir().expect("out dir");
        let ds_dir = tempdir().expect("ds dir");
        let hard = generate_hard_distribution(600, 32, 8, 10, 2026120608);
        let base_fvecs = ds_dir.path().join("base.fvecs");
        let q_fvecs = ds_dir.path().join("query.fvecs");
        datasets::write_fvecs(&base_fvecs, &hard.base_vectors).expect("write base");
        datasets::write_fvecs(&q_fvecs, &hard.queries).expect("write query");

        let cfg = V07BenchConfig {
            seed: 2026120608,
            dataset_fvecs: Some(base_fvecs),
            queries_fvecs: Some(q_fvecs),
            metric: DistanceMetric::Cosine,
            queries: 8,
            clusters: 16,
            max_iters: 4,
            synthetic_rtt_ms: 1,
            skip_hard_fallback: true,
            run_hard_768d: false,
            bq_ab_doc_count: 600,
            bq_ab_queries: 5,
            spfresh_docs: 600,
            spfresh_clusters: 16,
            spfresh_rounds: 2,
            n_probe_sweep: vec![4, 8],
            bq_oversample_sweep: vec![4, 12],
            default_bq_oversample: 12,
            oversample_sweep_n_probe: 8,
            ..Default::default()
        };

        let report = run_v07_real_benchmark(cfg).await.expect("run mini v07");
        write_v07_outputs(&report, out_dir.path()).expect("write outputs");

        assert_eq!(report.real_bench.len(), 4);
        for p in &report.real_bench {
            assert_eq!(p.bq_full_get_count, 0);
            assert_eq!(p.postings_full_get_count, 0);
            assert_eq!(p.immutability_violations, 0);
        }

        assert_eq!(report.bq_comparison.len(), 2);
        assert!(report.bq_comparison[0].bq_full_get_count > 0);
        assert_eq!(report.bq_comparison[1].bq_full_get_count, 0);

        assert_eq!(report.spfresh_wa.len(), 2);
        assert_eq!(report.spfresh_wa[0].global_kmeans_runs, 0);
        assert_eq!(report.spfresh_wa[1].global_kmeans_runs, 0);
        assert!(
            report.spfresh_wa[1].write_amplification_pct
                < report.spfresh_wa[0].write_amplification_pct,
            "sharded WA {:.2}% should be less than monolithic WA {:.2}%",
            report.spfresh_wa[1].write_amplification_pct,
            report.spfresh_wa[0].write_amplification_pct
        );

        assert_eq!(report.gc_audit.missing_or_corrupt_errors, 0);
        assert!(out_dir.path().join("v07_real_bench.csv").exists());
        assert!(out_dir.path().join("v07_real_bench.json").exists());
        assert!(out_dir.path().join("v07_real_bench.md").exists());
        assert!(out_dir.path().join("v07_bq_comparison.csv").exists());
        assert!(out_dir.path().join("v07_bq_comparison.json").exists());
        assert!(out_dir.path().join("v07_spfresh_wa.csv").exists());
        assert!(out_dir.path().join("v07_spfresh_wa.json").exists());
    }
}
