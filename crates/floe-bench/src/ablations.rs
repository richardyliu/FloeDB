//! Statistically rigorous ablation & multi-repeat benchmark harnesses for the Floe paper:
//!
//! 1. [`run_ablation_quantization`] — Quantization & rotation ablation comparing
//!    `no_rotation_sym_1bit`, `fwht_sym_1bit`, and `fwht_asym_4bit` across `bq_oversample`
//!    on SIFT-1M (`128d` L2) and an optional real high-dimensional dataset (e.g. GIST `960d`
//!    or BEIR FiQA `768d`).
//! 2. [`run_ablation_chunk_size`] — NVMe cache chunk size ablation (`64 KiB`, `128 KiB`, `256 KiB`)
//!    measuring multi-repeat latency, object-store `GET_RANGE` call amplification, byte read
//!    amplification, and NVMe chunk file counts.
//! 3. [`run_ablation_filter_selectivity`] — Filtered vector search ablation across `50%`, `10%`,
//!    `1%`, and `0.1%` selectivity (both uniform and cluster-correlated attributes) measuring
//!    Wave-1 pruning, dynamic `n_probe` expansion, byte budgets, exact filtered Recall@10, and
//!    cold/warm/hot latencies.
//! 4. [`run_sift1m_multirepeat`] — Full TEXMEX SIFT-1M (`1,000,000 x 128d` L2, `K=2048`)
//!    multi-repeat evaluation (`3` independent repeats, `1,000` Warm NVMe / Hot RAM queries,
//!    `100` stratified Cold queries) with `mean +/- std`, QPS, index footprint, and Peak RSS.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::codec::framing::extract_centroids_cluster_keys;
use floe_core::{
    index_file_key, index_prefix, AttrValue, AttributeSchema, AttributeType, ConsistencyLevel,
    DistanceMetric, DocId, FilterExpr, FloeError, IndexMeta, IndexPointer, Manifest,
    NamespaceSchema, QueryRequest, Result,
};
use floe_filter::{build_attrs_index, eval_filter, AttrClusterInput, FilterIndexReader};
use floe_index_vec::{
    build_sharded_ivf_index_with_options, fit_kmeans, BqScoringMode, CentroidsFile, CentroidsSlice,
    IndexDocument, IvfBuildConfig, StorageLayout, DEFAULT_ROTATION_SEED,
};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore, ObjectStore};
use floe_wal::ManifestStore;
use futures::stream::{self, StreamExt, TryStreamExt};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::datasets::{
    self, compute_exact_ground_truth, generate_hard_distribution, VectorDataset, DEFAULT_SIFT1M_DIR,
};
use crate::step1::{compute_recall_at_k, percentile_ms};
use crate::step5::{measure_index_storage_sizes, IndexStorageSizes, KeyTrackingObjectStore};

const MAX_UPLOAD_CONCURRENCY: usize = 64;
const PRIME_CONCURRENCY: usize = 32;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Computes `(mean, sample_std_dev)` for `values` (`0.0` std when `len <= 1`).
pub fn mean_and_std(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() <= 1 {
        return (mean, 0.0);
    }
    let var = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    (mean, var.max(0.0).sqrt())
}

/// Reads current process resident set size (RSS) in MiB via `ps -o rss= -p <pid>`.
pub fn current_rss_mib() -> f64 {
    let pid = std::process::id().to_string();
    let Ok(output) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output() else {
        return 0.0;
    };
    if !output.status.success() {
        return 0.0;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let kib: f64 = text.trim().parse().unwrap_or(0.0);
    kib / 1024.0
}

fn count_nvme_chunk_files(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    let mut count = 0u64;
    for entry in rd.flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) == Some("chunk") {
            count += 1;
        }
    }
    count
}

fn load_sift_or_fallback(
    sift_dir: &Path,
    base_limit: Option<usize>,
    query_limit: usize,
    top_k: usize,
    seed: u64,
    fallback_n: usize,
    allow_sift_download: bool,
) -> VectorDataset {
    let local_ready = sift_dir.join("sift_base.fvecs").is_file()
        && sift_dir.join("sift_query.fvecs").is_file()
        && sift_dir.join("sift_groundtruth.ivecs").is_file();
    if allow_sift_download || local_ready {
        match datasets::load_sift1m(sift_dir, base_limit, Some(query_limit), top_k) {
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
    let n = base_limit.unwrap_or(fallback_n);
    let mut ds = generate_hard_distribution(n, 128, query_limit, top_k, seed);
    ds.name = "hard_zipf_isotropic_fallback".to_string();
    ds
}

/// Builds and publishes a v2 cluster-sharded IVF+BQ index (with optional `attrs.bin` and
/// `bq_rotation_enabled` switch) directly into `store`.
#[allow(clippy::too_many_arguments)]
async fn build_and_publish_sharded_index<S: ObjectStore>(
    store: &Arc<S>,
    ns: &str,
    index_id: &str,
    idx_docs: Vec<IndexDocument>,
    dim: usize,
    metric: DistanceMetric,
    schema_attrs: BTreeMap<String, AttributeSchema>,
    cluster_count: u32,
    max_iters: usize,
    seed: u64,
    bq_rotation_enabled: bool,
    build_attrs: bool,
) -> Result<(IndexPointer, IndexStorageSizes, f64, f64)> {
    build_and_publish_sharded_index_inner(
        store,
        ns,
        index_id,
        idx_docs,
        dim,
        metric,
        schema_attrs,
        cluster_count,
        max_iters,
        seed,
        bq_rotation_enabled,
        build_attrs,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn build_and_publish_sharded_index_inner<S: ObjectStore>(
    store: &Arc<S>,
    ns: &str,
    index_id: &str,
    idx_docs: Vec<IndexDocument>,
    dim: usize,
    metric: DistanceMetric,
    schema_attrs: BTreeMap<String, AttributeSchema>,
    cluster_count: u32,
    max_iters: usize,
    seed: u64,
    bq_rotation_enabled: bool,
    build_attrs: bool,
    fp32_shadow: Option<(&str, &str)>,
) -> Result<(IndexPointer, IndexStorageSizes, f64, f64)> {
    let effective_k = (cluster_count as usize).min(idx_docs.len().max(1)) as u32;
    let ivf_cfg = IvfBuildConfig {
        cluster_count: Some(effective_k),
        max_iters,
        seed,
    };
    let prefix = index_prefix(ns, index_id);
    let ns_owned = ns.to_string();

    let t0 = Instant::now();
    let built = tokio::task::spawn_blocking(move || {
        build_sharded_ivf_index_with_options(
            &ns_owned,
            &idx_docs,
            dim,
            metric,
            ivf_cfg,
            true,
            DEFAULT_ROTATION_SEED,
            bq_rotation_enabled,
        )
    })
    .await
    .map_err(|e| FloeError::Storage(format!("sharded build join error: {e}")))??;

    let rss_after_build = current_rss_mib();

    let schema = NamespaceSchema {
        vector_dim: dim,
        metric,
        attributes: schema_attrs,
    };

    if build_attrs {
        let attr_inputs: Vec<AttrClusterInput<'_>> = built
            .blocks
            .iter()
            .map(|b| AttrClusterInput {
                cluster_id: b.cluster_id,
                attributes: &b.attributes,
            })
            .collect();
        let built_attrs = build_attrs_index(&attr_inputs, &schema)?;
        store
            .put_if_not_exists(&index_file_key(&prefix, "attrs.bin"), built_attrs.bytes)
            .await?;
    }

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

    let meta = IndexMeta {
        index_id: index_id.to_string(),
        schema_version: 2,
        indexed_wal_seq: 1,
        doc_count: built.doc_count,
        cluster_count: built.cluster_count,
        vector_dim: dim,
        metric,
        quantization: if bq_rotation_enabled {
            "rabitq_1bit".to_string()
        } else {
            "rabitq_1bit_no_rotation".to_string()
        },
        storage_layout: Some(StorageLayout::ClusterSharded.as_str().to_string()),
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
        doc_count: built.doc_count,
        cluster_count: built.cluster_count,
    };

    let manifest = Manifest {
        schema_version: 1,
        namespace: ns.to_string(),
        generation: 1,
        latest_wal_seq: 1,
        indexed_wal_seq: 1,
        schema: schema.clone(),
        active_index: Some(ptr.clone()),
        parent_branch: None,
        wal_files: Vec::new(),
        retained_indexes: Vec::new(),
        retained_wals: Vec::new(),
    };

    let engine = FloeQueryEngine::new(Arc::clone(store));
    engine.manifest_store().create_if_absent(&manifest).await?;

    if let Some((fp32_ns, fp32_idx)) = fp32_shadow {
        let fp32_prefix = index_prefix(fp32_ns, fp32_idx);
        let fp32_cen_bytes = Bytes::from(built.centroids.encode_v2_fp32()?);
        store
            .put_if_not_exists(
                &index_file_key(&fp32_prefix, "centroids.bin"),
                fp32_cen_bytes,
            )
            .await?;
        let fp32_ptr = IndexPointer {
            index_id: fp32_idx.to_string(),
            prefix: fp32_prefix,
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };
        let fp32_manifest = Manifest {
            schema_version: 1,
            namespace: fp32_ns.to_string(),
            generation: 1,
            latest_wal_seq: 1,
            indexed_wal_seq: 1,
            schema,
            active_index: Some(fp32_ptr),
            parent_branch: None,
            wal_files: Vec::new(),
            retained_indexes: Vec::new(),
            retained_wals: Vec::new(),
        };
        engine
            .manifest_store()
            .create_if_absent(&fp32_manifest)
            .await?;
    }

    let build_s = t0.elapsed().as_secs_f64();
    let sizes = measure_index_storage_sizes(store.as_ref(), &ptr).await?;
    Ok((ptr, sizes, build_s, rss_after_build))
}

/// Primes the cache concurrently across `queries` using `Eventual` consistency so NVMe / RAM
/// working sets are populated rapidly even under synthetic RTT profiles.
async fn prime_queries_concurrent<S: ObjectStore>(
    engine: &FloeQueryEngine<S>,
    ns: &str,
    queries: &[Vec<f32>],
    filter: Option<&FilterExpr>,
    top_k: usize,
    n_probe: Option<usize>,
) -> Result<()> {
    let futs = queries.iter().map(|qv| {
        let req = QueryRequest {
            namespace: ns.to_string(),
            vector: Some(qv.clone()),
            text_query: None,
            filter: filter.cloned(),
            top_k,
            n_probe,
            consistency: ConsistencyLevel::Eventual,
            include_attributes: false,
            include_vectors: false,
        };
        async move {
            let _ = engine.query(req).await?;
            Ok::<(), FloeError>(())
        }
    });
    stream::iter(futs)
        .buffer_unordered(PRIME_CONCURRENCY)
        .try_collect::<Vec<()>>()
        .await?;
    Ok(())
}

fn stratified_indices(total: usize, sample: usize) -> Vec<usize> {
    if total == 0 || sample == 0 {
        return Vec::new();
    }
    let count = sample.min(total);
    let stride = (total / count).max(1);
    (0..count).map(|i| (i * stride).min(total - 1)).collect()
}

// ============================================================================
// 1. Quantization & Rotation Ablation
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantAblationConfig {
    pub output_dir: PathBuf,
    pub seed: u64,
    pub sift_dir: PathBuf,
    pub sift_base_limit: usize,
    pub sift_clusters: u32,
    pub sift_queries: usize,
    pub sift_n_probes: Vec<usize>,
    pub highdim_fvecs: Option<PathBuf>,
    pub highdim_queries: Option<PathBuf>,
    pub highdim_gt: Option<PathBuf>,
    pub highdim_metric: DistanceMetric,
    pub highdim_name: String,
    pub highdim_base_limit: Option<usize>,
    pub highdim_clusters: u32,
    pub highdim_queries_limit: usize,
    pub highdim_n_probes: Vec<usize>,
    pub bq_oversample_sweep: Vec<usize>,
    pub top_k: usize,
    pub max_iters: usize,
    pub chunk_size: u64,
    pub allow_sift_download: bool,
}

impl Default for QuantAblationConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("docs/bench_data"),
            seed: 2026120701,
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            sift_base_limit: 200_000,
            sift_clusters: 1024,
            sift_queries: 500,
            sift_n_probes: vec![32, 64],
            highdim_fvecs: None,
            highdim_queries: None,
            highdim_gt: None,
            highdim_metric: DistanceMetric::L2,
            highdim_name: "highdim_custom".to_string(),
            highdim_base_limit: None,
            highdim_clusters: 512,
            highdim_queries_limit: 200,
            highdim_n_probes: vec![32],
            bq_oversample_sweep: vec![4, 8, 12, 16],
            top_k: 10,
            max_iters: 10,
            chunk_size: 256 * 1024,
            allow_sift_download: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantAblationPoint {
    pub dataset: String,
    pub dim: usize,
    pub doc_count: usize,
    pub clusters: u32,
    pub mode: String,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub queries: usize,
    pub recall_at_10: f64,
    pub recall_std: f64,
    pub warm_p50_ms: f64,
    pub warm_p95_ms: f64,
    pub hot_p50_ms: f64,
    pub hot_p95_ms: f64,
    pub postings_pct_read: f64,
    pub bq_pct_read: f64,
    pub postings_bytes_read: u64,
    pub postings_total_bytes: u64,
    pub bq_bytes_read: u64,
    pub bq_total_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantAblationReport {
    pub config: QuantAblationConfig,
    pub points: Vec<QuantAblationPoint>,
}

#[allow(clippy::too_many_arguments)]
async fn eval_quant_ablation_dataset(
    dataset: &VectorDataset,
    clusters: u32,
    n_probes: &[usize],
    bq_oversample_sweep: &[usize],
    top_k: usize,
    max_iters: usize,
    chunk_size: u64,
    seed: u64,
) -> Result<Vec<QuantAblationPoint>> {
    let data_dir = tempdir()?;
    let ns_rot = "ablate_quant_fwht";
    let ns_norot = "ablate_quant_norot";

    let make_idx_docs = || -> Vec<IndexDocument> {
        dataset
            .doc_ids
            .iter()
            .zip(dataset.base_vectors.iter())
            .map(|(id, v)| IndexDocument {
                doc_id: id.clone(),
                wal_seq: 1,
                vector: v.clone(),
                attributes: BTreeMap::new(),
            })
            .collect()
    };

    let (actual_clusters, sizes_rot, sizes_norot) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));

        let (ptr_rot, s_rot, _, _) = build_and_publish_sharded_index(
            &store,
            ns_rot,
            "idx_fwht",
            make_idx_docs(),
            dataset.dim,
            dataset.metric,
            BTreeMap::new(),
            clusters,
            max_iters,
            seed,
            true,
            false,
        )
        .await?;

        let (_ptr_norot, s_norot, _, _) = build_and_publish_sharded_index(
            &store,
            ns_norot,
            "idx_norot",
            make_idx_docs(),
            dataset.dim,
            dataset.metric,
            BTreeMap::new(),
            clusters,
            max_iters,
            seed,
            false,
            false,
        )
        .await?;

        (ptr_rot.cluster_count, s_rot, s_norot)
    };

    let modes: [(&str, &str, BqScoringMode, IndexStorageSizes); 3] = [
        (
            "no_rotation_sym_1bit",
            ns_norot,
            BqScoringMode::NoRotationSymmetric1Bit,
            sizes_norot,
        ),
        (
            "fwht_sym_1bit",
            ns_rot,
            BqScoringMode::FwhtSymmetric1Bit,
            sizes_rot,
        ),
        (
            "fwht_asym_4bit",
            ns_rot,
            BqScoringMode::FwhtAsymmetric4Bit,
            sizes_rot,
        ),
    ];

    let fs_uncached = LocalFsObjectStore::new(data_dir.path())?;
    let tracked_uncached = KeyTrackingObjectStore::new(fs_uncached);
    let store_uncached = Arc::new(InstrumentedObjectStore::new(tracked_uncached));

    let nvme_dir = tempdir()?;
    let fs_cached = LocalFsObjectStore::new(data_dir.path())?;
    let store_cached = Arc::new(InstrumentedObjectStore::new(fs_cached));
    let cache = Arc::new(TieredCacheObjectStore::new(
        Arc::clone(&store_cached),
        TieredCacheConfig {
            ram_capacity_bytes: 2 * 1024 * 1024 * 1024,
            nvme_capacity_bytes: 8 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();

    let q_count = dataset.queries.len();
    let qn = q_count.max(1) as f64;
    let mut points = Vec::new();

    for (mode_label, ns, scoring_mode, sizes) in modes {
        for &np in n_probes {
            let n_probe = np.min(actual_clusters as usize).max(1);
            for &oversample in bq_oversample_sweep {
                // Pass 1: Uncached exact byte-read accounting + exact per-query Recall@10.
                let uncached_engine = FloeQueryEngine::new(Arc::clone(&store_uncached))
                    .with_bq_oversample(oversample)
                    .with_bq_scoring_mode(scoring_mode)
                    .with_full_bq_prefetch_threshold_bytes(0);

                let mut recalls = Vec::with_capacity(q_count);
                let mut bq_bytes_sum = 0u64;
                let mut pst_bytes_sum = 0u64;

                for (q_idx, qv) in dataset.queries.iter().enumerate() {
                    store_uncached.inner().reset_key_stats();
                    let resp = uncached_engine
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
                    bq_bytes_sum += store_uncached.inner().stats_for_bq().total_bytes();
                    pst_bytes_sum += store_uncached.inner().stats_for_postings().total_bytes();
                    let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                    recalls.push(compute_recall_at_k(
                        &dataset.ground_truth[q_idx],
                        &actual_ids,
                        top_k,
                    ));
                }

                let (recall_mean, recall_std) = mean_and_std(&recalls);
                let avg_bq_bytes = (bq_bytes_sum as f64 / qn).round() as u64;
                let avg_pst_bytes = (pst_bytes_sum as f64 / qn).round() as u64;
                let bq_pct_read = if sizes.bq_total_bytes > 0 {
                    (avg_bq_bytes as f64 / sizes.bq_total_bytes as f64) * 100.0
                } else {
                    0.0
                };
                let postings_pct_read = if sizes.postings_total_bytes > 0 {
                    (avg_pst_bytes as f64 / sizes.postings_total_bytes as f64) * 100.0
                } else {
                    0.0
                };

                // Pass 2: Warm NVMe and Hot RAM latencies (`Eventual`, 1h manifest TTL).
                let cached_engine =
                    FloeQueryEngine::with_cache(Arc::clone(&store_cached), Arc::clone(&cache_dyn))
                        .with_bq_oversample(oversample)
                        .with_bq_scoring_mode(scoring_mode)
                        .with_full_bq_prefetch_threshold_bytes(0)
                        .with_eventual_manifest_ttl(Duration::from_secs(3600));

                // Prime NVMe + manifest cache for this (ns, n_probe, oversample).
                prime_queries_concurrent(
                    &cached_engine,
                    ns,
                    &dataset.queries,
                    None,
                    top_k,
                    Some(n_probe),
                )
                .await?;

                let mut warm_lats = Vec::with_capacity(q_count);
                for qv in &dataset.queries {
                    cache.evict_ram().await;
                    let resp = cached_engine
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
                    warm_lats.push(resp.stats.elapsed_ms);
                }

                // Prime RAM across all queries once, then measure Hot RAM.
                prime_queries_concurrent(
                    &cached_engine,
                    ns,
                    &dataset.queries,
                    None,
                    top_k,
                    Some(n_probe),
                )
                .await?;

                let mut hot_lats = Vec::with_capacity(q_count);
                for qv in &dataset.queries {
                    let resp = cached_engine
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
                    hot_lats.push(resp.stats.elapsed_ms);
                }

                warm_lats.sort_by(|a, b| a.total_cmp(b));
                hot_lats.sort_by(|a, b| a.total_cmp(b));

                points.push(QuantAblationPoint {
                    dataset: dataset.name.clone(),
                    dim: dataset.dim,
                    doc_count: dataset.len(),
                    clusters: actual_clusters,
                    mode: mode_label.to_string(),
                    n_probe,
                    bq_oversample: oversample,
                    queries: q_count,
                    recall_at_10: recall_mean,
                    recall_std,
                    warm_p50_ms: percentile_ms(&warm_lats, 0.50),
                    warm_p95_ms: percentile_ms(&warm_lats, 0.95),
                    hot_p50_ms: percentile_ms(&hot_lats, 0.50),
                    hot_p95_ms: percentile_ms(&hot_lats, 0.95),
                    postings_pct_read,
                    bq_pct_read,
                    postings_bytes_read: avg_pst_bytes,
                    postings_total_bytes: sizes.postings_total_bytes,
                    bq_bytes_read: avg_bq_bytes,
                    bq_total_bytes: sizes.bq_total_bytes,
                });
            }
        }
    }

    Ok(points)
}

/// Runs the quantization & rotation ablation (`no_rotation_sym_1bit`, `fwht_sym_1bit`,
/// `fwht_asym_4bit`) on SIFT-1M and an optional high-dimensional dataset, writing
/// `ablations_quantization.{json,csv}` to `config.output_dir`.
pub async fn run_ablation_quantization(config: QuantAblationConfig) -> Result<QuantAblationReport> {
    fs::create_dir_all(&config.output_dir)?;

    let sift_ds = load_sift_or_fallback(
        &config.sift_dir,
        Some(config.sift_base_limit),
        config.sift_queries,
        config.top_k,
        config.seed,
        config.sift_base_limit,
        config.allow_sift_download,
    );

    let mut points = eval_quant_ablation_dataset(
        &sift_ds,
        config.sift_clusters,
        &config.sift_n_probes,
        &config.bq_oversample_sweep,
        config.top_k,
        config.max_iters,
        config.chunk_size,
        config.seed,
    )
    .await?;

    if let Some(ref hd_base) = config.highdim_fvecs {
        let hd_ds = if let Some(ref hd_q) = config.highdim_queries {
            datasets::load_texmex_dataset(
                &config.highdim_name,
                hd_base,
                hd_q,
                config.highdim_gt.as_deref(),
                config.highdim_metric,
                config.highdim_base_limit,
                Some(config.highdim_queries_limit),
                config.top_k,
            )?
        } else {
            let (dim, base_vectors) = datasets::read_fvecs(hd_base, config.highdim_base_limit)?;
            let doc_ids: Vec<DocId> = (0..base_vectors.len())
                .map(datasets::texmex_doc_id)
                .collect();
            let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0x51A5_7777);
            let q_cnt = config.highdim_queries_limit.min(base_vectors.len());
            let stride = (base_vectors.len() / q_cnt.max(1)).max(1);
            let mut queries = Vec::with_capacity(q_cnt);
            for i in 0..q_cnt {
                let mut q = base_vectors[(i * stride) % base_vectors.len()].clone();
                for x in &mut q {
                    *x += rng.random_range(-0.02f32..0.02f32);
                }
                queries.push(q);
            }
            let gt = compute_exact_ground_truth(
                &doc_ids,
                &base_vectors,
                &queries,
                config.highdim_metric,
                config.top_k,
            );
            VectorDataset {
                name: config.highdim_name.clone(),
                metric: config.highdim_metric,
                dim,
                doc_ids,
                base_vectors,
                queries,
                ground_truth: gt,
            }
        };

        let hd_points = eval_quant_ablation_dataset(
            &hd_ds,
            config.highdim_clusters,
            &config.highdim_n_probes,
            &config.bq_oversample_sweep,
            config.top_k,
            config.max_iters,
            config.chunk_size,
            config.seed ^ 0xDEAD_BEEF,
        )
        .await?;
        points.extend(hd_points);
    }

    let report = QuantAblationReport {
        config: config.clone(),
        points,
    };

    let json_path = config.output_dir.join("ablations_quantization.json");
    let json_str = serde_json::to_string_pretty(&report)
        .map_err(|e| FloeError::Storage(format!("serialize quant ablation json: {e}")))?;
    fs::write(&json_path, json_str)?;

    let mut csv = String::from(
        "dataset,dim,doc_count,clusters,mode,n_probe,bq_oversample,queries,recall_at_10,recall_std,warm_p50_ms,warm_p95_ms,hot_p50_ms,hot_p95_ms,postings_pct_read,bq_pct_read,postings_bytes_read,postings_total_bytes,bq_bytes_read,bq_total_bytes\n",
    );
    for p in &report.points {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{:.6},{:.6},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{},{},{},{}\n",
            p.dataset,
            p.dim,
            p.doc_count,
            p.clusters,
            p.mode,
            p.n_probe,
            p.bq_oversample,
            p.queries,
            p.recall_at_10,
            p.recall_std,
            p.warm_p50_ms,
            p.warm_p95_ms,
            p.hot_p50_ms,
            p.hot_p95_ms,
            p.postings_pct_read,
            p.bq_pct_read,
            p.postings_bytes_read,
            p.postings_total_bytes,
            p.bq_bytes_read,
            p.bq_total_bytes,
        ));
    }
    fs::write(config.output_dir.join("ablations_quantization.csv"), csv)?;

    Ok(report)
}

// ============================================================================
// 2. NVMe Cache Chunk Size Ablation
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkAblationConfig {
    pub output_dir: PathBuf,
    pub seed: u64,
    pub sift_dir: PathBuf,
    pub base_limit: usize,
    pub clusters: u32,
    pub max_iters: usize,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub top_k: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_sizes_kib: Vec<u64>,
    pub repeats: usize,
    pub warm_queries: usize,
    pub cold_queries: usize,
    pub allow_sift_download: bool,
}

impl Default for ChunkAblationConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("docs/bench_data"),
            seed: 2026120702,
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            base_limit: 500_000,
            clusters: 2048,
            max_iters: 10,
            n_probe: 32,
            bq_oversample: 12,
            top_k: 10,
            synthetic_rtt_ms: 40,
            chunk_sizes_kib: vec![64, 128, 256],
            repeats: 3,
            warm_queries: 500,
            cold_queries: 100,
            allow_sift_download: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkAblationPoint {
    pub chunk_size_kib: u64,
    pub dataset: String,
    pub doc_count: usize,
    pub clusters: u32,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub repeats: usize,
    pub cold_queries: usize,
    pub warm_queries: usize,
    pub cold_p50_ms: f64,
    pub cold_p50_std_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p95_std_ms: f64,
    pub cold_p99_ms: f64,
    pub cold_p99_std_ms: f64,
    pub warm_nvme_p50_ms: f64,
    pub warm_nvme_p50_std_ms: f64,
    pub warm_nvme_p95_ms: f64,
    pub warm_nvme_p95_std_ms: f64,
    pub warm_nvme_p99_ms: f64,
    pub warm_nvme_p99_std_ms: f64,
    pub hot_ram_p50_ms: f64,
    pub hot_ram_p50_std_ms: f64,
    pub avg_clusters_probed_per_cold_query: f64,
    pub avg_obj_get_ranges_per_cold_query: f64,
    pub get_range_call_amplification: f64,
    pub logical_bytes_requested_per_cold_query: f64,
    pub actual_obj_bytes_read_per_cold_query: f64,
    pub byte_read_amplification: f64,
    pub nvme_chunk_files_created: u64,
    pub recall_at_10: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkAblationReport {
    pub config: ChunkAblationConfig,
    pub points: Vec<ChunkAblationPoint>,
    pub centroid_fp16_vs_fp32_recall_delta: f64,
    pub v2_fp32_readable: bool,
}

/// Runs the NVMe cache chunk size ablation (`64 KiB`, `128 KiB`, `256 KiB`) on SIFT-1M
/// (`500,000 x 128d` L2, `K=2048`), writing `ablations_chunk_size.{json,csv}`.
pub async fn run_ablation_chunk_size(config: ChunkAblationConfig) -> Result<ChunkAblationReport> {
    fs::create_dir_all(&config.output_dir)?;

    let q_total = config.warm_queries.max(config.cold_queries);
    let dataset = load_sift_or_fallback(
        &config.sift_dir,
        Some(config.base_limit),
        q_total,
        config.top_k,
        config.seed,
        config.base_limit,
        config.allow_sift_download,
    );

    let data_dir = tempdir()?;
    let ns = "ablate_chunk_size";
    let fp32_ns = "ablate_chunk_size_fp32";
    let fp32_idx = "idx_chunk_fp32";
    let actual_clusters = {
        let idx_docs: Vec<IndexDocument> = dataset
            .doc_ids
            .iter()
            .zip(dataset.base_vectors.iter())
            .map(|(id, v)| IndexDocument {
                doc_id: id.clone(),
                wal_seq: 1,
                vector: v.clone(),
                attributes: BTreeMap::new(),
            })
            .collect();
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let (ptr, _, _, _) = build_and_publish_sharded_index_inner(
            &store,
            ns,
            "idx_chunk",
            idx_docs,
            dataset.dim,
            dataset.metric,
            BTreeMap::new(),
            config.clusters,
            config.max_iters,
            config.seed,
            true,
            false,
            Some((fp32_ns, fp32_idx)),
        )
        .await?;
        ptr.cluster_count
    };

    let n_probe = config.n_probe.min(actual_clusters as usize).max(1);
    let repeats = config.repeats.max(1);
    let warm_q = config.warm_queries.min(dataset.queries.len());
    let cold_indices = stratified_indices(warm_q, config.cold_queries);
    let cold_q = cold_indices.len();

    let mut points = Vec::with_capacity(config.chunk_sizes_kib.len());

    for &chunk_kib in &config.chunk_sizes_kib {
        let nvme_dir = tempdir()?;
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
                ram_capacity_bytes: 2 * 1024 * 1024 * 1024,
                nvme_capacity_bytes: 8 * 1024 * 1024 * 1024,
                nvme_dir: Some(nvme_dir.path().to_path_buf()),
                chunk_size: chunk_kib * 1024,
            },
        )?);
        let cache_dyn: Arc<dyn CacheLayer> = cache.clone();

        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
            .with_bq_oversample(config.bq_oversample)
            .with_full_bq_prefetch_threshold_bytes(0)
            .with_eventual_manifest_ttl(Duration::from_secs(3600));

        // 1. Cold repeats (`cold_q` queries x `repeats`)
        let mut cold_p50s = Vec::with_capacity(repeats);
        let mut cold_p95s = Vec::with_capacity(repeats);
        let mut cold_p99s = Vec::with_capacity(repeats);
        let mut total_cold_queries = 0u64;
        let mut sum_clusters_probed = 0u64;
        let mut sum_get_ranges = 0u64;
        let mut sum_logical_bytes = 0u64;
        let mut sum_actual_obj_bytes = 0u64;

        for _ in 0..repeats {
            let mut lats = Vec::with_capacity(cold_q);
            for &q_idx in &cold_indices {
                cache.evict_all().await;
                engine.clear_manifest_cache();
                store.reset_metrics();
                store.inner().reset_key_stats();

                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(dataset.queries[q_idx].clone()),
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
                lats.push(resp.stats.elapsed_ms);
                total_cold_queries += 1;
                sum_clusters_probed += resp.stats.clusters_probed as u64;
                sum_get_ranges += snap.get_range_count;
                sum_logical_bytes += resp.stats.bytes_read;
                sum_actual_obj_bytes += snap.bytes_read;
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            cold_p50s.push(percentile_ms(&lats, 0.50));
            cold_p95s.push(percentile_ms(&lats, 0.95));
            cold_p99s.push(percentile_ms(&lats, 0.99));
        }

        // 2. Prime NVMe working set once cleanly across all `warm_q` queries and count chunk files.
        cache.evict_all().await;
        prime_queries_concurrent(
            &engine,
            ns,
            &dataset.queries[..warm_q],
            None,
            config.top_k,
            Some(n_probe),
        )
        .await?;
        let nvme_chunk_files_created = count_nvme_chunk_files(nvme_dir.path());

        // 3. Warm NVMe repeats (`warm_q` queries x `repeats`)
        let mut warm_p50s = Vec::with_capacity(repeats);
        let mut warm_p95s = Vec::with_capacity(repeats);
        let mut warm_p99s = Vec::with_capacity(repeats);
        let mut recall_sum = 0.0f64;

        for rep in 0..repeats {
            let mut lats = Vec::with_capacity(warm_q);
            for (q_idx, qv) in dataset.queries[..warm_q].iter().enumerate() {
                cache.evict_ram().await;
                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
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
                lats.push(resp.stats.elapsed_ms);
                if rep == 0 {
                    let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                    recall_sum +=
                        compute_recall_at_k(&dataset.ground_truth[q_idx], &ids, config.top_k);
                }
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            warm_p50s.push(percentile_ms(&lats, 0.50));
            warm_p95s.push(percentile_ms(&lats, 0.95));
            warm_p99s.push(percentile_ms(&lats, 0.99));
        }

        // 4. Prime RAM once, then run Hot RAM repeats (`warm_q` queries x `repeats`)
        prime_queries_concurrent(
            &engine,
            ns,
            &dataset.queries[..warm_q],
            None,
            config.top_k,
            Some(n_probe),
        )
        .await?;

        let mut hot_p50s = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut lats = Vec::with_capacity(warm_q);
            for qv in &dataset.queries[..warm_q] {
                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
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
                lats.push(resp.stats.elapsed_ms);
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            hot_p50s.push(percentile_ms(&lats, 0.50));
        }

        let (cold_p50_ms, cold_p50_std_ms) = mean_and_std(&cold_p50s);
        let (cold_p95_ms, cold_p95_std_ms) = mean_and_std(&cold_p95s);
        let (cold_p99_ms, cold_p99_std_ms) = mean_and_std(&cold_p99s);
        let (warm_nvme_p50_ms, warm_nvme_p50_std_ms) = mean_and_std(&warm_p50s);
        let (warm_nvme_p95_ms, warm_nvme_p95_std_ms) = mean_and_std(&warm_p95s);
        let (warm_nvme_p99_ms, warm_nvme_p99_std_ms) = mean_and_std(&warm_p99s);
        let (hot_ram_p50_ms, hot_ram_p50_std_ms) = mean_and_std(&hot_p50s);

        let denom = total_cold_queries.max(1) as f64;
        let avg_clusters = sum_clusters_probed as f64 / denom;
        let avg_get_ranges = sum_get_ranges as f64 / denom;
        let avg_logical = sum_logical_bytes as f64 / denom;
        let avg_actual = sum_actual_obj_bytes as f64 / denom;
        let byte_read_amp = if avg_logical > 0.0 {
            avg_actual / avg_logical
        } else {
            1.0
        };
        let get_range_call_amp = if avg_clusters > 0.0 {
            avg_get_ranges / avg_clusters
        } else {
            0.0
        };

        points.push(ChunkAblationPoint {
            chunk_size_kib: chunk_kib,
            dataset: dataset.name.clone(),
            doc_count: dataset.len(),
            clusters: actual_clusters,
            n_probe,
            bq_oversample: config.bq_oversample,
            repeats,
            cold_queries: cold_q,
            warm_queries: warm_q,
            cold_p50_ms,
            cold_p50_std_ms,
            cold_p95_ms,
            cold_p95_std_ms,
            cold_p99_ms,
            cold_p99_std_ms,
            warm_nvme_p50_ms,
            warm_nvme_p50_std_ms,
            warm_nvme_p95_ms,
            warm_nvme_p95_std_ms,
            warm_nvme_p99_ms,
            warm_nvme_p99_std_ms,
            hot_ram_p50_ms,
            hot_ram_p50_std_ms,
            avg_clusters_probed_per_cold_query: avg_clusters,
            avg_obj_get_ranges_per_cold_query: avg_get_ranges,
            get_range_call_amplification: get_range_call_amp,
            logical_bytes_requested_per_cold_query: avg_logical,
            actual_obj_bytes_read_per_cold_query: avg_actual,
            byte_read_amplification: byte_read_amp,
            nvme_chunk_files_created,
            recall_at_10: recall_sum / warm_q.max(1) as f64,
        });
    }

    // Verify v2 FP32 centroids remain 100% readable and compare Recall@10 vs default FP16 centroids.
    let (v2_fp32_readable, centroid_fp16_vs_fp32_recall_delta) = {
        let fp32_cen_key = index_file_key(&index_prefix(fp32_ns, fp32_idx), "centroids.bin");
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let raw_fp32 = fs_store.get(&fp32_cen_key).await?.bytes;
        let decoded_fp32 = CentroidsFile::decode(&fp32_cen_key, &raw_fp32)?;
        let slice_fp32 = CentroidsSlice::decode(&fp32_cen_key, &raw_fp32)?;
        let keys_fp32 = extract_centroids_cluster_keys(&fp32_cen_key, &raw_fp32)?;
        let readable = decoded_fp32.format_version == 2
            && !slice_fp32.is_fp16()
            && keys_fp32.len() == (actual_clusters as usize) * 2;

        let nvme_fp32_dir = tempdir()?;
        let store_fp32 = Arc::new(InstrumentedObjectStore::new(fs_store));
        let cache_fp32 = Arc::new(TieredCacheObjectStore::new(
            Arc::clone(&store_fp32),
            TieredCacheConfig {
                ram_capacity_bytes: 2 * 1024 * 1024 * 1024,
                nvme_capacity_bytes: 4 * 1024 * 1024 * 1024,
                nvme_dir: Some(nvme_fp32_dir.path().to_path_buf()),
                chunk_size: 256 * 1024,
            },
        )?);
        let cache_fp32_dyn: Arc<dyn CacheLayer> = cache_fp32;
        let engine_fp32 =
            FloeQueryEngine::with_cache(Arc::clone(&store_fp32), Arc::clone(&cache_fp32_dyn))
                .with_bq_oversample(config.bq_oversample)
                .with_full_bq_prefetch_threshold_bytes(0)
                .with_eventual_manifest_ttl(Duration::from_secs(3600));

        let mut fp32_recall_sum = 0.0f64;
        for (q_idx, qv) in dataset.queries[..warm_q].iter().enumerate() {
            let resp = engine_fp32
                .query(QueryRequest {
                    namespace: fp32_ns.to_string(),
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
            let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            fp32_recall_sum +=
                compute_recall_at_k(&dataset.ground_truth[q_idx], &ids, config.top_k);
        }
        let fp32_recall = fp32_recall_sum / warm_q.max(1) as f64;
        let fp16_recall = points
            .first()
            .map(|p| p.recall_at_10)
            .unwrap_or(fp32_recall);
        (readable, (fp16_recall - fp32_recall).abs())
    };

    let report = ChunkAblationReport {
        config: config.clone(),
        points,
        centroid_fp16_vs_fp32_recall_delta,
        v2_fp32_readable,
    };

    let json_str = serde_json::to_string_pretty(&report)
        .map_err(|e| FloeError::Storage(format!("serialize chunk ablation json: {e}")))?;
    fs::write(
        config.output_dir.join("ablations_chunk_size.json"),
        json_str,
    )?;

    let mut csv = String::from(
        "chunk_size_kib,dataset,doc_count,clusters,n_probe,bq_oversample,repeats,cold_queries,warm_queries,cold_p50_ms,cold_p50_std_ms,cold_p95_ms,cold_p95_std_ms,cold_p99_ms,cold_p99_std_ms,warm_nvme_p50_ms,warm_nvme_p50_std_ms,warm_nvme_p95_ms,warm_nvme_p95_std_ms,warm_nvme_p99_ms,warm_nvme_p99_std_ms,hot_ram_p50_ms,hot_ram_p50_std_ms,avg_clusters_probed_per_cold_query,avg_obj_get_ranges_per_cold_query,get_range_call_amplification,logical_bytes_requested_per_cold_query,actual_obj_bytes_read_per_cold_query,byte_read_amplification,nvme_chunk_files_created,recall_at_10\n",
    );
    for p in &report.points {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.4},{:.1},{:.1},{:.4},{},{:.6}\n",
            p.chunk_size_kib,
            p.dataset,
            p.doc_count,
            p.clusters,
            p.n_probe,
            p.bq_oversample,
            p.repeats,
            p.cold_queries,
            p.warm_queries,
            p.cold_p50_ms,
            p.cold_p50_std_ms,
            p.cold_p95_ms,
            p.cold_p95_std_ms,
            p.cold_p99_ms,
            p.cold_p99_std_ms,
            p.warm_nvme_p50_ms,
            p.warm_nvme_p50_std_ms,
            p.warm_nvme_p95_ms,
            p.warm_nvme_p95_std_ms,
            p.warm_nvme_p99_ms,
            p.warm_nvme_p99_std_ms,
            p.hot_ram_p50_ms,
            p.hot_ram_p50_std_ms,
            p.avg_clusters_probed_per_cold_query,
            p.avg_obj_get_ranges_per_cold_query,
            p.get_range_call_amplification,
            p.logical_bytes_requested_per_cold_query,
            p.actual_obj_bytes_read_per_cold_query,
            p.byte_read_amplification,
            p.nvme_chunk_files_created,
            p.recall_at_10,
        ));
    }
    fs::write(config.output_dir.join("ablations_chunk_size.csv"), csv)?;

    Ok(report)
}

// ============================================================================
// 3. Filter Selectivity & Wave-1 Pruning Ablation
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterAblationConfig {
    pub output_dir: PathBuf,
    pub seed: u64,
    pub sift_dir: PathBuf,
    pub doc_count: usize,
    pub clusters: u32,
    pub max_iters: usize,
    pub queries: usize,
    pub repeats: usize,
    pub top_k: usize,
    pub base_n_probe: usize,
    pub bq_oversample: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    pub include_clustered: bool,
    pub allow_sift_download: bool,
}

impl Default for FilterAblationConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("docs/bench_data"),
            seed: 2026120703,
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            doc_count: 200_000,
            clusters: 1024,
            max_iters: 10,
            queries: 100,
            repeats: 3,
            top_k: 10,
            base_n_probe: 16,
            bq_oversample: 12,
            synthetic_rtt_ms: 40,
            chunk_size: 256 * 1024,
            include_clustered: true,
            allow_sift_download: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterAblationPoint {
    pub dataset: String,
    pub distribution: String,
    pub selectivity_pct: f64,
    pub matching_docs: usize,
    pub total_docs: usize,
    pub total_clusters: u32,
    pub clusters_pruned_wave1: u32,
    pub pruned_pct: f64,
    pub clusters_probed: f64,
    pub postings_pct_read: f64,
    pub bq_pct_read: f64,
    pub attrs_bytes_read: u64,
    pub full_postings_gets: u64,
    pub recall_at_10: f64,
    pub recall_std: f64,
    pub cold_p50_ms: f64,
    pub cold_p50_std_ms: f64,
    pub cold_p99_ms: f64,
    pub cold_p99_std_ms: f64,
    pub warm_p50_ms: f64,
    pub warm_p50_std_ms: f64,
    pub warm_p99_ms: f64,
    pub warm_p99_std_ms: f64,
    pub hot_p50_ms: f64,
    pub hot_p50_std_ms: f64,
    pub hot_p99_ms: f64,
    pub hot_p99_std_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterAblationReport {
    pub config: FilterAblationConfig,
    pub points: Vec<FilterAblationPoint>,
}

fn filtered_exact_ground_truth(
    doc_ids: &[DocId],
    vectors: &[Vec<f32>],
    attrs: &[BTreeMap<String, AttrValue>],
    queries: &[Vec<f32>],
    metric: DistanceMetric,
    expr: &FilterExpr,
    top_k: usize,
) -> (usize, Vec<Vec<DocId>>) {
    let mut matching_ids = Vec::new();
    let mut matching_vecs = Vec::new();
    for i in 0..doc_ids.len() {
        if eval_filter(expr, &attrs[i]) {
            matching_ids.push(doc_ids[i].clone());
            matching_vecs.push(vectors[i].clone());
        }
    }
    let matching_docs = matching_ids.len();
    let gt = compute_exact_ground_truth(&matching_ids, &matching_vecs, queries, metric, top_k);
    (matching_docs, gt)
}

/// Runs the filter selectivity ablation (`50%`, `10%`, `1%`, `0.1%`, both uniform and
/// cluster-correlated metadata) on a 200k SIFT-1M corpus, writing
/// `ablations_filter_selectivity.{json,csv}`.
pub async fn run_ablation_filter_selectivity(
    config: FilterAblationConfig,
) -> Result<FilterAblationReport> {
    fs::create_dir_all(&config.output_dir)?;

    let dataset = load_sift_or_fallback(
        &config.sift_dir,
        Some(config.doc_count),
        config.queries,
        config.top_k,
        config.seed,
        config.doc_count,
        config.allow_sift_download,
    );

    let n = dataset.len();
    let dim = dataset.dim;
    let effective_k = (config.clusters as usize).min(n.max(1)) as u32;
    let ivf_cfg = IvfBuildConfig {
        cluster_count: Some(effective_k),
        max_iters: config.max_iters,
        seed: config.seed,
    };

    // Pre-run deterministic K-Means on doc_id-sorted vectors to assign cluster-correlated
    // metadata accurately alongside uniform metadata.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| dataset.doc_ids[a].cmp(&dataset.doc_ids[b]));
    let mut flat_vecs = Vec::with_capacity(n * dim);
    for &idx in &order {
        flat_vecs.extend_from_slice(&dataset.base_vectors[idx]);
    }
    let metric = dataset.metric;
    let kmeans = tokio::task::spawn_blocking(move || fit_kmeans(&flat_vecs, dim, metric, ivf_cfg))
        .await
        .map_err(|e| FloeError::Storage(format!("kmeans join error: {e}")))??;

    let mut orig_to_cluster = vec![0u32; n];
    for (sorted_pos, &orig_idx) in order.iter().enumerate() {
        orig_to_cluster[orig_idx] = kmeans.assignments[sorted_pos];
    }

    let k_total = kmeans.cluster_count.max(1);
    let c50_cut = (k_total / 2).max(1);
    let c10_cut = ((k_total as f64) * 0.10).round().max(1.0) as u32;
    let c1_cut = ((k_total as f64) * 0.01).round().max(1.0) as u32;
    let target_c01_docs = ((n as f64) * 0.001).round().max(config.top_k as f64) as usize;
    let c01_cid = kmeans
        .cluster_sizes
        .iter()
        .enumerate()
        .min_by_key(|&(_, &sz)| (sz as usize).abs_diff(target_c01_docs))
        .map(|(cid, _)| cid as u32)
        .unwrap_or(0);

    // Deterministic Fisher-Yates permutation for exact uniform selectivity counts
    // (`50%`, `10%`, `1%`, `0.1%`) with zero sampling variance.
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0xF117_E401);
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    let mut rank_of = vec![0usize; n];
    for (rank, &doc_idx) in perm.iter().enumerate() {
        rank_of[doc_idx] = rank;
    }
    let u50_cut = (n / 2).max(1);
    let u10_cut = (n / 10).max(1);
    let u1_cut = (n / 100).max(1);
    let u01_cut = (n / 1000).max(1);

    let mut doc_attrs: Vec<BTreeMap<String, AttrValue>> = Vec::with_capacity(n);
    let mut idx_docs: Vec<IndexDocument> = Vec::with_capacity(n);

    for i in 0..n {
        let rank = rank_of[i];
        let cid = orig_to_cluster[i];
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "u50".to_string(),
            AttrValue::String(if rank < u50_cut { "hit" } else { "miss" }.to_string()),
        );
        attrs.insert(
            "u10".to_string(),
            AttrValue::String(if rank < u10_cut { "hit" } else { "miss" }.to_string()),
        );
        attrs.insert(
            "u1".to_string(),
            AttrValue::String(if rank < u1_cut { "hit" } else { "miss" }.to_string()),
        );
        attrs.insert(
            "u01".to_string(),
            AttrValue::String(if rank < u01_cut { "hit" } else { "miss" }.to_string()),
        );
        attrs.insert(
            "c50".to_string(),
            AttrValue::String(if cid < c50_cut { "hit" } else { "miss" }.to_string()),
        );
        attrs.insert(
            "c10".to_string(),
            AttrValue::String(if cid < c10_cut { "hit" } else { "miss" }.to_string()),
        );
        attrs.insert(
            "c1".to_string(),
            AttrValue::String(if cid < c1_cut { "hit" } else { "miss" }.to_string()),
        );
        attrs.insert(
            "c01".to_string(),
            AttrValue::String(if cid == c01_cid { "hit" } else { "miss" }.to_string()),
        );
        doc_attrs.push(attrs.clone());
        idx_docs.push(IndexDocument {
            doc_id: dataset.doc_ids[i].clone(),
            wal_seq: 1,
            vector: dataset.base_vectors[i].clone(),
            attributes: attrs,
        });
    }

    let mut schema_attrs = BTreeMap::new();
    for field in ["u50", "u10", "u1", "u01", "c50", "c10", "c1", "c01"] {
        schema_attrs.insert(
            field.to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
    }

    let data_dir = tempdir()?;
    let ns = "ablate_filter_sel";
    let (ptr, sizes) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let (ptr, sizes, _, _) = build_and_publish_sharded_index(
            &store,
            ns,
            "idx_flt",
            idx_docs,
            dim,
            dataset.metric,
            schema_attrs,
            config.clusters,
            config.max_iters,
            config.seed,
            true,
            true,
        )
        .await?;
        (ptr, sizes)
    };

    // Load Wave-1 filter summary once to measure exact Wave-1 cluster pruning counts.
    let filter_summary = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(fs_store);
        let freader = FilterIndexReader::new(store);
        freader.load_summary(&ptr).await?.summary
    };

    let nvme_dir = tempdir()?;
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
            ram_capacity_bytes: 2 * 1024 * 1024 * 1024,
            nvme_capacity_bytes: 8 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size: config.chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();

    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
        .with_default_n_probe(config.base_n_probe)
        .with_bq_oversample(config.bq_oversample)
        .with_full_bq_prefetch_threshold_bytes(0)
        .with_eventual_manifest_ttl(Duration::from_secs(3600));

    let freader_probe = FilterIndexReader::new(Arc::clone(&store));

    let mut scenarios: Vec<(&str, f64, &str)> = vec![
        ("uniform", 50.0, "u50"),
        ("uniform", 10.0, "u10"),
        ("uniform", 1.0, "u1"),
        ("uniform", 0.1, "u01"),
    ];
    if config.include_clustered {
        scenarios.extend_from_slice(&[
            ("clustered", 50.0, "c50"),
            ("clustered", 10.0, "c10"),
            ("clustered", 1.0, "c1"),
            ("clustered", 0.1, "c01"),
        ]);
    }

    let q_count = dataset.queries.len();
    let repeats = config.repeats.max(1);
    let mut points = Vec::with_capacity(scenarios.len());

    for (distribution, sel_pct, field) in scenarios {
        let expr = FilterExpr::Eq(field.to_string(), AttrValue::String("hit".to_string()));
        let (matching_docs, gt) = filtered_exact_ground_truth(
            &dataset.doc_ids,
            &dataset.base_vectors,
            &doc_attrs,
            &dataset.queries,
            dataset.metric,
            &expr,
            config.top_k,
        );

        let surviving_wave1 = freader_probe.prune_clusters(&filter_summary, &expr);
        let total_clusters = ptr.cluster_count;
        let clusters_pruned_wave1 = total_clusters.saturating_sub(surviving_wave1.len() as u32);
        let pruned_pct = if total_clusters > 0 {
            (clusters_pruned_wave1 as f64 / total_clusters as f64) * 100.0
        } else {
            0.0
        };

        // 1. Cold repeats (`q_count` queries x `repeats`)
        let mut cold_p50s = Vec::with_capacity(repeats);
        let mut cold_p99s = Vec::with_capacity(repeats);
        let mut recalls = Vec::with_capacity(q_count);
        let mut total_cold_q = 0u64;
        let mut clusters_probed_sum = 0u64;
        let mut pst_bytes_sum = 0u64;
        let mut bq_bytes_sum = 0u64;
        let mut attrs_bytes_sum = 0u64;
        let mut full_pst_gets = 0u64;

        for rep in 0..repeats {
            let mut lats = Vec::with_capacity(q_count);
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
                        filter: Some(expr.clone()),
                        top_k: config.top_k,
                        n_probe: None,
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;
                let pst_io = store.inner().stats_for_postings();
                let bq_io = store.inner().stats_for_bq();
                let attrs_io = store.inner().stats_for_suffix("attrs.bin");

                lats.push(resp.stats.elapsed_ms);
                total_cold_q += 1;
                clusters_probed_sum += resp.stats.clusters_probed as u64;
                pst_bytes_sum += pst_io.total_bytes();
                bq_bytes_sum += bq_io.total_bytes();
                attrs_bytes_sum += attrs_io.total_bytes();
                full_pst_gets += pst_io.get_count;

                if rep == 0 {
                    let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                    recalls.push(compute_recall_at_k(&gt[q_idx], &ids, config.top_k));
                }
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            cold_p50s.push(percentile_ms(&lats, 0.50));
            cold_p99s.push(percentile_ms(&lats, 0.99));
        }

        // 2. Prime NVMe once across all queries for this filter, then Warm NVMe repeats.
        cache.evict_all().await;
        prime_queries_concurrent(
            &engine,
            ns,
            &dataset.queries,
            Some(&expr),
            config.top_k,
            None,
        )
        .await?;

        let mut warm_p50s = Vec::with_capacity(repeats);
        let mut warm_p99s = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut lats = Vec::with_capacity(q_count);
            for qv in &dataset.queries {
                cache.evict_ram().await;
                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: Some(expr.clone()),
                        top_k: config.top_k,
                        n_probe: None,
                        consistency: ConsistencyLevel::Eventual,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;
                lats.push(resp.stats.elapsed_ms);
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            warm_p50s.push(percentile_ms(&lats, 0.50));
            warm_p99s.push(percentile_ms(&lats, 0.99));
        }

        // 3. Prime RAM once, then Hot RAM repeats.
        prime_queries_concurrent(
            &engine,
            ns,
            &dataset.queries,
            Some(&expr),
            config.top_k,
            None,
        )
        .await?;

        let mut hot_p50s = Vec::with_capacity(repeats);
        let mut hot_p99s = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let mut lats = Vec::with_capacity(q_count);
            for qv in &dataset.queries {
                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: Some(expr.clone()),
                        top_k: config.top_k,
                        n_probe: None,
                        consistency: ConsistencyLevel::Eventual,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;
                lats.push(resp.stats.elapsed_ms);
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            hot_p50s.push(percentile_ms(&lats, 0.50));
            hot_p99s.push(percentile_ms(&lats, 0.99));
        }

        let denom = total_cold_q.max(1) as f64;
        let avg_pst_bytes = pst_bytes_sum as f64 / denom;
        let avg_bq_bytes = bq_bytes_sum as f64 / denom;
        let avg_attrs_bytes = (attrs_bytes_sum as f64 / denom).round() as u64;
        let postings_pct_read = if sizes.postings_total_bytes > 0 {
            (avg_pst_bytes / sizes.postings_total_bytes as f64) * 100.0
        } else {
            0.0
        };
        let bq_pct_read = if sizes.bq_total_bytes > 0 {
            (avg_bq_bytes / sizes.bq_total_bytes as f64) * 100.0
        } else {
            0.0
        };

        let (recall_at_10, recall_std) = mean_and_std(&recalls);
        let (cold_p50_ms, cold_p50_std_ms) = mean_and_std(&cold_p50s);
        let (cold_p99_ms, cold_p99_std_ms) = mean_and_std(&cold_p99s);
        let (warm_p50_ms, warm_p50_std_ms) = mean_and_std(&warm_p50s);
        let (warm_p99_ms, warm_p99_std_ms) = mean_and_std(&warm_p99s);
        let (hot_p50_ms, hot_p50_std_ms) = mean_and_std(&hot_p50s);
        let (hot_p99_ms, hot_p99_std_ms) = mean_and_std(&hot_p99s);

        points.push(FilterAblationPoint {
            dataset: dataset.name.clone(),
            distribution: distribution.to_string(),
            selectivity_pct: sel_pct,
            matching_docs,
            total_docs: n,
            total_clusters,
            clusters_pruned_wave1,
            pruned_pct,
            clusters_probed: clusters_probed_sum as f64 / denom,
            postings_pct_read,
            bq_pct_read,
            attrs_bytes_read: avg_attrs_bytes,
            full_postings_gets: full_pst_gets,
            recall_at_10,
            recall_std,
            cold_p50_ms,
            cold_p50_std_ms,
            cold_p99_ms,
            cold_p99_std_ms,
            warm_p50_ms,
            warm_p50_std_ms,
            warm_p99_ms,
            warm_p99_std_ms,
            hot_p50_ms,
            hot_p50_std_ms,
            hot_p99_ms,
            hot_p99_std_ms,
        });
    }

    let report = FilterAblationReport {
        config: config.clone(),
        points,
    };

    let json_str = serde_json::to_string_pretty(&report)
        .map_err(|e| FloeError::Storage(format!("serialize filter ablation json: {e}")))?;
    fs::write(
        config.output_dir.join("ablations_filter_selectivity.json"),
        json_str,
    )?;

    let mut csv = String::from(
        "dataset,distribution,selectivity_pct,matching_docs,total_docs,total_clusters,clusters_pruned_wave1,pruned_pct,clusters_probed,postings_pct_read,bq_pct_read,attrs_bytes_read,full_postings_gets,recall_at_10,recall_std,cold_p50_ms,cold_p50_std_ms,cold_p99_ms,cold_p99_std_ms,warm_p50_ms,warm_p50_std_ms,warm_p99_ms,warm_p99_std_ms,hot_p50_ms,hot_p50_std_ms,hot_p99_ms,hot_p99_std_ms\n",
    );
    for p in &report.points {
        csv.push_str(&format!(
            "{},{},{:.1},{},{},{},{},{:.2},{:.2},{:.4},{:.4},{},{},{:.6},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}\n",
            p.dataset,
            p.distribution,
            p.selectivity_pct,
            p.matching_docs,
            p.total_docs,
            p.total_clusters,
            p.clusters_pruned_wave1,
            p.pruned_pct,
            p.clusters_probed,
            p.postings_pct_read,
            p.bq_pct_read,
            p.attrs_bytes_read,
            p.full_postings_gets,
            p.recall_at_10,
            p.recall_std,
            p.cold_p50_ms,
            p.cold_p50_std_ms,
            p.cold_p99_ms,
            p.cold_p99_std_ms,
            p.warm_p50_ms,
            p.warm_p50_std_ms,
            p.warm_p99_ms,
            p.warm_p99_std_ms,
            p.hot_p50_ms,
            p.hot_p50_std_ms,
            p.hot_p99_ms,
            p.hot_p99_std_ms,
        ));
    }
    fs::write(
        config.output_dir.join("ablations_filter_selectivity.csv"),
        csv,
    )?;

    Ok(report)
}

// ============================================================================
// 4. Full SIFT-1M Statistically Rigorous Multi-Repeat Sweep
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiftMultiRepeatConfig {
    pub output_dir: PathBuf,
    pub seed: u64,
    pub sift_dir: PathBuf,
    pub base_limit: Option<usize>,
    pub clusters: u32,
    pub max_iters: usize,
    pub top_k: usize,
    pub warm_hot_queries: usize,
    pub cold_queries: usize,
    pub repeats: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    pub n_probe_sweep: Vec<usize>,
    pub bq_oversample_sweep: Vec<usize>,
    pub default_bq_oversample: usize,
    pub oversample_sweep_n_probe: usize,
    pub allow_sift_download: bool,
}

impl Default for SiftMultiRepeatConfig {
    fn default() -> Self {
        Self {
            output_dir: PathBuf::from("docs/bench_data"),
            seed: 2026120704,
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            base_limit: None,
            clusters: 2048,
            max_iters: 10,
            top_k: 10,
            warm_hot_queries: 1_000,
            cold_queries: 100,
            repeats: 3,
            synthetic_rtt_ms: 40,
            chunk_size: 256 * 1024,
            n_probe_sweep: vec![4, 8, 16, 32, 64],
            bq_oversample_sweep: vec![4, 8, 12, 16],
            default_bq_oversample: 12,
            oversample_sweep_n_probe: 64,
            allow_sift_download: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiftMultiRepeatPoint {
    pub dataset: String,
    pub sweep_kind: String,
    pub doc_count: usize,
    pub dim: usize,
    pub clusters: u32,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub repeats: usize,
    pub warm_hot_queries: usize,
    pub cold_queries: usize,
    pub recall_at_10: f64,
    pub recall_std: f64,
    pub warm_nvme_p50_ms: f64,
    pub warm_nvme_p50_std_ms: f64,
    pub warm_nvme_p95_ms: f64,
    pub warm_nvme_p95_std_ms: f64,
    pub warm_nvme_p99_ms: f64,
    pub warm_nvme_p99_std_ms: f64,
    pub warm_nvme_qps: f64,
    pub warm_nvme_qps_std: f64,
    pub hot_ram_p50_ms: f64,
    pub hot_ram_p50_std_ms: f64,
    pub hot_ram_p95_ms: f64,
    pub hot_ram_p95_std_ms: f64,
    pub hot_ram_p99_ms: f64,
    pub hot_ram_p99_std_ms: f64,
    pub hot_ram_qps: f64,
    pub hot_ram_qps_std: f64,
    pub cold_p50_ms: f64,
    pub cold_p50_std_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p95_std_ms: f64,
    pub cold_p99_ms: f64,
    pub cold_p99_std_ms: f64,
    pub bq_pct_read: f64,
    pub postings_pct_read: f64,
    pub bq_full_gets: u64,
    pub postings_full_gets: u64,
    pub avg_rtts: f64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiftMultiRepeatReport {
    pub config: SiftMultiRepeatConfig,
    pub dataset: String,
    pub doc_count: usize,
    pub dim: usize,
    pub clusters: u32,
    pub index_build_s: f64,
    pub total_index_bytes: u64,
    pub centroids_bytes: u64,
    pub bq_total_bytes: u64,
    pub postings_total_bytes: u64,
    pub peak_rss_build_mib: f64,
    pub peak_rss_serve_mib: f64,
    pub points: Vec<SiftMultiRepeatPoint>,
}

/// Runs the full TEXMEX SIFT-1M (`1,000,000 x 128d` L2, `K=2048`) v2 cluster-sharded
/// multi-repeat benchmark (`1,000` Warm NVMe / Hot RAM queries x `3` repeats, `100` stratified
/// Cold queries x `3` repeats), writing `sift1m_multirepeat.{json,csv}`.
pub async fn run_sift1m_multirepeat(
    config: SiftMultiRepeatConfig,
) -> Result<SiftMultiRepeatReport> {
    fs::create_dir_all(&config.output_dir)?;

    let dataset = load_sift_or_fallback(
        &config.sift_dir,
        config.base_limit,
        config.warm_hot_queries,
        config.top_k,
        config.seed,
        100_000,
        config.allow_sift_download,
    );

    let data_dir = tempdir()?;
    let nvme_dir = tempdir()?;
    let ns = "bench_sift1m_multirepeat";

    let (actual_clusters, sizes, index_build_s, peak_rss_build_mib) = {
        let idx_docs: Vec<IndexDocument> = dataset
            .doc_ids
            .iter()
            .zip(dataset.base_vectors.iter())
            .map(|(id, v)| IndexDocument {
                doc_id: id.clone(),
                wal_seq: 1,
                vector: v.clone(),
                attributes: BTreeMap::new(),
            })
            .collect();
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let (ptr, sizes, build_s, rss_build) = build_and_publish_sharded_index(
            &store,
            ns,
            "idx_sift1m_v2",
            idx_docs,
            dataset.dim,
            dataset.metric,
            BTreeMap::new(),
            config.clusters,
            config.max_iters,
            config.seed,
            true,
            false,
        )
        .await?;
        (ptr.cluster_count, sizes, build_s, rss_build)
    };

    // Free base_vectors memory before measuring serving RSS!
    let dataset_name = dataset.name.clone();
    let doc_count = dataset.len();
    let dim = dataset.dim;
    let queries = dataset.queries;
    let ground_truth = dataset.ground_truth;

    let total_index_bytes =
        sizes.centroids_bytes + sizes.bq_total_bytes + sizes.postings_total_bytes;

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
            ram_capacity_bytes: 2 * 1024 * 1024 * 1024,
            nvme_capacity_bytes: 8 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size: config.chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();

    let mut sweep_plan: Vec<(&str, usize, usize)> = Vec::new();
    for &np in &config.n_probe_sweep {
        let clamped_np = np.min(actual_clusters as usize).max(1);
        sweep_plan.push(("n_probe", clamped_np, config.default_bq_oversample));
    }
    let os_np = config
        .oversample_sweep_n_probe
        .min(actual_clusters as usize)
        .max(1);
    for &os in &config.bq_oversample_sweep {
        sweep_plan.push(("bq_oversample", os_np, os));
    }

    let warm_hot_q = queries.len();
    let cold_indices = stratified_indices(warm_hot_q, config.cold_queries);
    let cold_q = cold_indices.len();
    let repeats = config.repeats.max(1);
    let mut peak_rss_serve_mib = current_rss_mib();
    let mut points = Vec::with_capacity(sweep_plan.len());

    for (sweep_kind, n_probe, bq_oversample) in sweep_plan {
        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
            .with_bq_oversample(bq_oversample)
            .with_full_bq_prefetch_threshold_bytes(0)
            .with_eventual_manifest_ttl(Duration::from_secs(3600));

        // 1. Cold repeats (`cold_q` stratified queries x `repeats`, Strong, synthetic RTT)
        let mut cold_p50s = Vec::with_capacity(repeats);
        let mut cold_p95s = Vec::with_capacity(repeats);
        let mut cold_p99s = Vec::with_capacity(repeats);
        let mut total_cold_q = 0u64;
        let mut bq_bytes_sum = 0u64;
        let mut pst_bytes_sum = 0u64;
        let mut bq_full_gets = 0u64;
        let mut pst_full_gets = 0u64;
        let mut cold_rtts_sum = 0u64;

        for _ in 0..repeats {
            let mut lats = Vec::with_capacity(cold_q);
            for &q_idx in &cold_indices {
                cache.evict_all().await;
                engine.clear_manifest_cache();
                store.reset_metrics();
                store.inner().reset_key_stats();

                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(queries[q_idx].clone()),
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
                pst_full_gets += pst_io.get_count;
                bq_bytes_sum += bq_io.total_bytes();
                pst_bytes_sum += pst_io.total_bytes();
                cold_rtts_sum += resp.stats.obj_store_rtts;
                lats.push(resp.stats.elapsed_ms);
                total_cold_q += 1;
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            cold_p50s.push(percentile_ms(&lats, 0.50));
            cold_p95s.push(percentile_ms(&lats, 0.95));
            cold_p99s.push(percentile_ms(&lats, 0.99));
        }

        // 2. Prime NVMe once across all `warm_hot_q` queries before timing Warm NVMe repeats.
        prime_queries_concurrent(&engine, ns, &queries, None, config.top_k, Some(n_probe)).await?;

        let mut warm_p50s = Vec::with_capacity(repeats);
        let mut warm_p95s = Vec::with_capacity(repeats);
        let mut warm_p99s = Vec::with_capacity(repeats);
        let mut warm_qpss = Vec::with_capacity(repeats);
        let mut all_recalls = Vec::with_capacity(warm_hot_q);

        for rep in 0..repeats {
            let mut lats = Vec::with_capacity(warm_hot_q);
            let mut total_query_secs = 0.0f64;
            for (q_idx, qv) in queries.iter().enumerate() {
                cache.evict_ram().await;
                let t_q = Instant::now();
                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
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
                total_query_secs += t_q.elapsed().as_secs_f64();
                lats.push(resp.stats.elapsed_ms);
                if rep == 0 {
                    let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                    all_recalls.push(compute_recall_at_k(
                        &ground_truth[q_idx],
                        &ids,
                        config.top_k,
                    ));
                }
            }
            lats.sort_by(|a, b| a.total_cmp(b));
            warm_p50s.push(percentile_ms(&lats, 0.50));
            warm_p95s.push(percentile_ms(&lats, 0.95));
            warm_p99s.push(percentile_ms(&lats, 0.99));
            warm_qpss.push(if total_query_secs > 0.0 {
                warm_hot_q as f64 / total_query_secs
            } else {
                0.0
            });
        }

        // 3. Prime RAM across all `warm_hot_q` queries once, then run Hot RAM repeats.
        prime_queries_concurrent(&engine, ns, &queries, None, config.top_k, Some(n_probe)).await?;

        let mut hot_p50s = Vec::with_capacity(repeats);
        let mut hot_p95s = Vec::with_capacity(repeats);
        let mut hot_p99s = Vec::with_capacity(repeats);
        let mut hot_qpss = Vec::with_capacity(repeats);

        for _ in 0..repeats {
            let mut lats = Vec::with_capacity(warm_hot_q);
            let t_rep = Instant::now();
            for qv in &queries {
                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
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
                lats.push(resp.stats.elapsed_ms);
            }
            let rep_secs = t_rep.elapsed().as_secs_f64();
            lats.sort_by(|a, b| a.total_cmp(b));
            hot_p50s.push(percentile_ms(&lats, 0.50));
            hot_p95s.push(percentile_ms(&lats, 0.95));
            hot_p99s.push(percentile_ms(&lats, 0.99));
            hot_qpss.push(if rep_secs > 0.0 {
                warm_hot_q as f64 / rep_secs
            } else {
                0.0
            });
        }

        peak_rss_serve_mib = peak_rss_serve_mib.max(current_rss_mib());

        let cold_denom = total_cold_q.max(1) as f64;
        let avg_bq_bytes = bq_bytes_sum as f64 / cold_denom;
        let avg_pst_bytes = pst_bytes_sum as f64 / cold_denom;
        let bq_pct_read = if sizes.bq_total_bytes > 0 {
            (avg_bq_bytes / sizes.bq_total_bytes as f64) * 100.0
        } else {
            0.0
        };
        let postings_pct_read = if sizes.postings_total_bytes > 0 {
            (avg_pst_bytes / sizes.postings_total_bytes as f64) * 100.0
        } else {
            0.0
        };

        let (recall_at_10, recall_std) = mean_and_std(&all_recalls);
        let (warm_nvme_p50_ms, warm_nvme_p50_std_ms) = mean_and_std(&warm_p50s);
        let (warm_nvme_p95_ms, warm_nvme_p95_std_ms) = mean_and_std(&warm_p95s);
        let (warm_nvme_p99_ms, warm_nvme_p99_std_ms) = mean_and_std(&warm_p99s);
        let (warm_nvme_qps, warm_nvme_qps_std) = mean_and_std(&warm_qpss);
        let (hot_ram_p50_ms, hot_ram_p50_std_ms) = mean_and_std(&hot_p50s);
        let (hot_ram_p95_ms, hot_ram_p95_std_ms) = mean_and_std(&hot_p95s);
        let (hot_ram_p99_ms, hot_ram_p99_std_ms) = mean_and_std(&hot_p99s);
        let (hot_ram_qps, hot_ram_qps_std) = mean_and_std(&hot_qpss);
        let (cold_p50_ms, cold_p50_std_ms) = mean_and_std(&cold_p50s);
        let (cold_p95_ms, cold_p95_std_ms) = mean_and_std(&cold_p95s);
        let (cold_p99_ms, cold_p99_std_ms) = mean_and_std(&cold_p99s);

        points.push(SiftMultiRepeatPoint {
            dataset: dataset_name.clone(),
            sweep_kind: sweep_kind.to_string(),
            doc_count,
            dim,
            clusters: actual_clusters,
            n_probe,
            bq_oversample,
            repeats,
            warm_hot_queries: warm_hot_q,
            cold_queries: cold_q,
            recall_at_10,
            recall_std,
            warm_nvme_p50_ms,
            warm_nvme_p50_std_ms,
            warm_nvme_p95_ms,
            warm_nvme_p95_std_ms,
            warm_nvme_p99_ms,
            warm_nvme_p99_std_ms,
            warm_nvme_qps,
            warm_nvme_qps_std,
            hot_ram_p50_ms,
            hot_ram_p50_std_ms,
            hot_ram_p95_ms,
            hot_ram_p95_std_ms,
            hot_ram_p99_ms,
            hot_ram_p99_std_ms,
            hot_ram_qps,
            hot_ram_qps_std,
            cold_p50_ms,
            cold_p50_std_ms,
            cold_p95_ms,
            cold_p95_std_ms,
            cold_p99_ms,
            cold_p99_std_ms,
            bq_pct_read,
            postings_pct_read,
            bq_full_gets,
            postings_full_gets: pst_full_gets,
            avg_rtts: cold_rtts_sum as f64 / cold_denom,
            immutability_violations: store.immutability_violations(),
        });
    }

    let report = SiftMultiRepeatReport {
        config: config.clone(),
        dataset: dataset_name,
        doc_count,
        dim,
        clusters: actual_clusters,
        index_build_s,
        total_index_bytes,
        centroids_bytes: sizes.centroids_bytes,
        bq_total_bytes: sizes.bq_total_bytes,
        postings_total_bytes: sizes.postings_total_bytes,
        peak_rss_build_mib,
        peak_rss_serve_mib,
        points,
    };

    let json_str = serde_json::to_string_pretty(&report)
        .map_err(|e| FloeError::Storage(format!("serialize sift1m multirepeat json: {e}")))?;
    fs::write(config.output_dir.join("sift1m_multirepeat.json"), json_str)?;

    let mut csv = String::from(
        "dataset,sweep_kind,doc_count,dim,clusters,n_probe,bq_oversample,repeats,warm_hot_queries,cold_queries,recall_at_10,recall_std,warm_nvme_p50_ms,warm_nvme_p50_std_ms,warm_nvme_p95_ms,warm_nvme_p95_std_ms,warm_nvme_p99_ms,warm_nvme_p99_std_ms,warm_nvme_qps,warm_nvme_qps_std,hot_ram_p50_ms,hot_ram_p50_std_ms,hot_ram_p95_ms,hot_ram_p95_std_ms,hot_ram_p99_ms,hot_ram_p99_std_ms,hot_ram_qps,hot_ram_qps_std,cold_p50_ms,cold_p50_std_ms,cold_p95_ms,cold_p95_std_ms,cold_p99_ms,cold_p99_std_ms,bq_pct_read,postings_pct_read,bq_full_gets,postings_full_gets,avg_rtts,immutability_violations,index_build_s,total_index_bytes,centroids_bytes,bq_total_bytes,postings_total_bytes,peak_rss_build_mib,peak_rss_serve_mib\n",
    );
    for p in &report.points {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{:.4},{},{},{:.2},{},{:.3},{},{},{},{},{:.2},{:.2}\n",
            p.dataset,
            p.sweep_kind,
            p.doc_count,
            p.dim,
            p.clusters,
            p.n_probe,
            p.bq_oversample,
            p.repeats,
            p.warm_hot_queries,
            p.cold_queries,
            p.recall_at_10,
            p.recall_std,
            p.warm_nvme_p50_ms,
            p.warm_nvme_p50_std_ms,
            p.warm_nvme_p95_ms,
            p.warm_nvme_p95_std_ms,
            p.warm_nvme_p99_ms,
            p.warm_nvme_p99_std_ms,
            p.warm_nvme_qps,
            p.warm_nvme_qps_std,
            p.hot_ram_p50_ms,
            p.hot_ram_p50_std_ms,
            p.hot_ram_p95_ms,
            p.hot_ram_p95_std_ms,
            p.hot_ram_p99_ms,
            p.hot_ram_p99_std_ms,
            p.hot_ram_qps,
            p.hot_ram_qps_std,
            p.cold_p50_ms,
            p.cold_p50_std_ms,
            p.cold_p95_ms,
            p.cold_p95_std_ms,
            p.cold_p99_ms,
            p.cold_p99_std_ms,
            p.bq_pct_read,
            p.postings_pct_read,
            p.bq_full_gets,
            p.postings_full_gets,
            p.avg_rtts,
            p.immutability_violations,
            report.index_build_s,
            report.total_index_bytes,
            report.centroids_bytes,
            report.bq_total_bytes,
            report.postings_total_bytes,
            report.peak_rss_build_mib,
            report.peak_rss_serve_mib,
        ));
    }
    fs::write(config.output_dir.join("sift1m_multirepeat.csv"), csv)?;

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_and_std_computes_sample_statistics() {
        let (m, s) = mean_and_std(&[10.0, 20.0, 30.0]);
        assert!((m - 20.0).abs() < 1e-9);
        assert!((s - 10.0).abs() < 1e-9);
        assert_eq!(mean_and_std(&[42.0]), (42.0, 0.0));
        assert_eq!(mean_and_std(&[]), (0.0, 0.0));
    }

    #[tokio::test]
    async fn ablations_smoke_all_four_harnesses_write_json_and_csv() {
        let out = tempdir().expect("out tempdir");
        let missing_sift = out.path().join("no_sift_here");

        let q_rep = run_ablation_quantization(QuantAblationConfig {
            output_dir: out.path().to_path_buf(),
            sift_dir: missing_sift.clone(),
            sift_base_limit: 500,
            sift_clusters: 16,
            sift_queries: 10,
            sift_n_probes: vec![4],
            bq_oversample_sweep: vec![4, 8],
            max_iters: 4,
            allow_sift_download: false,
            ..Default::default()
        })
        .await
        .expect("quant ablation smoke");
        assert_eq!(q_rep.points.len(), 6);
        assert!(out.path().join("ablations_quantization.json").is_file());
        assert!(out.path().join("ablations_quantization.csv").is_file());

        let c_rep = run_ablation_chunk_size(ChunkAblationConfig {
            output_dir: out.path().to_path_buf(),
            sift_dir: missing_sift.clone(),
            base_limit: 500,
            clusters: 16,
            max_iters: 4,
            n_probe: 4,
            synthetic_rtt_ms: 0,
            chunk_sizes_kib: vec![64, 128],
            repeats: 2,
            warm_queries: 10,
            cold_queries: 5,
            allow_sift_download: false,
            ..Default::default()
        })
        .await
        .expect("chunk ablation smoke");
        assert_eq!(c_rep.points.len(), 2);
        assert!(c_rep.v2_fp32_readable);
        assert!(out.path().join("ablations_chunk_size.json").is_file());
        assert!(out.path().join("ablations_chunk_size.csv").is_file());

        let f_rep = run_ablation_filter_selectivity(FilterAblationConfig {
            output_dir: out.path().to_path_buf(),
            sift_dir: missing_sift.clone(),
            doc_count: 1000,
            clusters: 16,
            max_iters: 4,
            queries: 8,
            repeats: 2,
            synthetic_rtt_ms: 0,
            allow_sift_download: false,
            ..Default::default()
        })
        .await
        .expect("filter ablation smoke");
        assert_eq!(f_rep.points.len(), 8);
        assert!(out
            .path()
            .join("ablations_filter_selectivity.json")
            .is_file());
        assert!(out
            .path()
            .join("ablations_filter_selectivity.csv")
            .is_file());

        let s_rep = run_sift1m_multirepeat(SiftMultiRepeatConfig {
            output_dir: out.path().to_path_buf(),
            sift_dir: missing_sift,
            base_limit: Some(500),
            clusters: 16,
            max_iters: 4,
            warm_hot_queries: 10,
            cold_queries: 5,
            repeats: 2,
            synthetic_rtt_ms: 0,
            n_probe_sweep: vec![4],
            bq_oversample_sweep: vec![4],
            oversample_sweep_n_probe: 4,
            allow_sift_download: false,
            ..Default::default()
        })
        .await
        .expect("sift1m multirepeat smoke");
        assert_eq!(s_rep.points.len(), 2);
        assert!(out.path().join("sift1m_multirepeat.json").is_file());
        assert!(out.path().join("sift1m_multirepeat.csv").is_file());
    }
}
