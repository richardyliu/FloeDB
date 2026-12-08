//! High-dimensional real-world benchmarks for the Floe arXiv paper:
//!
//! 1. **TEXMEX GIST-1M (`960d` L2)**: High-dimensional IVF + 1-bit RaBitQ (`padded_bits = 1024`)
//!    Recall@10, Cold/Warm/Hot latency, byte-budget (`bq_pct_read`, `postings_pct_read`),
//!    zero-full-GET verification, and 30x+ storage compression at `960d`.
//! 2. **BEIR Real-World Hybrid Retrieval (e.g., FiQA `768d` BGE + BM25 + RRF)**:
//!    Real text corpus + real `768d` dense embeddings + human relevance judgments (`qrels`),
//!    evaluating Pure BM25 (Block-Max WAND), Pure Vector (768d Cosine + RaBitQ), and
//!    Hybrid BM25 + Vector + RRF (`k=60`) on standard IR metrics (**NDCG@10**, **MRR@10**,
//!    **Recall@10**) alongside Cold/Warm/Hot latency, byte budgets, and a `768d` real-embedding
//!    ANN sweep (`n_probe` and `bq_oversample`) against exact brute-force Cosine top-10.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    index_file_key, index_prefix, AttrValue, AttributeSchema, AttributeType, ConsistencyLevel,
    DistanceMetric, DocId, Document, FloeError, FusionStrategy, IndexMeta, IndexPointer, Manifest,
    NamespaceSchema, QueryRequest, Result, TextQuery,
};
use floe_index_fts::Bm25IndexReader;
use floe_index_vec::{
    build_sharded_ivf_index, padded_bits_for_dim, IndexDocument, IvfBuildConfig, StorageLayout,
    DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::engine::{DEFAULT_RRF_BM25_WEIGHT, DEFAULT_RRF_VECTOR_WEIGHT};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore, ObjectStore};
use floe_wal::ManifestStore;
use futures::stream::{self, TryStreamExt};
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::datasets::{self, compute_exact_ground_truth};
use crate::step1::{compute_recall_at_k, percentile_ms};
use crate::step5::{measure_index_storage_sizes, KeyTrackingObjectStore};

/// Default local cache directory for TEXMEX GIST-1M (`960d` L2).
pub const DEFAULT_GIST1M_DIR: &str = ".floe-data/datasets/gist1m";

/// Default local directory for prepared BEIR FiQA (`768d` BGE embeddings + qrels).
pub const DEFAULT_BEIR_FIQA_DIR: &str = ".floe-data/datasets/beir/fiqa_prepared";

const MAX_UPLOAD_CONCURRENCY: usize = 64;
const IO_BUF_CAPACITY: usize = 1 << 20;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn stratified_indices(total: usize, count: usize) -> Vec<usize> {
    if total == 0 || count == 0 {
        return Vec::new();
    }
    let n = count.min(total);
    (0..n).map(|i| (i * total) / n).collect()
}

// ============================================================================
// Part 1: TEXMEX GIST-1M (960d L2) High-Dimensional Vector Benchmark
// ============================================================================

/// Configuration for the TEXMEX GIST-1M (`960d` L2) benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GistBenchConfig {
    pub gist_dir: PathBuf,
    pub base_limit: Option<usize>,
    pub queries: usize,
    pub top_k: usize,
    pub clusters: u32,
    pub max_iters: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    pub n_probe_sweep: Vec<usize>,
    pub bq_oversample_sweep: Vec<usize>,
    pub default_bq_oversample: usize,
    pub oversample_sweep_n_probe: usize,
    pub seed: u64,
}

impl Default for GistBenchConfig {
    fn default() -> Self {
        Self {
            gist_dir: PathBuf::from(DEFAULT_GIST1M_DIR),
            base_limit: Some(200_000),
            queries: 100,
            top_k: 10,
            clusters: 1024,
            max_iters: 8,
            synthetic_rtt_ms: 40,
            chunk_size: 256 * 1024,
            n_probe_sweep: vec![4, 8, 16, 32, 64],
            bq_oversample_sweep: vec![4, 8, 12, 16],
            default_bq_oversample: 12,
            oversample_sweep_n_probe: 64,
            seed: 2026120702,
        }
    }
}

/// Storage footprint and 1-bit RaBitQ compression breakdown at high dimensionality (`960d`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighDimCompressionStats {
    pub doc_count: usize,
    pub vector_dim: usize,
    pub padded_bits: usize,
    pub fp32_raw_bytes: u64,
    pub bq_code_only_bytes: u64,
    pub centroids_bytes: u64,
    pub postings_total_bytes: u64,
    pub bq_total_bytes: u64,
    pub code_compression_ratio: f64,
    pub storage_compression_ratio: f64,
}

/// One sweep point (`n_probe` or `bq_oversample`) in the GIST-1M or 768d BGE ANN evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HighDimSweepPoint {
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

/// Complete TEXMEX GIST-1M (`960d` L2) benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GistBenchReport {
    pub config: GistBenchConfig,
    pub dataset_name: String,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub actual_clusters: u32,
    pub index_build_ms: f64,
    pub compression: HighDimCompressionStats,
    pub sweeps: Vec<HighDimSweepPoint>,
}

fn resolve_gist_paths(gist_dir: &Path) -> Result<(PathBuf, PathBuf, Option<PathBuf>)> {
    let candidates = [gist_dir.to_path_buf(), gist_dir.join("gist")];
    for dir in &candidates {
        let base = dir.join("gist_base.fvecs");
        let query = dir.join("gist_query.fvecs");
        let gt = dir.join("gist_groundtruth.ivecs");
        if base.is_file() && query.is_file() {
            let gt_opt = if gt.is_file() { Some(gt) } else { None };
            return Ok((base, query, gt_opt));
        }
    }
    Err(FloeError::NotFound {
        key: format!(
            "GIST-1M files (gist_base.fvecs, gist_query.fvecs) not found under {}",
            gist_dir.display()
        ),
    })
}

/// Directly builds and publishes a `v2` cluster-sharded IVF+BQ index consuming `idx_docs`
/// without duplicating large high-dimensional vector buffers in RAM.
#[allow(clippy::too_many_arguments)]
async fn publish_sharded_index_consuming<S: ObjectStore>(
    store: &Arc<S>,
    ns: &str,
    index_id: &str,
    idx_docs: Vec<IndexDocument>,
    dim: usize,
    metric: DistanceMetric,
    cluster_count: u32,
    max_iters: usize,
    seed: u64,
) -> Result<(IndexPointer, f64)> {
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
        quantization: "rabitq_1bit".to_string(),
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

/// Evaluates `n_probe` and `bq_oversample` sweeps against an already-published `data_dir` index.
#[allow(clippy::too_many_arguments)]
async fn run_vector_ann_sweeps(
    data_dir: &Path,
    ns: &str,
    dataset_label: &str,
    metric_label: &str,
    doc_count: usize,
    vector_dim: usize,
    actual_clusters: u32,
    index_build_ms: f64,
    postings_total_bytes: u64,
    bq_total_bytes: u64,
    queries: &[Vec<f32>],
    ground_truth: &[Vec<DocId>],
    top_k: usize,
    synthetic_rtt_ms: u64,
    chunk_size: u64,
    n_probe_sweep: &[usize],
    bq_oversample_sweep: &[usize],
    default_bq_oversample: usize,
    oversample_sweep_n_probe: usize,
) -> Result<Vec<HighDimSweepPoint>> {
    let nvme_dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(data_dir)?;
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        tracked,
        LatencyProfile::new(Duration::from_millis(synthetic_rtt_ms), Duration::ZERO),
    ));
    let cache = Arc::new(TieredCacheObjectStore::new(
        Arc::clone(&store),
        TieredCacheConfig {
            ram_capacity_bytes: 1024 * 1024 * 1024,
            nvme_capacity_bytes: 8 * 1024 * 1024 * 1024,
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

    let q_count = queries.len();
    let qn = q_count.max(1) as f64;
    let mut points = Vec::with_capacity(sweep_plan.len());

    for (sweep_kind, n_probe, bq_oversample) in sweep_plan {
        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
            .with_bq_oversample(bq_oversample)
            .with_full_bq_prefetch_threshold_bytes(0);

        // 1. Cold (Strong)
        let mut cold_lats = Vec::with_capacity(q_count);
        let mut recall_sum = 0.0f64;
        let mut cold_rtts_sum = 0u64;
        let mut bq_full_gets = 0u64;
        let mut pst_full_gets = 0u64;
        let mut bq_bytes_sum = 0u64;
        let mut pst_bytes_sum = 0u64;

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
            recall_sum += compute_recall_at_k(&ground_truth[q_idx], &actual_ids, top_k);
        }

        // Prime NVMe + eventual manifest cache
        for qv in queries {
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

        // 2. Warm NVMe (Eventual)
        let mut warm_lats = Vec::with_capacity(q_count);
        let mut warm_rtts_sum = 0u64;
        for qv in queries {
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
        for qv in queries {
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

        // 3. Hot RAM (Eventual)
        let mut hot_lats = Vec::with_capacity(q_count);
        let mut hot_rtts_sum = 0u64;
        for qv in queries {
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

        points.push(HighDimSweepPoint {
            dataset: dataset_label.to_string(),
            sweep_kind: sweep_kind.to_string(),
            doc_count,
            vector_dim,
            metric: metric_label.to_string(),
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

/// Runs the TEXMEX GIST-1M (`960d` L2) high-dimensional benchmark.
pub async fn run_gist_benchmark(config: GistBenchConfig) -> Result<GistBenchReport> {
    let (base_path, query_path, gt_path) = resolve_gist_paths(&config.gist_dir)?;
    let dataset = datasets::load_texmex_dataset(
        "gist1m_l2",
        &base_path,
        &query_path,
        gt_path.as_deref(),
        DistanceMetric::L2,
        config.base_limit,
        Some(config.queries),
        config.top_k,
    )?;

    let doc_count = dataset.len();
    let vector_dim = dataset.dim;
    let queries = dataset.queries;
    let ground_truth = dataset.ground_truth;
    let dataset_name = if doc_count == 1_000_000 {
        "gist1m_960d_l2".to_string()
    } else {
        format!("gist_{}k_960d_l2", doc_count / 1_000)
    };

    // Consume base vectors directly into `IndexDocument` without duplicating gigabytes of f32s!
    let idx_docs: Vec<IndexDocument> = dataset
        .doc_ids
        .into_iter()
        .zip(dataset.base_vectors)
        .map(|(id, vector)| IndexDocument {
            doc_id: id,
            wal_seq: 1,
            vector,
            attributes: BTreeMap::new(),
        })
        .collect();

    let data_dir = tempdir()?;
    let ns = "highdim_gist_960d";
    let (actual_clusters, index_build_ms, centroids_bytes, postings_total_bytes, bq_total_bytes) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let (ptr, build_ms) = publish_sharded_index_consuming(
            &store,
            ns,
            "01JEXHIGHDIM00000000GIST01",
            idx_docs,
            vector_dim,
            DistanceMetric::L2,
            config.clusters,
            config.max_iters,
            config.seed,
        )
        .await?;
        let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;
        (
            ptr.cluster_count,
            build_ms,
            sizes.centroids_bytes,
            sizes.postings_total_bytes,
            sizes.bq_total_bytes,
        )
    };

    let padded_bits = padded_bits_for_dim(vector_dim)? as usize;
    let fp32_raw_bytes = (doc_count as u64) * (vector_dim as u64) * 4;
    let bq_code_only_bytes = (doc_count as u64) * ((padded_bits / 8) as u64);
    let code_compression_ratio = if bq_code_only_bytes > 0 {
        fp32_raw_bytes as f64 / bq_code_only_bytes as f64
    } else {
        0.0
    };
    let storage_compression_ratio = if bq_total_bytes > 0 {
        postings_total_bytes as f64 / bq_total_bytes as f64
    } else {
        0.0
    };
    let compression = HighDimCompressionStats {
        doc_count,
        vector_dim,
        padded_bits,
        fp32_raw_bytes,
        bq_code_only_bytes,
        centroids_bytes,
        postings_total_bytes,
        bq_total_bytes,
        code_compression_ratio,
        storage_compression_ratio,
    };

    let sweeps = run_vector_ann_sweeps(
        data_dir.path(),
        ns,
        &dataset_name,
        "l2",
        doc_count,
        vector_dim,
        actual_clusters,
        index_build_ms,
        postings_total_bytes,
        bq_total_bytes,
        &queries,
        &ground_truth,
        config.top_k,
        config.synthetic_rtt_ms,
        config.chunk_size,
        &config.n_probe_sweep,
        &config.bq_oversample_sweep,
        config.default_bq_oversample,
        config.oversample_sweep_n_probe,
    )
    .await?;

    Ok(GistBenchReport {
        config,
        dataset_name,
        doc_count,
        vector_dim,
        actual_clusters,
        index_build_ms,
        compression,
        sweeps,
    })
}

/// Writes `highdim_gist.json` and `highdim_gist.csv` into `output_dir`.
pub fn write_gist_outputs(report: &GistBenchReport, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("highdim_gist.json");
    let json_str = serde_json::to_string_pretty(report)
        .map_err(|e| FloeError::Storage(format!("serialize gist report json: {e}")))?;
    fs::write(json_path, json_str)?;

    let csv_path = output_dir.join("highdim_gist.csv");
    let mut csv = String::from(
        "dataset,sweep_kind,doc_count,vector_dim,metric,clusters,index_build_ms,queries,\
n_probe,bq_oversample,recall_at_10,cold_p50_ms,cold_p95_ms,cold_p99_ms,\
warm_nvme_p50_ms,warm_nvme_p95_ms,warm_nvme_p99_ms,hot_ram_p50_ms,hot_ram_p95_ms,hot_ram_p99_ms,\
cold_avg_rtts,warm_avg_rtts,hot_avg_rtts,bq_full_get_count,postings_full_get_count,\
bq_bytes_read,bq_total_bytes,bq_pct_read,postings_bytes_read,postings_total_bytes,\
postings_pct_read,immutability_violations\n",
    );
    for p in &report.sweeps {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.2},{},{},{},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{:.4},{},{},{:.4},{}\n",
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
    fs::write(csv_path, csv)?;

    Ok(())
}

// ============================================================================
// Part 2: BEIR Real-World Hybrid Benchmark (768d BGE + BM25 + RRF + Qrels)
// ============================================================================

/// Configuration for the BEIR real-world hybrid benchmark (`corpus_embedded.jsonl` +
/// `queries_embedded.jsonl` + `qrels_test.tsv`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeirHybridConfig {
    pub data_dir: PathBuf,
    pub dataset_name: String,
    pub clusters: u32,
    pub max_iters: usize,
    pub top_k: usize,
    pub default_n_probe: usize,
    pub default_bq_oversample: usize,
    pub vector_ir_n_probe_sweep: Vec<usize>,
    pub ann_n_probe_sweep: Vec<usize>,
    pub ann_bq_oversample_sweep: Vec<usize>,
    pub ann_oversample_n_probe: usize,
    pub rrf_k: f32,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    /// Optional cap on evaluated qrel queries (`None` evaluates ALL test queries with qrels).
    pub max_eval_queries: Option<usize>,
    /// Number of stratified queries measured in Cold mode (at 40ms RTT) for latency/byte stats;
    /// IR quality (NDCG@10, MRR@10, Recall@10) is always computed across ALL evaluated queries!
    pub cold_latency_queries: usize,
    /// Number of stratified queries for the 768d vector-only ANN sweep vs brute-force Cosine top-10.
    pub ann_sweep_queries: usize,
    pub seed: u64,
}

impl Default for BeirHybridConfig {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from(DEFAULT_BEIR_FIQA_DIR),
            dataset_name: "beir_fiqa_768d".to_string(),
            clusters: 256,
            max_iters: 10,
            top_k: 10,
            default_n_probe: 32,
            default_bq_oversample: 12,
            vector_ir_n_probe_sweep: vec![8, 16, 32, 64],
            ann_n_probe_sweep: vec![4, 8, 16, 32, 64],
            ann_bq_oversample_sweep: vec![4, 8, 12, 16],
            ann_oversample_n_probe: 64,
            rrf_k: 60.0,
            synthetic_rtt_ms: 40,
            chunk_size: 256 * 1024,
            max_eval_queries: None,
            cold_latency_queries: 100,
            ann_sweep_queries: 100,
            seed: 2026120703,
        }
    }
}

/// Evaluation metrics for one BEIR retrieval mode (Pure BM25, Pure Vector, or Hybrid RRF).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeirModeResult {
    pub dataset: String,
    pub mode: String,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub rrf_k: f32,
    pub evaluated_queries: usize,
    pub cold_latency_queries: usize,
    pub ndcg_at_10: f64,
    pub mrr_at_10: f64,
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
    pub bm25_postings_full_get_count: u64,
    pub bq_bytes_read: u64,
    pub bq_pct_read: f64,
    pub postings_bytes_read: u64,
    pub postings_pct_read: f64,
    pub bm25_postings_bytes_read: u64,
    pub bm25_postings_pct_read: f64,
    pub bm25_blocks_decoded: f64,
    pub bm25_blocks_pruned: f64,
    pub immutability_violations: u64,
}

/// Complete BEIR real-world hybrid benchmark report (IR quality + latency + 768d ANN sweeps).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeirHybridReport {
    pub config: BeirHybridConfig,
    pub corpus_docs: usize,
    pub total_queries_loaded: usize,
    pub evaluated_qrel_queries: usize,
    pub vector_dim: usize,
    pub actual_clusters: u32,
    pub index_build_ms: f64,
    pub centroids_bytes: u64,
    pub postings_total_bytes: u64,
    pub bq_total_bytes: u64,
    pub bm25_dict_bytes: u64,
    pub bm25_postings_total_bytes: u64,
    pub compression: HighDimCompressionStats,
    pub retrieval_modes: Vec<BeirModeResult>,
    pub vector_ann_sweeps: Vec<HighDimSweepPoint>,
}

#[derive(Debug, Deserialize)]
struct EmbeddedTextRow {
    #[serde(alias = "_id")]
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    text: String,
    vector: Vec<f32>,
}

#[derive(Debug, Clone)]
struct BeirRecord {
    id: DocId,
    text: String,
    vector: Vec<f32>,
}

fn read_embedded_jsonl(path: &Path) -> Result<(usize, Vec<BeirRecord>)> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);

    let mut expected_dim: Option<usize> = None;
    let mut rows = Vec::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: EmbeddedTextRow =
            serde_json::from_str(trimmed).map_err(|e| FloeError::CorruptData {
                key: path.display().to_string(),
                reason: format!("invalid JSONL row at line {}: {e}", line_idx + 1),
            })?;
        let dim = parsed.vector.len();
        if dim == 0 {
            return Err(FloeError::CorruptData {
                key: path.display().to_string(),
                reason: format!("empty embedding vector at line {}", line_idx + 1),
            });
        }
        match expected_dim {
            None => expected_dim = Some(dim),
            Some(prev) if prev != dim => {
                return Err(FloeError::CorruptData {
                    key: path.display().to_string(),
                    reason: format!(
                        "inconsistent dim at line {}: expected {prev}, got {dim}",
                        line_idx + 1
                    ),
                });
            }
            Some(_) => {}
        }
        for &val in &parsed.vector {
            if !val.is_finite() {
                return Err(FloeError::CorruptData {
                    key: path.display().to_string(),
                    reason: format!("non-finite float at line {}", line_idx + 1),
                });
            }
        }
        let combined_text = if parsed.title.trim().is_empty() {
            parsed.text
        } else if parsed.text.trim().is_empty() {
            parsed.title
        } else {
            format!("{} {}", parsed.title.trim(), parsed.text.trim())
        };
        rows.push(BeirRecord {
            id: parsed.id,
            text: combined_text,
            vector: parsed.vector,
        });
    }

    let dim = expected_dim.ok_or_else(|| FloeError::CorruptData {
        key: path.display().to_string(),
        reason: "empty embedded JSONL file".to_string(),
    })?;
    Ok((dim, rows))
}

/// Relevance judgments map: `query_id -> { corpus_doc_id -> relevance_score }`.
pub type QrelMap = HashMap<String, HashMap<DocId, f64>>;

/// Parses standard BEIR TSV qrels (`query-id\tcorpus-id\tscore`, skipping header row).
pub fn read_beir_qrels(path: &Path) -> Result<QrelMap> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut qrels: HashMap<String, HashMap<DocId, f64>> = HashMap::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        let Ok(score) = parts[2].trim().parse::<f64>() else {
            // Skip standard header row (`query-id\tcorpus-id\tscore`)
            if idx == 0 {
                continue;
            }
            return Err(FloeError::CorruptData {
                key: path.display().to_string(),
                reason: format!("invalid qrel score '{}' at line {}", parts[2], idx + 1),
            });
        };
        if score > 0.0 {
            qrels
                .entry(parts[0].trim().to_string())
                .or_default()
                .insert(parts[1].trim().to_string(), score);
        }
    }
    Ok(qrels)
}

/// Standard TREC/BEIR `NDCG@k` (`(2^rel - 1) / log2(rank + 1)` divided by ideal `IDCG@k`).
pub fn compute_ndcg_at_k(qrel: &HashMap<DocId, f64>, ranked: &[DocId], k: usize) -> f64 {
    if k == 0 || qrel.is_empty() {
        return 0.0;
    }
    let mut dcg = 0.0f64;
    let mut seen: HashSet<&str> = HashSet::new();
    for (idx, doc_id) in ranked.iter().take(k).enumerate() {
        if !seen.insert(doc_id.as_str()) {
            continue;
        }
        let rel = qrel.get(doc_id).copied().unwrap_or(0.0);
        if rel > 0.0 {
            let gain = 2.0f64.powf(rel) - 1.0;
            dcg += gain / ((idx + 2) as f64).log2();
        }
    }

    let mut ideal_rels: Vec<f64> = qrel.values().copied().filter(|&r| r > 0.0).collect();
    ideal_rels.sort_by(|a, b| b.total_cmp(a));
    let mut idcg = 0.0f64;
    for (idx, rel) in ideal_rels.into_iter().take(k).enumerate() {
        let gain = 2.0f64.powf(rel) - 1.0;
        idcg += gain / ((idx + 2) as f64).log2();
    }

    if idcg > 0.0 {
        dcg / idcg
    } else {
        0.0
    }
}

/// Standard `MRR@k` against positive qrel judgments.
pub fn compute_mrr_at_k(qrel: &HashMap<DocId, f64>, ranked: &[DocId], k: usize) -> f64 {
    for (idx, doc_id) in ranked.iter().take(k).enumerate() {
        if qrel.get(doc_id).copied().unwrap_or(0.0) > 0.0 {
            return 1.0 / (idx + 1) as f64;
        }
    }
    0.0
}

/// Standard BEIR `Recall@k`: fraction of all relevant documents for this query retrieved in top-`k`.
pub fn compute_qrel_recall_at_k(qrel: &HashMap<DocId, f64>, ranked: &[DocId], k: usize) -> f64 {
    let total_rel = qrel.values().filter(|&&r| r > 0.0).count();
    if total_rel == 0 || k == 0 {
        return 0.0;
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let mut found = 0usize;
    for doc_id in ranked.iter().take(k) {
        if seen.insert(doc_id.as_str()) && qrel.get(doc_id).copied().unwrap_or(0.0) > 0.0 {
            found += 1;
        }
    }
    found as f64 / total_rel as f64
}

fn beir_hybrid_schema(dim: usize) -> NamespaceSchema {
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    NamespaceSchema {
        vector_dim: dim,
        metric: DistanceMetric::Cosine,
        attributes,
    }
}

#[derive(Debug, Clone, Copy)]
enum BeirRetrievalMode {
    PureBm25,
    PureVector,
    HybridRrf,
    HybridWeightedRrf,
}

impl BeirRetrievalMode {
    fn label(&self, n_probe: usize) -> String {
        match self {
            BeirRetrievalMode::PureBm25 => "bm25_only".to_string(),
            BeirRetrievalMode::PureVector => format!("vector_only_np{n_probe}"),
            BeirRetrievalMode::HybridRrf => format!("hybrid_rrf_np{n_probe}"),
            BeirRetrievalMode::HybridWeightedRrf => format!("hybrid_weighted_rrf_np{n_probe}"),
        }
    }
}

/// Runs the real-world BEIR hybrid benchmark (`768d` BGE embeddings + BM25 + RRF + human qrels).
pub async fn run_beir_hybrid_benchmark(config: BeirHybridConfig) -> Result<BeirHybridReport> {
    let corpus_path = config.data_dir.join("corpus_embedded.jsonl");
    let queries_path = config.data_dir.join("queries_embedded.jsonl");
    let qrels_path = config.data_dir.join("qrels_test.tsv");

    let (corpus_dim, corpus) = read_embedded_jsonl(&corpus_path)?;
    let (query_dim, all_queries) = read_embedded_jsonl(&queries_path)?;
    if corpus_dim != query_dim {
        return Err(FloeError::CorruptData {
            key: queries_path.display().to_string(),
            reason: format!("query dim {query_dim} != corpus dim {corpus_dim}"),
        });
    }
    let qrels = read_beir_qrels(&qrels_path)?;

    let mut eval_queries: Vec<BeirRecord> = all_queries
        .iter()
        .filter(|q| qrels.get(&q.id).is_some_and(|m| !m.is_empty()))
        .cloned()
        .collect();
    if let Some(cap) = config.max_eval_queries {
        eval_queries.truncate(cap);
    }
    if eval_queries.is_empty() {
        return Err(FloeError::InvalidQuery(format!(
            "no test queries in {} matched qrels in {}",
            queries_path.display(),
            qrels_path.display()
        )));
    }

    // Prepare exact brute-force Cosine ground truth for the 768d real-embedding ANN sweep
    let ann_indices = stratified_indices(eval_queries.len(), config.ann_sweep_queries);
    let ann_queries: Vec<Vec<f32>> = ann_indices
        .iter()
        .map(|&i| eval_queries[i].vector.clone())
        .collect();
    let corpus_ids: Vec<DocId> = corpus.iter().map(|d| d.id.clone()).collect();
    let corpus_vecs: Vec<Vec<f32>> = corpus.iter().map(|d| d.vector.clone()).collect();
    let ann_gt = compute_exact_ground_truth(
        &corpus_ids,
        &corpus_vecs,
        &ann_queries,
        DistanceMetric::Cosine,
        config.top_k,
    );
    drop(corpus_ids);
    drop(corpus_vecs);

    // Index entire BEIR corpus into Floe (`v2` cluster-sharded IVF+BQ + BM25 on `body`)
    let data_dir = tempdir()?;
    let ns = "beir_hybrid_768d";
    let corpus_docs_count = corpus.len();

    let (
        ptr,
        index_build_ms,
        centroids_bytes,
        postings_total_bytes,
        bq_total_bytes,
        bm25_dict_bytes,
        bm25_postings_total_bytes,
    ) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(ns, beir_hybrid_schema(corpus_dim))
            .await?;

        let floe_docs: Vec<Document> = corpus
            .into_iter()
            .map(|r| {
                let mut attrs = BTreeMap::new();
                attrs.insert("body".to_string(), AttrValue::String(r.text));
                Document {
                    id: r.id,
                    vector: r.vector,
                    attributes: attrs,
                }
            })
            .collect();

        for chunk in floe_docs.chunks(5_000) {
            engine.upsert(ns, chunk.to_vec()).await?;
        }
        drop(floe_docs);

        let effective_k = (config.clusters as usize).min(corpus_docs_count.max(1)) as u32;
        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(effective_k),
                    max_iters: config.max_iters,
                    seed: config.seed,
                },
                enable_bq: true,
                storage_layout: StorageLayout::ClusterSharded,
                ..Default::default()
            },
        );
        let build_t0 = Instant::now();
        let ptr = indexer
            .index_namespace(ns)
            .await?
            .expect("BEIR indexer must publish snapshot");
        let build_ms = build_t0.elapsed().as_secs_f64() * 1000.0;

        let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;
        let dict_len = store
            .inner()
            .get(&index_file_key(&ptr.prefix, "bm25_dict.bin"))
            .await?
            .bytes
            .len() as u64;
        let fts_pst_len = store
            .inner()
            .get(&index_file_key(&ptr.prefix, "bm25_postings.bin"))
            .await?
            .bytes
            .len() as u64;

        (
            ptr,
            build_ms,
            sizes.centroids_bytes,
            sizes.postings_total_bytes,
            sizes.bq_total_bytes,
            dict_len,
            fts_pst_len,
        )
    };

    let padded_bits = padded_bits_for_dim(corpus_dim)? as usize;
    let fp32_raw_bytes = (corpus_docs_count as u64) * (corpus_dim as u64) * 4;
    let bq_code_only_bytes = (corpus_docs_count as u64) * ((padded_bits / 8) as u64);
    let compression = HighDimCompressionStats {
        doc_count: corpus_docs_count,
        vector_dim: corpus_dim,
        padded_bits,
        fp32_raw_bytes,
        bq_code_only_bytes,
        centroids_bytes,
        postings_total_bytes,
        bq_total_bytes,
        code_compression_ratio: if bq_code_only_bytes > 0 {
            fp32_raw_bytes as f64 / bq_code_only_bytes as f64
        } else {
            0.0
        },
        storage_compression_ratio: if bq_total_bytes > 0 {
            postings_total_bytes as f64 / bq_total_bytes as f64
        } else {
            0.0
        },
    };

    // Set up cached query stack with synthetic RTT for BEIR retrieval mode evaluation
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
            ram_capacity_bytes: 1024 * 1024 * 1024,
            nvme_capacity_bytes: 4 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size: config.chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let direct_fts_reader = Bm25IndexReader::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn));

    let base_engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
        .with_bq_oversample(config.default_bq_oversample)
        .with_full_bq_prefetch_threshold_bytes(0)
        .with_fusion_strategy(FusionStrategy::Rrf { k: config.rrf_k });

    // Build evaluation plan:
    // 1. Pure BM25
    // 2. Pure Vector across `vector_ir_n_probe_sweep` (e.g. 8, 16, 32, 64)
    // 3. Hybrid BM25 + Vector + RRF (k=60) at `default_n_probe` (32)
    let mut mode_plan: Vec<(BeirRetrievalMode, usize)> = vec![(BeirRetrievalMode::PureBm25, 0)];
    for &np in &config.vector_ir_n_probe_sweep {
        let clamped = np.min(ptr.cluster_count as usize).max(1);
        mode_plan.push((BeirRetrievalMode::PureVector, clamped));
    }
    let hybrid_np = config
        .default_n_probe
        .min(ptr.cluster_count as usize)
        .max(1);
    mode_plan.push((BeirRetrievalMode::HybridRrf, hybrid_np));
    mode_plan.push((BeirRetrievalMode::HybridWeightedRrf, hybrid_np));

    let cold_sample_indices = stratified_indices(eval_queries.len(), config.cold_latency_queries);
    let mut retrieval_modes = Vec::with_capacity(mode_plan.len());

    for (mode, n_probe) in mode_plan {
        let mode_engine = match mode {
            BeirRetrievalMode::HybridWeightedRrf => base_engine
                .clone()
                .with_rrf_weights(DEFAULT_RRF_VECTOR_WEIGHT, DEFAULT_RRF_BM25_WEIGHT),
            _ => base_engine.clone().with_unweighted_rrf(),
        };
        let build_req = |q: &BeirRecord, consistency: ConsistencyLevel| -> QueryRequest {
            match mode {
                BeirRetrievalMode::PureBm25 => QueryRequest {
                    namespace: ns.to_string(),
                    vector: None,
                    text_query: Some(TextQuery {
                        field: "body".into(),
                        query: q.text.clone(),
                        boost: Some(1.0),
                    }),
                    filter: None,
                    top_k: config.top_k,
                    n_probe: None,
                    consistency,
                    include_attributes: false,
                    include_vectors: false,
                },
                BeirRetrievalMode::PureVector => QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(q.vector.clone()),
                    text_query: None,
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(n_probe),
                    consistency,
                    include_attributes: false,
                    include_vectors: false,
                },
                BeirRetrievalMode::HybridRrf | BeirRetrievalMode::HybridWeightedRrf => {
                    QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(q.vector.clone()),
                        text_query: Some(TextQuery {
                            field: "body".into(),
                            query: q.text.clone(),
                            boost: Some(1.0),
                        }),
                        filter: None,
                        top_k: config.top_k,
                        n_probe: Some(n_probe),
                        consistency,
                        include_attributes: false,
                        include_vectors: false,
                    }
                }
            }
        };

        // 1. Cold latency & byte-budget pass over `cold_sample_indices`
        let mut cold_lats = Vec::with_capacity(cold_sample_indices.len());
        let mut cold_rtts_sum = 0u64;
        let mut bq_full_gets = 0u64;
        let mut pst_full_gets = 0u64;
        let mut bm25_full_gets = 0u64;
        let mut bq_bytes_sum = 0u64;
        let mut pst_bytes_sum = 0u64;
        let mut bm25_bytes_sum = 0u64;

        for &idx in &cold_sample_indices {
            let q = &eval_queries[idx];
            cache.evict_all().await;
            mode_engine.clear_manifest_cache();
            store.reset_metrics();
            store.inner().reset_key_stats();

            let resp = mode_engine
                .query(build_req(q, ConsistencyLevel::Strong))
                .await?;
            let bq_io = store.inner().stats_for_bq();
            let pst_io = store.inner().stats_for_postings();
            let bm25_io = store.inner().stats_for_suffix("/bm25_postings.bin");

            bq_full_gets += bq_io.get_count;
            pst_full_gets += pst_io.get_count;
            bm25_full_gets += bm25_io.get_count;
            bq_bytes_sum += bq_io.total_bytes();
            pst_bytes_sum += pst_io.total_bytes();
            bm25_bytes_sum += bm25_io.total_bytes();
            cold_rtts_sum += resp.stats.obj_store_rtts;
            cold_lats.push(resp.stats.elapsed_ms);
        }

        // 2. Prime cache & evaluate exact IR metrics (NDCG@10, MRR@10, Recall@10) across ALL eval_queries!
        let mut ndcg_sum = 0.0f64;
        let mut mrr_sum = 0.0f64;
        let mut recall_sum = 0.0f64;
        let mut blocks_decoded_sum = 0usize;
        let mut blocks_pruned_sum = 0usize;

        for q in &eval_queries {
            let resp = mode_engine
                .query(build_req(q, ConsistencyLevel::Eventual))
                .await?;
            let ranked: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            if let Some(qrel) = qrels.get(&q.id) {
                ndcg_sum += compute_ndcg_at_k(qrel, &ranked, config.top_k);
                mrr_sum += compute_mrr_at_k(qrel, &ranked, config.top_k);
                recall_sum += compute_qrel_recall_at_k(qrel, &ranked, config.top_k);
            }
        }

        // Capture Block-Max WAND block decode/prune stats for BM25/Hybrid modes on cached data
        if matches!(
            mode,
            BeirRetrievalMode::PureBm25
                | BeirRetrievalMode::HybridRrf
                | BeirRetrievalMode::HybridWeightedRrf
        ) {
            for &idx in &cold_sample_indices {
                let q = &eval_queries[idx];
                let direct = direct_fts_reader
                    .search_bm25_with_options(
                        &ptr,
                        "body",
                        &q.text,
                        1.0,
                        config.top_k,
                        false,
                        false,
                    )
                    .await?;
                blocks_decoded_sum += direct.blocks_decoded;
                blocks_pruned_sum += direct.blocks_pruned;
            }
        }

        // 3. Warm NVMe (Eventual, evict_ram per query) over `cold_sample_indices`
        let mut warm_lats = Vec::with_capacity(cold_sample_indices.len());
        let mut warm_rtts_sum = 0u64;
        for &idx in &cold_sample_indices {
            let q = &eval_queries[idx];
            cache.evict_ram().await;
            let resp = mode_engine
                .query(build_req(q, ConsistencyLevel::Eventual))
                .await?;
            warm_rtts_sum += resp.stats.obj_store_rtts;
            warm_lats.push(resp.stats.elapsed_ms);
        }

        // Prime RAM once for `cold_sample_indices`
        for &idx in &cold_sample_indices {
            let q = &eval_queries[idx];
            let _ = mode_engine
                .query(build_req(q, ConsistencyLevel::Eventual))
                .await?;
        }

        // 4. Hot RAM (Eventual) over `cold_sample_indices`
        let mut hot_lats = Vec::with_capacity(cold_sample_indices.len());
        let mut hot_rtts_sum = 0u64;
        for &idx in &cold_sample_indices {
            let q = &eval_queries[idx];
            let resp = mode_engine
                .query(build_req(q, ConsistencyLevel::Eventual))
                .await?;
            hot_rtts_sum += resp.stats.obj_store_rtts;
            hot_lats.push(resp.stats.elapsed_ms);
        }

        cold_lats.sort_by(f64::total_cmp);
        warm_lats.sort_by(f64::total_cmp);
        hot_lats.sort_by(f64::total_cmp);

        let n_eval = eval_queries.len().max(1) as f64;
        let n_cold = cold_sample_indices.len().max(1) as u64;
        let n_cold_f = n_cold as f64;

        let avg_bq = bq_bytes_sum / n_cold;
        let avg_pst = pst_bytes_sum / n_cold;
        let avg_bm25 = bm25_bytes_sum / n_cold;

        retrieval_modes.push(BeirModeResult {
            dataset: config.dataset_name.clone(),
            mode: mode.label(n_probe),
            n_probe,
            bq_oversample: config.default_bq_oversample,
            rrf_k: if matches!(
                mode,
                BeirRetrievalMode::HybridRrf | BeirRetrievalMode::HybridWeightedRrf
            ) {
                config.rrf_k
            } else {
                0.0
            },
            evaluated_queries: eval_queries.len(),
            cold_latency_queries: cold_sample_indices.len(),
            ndcg_at_10: ndcg_sum / n_eval,
            mrr_at_10: mrr_sum / n_eval,
            recall_at_10: recall_sum / n_eval,
            cold_p50_ms: percentile_ms(&cold_lats, 0.50),
            cold_p95_ms: percentile_ms(&cold_lats, 0.95),
            cold_p99_ms: percentile_ms(&cold_lats, 0.99),
            warm_nvme_p50_ms: percentile_ms(&warm_lats, 0.50),
            warm_nvme_p95_ms: percentile_ms(&warm_lats, 0.95),
            warm_nvme_p99_ms: percentile_ms(&warm_lats, 0.99),
            hot_ram_p50_ms: percentile_ms(&hot_lats, 0.50),
            hot_ram_p95_ms: percentile_ms(&hot_lats, 0.95),
            hot_ram_p99_ms: percentile_ms(&hot_lats, 0.99),
            cold_avg_rtts: cold_rtts_sum as f64 / n_cold_f,
            warm_avg_rtts: warm_rtts_sum as f64 / n_cold_f,
            hot_avg_rtts: hot_rtts_sum as f64 / n_cold_f,
            bq_full_get_count: bq_full_gets,
            postings_full_get_count: pst_full_gets,
            bm25_postings_full_get_count: bm25_full_gets,
            bq_bytes_read: avg_bq,
            bq_pct_read: if bq_total_bytes > 0 {
                (avg_bq as f64 / bq_total_bytes as f64) * 100.0
            } else {
                0.0
            },
            postings_bytes_read: avg_pst,
            postings_pct_read: if postings_total_bytes > 0 {
                (avg_pst as f64 / postings_total_bytes as f64) * 100.0
            } else {
                0.0
            },
            bm25_postings_bytes_read: avg_bm25,
            bm25_postings_pct_read: if bm25_postings_total_bytes > 0 {
                (avg_bm25 as f64 / bm25_postings_total_bytes as f64) * 100.0
            } else {
                0.0
            },
            bm25_blocks_decoded: blocks_decoded_sum as f64 / n_cold_f,
            bm25_blocks_pruned: blocks_pruned_sum as f64 / n_cold_f,
            immutability_violations: store.immutability_violations(),
        });
    }

    // Also run the 768d real BGE-embedding ANN Recall@10 sweep vs exact brute-force Cosine top-10!
    let vector_ann_sweeps = run_vector_ann_sweeps(
        data_dir.path(),
        ns,
        &config.dataset_name,
        "cosine",
        corpus_docs_count,
        corpus_dim,
        ptr.cluster_count,
        index_build_ms,
        postings_total_bytes,
        bq_total_bytes,
        &ann_queries,
        &ann_gt,
        config.top_k,
        config.synthetic_rtt_ms,
        config.chunk_size,
        &config.ann_n_probe_sweep,
        &config.ann_bq_oversample_sweep,
        config.default_bq_oversample,
        config.ann_oversample_n_probe,
    )
    .await?;

    Ok(BeirHybridReport {
        config,
        corpus_docs: corpus_docs_count,
        total_queries_loaded: all_queries.len(),
        evaluated_qrel_queries: eval_queries.len(),
        vector_dim: corpus_dim,
        actual_clusters: ptr.cluster_count,
        index_build_ms,
        centroids_bytes,
        postings_total_bytes,
        bq_total_bytes,
        bm25_dict_bytes,
        bm25_postings_total_bytes,
        compression,
        retrieval_modes,
        vector_ann_sweeps,
    })
}

/// Writes `beir_fiqa_hybrid.json` and `beir_fiqa_hybrid.csv` into `output_dir`.
pub fn write_beir_hybrid_outputs(report: &BeirHybridReport, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("beir_fiqa_hybrid.json");
    let json_str = serde_json::to_string_pretty(report)
        .map_err(|e| FloeError::Storage(format!("serialize beir report json: {e}")))?;
    fs::write(json_path, json_str)?;

    let csv_path = output_dir.join("beir_fiqa_hybrid.csv");
    let mut csv = String::from(
        "dataset,mode,n_probe,bq_oversample,rrf_k,evaluated_queries,cold_latency_queries,\
ndcg_at_10,mrr_at_10,recall_at_10,cold_p50_ms,cold_p95_ms,cold_p99_ms,\
warm_nvme_p50_ms,warm_nvme_p95_ms,warm_nvme_p99_ms,hot_ram_p50_ms,hot_ram_p95_ms,hot_ram_p99_ms,\
cold_avg_rtts,warm_avg_rtts,hot_avg_rtts,\
bq_full_get_count,postings_full_get_count,bm25_postings_full_get_count,\
bq_bytes_read,bq_pct_read,postings_bytes_read,postings_pct_read,\
bm25_postings_bytes_read,bm25_postings_pct_read,bm25_blocks_decoded,bm25_blocks_pruned,\
immutability_violations\n",
    );
    for m in &report.retrieval_modes {
        csv.push_str(&format!(
            "{},{},{},{},{:.1},{},{},{:.6},{:.6},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{:.4},{},{:.4},{},{:.4},{:.2},{:.2},{}\n",
            m.dataset,
            m.mode,
            m.n_probe,
            m.bq_oversample,
            m.rrf_k,
            m.evaluated_queries,
            m.cold_latency_queries,
            m.ndcg_at_10,
            m.mrr_at_10,
            m.recall_at_10,
            m.cold_p50_ms,
            m.cold_p95_ms,
            m.cold_p99_ms,
            m.warm_nvme_p50_ms,
            m.warm_nvme_p95_ms,
            m.warm_nvme_p99_ms,
            m.hot_ram_p50_ms,
            m.hot_ram_p95_ms,
            m.hot_ram_p99_ms,
            m.cold_avg_rtts,
            m.warm_avg_rtts,
            m.hot_avg_rtts,
            m.bq_full_get_count,
            m.postings_full_get_count,
            m.bm25_postings_full_get_count,
            m.bq_bytes_read,
            m.bq_pct_read,
            m.postings_bytes_read,
            m.postings_pct_read,
            m.bm25_postings_bytes_read,
            m.bm25_postings_pct_read,
            m.bm25_blocks_decoded,
            m.bm25_blocks_pruned,
            m.immutability_violations,
        ));
    }
    fs::write(csv_path, csv)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ir_metrics_ndcg_mrr_and_recall_exact() {
        let mut qrel = HashMap::new();
        qrel.insert("d1".to_string(), 1.0);
        qrel.insert("d3".to_string(), 1.0);

        // Perfect ranking: d1 at rank 1, d3 at rank 2
        let perfect = vec!["d1".to_string(), "d3".to_string(), "d9".to_string()];
        assert!((compute_ndcg_at_k(&qrel, &perfect, 10) - 1.0).abs() < 1e-9);
        assert!((compute_mrr_at_k(&qrel, &perfect, 10) - 1.0).abs() < 1e-9);
        assert!((compute_qrel_recall_at_k(&qrel, &perfect, 10) - 1.0).abs() < 1e-9);

        // Relevant doc d3 at rank 2 only
        let partial = vec!["d9".to_string(), "d3".to_string(), "d8".to_string()];
        assert!((compute_mrr_at_k(&qrel, &partial, 10) - 0.5).abs() < 1e-9);
        assert!((compute_qrel_recall_at_k(&qrel, &partial, 10) - 0.5).abs() < 1e-9);
        let expected_ndcg = (1.0 / 3.0f64.log2()) / (1.0 + 1.0 / 3.0f64.log2());
        assert!((compute_ndcg_at_k(&qrel, &partial, 10) - expected_ndcg).abs() < 1e-9);
    }

    #[test]
    fn parse_beir_qrels_handles_crlf_and_header() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("qrels_test.tsv");
        fs::write(
            &path,
            "query-id\tcorpus-id\tscore\r\n8\t566392\t1\r\n8\t65404\t2\r\n8\t999\t0\r\n",
        )
        .expect("write tsv");
        let qrels = read_beir_qrels(&path).expect("parse qrels");
        assert_eq!(qrels.len(), 1);
        let q8 = qrels.get("8").expect("q8");
        assert_eq!(q8.len(), 2);
        assert_eq!(q8.get("566392"), Some(&1.0));
        assert_eq!(q8.get("65404"), Some(&2.0));
    }

    #[tokio::test]
    async fn mini_beir_hybrid_end_to_end() {
        let dir = tempdir().expect("tempdir");
        let out_dir = tempdir().expect("out_dir");

        let mut corpus_lines = String::new();
        for i in 0..40usize {
            let mut v = vec![0.0f32; 16];
            v[i % 16] = 1.0;
            let text = if i == 3 {
                "capital gains tax deduction dividend equity portfolio".to_string()
            } else {
                format!("general financial article number {i} market update")
            };
            corpus_lines.push_str(&format!(
                "{{\"id\":\"doc-{i}\",\"text\":\"{text}\",\"vector\":{}}}\n",
                serde_json::to_string(&v).unwrap()
            ));
        }
        fs::write(dir.path().join("corpus_embedded.jsonl"), corpus_lines).unwrap();

        let mut qv = vec![0.0f32; 16];
        qv[3] = 1.0;
        let query_line = format!(
            "{{\"id\":\"q1\",\"text\":\"capital gains dividend tax\",\"vector\":{}}}\n",
            serde_json::to_string(&qv).unwrap()
        );
        fs::write(dir.path().join("queries_embedded.jsonl"), query_line).unwrap();
        fs::write(
            dir.path().join("qrels_test.tsv"),
            "query-id\tcorpus-id\tscore\nq1\tdoc-3\t1\n",
        )
        .unwrap();

        let cfg = BeirHybridConfig {
            data_dir: dir.path().to_path_buf(),
            dataset_name: "mini_fiqa".to_string(),
            clusters: 4,
            max_iters: 4,
            default_n_probe: 4,
            vector_ir_n_probe_sweep: vec![4],
            ann_n_probe_sweep: vec![4],
            ann_bq_oversample_sweep: vec![8],
            ann_oversample_n_probe: 4,
            synthetic_rtt_ms: 0,
            cold_latency_queries: 1,
            ann_sweep_queries: 1,
            ..Default::default()
        };

        let report = run_beir_hybrid_benchmark(cfg).await.expect("run mini beir");
        assert_eq!(report.corpus_docs, 40);
        assert_eq!(report.evaluated_qrel_queries, 1);
        assert_eq!(report.retrieval_modes.len(), 4);
        assert!(report
            .retrieval_modes
            .iter()
            .any(|m| m.mode == "hybrid_weighted_rrf_np4"));
        for m in &report.retrieval_modes {
            assert!(
                m.ndcg_at_10 > 0.5,
                "mode {} low ndcg {}",
                m.mode,
                m.ndcg_at_10
            );
            assert_eq!(m.bq_full_get_count, 0);
            assert_eq!(m.postings_full_get_count, 0);
            assert_eq!(m.immutability_violations, 0);
        }
        write_beir_hybrid_outputs(&report, out_dir.path()).expect("write outputs");
        assert!(out_dir.path().join("beir_fiqa_hybrid.json").is_file());
        assert!(out_dir.path().join("beir_fiqa_hybrid.csv").is_file());
    }
}
