//! Real-cloud object-storage benchmark runner (Cloudflare R2 & AWS S3) for the Floe arXiv paper.
//!
//! Executes four end-to-end phases against live S3-compatible object storage:
//! - **Phase 0**: Connectivity & conditional CAS contract verification (`put_if_not_exists`,
//!   `put_if_match`, `get`, `get_range`, `delete`).
//! - **Phase 1**: Real-cloud conditional CAS & group-commit WAL throughput (1-node group commit
//!   and 4-node uncoordinated CAS contention verifying `0` lost writes and `0` immutability
//!   violations).
//! - **Phase 2**: Real-cloud TEXMEX SIFT-1M (`doc_count x 128d` L2, `K=2048`) cluster-sharded v2
//!   upload and Cold (`Strong`), Warm NVMe (`Eventual` & `Strong`), and Hot RAM (`Eventual` &
//!   `Strong`) sweeps across `n_probe = 16, 32, 64`.
//! - **Phase 3**: Real-cloud incremental SPFresh updates (2 rounds on a dedicated `100k x 128d`,
//!   `K=512` namespace) measuring real-cloud write amplification (`< 10%`), `0` global K-Means
//!   rebuilds, `0` full BQ/postings GETs, and post-update Recall@10.
//! - **Phase 4**: Guaranteed parallel cleanup of all temporary benchmark objects, even on error.
//!
//! Security invariant: cloud credentials are loaded exclusively from `--env-file` (default
//! `.env.bench`) or process environment variables and are NEVER printed, logged, or serialized.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use bytes::Bytes;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    index_file_key, index_prefix, AttrValue, ConsistencyLevel, DistanceMetric, DocId, Document,
    FloeError, IndexMeta, IndexPointer, Manifest, NamespaceSchema, QueryRequest, Result, WalSeq,
};
use floe_index_vec::{
    build_ivf_index_with_bq, build_sharded_ivf_index, IndexDocument, IvfBuildConfig, SpfreshConfig,
    StorageLayout, DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{
    GetResult, InstrumentedObjectStore, ObjectStore, PutResult, RemoteObjectStore, S3Config,
};
use floe_wal::{GroupCommitWalConfig, GroupCommitWalWriter, ManifestStore};
use futures::stream::{self, StreamExt, TryStreamExt};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::datasets::{self, compute_exact_ground_truth, DEFAULT_SIFT1M_DIR};
use crate::step1::{compute_recall_at_k, generate_unit_vector, percentile_ms};
use crate::step5::{measure_index_storage_sizes, KeyTrackingObjectStore};

const CLEANUP_CONCURRENCY: usize = 32;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Supported live cloud object-storage backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CloudBackend {
    R2,
    S3,
}

impl CloudBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            CloudBackend::R2 => "r2",
            CloudBackend::S3 => "s3",
        }
    }
}

/// Configuration for the real-cloud object-storage benchmark suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudBenchConfig {
    pub backend: CloudBackend,
    pub env_file: PathBuf,
    pub sift_dir: PathBuf,
    pub doc_count: usize,
    pub clusters: u32,
    pub queries: usize,
    pub cold_repeats: usize,
    pub cas_writers: usize,
    pub cas_total_ops: usize,
    pub spfresh_docs: usize,
    pub spfresh_clusters: u32,
    pub spfresh_rounds: usize,
    pub synthetic_rtt_ms: u64,
    pub n_probe_sweep: Vec<usize>,
    pub bq_oversample: usize,
    pub upload_concurrency: usize,
    pub chunk_size: u64,
    pub top_k: usize,
    pub seed: u64,
    pub cleanup: bool,
}

impl Default for CloudBenchConfig {
    fn default() -> Self {
        Self {
            backend: CloudBackend::R2,
            env_file: PathBuf::from(".env.bench"),
            sift_dir: PathBuf::from(DEFAULT_SIFT1M_DIR),
            doc_count: 500_000,
            clusters: 2048,
            queries: 100,
            cold_repeats: 3,
            cas_writers: 16,
            cas_total_ops: 640,
            spfresh_docs: 100_000,
            spfresh_clusters: 512,
            spfresh_rounds: 2,
            synthetic_rtt_ms: 40,
            n_probe_sweep: vec![16, 32, 64],
            bq_oversample: 12,
            upload_concurrency: 32,
            chunk_size: 256 * 1024,
            top_k: 10,
            seed: 2026120701,
            cleanup: true,
        }
    }
}

/// Summary statistics for one object-store operation class (milliseconds).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpLatencySummary {
    pub op: String,
    pub count: usize,
    pub mean_ms: f64,
    pub std_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub p999_ms: f64,
    pub max_ms: f64,
}

/// Computes summary statistics (mean, sample std, p50, p95, p99, p99.9, max) for a slice of ms samples.
pub fn summarize_latencies(op: &str, samples: &[f64]) -> OpLatencySummary {
    if samples.is_empty() {
        return OpLatencySummary {
            op: op.to_string(),
            count: 0,
            mean_ms: 0.0,
            std_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            p999_ms: 0.0,
            max_ms: 0.0,
        };
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let mean = sorted.iter().sum::<f64>() / n;
    let var = if sorted.len() > 1 {
        sorted.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    OpLatencySummary {
        op: op.to_string(),
        count: sorted.len(),
        mean_ms: mean,
        std_ms: var.sqrt(),
        p50_ms: percentile_ms(&sorted, 0.50),
        p95_ms: percentile_ms(&sorted, 0.95),
        p99_ms: percentile_ms(&sorted, 0.99),
        p999_ms: percentile_ms(&sorted, 0.999),
        max_ms: *sorted.last().unwrap_or(&0.0),
    }
}

#[derive(Debug, Default)]
struct OpLatencyBuckets {
    get: Vec<f64>,
    get_range: Vec<f64>,
    put: Vec<f64>,
    put_if_not_exists: Vec<f64>,
    put_if_match: Vec<f64>,
    delete: Vec<f64>,
    list_prefix: Vec<f64>,
}

impl OpLatencyBuckets {
    fn clear(&mut self) {
        self.get.clear();
        self.get_range.clear();
        self.put.clear();
        self.put_if_not_exists.clear();
        self.put_if_match.clear();
        self.delete.clear();
        self.list_prefix.clear();
    }

    fn summaries(&self) -> Vec<OpLatencySummary> {
        vec![
            summarize_latencies("get", &self.get),
            summarize_latencies("get_range", &self.get_range),
            summarize_latencies("put", &self.put),
            summarize_latencies("put_if_not_exists", &self.put_if_not_exists),
            summarize_latencies("put_if_match", &self.put_if_match),
            summarize_latencies("delete", &self.delete),
            summarize_latencies("list_prefix", &self.list_prefix),
        ]
    }
}

/// Transparent [`ObjectStore`] wrapper that records exact wall-clock milliseconds for every call
/// grouped by operation class (`get`, `get_range`, `put`, `put_if_not_exists`, `put_if_match`,
/// `delete`, `list_prefix`).
#[derive(Debug)]
pub struct LatencyMeasuringObjectStore<S: ObjectStore> {
    inner: S,
    overall: Mutex<OpLatencyBuckets>,
    phase: Mutex<OpLatencyBuckets>,
}

impl<S: ObjectStore> LatencyMeasuringObjectStore<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            overall: Mutex::new(OpLatencyBuckets::default()),
            phase: Mutex::new(OpLatencyBuckets::default()),
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn reset_phase_latencies(&self) {
        let mut guard = self.phase.lock().unwrap_or_else(|p| p.into_inner());
        guard.clear();
    }

    pub fn phase_summaries(&self) -> Vec<OpLatencySummary> {
        let guard = self.phase.lock().unwrap_or_else(|p| p.into_inner());
        guard.summaries()
    }

    pub fn overall_summaries(&self) -> Vec<OpLatencySummary> {
        let guard = self.overall.lock().unwrap_or_else(|p| p.into_inner());
        guard.summaries()
    }

    fn record(&self, op: &str, ms: f64) {
        for lock in [&self.overall, &self.phase] {
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            match op {
                "get" => guard.get.push(ms),
                "get_range" => guard.get_range.push(ms),
                "put" => guard.put.push(ms),
                "put_if_not_exists" => guard.put_if_not_exists.push(ms),
                "put_if_match" => guard.put_if_match.push(ms),
                "delete" => guard.delete.push(ms),
                "list_prefix" => guard.list_prefix.push(ms),
                _ => {}
            }
        }
    }
}

#[async_trait]
impl<S: ObjectStore> ObjectStore for LatencyMeasuringObjectStore<S> {
    async fn get(&self, key: &str) -> Result<GetResult> {
        let t0 = Instant::now();
        let res = self.inner.get(key).await;
        self.record("get", t0.elapsed().as_secs_f64() * 1000.0);
        res
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        let t0 = Instant::now();
        let res = self.inner.get_range(key, range).await;
        self.record("get_range", t0.elapsed().as_secs_f64() * 1000.0);
        res
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let t0 = Instant::now();
        let res = self.inner.put(key, bytes).await;
        self.record("put", t0.elapsed().as_secs_f64() * 1000.0);
        res
    }

    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let t0 = Instant::now();
        let res = self.inner.put_if_not_exists(key, bytes).await;
        self.record("put_if_not_exists", t0.elapsed().as_secs_f64() * 1000.0);
        res
    }

    async fn put_if_match(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: &str,
    ) -> Result<PutResult> {
        let t0 = Instant::now();
        let res = self.inner.put_if_match(key, bytes, expected_etag).await;
        self.record("put_if_match", t0.elapsed().as_secs_f64() * 1000.0);
        res
    }

    async fn delete(&self, key: &str) -> Result<()> {
        let t0 = Instant::now();
        let res = self.inner.delete(key).await;
        self.record("delete", t0.elapsed().as_secs_f64() * 1000.0);
        res
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let t0 = Instant::now();
        let res = self.inner.list_prefix(prefix).await;
        self.record("list_prefix", t0.elapsed().as_secs_f64() * 1000.0);
        res
    }
}

/// Pure-Rust `.env` parser supporting comments (`#`), blank lines, optional `export ` prefix,
/// and optional single or double quotes around values.
pub fn parse_env_contents(contents: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for raw_line in contents.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let line = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = raw_val.trim();
        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val = &val[1..val.len() - 1];
        } else if let Some(comment_idx) = val.find(" #") {
            val = val[..comment_idx].trim();
        }
        map.insert(key.to_string(), val.to_string());
    }
    map
}

fn lookup_env_var(file_vars: &HashMap<String, String>, key: &str) -> Option<String> {
    if let Some(v) = file_vars.get(key) {
        if !v.trim().is_empty() {
            return Some(v.trim().to_string());
        }
    }
    if let Ok(v) = std::env::var(key) {
        if !v.trim().is_empty() {
            return Some(v.trim().to_string());
        }
    }
    None
}

/// Loads [`S3Config`] for the selected [`CloudBackend`] from `env_file` (fallback: process env).
///
/// Never exposes secret values in error messages — missing variables are reported strictly by name.
pub fn load_s3_config_from_env(backend: CloudBackend, env_file: &Path) -> Result<S3Config> {
    let file_vars = if env_file.exists() {
        let contents = fs::read_to_string(env_file)?;
        parse_env_contents(&contents)
    } else {
        HashMap::new()
    };

    match backend {
        CloudBackend::R2 => {
            let bucket = lookup_env_var(&file_vars, "FLOE_R2_BUCKET");
            let endpoint = lookup_env_var(&file_vars, "FLOE_R2_ENDPOINT");
            let region =
                lookup_env_var(&file_vars, "FLOE_R2_REGION").or_else(|| Some("auto".to_string()));
            let access_key = lookup_env_var(&file_vars, "FLOE_R2_ACCESS_KEY_ID");
            let secret_key = lookup_env_var(&file_vars, "FLOE_R2_SECRET_ACCESS_KEY");

            let mut missing = Vec::new();
            if bucket.is_none() {
                missing.push("FLOE_R2_BUCKET");
            }
            if endpoint.is_none() {
                missing.push("FLOE_R2_ENDPOINT");
            }
            if access_key.is_none() {
                missing.push("FLOE_R2_ACCESS_KEY_ID");
            }
            if secret_key.is_none() {
                missing.push("FLOE_R2_SECRET_ACCESS_KEY");
            }
            if !missing.is_empty() {
                return Err(FloeError::InvalidQuery(format!(
                    "missing required R2 credentials in {} or process env: {}",
                    env_file.display(),
                    missing.join(", ")
                )));
            }

            let allow_http = endpoint
                .as_deref()
                .is_some_and(|e| e.starts_with("http://"));
            Ok(S3Config {
                bucket: bucket.expect("validated bucket"),
                endpoint,
                region,
                access_key_id: access_key,
                secret_access_key: secret_key,
                allow_http,
            })
        }
        CloudBackend::S3 => {
            let bucket = lookup_env_var(&file_vars, "FLOE_S3_BUCKET");
            let endpoint = lookup_env_var(&file_vars, "FLOE_S3_ENDPOINT");
            let region = lookup_env_var(&file_vars, "FLOE_S3_REGION")
                .or_else(|| Some("us-east-1".to_string()));
            let access_key = lookup_env_var(&file_vars, "FLOE_S3_ACCESS_KEY_ID");
            let secret_key = lookup_env_var(&file_vars, "FLOE_S3_SECRET_ACCESS_KEY");

            let mut missing = Vec::new();
            if bucket.is_none() {
                missing.push("FLOE_S3_BUCKET");
            }
            if access_key.is_none() {
                missing.push("FLOE_S3_ACCESS_KEY_ID");
            }
            if secret_key.is_none() {
                missing.push("FLOE_S3_SECRET_ACCESS_KEY");
            }
            if !missing.is_empty() {
                return Err(FloeError::InvalidQuery(format!(
                    "missing required S3 credentials in {} or process env: {}",
                    env_file.display(),
                    missing.join(", ")
                )));
            }

            let allow_http = endpoint
                .as_deref()
                .is_some_and(|e| e.starts_with("http://"));
            Ok(S3Config {
                bucket: bucket.expect("validated bucket"),
                endpoint,
                region,
                access_key_id: access_key,
                secret_access_key: secret_key,
                allow_http,
            })
        }
    }
}

/// Phase 0 connectivity & conditional CAS contract verification report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectivityReport {
    pub put_if_not_exists_ok: bool,
    pub put_if_not_exists_ms: f64,
    pub duplicate_rejected_ok: bool,
    pub duplicate_rejected_ms: f64,
    pub get_ok: bool,
    pub get_ms: f64,
    pub get_range_ok: bool,
    pub get_range_ms: f64,
    pub put_if_match_ok: bool,
    pub put_if_match_ms: f64,
    pub stale_etag_rejected_ok: bool,
    pub stale_etag_rejected_ms: f64,
    pub delete_ok: bool,
    pub delete_ms: f64,
    pub all_passed: bool,
}

/// Phase 1 conditional CAS & group-commit WAL result on live cloud storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudCasResult {
    pub scenario: String,
    pub writers: usize,
    pub engine_nodes: usize,
    pub coalesce_window_ms: u64,
    pub total_ops: usize,
    pub upserts: usize,
    pub overwrites: usize,
    pub deletes: usize,
    pub elapsed_ms: f64,
    pub ops_per_sec: f64,
    pub wal_segments_written: usize,
    pub group_commit_amp_ratio: f64,
    pub cas_put_count: u64,
    pub cas_conflict_count: u64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub expected_live_docs: usize,
    pub final_live_docs: usize,
    pub final_generation: u64,
    pub lost_writes: usize,
    pub immutability_violations: u64,
}

/// Phase 2 index build and upload statistics on live cloud storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudUploadSummary {
    pub doc_count: usize,
    pub vector_dim: usize,
    pub clusters: u32,
    pub index_build_local_ms: f64,
    pub upload_elapsed_ms: f64,
    pub upload_objects_count: usize,
    pub upload_total_bytes: u64,
    pub upload_throughput_mb_s: f64,
    pub centroids_bytes: u64,
    pub postings_total_bytes: u64,
    pub bq_total_bytes: u64,
}

/// One `n_probe` sweep point on live cloud object storage (Phase 2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudSweepPoint {
    pub backend: String,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub clusters: u32,
    pub queries: usize,
    pub cold_repeats: usize,
    pub n_probe: usize,
    pub bq_oversample: usize,
    pub recall_at_10: f64,
    pub cold_p50_ms: f64,
    pub cold_p95_ms: f64,
    pub cold_p99_ms: f64,
    pub cold_mean_ms: f64,
    pub cold_std_ms: f64,
    pub cold_repeat_p50s_ms: Vec<f64>,
    pub warm_nvme_eventual_p50_ms: f64,
    pub warm_nvme_eventual_p95_ms: f64,
    pub warm_nvme_eventual_p99_ms: f64,
    pub warm_nvme_strong_p50_ms: f64,
    pub warm_nvme_strong_p95_ms: f64,
    pub warm_nvme_strong_p99_ms: f64,
    pub hot_ram_eventual_p50_ms: f64,
    pub hot_ram_eventual_p95_ms: f64,
    pub hot_ram_eventual_p99_ms: f64,
    pub hot_ram_strong_p50_ms: f64,
    pub hot_ram_strong_p95_ms: f64,
    pub hot_ram_strong_p99_ms: f64,
    pub cold_avg_rtts: f64,
    pub warm_nvme_eventual_avg_rtts: f64,
    pub warm_nvme_strong_avg_rtts: f64,
    pub hot_ram_eventual_avg_rtts: f64,
    pub hot_ram_strong_avg_rtts: f64,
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

/// Phase 3 real-cloud incremental SPFresh update result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudSpfreshReport {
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
    pub incremental_elapsed_ms: f64,
    pub post_update_recall_at_10: f64,
    pub bq_full_get_count: u64,
    pub postings_full_get_count: u64,
    pub immutability_violations: u64,
}

/// Phase 4 guaranteed cleanup telemetry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudCleanupReport {
    pub enabled: bool,
    pub prefixes_cleaned: Vec<String>,
    pub deleted_objects: usize,
    pub cleanup_elapsed_ms: f64,
    pub remaining_objects: usize,
}

/// Complete real-cloud benchmark report (never contains secrets, endpoints, or bucket names).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudBenchReport {
    pub backend: String,
    pub region: String,
    pub run_id: String,
    pub synthetic_rtt_reference_ms: u64,
    pub config: CloudBenchConfig,
    pub connectivity: ConnectivityReport,
    pub cas_results: Vec<CloudCasResult>,
    pub sift_upload: CloudUploadSummary,
    pub sift_sweeps: Vec<CloudSweepPoint>,
    pub spfresh: CloudSpfreshReport,
    pub op_latencies_query_phase: Vec<OpLatencySummary>,
    pub op_latencies_overall: Vec<OpLatencySummary>,
    pub cleanup: CloudCleanupReport,
}

type CloudStackStore =
    InstrumentedObjectStore<KeyTrackingObjectStore<LatencyMeasuringObjectStore<RemoteObjectStore>>>;

fn stratified_indices(total: usize, count: usize) -> Vec<usize> {
    if total == 0 || count == 0 {
        return Vec::new();
    }
    let n = count.min(total);
    (0..n).map(|i| (i * total) / n).collect()
}

struct SiftStratifiedData {
    doc_ids: Vec<DocId>,
    base_vectors: Vec<Vec<f32>>,
    queries: Vec<Vec<f32>>,
    ground_truth: Vec<Vec<DocId>>,
}

struct Phase2Output {
    upload: CloudUploadSummary,
    sweeps: Vec<CloudSweepPoint>,
    query_phase_latencies: Vec<OpLatencySummary>,
}

struct CloudPhasesOutput {
    connectivity: ConnectivityReport,
    cas_results: Vec<CloudCasResult>,
    sift_upload: CloudUploadSummary,
    sift_sweeps: Vec<CloudSweepPoint>,
    query_phase_latencies: Vec<OpLatencySummary>,
    spfresh: CloudSpfreshReport,
}

/// Loads SIFT-1M vectors and stratified queries + exact ground truth for `doc_count`.
fn load_sift_stratified(
    sift_dir: &Path,
    doc_count: usize,
    num_queries: usize,
    top_k: usize,
) -> Result<SiftStratifiedData> {
    let paths = datasets::fetch_sift1m(sift_dir)?;
    let (base_dim, base_vectors) = datasets::read_fvecs(&paths.base_fvecs, Some(doc_count))?;
    let (q_dim, all_queries) = datasets::read_fvecs(&paths.query_fvecs, None)?;
    if base_dim != q_dim {
        return Err(FloeError::CorruptData {
            key: paths.query_fvecs.display().to_string(),
            reason: format!("query dim {q_dim} != base dim {base_dim}"),
        });
    }

    let indices = stratified_indices(all_queries.len(), num_queries);
    let queries: Vec<Vec<f32>> = indices.iter().map(|&i| all_queries[i].clone()).collect();
    let doc_ids: Vec<DocId> = (0..base_vectors.len())
        .map(datasets::texmex_doc_id)
        .collect();

    let base_file_len = fs::metadata(&paths.base_fvecs)?.len();
    let record_bytes = (base_dim as u64).saturating_mul(4).saturating_add(4);
    let loaded_full_base = record_bytes > 0
        && (base_vectors.len() as u64).saturating_mul(record_bytes) == base_file_len;

    let ground_truth = if loaded_full_base {
        let (gt_k, all_gt) = datasets::read_ivecs(&paths.gt_ivecs, None)?;
        if gt_k >= top_k && all_gt.len() >= all_queries.len() {
            indices
                .iter()
                .map(|&qi| {
                    all_gt[qi]
                        .iter()
                        .take(top_k)
                        .map(|&id| datasets::texmex_doc_id(id as usize))
                        .collect()
                })
                .collect()
        } else {
            compute_exact_ground_truth(&doc_ids, &base_vectors, &queries, DistanceMetric::L2, top_k)
        }
    } else {
        compute_exact_ground_truth(&doc_ids, &base_vectors, &queries, DistanceMetric::L2, top_k)
    };

    Ok(SiftStratifiedData {
        doc_ids,
        base_vectors,
        queries,
        ground_truth,
    })
}

/// Phase 0: verify live cloud conditional CAS and range-read semantics.
async fn run_phase0_connectivity<S: ObjectStore>(
    store: &Arc<S>,
    probe_key: &str,
) -> Result<ConnectivityReport> {
    let payload_v1 = Bytes::from_static(b"floe-cloud-probe-v1");
    let payload_dup = Bytes::from_static(b"floe-cloud-probe-dup");
    let payload_v2 = Bytes::from_static(b"floe-cloud-probe-v2");
    let payload_stale = Bytes::from_static(b"floe-cloud-probe-stale");

    // 1. put_if_not_exists (fresh key -> Ok)
    let t0 = Instant::now();
    let put1 = store
        .put_if_not_exists(probe_key, payload_v1.clone())
        .await?;
    let put_if_not_exists_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let put_if_not_exists_ok = true;

    // 2. duplicate put_if_not_exists -> must return PreconditionFailed
    let t1 = Instant::now();
    let dup_res = store.put_if_not_exists(probe_key, payload_dup).await;
    let duplicate_rejected_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let duplicate_rejected_ok = matches!(dup_res, Err(FloeError::PreconditionFailed { .. }));
    if !duplicate_rejected_ok {
        return Err(FloeError::Storage(format!(
            "Phase 0 failed: duplicate put_if_not_exists did not return PreconditionFailed: {dup_res:?}"
        )));
    }

    // 3. get -> verify exact bytes & ETag
    let t2 = Instant::now();
    let got = store.get(probe_key).await?;
    let get_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let get_ok = got.bytes == payload_v1 && !got.etag.is_empty();
    let active_etag = if !put1.etag.is_empty() {
        put1.etag.clone()
    } else {
        got.etag.clone()
    };
    if !get_ok {
        return Err(FloeError::Storage(
            "Phase 0 failed: get returned unexpected payload or empty ETag".to_string(),
        ));
    }

    // 4. get_range -> verify exact byte slice `b"cloud"` (bytes 5..10 of "floe-cloud-probe-v1")
    let t3 = Instant::now();
    let range_bytes = store.get_range(probe_key, 5..10).await?;
    let get_range_ms = t3.elapsed().as_secs_f64() * 1000.0;
    let get_range_ok = range_bytes == Bytes::from_static(b"cloud");
    if !get_range_ok {
        return Err(FloeError::Storage(format!(
            "Phase 0 failed: get_range(5..10) returned {} bytes instead of 'cloud'",
            range_bytes.len()
        )));
    }

    // 5. put_if_match with valid ETag -> Ok
    let t4 = Instant::now();
    let _put2 = store
        .put_if_match(probe_key, payload_v2, &active_etag)
        .await?;
    let put_if_match_ms = t4.elapsed().as_secs_f64() * 1000.0;
    let put_if_match_ok = true;

    // 6. put_if_match with stale ETag -> PreconditionFailed
    let t5 = Instant::now();
    let stale_res = store
        .put_if_match(probe_key, payload_stale, &active_etag)
        .await;
    let stale_etag_rejected_ms = t5.elapsed().as_secs_f64() * 1000.0;
    let stale_etag_rejected_ok = matches!(stale_res, Err(FloeError::PreconditionFailed { .. }));
    if !stale_etag_rejected_ok {
        return Err(FloeError::Storage(format!(
            "Phase 0 failed: stale put_if_match did not return PreconditionFailed: {stale_res:?}"
        )));
    }

    // 7. delete -> Ok
    let t6 = Instant::now();
    store.delete(probe_key).await?;
    let delete_ms = t6.elapsed().as_secs_f64() * 1000.0;
    let delete_ok = true;

    let all_passed = put_if_not_exists_ok
        && duplicate_rejected_ok
        && get_ok
        && get_range_ok
        && put_if_match_ok
        && stale_etag_rejected_ok
        && delete_ok;

    Ok(ConnectivityReport {
        put_if_not_exists_ok,
        put_if_not_exists_ms,
        duplicate_rejected_ok,
        duplicate_rejected_ms,
        get_ok,
        get_ms,
        get_range_ok,
        get_range_ms,
        put_if_match_ok,
        put_if_match_ms,
        stale_etag_rejected_ok,
        stale_etag_rejected_ms,
        delete_ok,
        delete_ms,
        all_passed,
    })
}

/// Runs one live-cloud conditional CAS & group-commit WAL write benchmark scenario.
#[allow(clippy::too_many_arguments)]
async fn run_cloud_cas_scenario(
    store: &Arc<CloudStackStore>,
    ns: &str,
    scenario: &str,
    writers: usize,
    engine_nodes: usize,
    total_write_ops: usize,
    coalesce_window: Duration,
    seed: u64,
) -> Result<CloudCasResult> {
    let dim = 128usize;
    let wal_cfg = GroupCommitWalConfig {
        coalesce_window,
        max_cas_retries: 256,
        base_backoff: Duration::from_millis(10),
        max_backoff: Duration::from_millis(250),
        ..Default::default()
    };

    let mut engines = Vec::with_capacity(engine_nodes);
    for _ in 0..engine_nodes {
        let writer = GroupCommitWalWriter::new(Arc::clone(store), wal_cfg.clone());
        engines.push(FloeQueryEngine::with_wal_writer(Arc::clone(store), writer));
    }

    engines[0]
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await?;

    store.reset_metrics();
    let base_ops = total_write_ops / writers.max(1);
    let rem_ops = total_write_ops % writers.max(1);

    let start = Instant::now();
    let mut handles = Vec::with_capacity(writers);
    for writer_id in 0..writers {
        let engine = engines[writer_id % engine_nodes].clone();
        let ns_owned = ns.to_string();
        let n_ops = base_ops + usize::from(writer_id < rem_ops);
        let w_seed = seed ^ ((writer_id as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        handles.push(tokio::spawn(async move {
            let mut rng = ChaCha8Rng::seed_from_u64(w_seed);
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
                            &ns_owned,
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
                            &ns_owned,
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
                    let seq = engine.delete(&ns_owned, vec![id]).await?;
                    deletes += 1;
                    seq
                };
                latencies_ms.push(op_start.elapsed().as_secs_f64() * 1000.0);
            }

            Ok::<_, FloeError>((latencies_ms, upserts, overwrites, deletes, live_local))
        }));
    }

    let mut all_latencies = Vec::with_capacity(total_write_ops);
    let mut total_upserts = 0usize;
    let mut total_overwrites = 0usize;
    let mut total_deletes = 0usize;
    let mut expected_live: HashSet<DocId> = HashSet::new();

    for h in handles {
        let (lats, u, o, d, live) = h
            .await
            .map_err(|e| FloeError::Storage(format!("cloud CAS writer task panic: {e}")))??;
        all_latencies.extend(lats);
        total_upserts += u;
        total_overwrites += o;
        total_deletes += d;
        for id in live {
            expected_live.insert(id);
        }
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
            top_k: total_write_ops + 16,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await?;

    let actual_live: HashSet<DocId> = final_resp.hits.iter().map(|h| h.id.clone()).collect();
    let lost_writes = expected_live.symmetric_difference(&actual_live).count();

    all_latencies.sort_by(f64::total_cmp);
    let wal_segments_written = manifest.wal_files.len();
    let total_ops = total_upserts + total_overwrites + total_deletes;
    let ops_per_sec = if elapsed_ms > 0.0 {
        total_ops as f64 / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let group_commit_amp_ratio = if wal_segments_written > 0 {
        total_ops as f64 / wal_segments_written as f64
    } else {
        0.0
    };

    Ok(CloudCasResult {
        scenario: scenario.to_string(),
        writers,
        engine_nodes,
        coalesce_window_ms: coalesce_window.as_millis() as u64,
        total_ops,
        upserts: total_upserts,
        overwrites: total_overwrites,
        deletes: total_deletes,
        elapsed_ms,
        ops_per_sec,
        wal_segments_written,
        group_commit_amp_ratio,
        cas_put_count: snap.cas_put_count,
        cas_conflict_count: snap.cas_conflict_count,
        p50_ms: percentile_ms(&all_latencies, 0.50),
        p95_ms: percentile_ms(&all_latencies, 0.95),
        p99_ms: percentile_ms(&all_latencies, 0.99),
        expected_live_docs: expected_live.len(),
        final_live_docs: actual_live.len(),
        final_generation: manifest.generation,
        lost_writes,
        immutability_violations: store.immutability_violations(),
    })
}

/// Builds a sharded v2 IVF+BQ index locally and uploads all objects to the live cloud store
/// with bounded concurrency.
#[allow(clippy::too_many_arguments)]
async fn build_and_upload_sharded_cloud_index(
    store: &Arc<CloudStackStore>,
    ns: &str,
    index_id: &str,
    doc_ids: &[DocId],
    vectors: &[Vec<f32>],
    dim: usize,
    metric: DistanceMetric,
    cluster_count: u32,
    max_iters: usize,
    seed: u64,
    upload_concurrency: usize,
) -> Result<(IndexPointer, CloudUploadSummary)> {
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

    let build_t0 = Instant::now();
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
    let index_build_local_ms = build_t0.elapsed().as_secs_f64() * 1000.0;

    let centroids_bytes_len = built.centroids_bytes.len() as u64;
    let mut upload_total_bytes = centroids_bytes_len;
    let mut upload_objects_count = 1usize; // centroids.bin
    for obj in &built.objects_to_upload {
        upload_total_bytes += obj.bytes.len() as u64;
        upload_objects_count += 1;
    }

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
    upload_total_bytes += meta_bytes.len() as u64;
    upload_objects_count += 1; // index_meta.json

    let upload_t0 = Instant::now();
    store
        .put_if_not_exists(
            &index_file_key(&prefix, "centroids.bin"),
            built.centroids_bytes,
        )
        .await?;

    let concurrency = upload_concurrency.max(1);
    let store_ref = Arc::clone(store);
    stream::iter(built.objects_to_upload.into_iter().map(Ok))
        .try_for_each_concurrent(concurrency, |obj| {
            let s = Arc::clone(&store_ref);
            async move {
                s.put_if_not_exists(&obj.key, obj.bytes).await?;
                Ok::<(), FloeError>(())
            }
        })
        .await?;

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
    upload_objects_count += 1; // manifest.json

    let upload_elapsed_ms = upload_t0.elapsed().as_secs_f64() * 1000.0;
    let upload_throughput_mb_s = if upload_elapsed_ms > 0.0 {
        (upload_total_bytes as f64 / (1024.0 * 1024.0)) / (upload_elapsed_ms / 1000.0)
    } else {
        0.0
    };

    let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;

    let summary = CloudUploadSummary {
        doc_count: doc_ids.len(),
        vector_dim: dim,
        clusters: built.cluster_count,
        index_build_local_ms,
        upload_elapsed_ms,
        upload_objects_count,
        upload_total_bytes,
        upload_throughput_mb_s,
        centroids_bytes: sizes.centroids_bytes,
        postings_total_bytes: sizes.postings_total_bytes,
        bq_total_bytes: sizes.bq_total_bytes,
    };
    Ok((ptr, summary))
}

/// Phase 2: SIFT-1M sharded v2 upload & real-cloud Cold / Warm NVMe / Hot RAM sweeps.
#[allow(clippy::too_many_arguments)]
async fn run_phase2_sift_sweeps(
    store: &Arc<CloudStackStore>,
    ns: &str,
    index_id: &str,
    doc_ids: &[DocId],
    base_vectors: &[Vec<f32>],
    queries: &[Vec<f32>],
    ground_truth: &[Vec<DocId>],
    config: &CloudBenchConfig,
) -> Result<Phase2Output> {
    let dim = base_vectors.first().map(Vec::len).unwrap_or(128);
    let (ptr, upload_summary) = build_and_upload_sharded_cloud_index(
        store,
        ns,
        index_id,
        doc_ids,
        base_vectors,
        dim,
        DistanceMetric::L2,
        config.clusters,
        10,
        config.seed ^ 0x51F7_0001,
        config.upload_concurrency,
    )
    .await?;

    let nvme_dir = tempdir()?;
    let cache = Arc::new(TieredCacheObjectStore::new(
        Arc::clone(store),
        TieredCacheConfig {
            ram_capacity_bytes: 1024 * 1024 * 1024,
            nvme_capacity_bytes: 4 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size: config.chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();

    let engine = FloeQueryEngine::with_cache(Arc::clone(store), Arc::clone(&cache_dyn))
        .with_bq_oversample(config.bq_oversample)
        .with_full_bq_prefetch_threshold_bytes(0);

    // Reset phase-level latency buckets to isolate live query-path object-store RTTs!
    store.inner().inner().reset_phase_latencies();

    let q_count = queries.len().max(1);
    let cold_repeats = config.cold_repeats.max(1);
    let mut points = Vec::with_capacity(config.n_probe_sweep.len());

    for &raw_np in &config.n_probe_sweep {
        let n_probe = raw_np.min(ptr.cluster_count as usize).max(1);

        // 1. Cold (Strong) across `cold_repeats` repeats
        let mut cold_all_lats = Vec::with_capacity(q_count * cold_repeats);
        let mut cold_repeat_p50s = Vec::with_capacity(cold_repeats);
        let mut recall_sum = 0.0f64;
        let mut cold_rtts_sum = 0u64;
        let mut bq_full_gets = 0u64;
        let mut pst_full_gets = 0u64;
        let mut bq_bytes_sum = 0u64;
        let mut pst_bytes_sum = 0u64;

        for _rep in 0..cold_repeats {
            let mut rep_lats = Vec::with_capacity(q_count);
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
                rep_lats.push(resp.stats.elapsed_ms);
                cold_all_lats.push(resp.stats.elapsed_ms);

                let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                recall_sum += compute_recall_at_k(&ground_truth[q_idx], &actual_ids, config.top_k);
            }
            rep_lats.sort_by(f64::total_cmp);
            cold_repeat_p50s.push(percentile_ms(&rep_lats, 0.50));
        }

        // Prime NVMe + eventual manifest cache once across all queries
        for qv in queries {
            let _ = engine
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
        }

        // 2a. Warm NVMe (Eventual)
        let mut warm_ev_lats = Vec::with_capacity(q_count);
        let mut warm_ev_rtts_sum = 0u64;
        for qv in queries {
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
            warm_ev_rtts_sum += resp.stats.obj_store_rtts;
            warm_ev_lats.push(resp.stats.elapsed_ms);
        }

        // 2b. Warm NVMe (Strong — pays 1 real cloud manifest GET per query, data from NVMe)
        let mut warm_st_lats = Vec::with_capacity(q_count);
        let mut warm_st_rtts_sum = 0u64;
        for qv in queries {
            cache.evict_ram().await;
            engine.clear_manifest_cache();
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
            warm_st_rtts_sum += resp.stats.obj_store_rtts;
            warm_st_lats.push(resp.stats.elapsed_ms);
        }

        // Prime RAM once
        for qv in queries {
            let _ = engine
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
        }

        // 3a. Hot RAM (Eventual)
        let mut hot_ev_lats = Vec::with_capacity(q_count);
        let mut hot_ev_rtts_sum = 0u64;
        for qv in queries {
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
            hot_ev_rtts_sum += resp.stats.obj_store_rtts;
            hot_ev_lats.push(resp.stats.elapsed_ms);
        }

        // 3b. Hot RAM (Strong — pays 1 real cloud manifest GET, vector chunks in RAM)
        let mut hot_st_lats = Vec::with_capacity(q_count);
        let mut hot_st_rtts_sum = 0u64;
        for qv in queries {
            engine.clear_manifest_cache();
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
            hot_st_rtts_sum += resp.stats.obj_store_rtts;
            hot_st_lats.push(resp.stats.elapsed_ms);
        }

        let cold_summary = summarize_latencies("cold", &cold_all_lats);
        warm_ev_lats.sort_by(f64::total_cmp);
        warm_st_lats.sort_by(f64::total_cmp);
        hot_ev_lats.sort_by(f64::total_cmp);
        hot_st_lats.sort_by(f64::total_cmp);

        let total_cold_evals = (q_count * cold_repeats) as u64;
        let qn = q_count as f64;
        let avg_bq_bytes = bq_bytes_sum / total_cold_evals.max(1);
        let avg_pst_bytes = pst_bytes_sum / total_cold_evals.max(1);
        let bq_pct_read = if upload_summary.bq_total_bytes > 0 {
            (avg_bq_bytes as f64 / upload_summary.bq_total_bytes as f64) * 100.0
        } else {
            0.0
        };
        let postings_pct_read = if upload_summary.postings_total_bytes > 0 {
            (avg_pst_bytes as f64 / upload_summary.postings_total_bytes as f64) * 100.0
        } else {
            0.0
        };

        points.push(CloudSweepPoint {
            backend: config.backend.as_str().to_string(),
            doc_count: doc_ids.len(),
            vector_dim: dim,
            clusters: ptr.cluster_count,
            queries: queries.len(),
            cold_repeats,
            n_probe,
            bq_oversample: config.bq_oversample,
            recall_at_10: recall_sum / (total_cold_evals.max(1) as f64),
            cold_p50_ms: cold_summary.p50_ms,
            cold_p95_ms: cold_summary.p95_ms,
            cold_p99_ms: cold_summary.p99_ms,
            cold_mean_ms: cold_summary.mean_ms,
            cold_std_ms: cold_summary.std_ms,
            cold_repeat_p50s_ms: cold_repeat_p50s,
            warm_nvme_eventual_p50_ms: percentile_ms(&warm_ev_lats, 0.50),
            warm_nvme_eventual_p95_ms: percentile_ms(&warm_ev_lats, 0.95),
            warm_nvme_eventual_p99_ms: percentile_ms(&warm_ev_lats, 0.99),
            warm_nvme_strong_p50_ms: percentile_ms(&warm_st_lats, 0.50),
            warm_nvme_strong_p95_ms: percentile_ms(&warm_st_lats, 0.95),
            warm_nvme_strong_p99_ms: percentile_ms(&warm_st_lats, 0.99),
            hot_ram_eventual_p50_ms: percentile_ms(&hot_ev_lats, 0.50),
            hot_ram_eventual_p95_ms: percentile_ms(&hot_ev_lats, 0.95),
            hot_ram_eventual_p99_ms: percentile_ms(&hot_ev_lats, 0.99),
            hot_ram_strong_p50_ms: percentile_ms(&hot_st_lats, 0.50),
            hot_ram_strong_p95_ms: percentile_ms(&hot_st_lats, 0.95),
            hot_ram_strong_p99_ms: percentile_ms(&hot_st_lats, 0.99),
            cold_avg_rtts: cold_rtts_sum as f64 / total_cold_evals.max(1) as f64,
            warm_nvme_eventual_avg_rtts: warm_ev_rtts_sum as f64 / qn,
            warm_nvme_strong_avg_rtts: warm_st_rtts_sum as f64 / qn,
            hot_ram_eventual_avg_rtts: hot_ev_rtts_sum as f64 / qn,
            hot_ram_strong_avg_rtts: hot_st_rtts_sum as f64 / qn,
            bq_full_get_count: bq_full_gets,
            postings_full_get_count: pst_full_gets,
            bq_bytes_read: avg_bq_bytes,
            bq_total_bytes: upload_summary.bq_total_bytes,
            bq_pct_read,
            postings_bytes_read: avg_pst_bytes,
            postings_total_bytes: upload_summary.postings_total_bytes,
            postings_pct_read,
            immutability_violations: store.immutability_violations(),
        });
    }

    let query_phase_latencies = store.inner().inner().phase_summaries();
    Ok(Phase2Output {
        upload: upload_summary,
        sweeps: points,
        query_phase_latencies,
    })
}

/// Phase 3: Real-cloud incremental SPFresh updates on a dedicated `100k x 128d`, `K=512` namespace.
#[allow(clippy::too_many_arguments)]
async fn run_phase3_cloud_spfresh(
    store: &Arc<CloudStackStore>,
    ns: &str,
    index_id: &str,
    all_doc_ids: &[DocId],
    all_vectors: &[Vec<f32>],
    queries: &[Vec<f32>],
    config: &CloudBenchConfig,
) -> Result<CloudSpfreshReport> {
    let n_init = config.spfresh_docs.min(all_doc_ids.len());
    let init_ids = &all_doc_ids[..n_init];
    let init_vecs = &all_vectors[..n_init];
    let dim = init_vecs.first().map(Vec::len).unwrap_or(128);
    let metric = DistanceMetric::L2;
    let init_k = config
        .spfresh_clusters
        .min((n_init / 64).max(16) as u32)
        .max(16);
    let rounds = config.spfresh_rounds.max(1);
    let eval_queries: Vec<Vec<f32>> = queries.iter().take(25).cloned().collect();

    // Deterministic reference clustering locally to construct localized upserts + deletes
    // that trigger localized splits and merges on ~1.5% of clusters while reusing ~97%+.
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
    .map_err(|e| FloeError::Storage(format!("cloud spfresh ref build join: {e}")))??;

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

    // ~1.2% incremental delta across `rounds` (e.g. ~1,000 upserts + ~200 deletes on 100k docs)
    let total_delta_ops = ((n_init as f64) * 0.012).round() as usize;
    let total_upserts = ((total_delta_ops as f64) * 0.85).round().max(60.0) as usize;
    let target_delete_budget = total_delta_ops.saturating_sub(total_upserts).max(20);

    let num_hot_clusters = ((init_k as usize) / 100).clamp(2, 8);
    let hot_clusters: Vec<usize> = size_order
        .iter()
        .rev()
        .take(num_hot_clusters)
        .map(|&(cid, _)| cid)
        .collect();

    let num_cold_clusters = ((init_k as usize) / 200).clamp(2, 4);
    let cold_clusters: Vec<usize> = size_order
        .iter()
        .filter(|&&(cid, sz)| sz >= 8 && !hot_clusters.contains(&cid))
        .take(num_cold_clusters)
        .map(|&(cid, _)| cid)
        .collect();

    let per_hot_upserts = (total_upserts / num_hot_clusters.max(1)).max(10);
    let s_max = max_initial_size + (per_hot_upserts / 3).max(8);
    let s_min = (min_nonzero_size / 2).clamp(4, (s_max / 4).max(4));

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0x50F2_9999);
    let mut all_new_docs: Vec<Document> = Vec::with_capacity(total_upserts);
    for i in 0..total_upserts {
        let cid = hot_clusters[i % hot_clusters.len()];
        let centroid = ref_built
            .centroids
            .centroid(cid)
            .expect("hot cluster centroid");
        let v: Vec<f32> = centroid
            .iter()
            .map(|&c| c + rng.random_range(-2.0f32..2.0f32))
            .collect();
        all_new_docs.push(Document {
            id: format!("cloud-spfresh-inc-{i:07}"),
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

    // Compute exact post-update ground truth over `eval_queries`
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
        compute_exact_ground_truth(&final_ids, &final_vecs, &eval_queries, metric, config.top_k);
    drop(oracle_map);
    drop(final_ids);
    drop(final_vecs);
    drop(ref_built);

    // Upload initial sharded v2 index for Phase 3 namespace
    let (init_ptr, init_upload) = build_and_upload_sharded_cloud_index(
        store,
        ns,
        index_id,
        init_ids,
        init_vecs,
        dim,
        metric,
        init_k,
        6,
        ref_seed,
        config.upload_concurrency,
    )
    .await?;

    let total_index_bytes =
        init_upload.centroids_bytes + init_upload.postings_total_bytes + init_upload.bq_total_bytes;

    let engine = FloeQueryEngine::new(Arc::clone(store))
        .with_bq_oversample(config.bq_oversample)
        .with_full_bq_prefetch_threshold_bytes(0);
    let indexer = BackgroundIndexer::new(
        Arc::clone(store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(init_k),
                max_iters: 6,
                seed: ref_seed,
            },
            spfresh: SpfreshConfig {
                s_max,
                s_min,
                tombstone_ratio_threshold: 0.25,
                seed: config.seed ^ 0x50F2_7777,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );
    indexer.reset_telemetry();

    let upserts_per_round = actual_upserts.div_ceil(rounds);
    let deletes_per_round = actual_deletes.div_ceil(rounds);
    let mut total_bytes_written = 0u64;
    let mut last_ptr = init_ptr;

    let inc_t0 = Instant::now();
    for r in 0..rounds {
        let u_start = r * upserts_per_round;
        let u_end = (u_start + upserts_per_round).min(actual_upserts);
        if u_start < u_end {
            engine
                .upsert(ns, all_new_docs[u_start..u_end].to_vec())
                .await?;
        }
        let d_start = r * deletes_per_round;
        let d_end = (d_start + deletes_per_round).min(actual_deletes);
        if d_start < d_end {
            engine
                .delete(ns, all_delete_ids[d_start..d_end].to_vec())
                .await?;
        }

        store.reset_metrics();
        if let Some(ptr) = indexer.index_namespace(ns).await? {
            last_ptr = ptr;
        }
        total_bytes_written += store.snapshot().bytes_written;
    }
    let incremental_elapsed_ms = inc_t0.elapsed().as_secs_f64() * 1000.0;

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

    // Verify post-update Recall@10 and zero full BQ/postings GETs directly on live cloud storage
    let eval_n_probe = 32usize.min(last_ptr.cluster_count as usize).max(1);
    let mut recall_sum = 0.0f64;
    let mut bq_full_gets = 0u64;
    let mut pst_full_gets = 0u64;
    for (q_idx, qv) in eval_queries.iter().enumerate() {
        store.inner().reset_key_stats();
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
        bq_full_gets += store.inner().stats_for_bq().get_count;
        pst_full_gets += store.inner().stats_for_postings().get_count;
        let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
        recall_sum += compute_recall_at_k(&post_gt[q_idx], &actual_ids, config.top_k);
    }

    Ok(CloudSpfreshReport {
        initial_docs: n_init,
        vector_dim: dim,
        initial_clusters: init_k,
        rounds,
        incremental_upserts: actual_upserts,
        incremental_deletes: actual_deletes,
        incremental_pct: ((actual_upserts + actual_deletes) as f64 / n_init.max(1) as f64) * 100.0,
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
        incremental_elapsed_ms,
        post_update_recall_at_10: recall_sum / eval_queries.len().max(1) as f64,
        bq_full_get_count: bq_full_gets,
        postings_full_get_count: pst_full_gets,
        immutability_violations: store.immutability_violations(),
    })
}

/// Phase 4: Deletes all temporary objects under `prefixes` concurrently with bounded concurrency.
pub async fn cleanup_prefixes<S: ObjectStore>(
    store: &Arc<S>,
    prefixes: &[String],
) -> CloudCleanupReport {
    let t0 = Instant::now();
    let mut all_keys = Vec::new();
    for prefix in prefixes {
        if let Ok(keys) = store.list_prefix(prefix).await {
            all_keys.extend(keys);
        }
    }
    all_keys.sort();
    all_keys.dedup();

    let total_deleted = stream::iter(all_keys)
        .map(|key| {
            let s = Arc::clone(store);
            async move { s.delete(&key).await.is_ok() }
        })
        .buffer_unordered(CLEANUP_CONCURRENCY)
        .filter(|ok| futures::future::ready(*ok))
        .count()
        .await;

    let mut remaining = 0usize;
    for prefix in prefixes {
        if let Ok(keys) = store.list_prefix(prefix).await {
            remaining += keys.len();
        }
    }

    CloudCleanupReport {
        enabled: true,
        prefixes_cleaned: prefixes.to_vec(),
        deleted_objects: total_deleted,
        cleanup_elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        remaining_objects: remaining,
    }
}

/// Runs the complete real-cloud object-storage benchmark suite (Phases 0–4) with guaranteed cleanup.
pub async fn run_cloud_benchmark(config: CloudBenchConfig) -> Result<CloudBenchReport> {
    let s3_cfg = load_s3_config_from_env(config.backend, &config.env_file)?;
    let region_label = s3_cfg
        .region
        .clone()
        .unwrap_or_else(|| "default".to_string());
    let remote = RemoteObjectStore::from_s3(&s3_cfg)?;

    let measured = LatencyMeasuringObjectStore::new(remote);
    let tracked = KeyTrackingObjectStore::new(measured);
    let store: Arc<CloudStackStore> = Arc::new(InstrumentedObjectStore::new(tracked));

    let tag = config.backend.as_str();
    let run_id = format!("{:x}_{:x}", now_ms(), std::process::id());
    let probe_prefix = format!("namespaces/{tag}_probe_{run_id}/");
    let probe_key = format!("{probe_prefix}probe.bin");
    let cas1_ns = format!("{tag}_cas1_{run_id}");
    let cas4_ns = format!("{tag}_cas4_{run_id}");
    let sift_ns = format!("{tag}_sift_{run_id}");
    let spfresh_ns = format!("{tag}_spfresh_{run_id}");

    let cleanup_prefixes_list = vec![
        probe_prefix,
        format!("namespaces/{cas1_ns}/"),
        format!("namespaces/{cas4_ns}/"),
        format!("namespaces/{sift_ns}/"),
        format!("namespaces/{spfresh_ns}/"),
    ];

    let phases_result: Result<CloudPhasesOutput> = async {
        // Phase 0: Connectivity & CAS verification
        let connectivity = run_phase0_connectivity(&store, &probe_key).await?;

        // Phase 1: Real-cloud CAS & group-commit WAL
        let cas_1node = run_cloud_cas_scenario(
            &store,
            &cas1_ns,
            "1_node_group_commit_10ms",
            config.cas_writers,
            1,
            config.cas_total_ops,
            Duration::from_millis(10),
            config.seed ^ 0xCA51_0001,
        )
        .await?;

        let cas4_ops = (config.cas_total_ops / 4).max(64);
        let cas_4node = run_cloud_cas_scenario(
            &store,
            &cas4_ns,
            "4_node_uncoordinated_cas_5ms",
            config.cas_writers,
            4,
            cas4_ops,
            Duration::from_millis(5),
            config.seed ^ 0xCA54_0004,
        )
        .await?;

        let cas_results = vec![cas_1node, cas_4node];

        // Load SIFT-1M stratified dataset once for Phases 2 and 3
        let load_docs = config.doc_count.max(config.spfresh_docs);
        let sift = load_sift_stratified(&config.sift_dir, load_docs, config.queries, config.top_k)?;

        let p2_n = config.doc_count.min(sift.doc_ids.len());
        let p2_gt = if p2_n == sift.doc_ids.len() {
            sift.ground_truth
        } else {
            compute_exact_ground_truth(
                &sift.doc_ids[..p2_n],
                &sift.base_vectors[..p2_n],
                &sift.queries,
                DistanceMetric::L2,
                config.top_k,
            )
        };

        // Phase 2: Real-cloud SIFT-1M sharded v2 upload + Cold/Warm/Hot sweeps
        let phase2 = run_phase2_sift_sweeps(
            &store,
            &sift_ns,
            "01JEXCLOUD0000000000SIFT01",
            &sift.doc_ids[..p2_n],
            &sift.base_vectors[..p2_n],
            &sift.queries,
            &p2_gt,
            &config,
        )
        .await?;

        // Phase 3: Real-cloud incremental SPFresh updates (2 rounds)
        let spfresh = run_phase3_cloud_spfresh(
            &store,
            &spfresh_ns,
            "01JEXCLOUD0000000000SPFR01",
            &sift.doc_ids,
            &sift.base_vectors,
            &sift.queries,
            &config,
        )
        .await?;

        Ok(CloudPhasesOutput {
            connectivity,
            cas_results,
            sift_upload: phase2.upload,
            sift_sweeps: phase2.sweeps,
            query_phase_latencies: phase2.query_phase_latencies,
            spfresh,
        })
    }
    .await;

    // Phase 4: Guaranteed cleanup (runs regardless of Ok or Err!)
    let cleanup = if config.cleanup {
        cleanup_prefixes(&store, &cleanup_prefixes_list).await
    } else {
        CloudCleanupReport {
            enabled: false,
            prefixes_cleaned: Vec::new(),
            deleted_objects: 0,
            cleanup_elapsed_ms: 0.0,
            remaining_objects: 0,
        }
    };

    let phases = phases_result?;
    let op_latencies_overall = store.inner().inner().overall_summaries();

    Ok(CloudBenchReport {
        backend: tag.to_string(),
        region: region_label,
        run_id,
        synthetic_rtt_reference_ms: config.synthetic_rtt_ms,
        config,
        connectivity: phases.connectivity,
        cas_results: phases.cas_results,
        sift_upload: phases.sift_upload,
        sift_sweeps: phases.sift_sweeps,
        spfresh: phases.spfresh,
        op_latencies_query_phase: phases.query_phase_latencies,
        op_latencies_overall,
        cleanup,
    })
}

/// Writes `real_cloud_{backend_tag}.json` and `real_cloud_{backend_tag}.csv` into `output_dir`.
pub fn write_cloud_outputs(
    report: &CloudBenchReport,
    output_dir: &Path,
    backend_tag: &str,
) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join(format!("real_cloud_{backend_tag}.json"));
    let json_str = serde_json::to_string_pretty(report)
        .map_err(|e| FloeError::Storage(format!("serialize cloud report json: {e}")))?;
    fs::write(json_path, json_str)?;

    let csv_path = output_dir.join(format!("real_cloud_{backend_tag}.csv"));
    let mut csv = String::from(
        "backend,doc_count,vector_dim,clusters,queries,cold_repeats,n_probe,bq_oversample,\
recall_at_10,cold_p50_ms,cold_p95_ms,cold_p99_ms,cold_mean_ms,cold_std_ms,\
warm_nvme_eventual_p50_ms,warm_nvme_eventual_p95_ms,warm_nvme_eventual_p99_ms,\
warm_nvme_strong_p50_ms,warm_nvme_strong_p95_ms,warm_nvme_strong_p99_ms,\
hot_ram_eventual_p50_ms,hot_ram_eventual_p95_ms,hot_ram_eventual_p99_ms,\
hot_ram_strong_p50_ms,hot_ram_strong_p95_ms,hot_ram_strong_p99_ms,\
cold_avg_rtts,warm_nvme_eventual_avg_rtts,warm_nvme_strong_avg_rtts,\
hot_ram_eventual_avg_rtts,hot_ram_strong_avg_rtts,\
bq_full_get_count,postings_full_get_count,bq_bytes_read,bq_total_bytes,bq_pct_read,\
postings_bytes_read,postings_total_bytes,postings_pct_read,immutability_violations\n",
    );
    for p in &report.sift_sweeps {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{:.4},{},{},{:.4},{}\n",
            p.backend,
            p.doc_count,
            p.vector_dim,
            p.clusters,
            p.queries,
            p.cold_repeats,
            p.n_probe,
            p.bq_oversample,
            p.recall_at_10,
            p.cold_p50_ms,
            p.cold_p95_ms,
            p.cold_p99_ms,
            p.cold_mean_ms,
            p.cold_std_ms,
            p.warm_nvme_eventual_p50_ms,
            p.warm_nvme_eventual_p95_ms,
            p.warm_nvme_eventual_p99_ms,
            p.warm_nvme_strong_p50_ms,
            p.warm_nvme_strong_p95_ms,
            p.warm_nvme_strong_p99_ms,
            p.hot_ram_eventual_p50_ms,
            p.hot_ram_eventual_p95_ms,
            p.hot_ram_eventual_p99_ms,
            p.hot_ram_strong_p50_ms,
            p.hot_ram_strong_p95_ms,
            p.hot_ram_strong_p99_ms,
            p.cold_avg_rtts,
            p.warm_nvme_eventual_avg_rtts,
            p.warm_nvme_strong_avg_rtts,
            p.hot_ram_eventual_avg_rtts,
            p.hot_ram_strong_avg_rtts,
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

#[cfg(test)]
mod tests {
    use super::*;
    use floe_storage::InMemoryObjectStore;

    #[test]
    fn env_parser_handles_quotes_comments_and_exports() {
        let sample = "\
# comment line
   
FLOE_R2_BUCKET=\"demo-bucket\"
export FLOE_R2_ENDPOINT='https://example.r2.cloudflarestorage.com'
FLOE_R2_REGION=auto # inline comment
EMPTY_KEY=
";
        let parsed = parse_env_contents(sample);
        assert_eq!(
            parsed.get("FLOE_R2_BUCKET").map(String::as_str),
            Some("demo-bucket")
        );
        assert_eq!(
            parsed.get("FLOE_R2_ENDPOINT").map(String::as_str),
            Some("https://example.r2.cloudflarestorage.com")
        );
        assert_eq!(
            parsed.get("FLOE_R2_REGION").map(String::as_str),
            Some("auto")
        );
        assert_eq!(parsed.get("EMPTY_KEY").map(String::as_str), Some(""));
    }

    #[test]
    fn summarize_latencies_computes_percentiles_and_std() {
        let samples = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        let s = summarize_latencies("get_range", &samples);
        assert_eq!(s.count, 5);
        assert!((s.mean_ms - 30.0).abs() < 1e-9);
        assert!((s.p50_ms - 30.0).abs() < 1e-9);
        assert!((s.max_ms - 50.0).abs() < 1e-9);
        assert!(s.std_ms > 15.0 && s.std_ms < 16.0);
    }

    #[tokio::test]
    async fn latency_wrapper_phase0_and_cleanup_work_on_in_memory_store() {
        let store = Arc::new(LatencyMeasuringObjectStore::new(InMemoryObjectStore::new()));
        let conn = run_phase0_connectivity(&store, "namespaces/t_probe/probe.bin")
            .await
            .expect("phase0 connectivity");
        assert!(conn.all_passed);

        store
            .put_if_not_exists("namespaces/t_tmp/a.bin", Bytes::from_static(b"a"))
            .await
            .expect("put a");
        store
            .put_if_not_exists("namespaces/t_tmp/b.bin", Bytes::from_static(b"b"))
            .await
            .expect("put b");

        let report = cleanup_prefixes(&store, &["namespaces/t_tmp/".to_string()]).await;
        assert_eq!(report.deleted_objects, 2);
        assert_eq!(report.remaining_objects, 0);

        let summaries = store.overall_summaries();
        let get_summary = summaries.iter().find(|s| s.op == "get").expect("get");
        assert_eq!(get_summary.count, 1);
    }
}
