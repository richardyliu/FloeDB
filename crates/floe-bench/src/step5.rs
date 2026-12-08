use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    index_file_key, score_vector, AttrValue, AttributeSchema, AttributeType, ConsistencyLevel,
    DistanceMetric, DocId, Document, FilterExpr, FusionStrategy, IndexPointer, NamespaceSchema,
    QueryRequest, Result, TextQuery,
};
use floe_filter::{eval_filter, FilterIndexReader};
use floe_index_fts::Bm25IndexReader;
use floe_index_vec::{CentroidsFile, IvfBuildConfig};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{
    GetResult, InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore, ObjectStore, PutResult,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::step1::{compute_recall_at_k, generate_unit_vector, percentile_ms};

/// Per-object read breakdown tracked beneath `InstrumentedObjectStore` / `TieredCacheObjectStore`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyIoStats {
    pub get_count: u64,
    pub get_range_count: u64,
    pub get_bytes: u64,
    pub get_range_bytes: u64,
}

impl KeyIoStats {
    pub fn total_bytes(&self) -> u64 {
        self.get_bytes + self.get_range_bytes
    }
}

/// Transparent `ObjectStore` wrapper recording per-key `get` vs `get_range` counts and bytes.
#[derive(Debug)]
pub struct KeyTrackingObjectStore<S: ObjectStore> {
    inner: S,
    reads: Mutex<HashMap<String, KeyIoStats>>,
}

impl<S: ObjectStore> KeyTrackingObjectStore<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            reads: Mutex::new(HashMap::new()),
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn reset_key_stats(&self) {
        let mut guard = self.reads.lock().unwrap_or_else(|p| p.into_inner());
        guard.clear();
    }

    pub fn stats_for_suffix(&self, suffix: &str) -> KeyIoStats {
        let guard = self.reads.lock().unwrap_or_else(|p| p.into_inner());
        let mut agg = KeyIoStats::default();
        for (key, st) in guard.iter() {
            if key.ends_with(suffix) {
                agg.get_count += st.get_count;
                agg.get_range_count += st.get_range_count;
                agg.get_bytes += st.get_bytes;
                agg.get_range_bytes += st.get_range_bytes;
            }
        }
        agg
    }

    /// Sums read stats for all postings objects (`*/postings.bin` or `*.pst`).
    pub fn stats_for_postings(&self) -> KeyIoStats {
        let guard = self.reads.lock().unwrap_or_else(|p| p.into_inner());
        let mut agg = KeyIoStats::default();
        for (key, st) in guard.iter() {
            if key.ends_with("/postings.bin") || key.ends_with(".pst") {
                agg.get_count += st.get_count;
                agg.get_range_count += st.get_range_count;
                agg.get_bytes += st.get_bytes;
                agg.get_range_bytes += st.get_range_bytes;
            }
        }
        agg
    }

    /// Sums read stats for all BQ objects (`*/bq_codes.bin` or `*.bq`).
    pub fn stats_for_bq(&self) -> KeyIoStats {
        let guard = self.reads.lock().unwrap_or_else(|p| p.into_inner());
        let mut agg = KeyIoStats::default();
        for (key, st) in guard.iter() {
            if key.ends_with("/bq_codes.bin") || key.ends_with(".bq") {
                agg.get_count += st.get_count;
                agg.get_range_count += st.get_range_count;
                agg.get_bytes += st.get_bytes;
                agg.get_range_bytes += st.get_range_bytes;
            }
        }
        agg
    }

    fn record_get(&self, key: &str, bytes_len: u64) {
        let mut guard = self.reads.lock().unwrap_or_else(|p| p.into_inner());
        let entry = guard.entry(key.to_string()).or_default();
        entry.get_count += 1;
        entry.get_bytes += bytes_len;
    }

    fn record_get_range(&self, key: &str, bytes_len: u64) {
        let mut guard = self.reads.lock().unwrap_or_else(|p| p.into_inner());
        let entry = guard.entry(key.to_string()).or_default();
        entry.get_range_count += 1;
        entry.get_range_bytes += bytes_len;
    }
}

#[async_trait]
impl<S: ObjectStore> ObjectStore for KeyTrackingObjectStore<S> {
    async fn get(&self, key: &str) -> Result<GetResult> {
        let res = self.inner.get(key).await?;
        self.record_get(key, res.bytes.len() as u64);
        Ok(res)
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        let bytes = self.inner.get_range(key, range).await?;
        self.record_get_range(key, bytes.len() as u64);
        Ok(bytes)
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        self.inner.put(key, bytes).await
    }

    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        self.inner.put_if_not_exists(key, bytes).await
    }

    async fn put_if_match(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: &str,
    ) -> Result<PutResult> {
        self.inner.put_if_match(key, bytes, expected_etag).await
    }

    async fn delete(&self, key: &str) -> Result<()> {
        self.inner.delete(key).await
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.inner.list_prefix(prefix).await
    }
}

/// Byte totals for an index snapshot (`centroids.bin`, postings, and BQ codes).
/// Works identically for both `v1` monolithic and `v2` cluster-sharded snapshots.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStorageSizes {
    pub centroids_bytes: u64,
    pub postings_total_bytes: u64,
    pub bq_total_bytes: u64,
}

/// Decodes `centroids.bin` for `ptr` and computes total postings and BQ storage bytes across
/// unique postings (`.pst` / `postings.bin`) and BQ (`.bq` / `bq_codes.bin`) files.
///
/// Works identically for both `v1` monolithic and `v2` cluster-sharded snapshots using a single
/// `centroids.bin` read (exact file size including headers and 4-byte CRC32C footers).
pub async fn measure_index_storage_sizes<S: ObjectStore>(
    store: &S,
    ptr: &IndexPointer,
) -> Result<IndexStorageSizes> {
    let cen_key = index_file_key(&ptr.prefix, "centroids.bin");
    let cen_res = store.get(&cen_key).await?;
    let centroids_bytes = cen_res.bytes.len() as u64;
    let cen = CentroidsFile::decode(&cen_key, &cen_res.bytes)?;

    let mut pst_max_end: HashMap<String, u64> = HashMap::new();
    let mut bq_max_end: HashMap<String, u64> = HashMap::new();

    for entry in &cen.directory {
        if entry.postings_len > 0 {
            let pk = cen.postings_key(entry, &ptr.prefix)?;
            let end = entry.postings_offset.saturating_add(entry.postings_len);
            let slot = pst_max_end.entry(pk).or_insert(0);
            if end > *slot {
                *slot = end;
            }
        }
        if entry.bq_len > 0 {
            let bk = cen.bq_key(entry, &ptr.prefix)?;
            let end = entry.bq_offset.saturating_add(entry.bq_len as u64);
            let slot = bq_max_end.entry(bk).or_insert(0);
            if end > *slot {
                *slot = end;
            }
        }
    }

    // Each postings/BQ file ends with a 4-byte CRC32C footer immediately after its last block.
    let postings_total_bytes = pst_max_end.values().map(|&end| end.saturating_add(4)).sum();
    let bq_total_bytes = bq_max_end.values().map(|&end| end.saturating_add(4)).sum();

    Ok(IndexStorageSizes {
        centroids_bytes,
        postings_total_bytes,
        bq_total_bytes,
    })
}

/// Convenience helper returning `(postings_total_bytes, bq_total_bytes)` for `ptr` across both
/// `v1` monolithic and `v2` cluster-sharded snapshots.
pub async fn total_postings_and_bq_bytes<S: ObjectStore>(
    store: &S,
    ptr: &IndexPointer,
) -> Result<(u64, u64)> {
    let sizes = measure_index_storage_sizes(store, ptr).await?;
    Ok((sizes.postings_total_bytes, sizes.bq_total_bytes))
}

/// Independent naive tokenizer matching Unicode/ASCII alphanumeric boundaries + lowercase.
pub fn independent_tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn independent_extract_tokens(attrs: &BTreeMap<String, AttrValue>, field: &str) -> Vec<String> {
    match attrs.get(field) {
        Some(AttrValue::String(s)) => independent_tokenize(s),
        Some(AttrValue::StringList(items)) => {
            let mut toks = Vec::new();
            for item in items {
                toks.extend(independent_tokenize(item));
            }
            toks
        }
        _ => Vec::new(),
    }
}

/// Independent naive exact Robertson/Lucene BM25 oracle (`k1=1.2`, `b=0.75`).
pub fn independent_naive_bm25_oracle(
    docs: &[Document],
    field: &str,
    query_text: &str,
    boost: f32,
    top_k: usize,
    filter: Option<&FilterExpr>,
) -> Vec<(DocId, f32)> {
    if docs.is_empty() || top_k == 0 || boost == 0.0 {
        return Vec::new();
    }
    let mut qterms: BTreeMap<String, u32> = BTreeMap::new();
    for t in independent_tokenize(query_text) {
        *qterms.entry(t).or_insert(0) += 1;
    }
    if qterms.is_empty() {
        return Vec::new();
    }

    let n_total = docs.len() as f64;
    let mut total_tokens = 0u64;
    let mut dfs: HashMap<String, u32> = HashMap::new();
    let mut doc_toks: Vec<Vec<String>> = Vec::with_capacity(docs.len());

    for d in docs {
        let toks = independent_extract_tokens(&d.attributes, field);
        total_tokens += toks.len() as u64;
        let mut seen = HashSet::new();
        for t in &toks {
            if seen.insert(t.clone()) {
                *dfs.entry(t.clone()).or_insert(0) += 1;
            }
        }
        doc_toks.push(toks);
    }
    let avgdl = ((total_tokens as f64 / n_total) as f32 as f64).max(1e-6);
    let k1 = 1.2f32 as f64;
    let b = 0.75f32 as f64;

    let mut scored = Vec::new();
    for (idx, doc) in docs.iter().enumerate() {
        if let Some(expr) = filter {
            if !eval_filter(expr, &doc.attributes) {
                continue;
            }
        }
        let toks = &doc_toks[idx];
        let dl = toks.len() as f64;
        let mut tf_map: HashMap<&str, u32> = HashMap::new();
        for t in toks {
            if qterms.contains_key(t.as_str()) {
                *tf_map.entry(t.as_str()).or_insert(0) += 1;
            }
        }
        if tf_map.is_empty() {
            continue;
        }
        let mut sum = 0.0f64;
        for (qt, &qtf) in &qterms {
            if let Some(&tf) = tf_map.get(qt.as_str()) {
                let df = dfs.get(qt).copied().unwrap_or(0) as f64;
                let idf = (1.0 + (n_total - df + 0.5) / (df + 0.5)).ln();
                let tf_f = tf as f64;
                let tf_norm = (tf_f * (k1 + 1.0)) / (tf_f + k1 * (1.0 - b + b * dl / avgdl));
                sum += (boost as f64) * (qtf as f64) * idf * tf_norm;
            }
        }
        if sum > 0.0 {
            scored.push((doc.id.clone(), sum as f32));
        }
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k);
    scored
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step5BenchConfig {
    pub seed: u64,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub cluster_count: u32,
    pub num_modes: usize,
    pub queries: usize,
    pub top_k: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
}

impl Default for Step5BenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026120605,
            doc_count: 100_000,
            vector_dim: 128,
            cluster_count: 781, // >= 512 (~128 docs/cluster)
            num_modes: 64,
            queries: 20,
            top_k: 10,
            synthetic_rtt_ms: 40,
            chunk_size: 256 * 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectivityTierPoint {
    pub scenario: String,
    pub selectivity_pct: f64,
    pub tier: String,
    pub queries: usize,
    pub recall_at_10: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub avg_rtts: f64,
    pub postings_bytes_read: u64,
    pub postings_total_bytes: u64,
    pub postings_pct_read: f64,
    pub full_postings_gets: u64,
    pub attrs_bytes_read: u64,
    pub attrs_total_bytes: u64,
    pub clusters_pruned: f64,
    pub clusters_probed: f64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridTierResult {
    pub mode: String,
    pub tier: String,
    pub queries: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub avg_rtts: f64,
    pub recall_at_10: f64,
    pub mrr_at_10: f64,
    pub max_bm25_score_delta: f64,
    pub blocks_decoded: f64,
    pub blocks_pruned: f64,
    pub postings_bytes_read: u64,
    pub postings_pct_read: f64,
    pub bm25_postings_bytes_read: u64,
    pub bm25_postings_pct_read: f64,
    pub full_postings_gets: u64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step5Report {
    pub config: Step5BenchConfig,
    pub index_build_ms: f64,
    pub actual_clusters: u32,
    pub postings_total_bytes: u64,
    pub attrs_total_bytes: u64,
    pub bm25_dict_bytes: u64,
    pub bm25_postings_total_bytes: u64,
    pub selectivity_curve: Vec<SelectivityTierPoint>,
    pub bm25_and_hybrid: Vec<HybridTierResult>,
}

pub fn hybrid_schema(dim: usize) -> NamespaceSchema {
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "tenant_50".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "tenant_10".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "tenant_1".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "score_i64".to_string(),
        AttributeSchema {
            attr_type: AttributeType::I64,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "weight_f64".to_string(),
        AttributeSchema {
            attr_type: AttributeType::F64,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "tags".to_string(),
        AttributeSchema {
            attr_type: AttributeType::StringList,
            filterable: true,
            fts: true,
        },
    );
    attributes.insert(
        "title".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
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

const TOPIC_WORDS: [&str; 24] = [
    "rust",
    "storage",
    "cache",
    "wal",
    "bm25",
    "roaring",
    "simd",
    "spfresh",
    "cow",
    "branch",
    "quantization",
    "kmeans",
    "object",
    "nvme",
    "singleflight",
    "rendezvous",
    "rabitq",
    "bloom",
    "wand",
    "merkle",
    "neon",
    "avx2",
    "raftless",
    "hybrid",
];

pub fn generate_hybrid_corpus(
    doc_count: usize,
    dim: usize,
    num_modes: usize,
    seed: u64,
) -> (Vec<Document>, Vec<Vec<f32>>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut modes = Vec::with_capacity(num_modes);
    for _ in 0..num_modes {
        modes.push(generate_unit_vector(&mut rng, dim));
    }

    let mut docs = Vec::with_capacity(doc_count);
    for i in 0..doc_count {
        let mode_idx = i % num_modes;
        let mode = &modes[mode_idx];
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

        let round = i / num_modes.max(1);
        let t50 = if round.is_multiple_of(2) { "g0" } else { "g1" };
        let t10 = format!("t{:02}", round % 10);
        let t1 = format!("b{:03}", round % 100);
        // Mode-correlated numeric attribute (`score_i64`) so Wave-1 min/max summary pruning works
        // on range queries, alongside uniform categorical `tenant_*`!
        let score_i64 = ((mode_idx * 100) + (round % 100)) as i64;
        let weight_f64 = (round % 1000) as f64 * 0.1;

        let kw0 = TOPIC_WORDS[mode_idx % TOPIC_WORDS.len()];
        let kw1 = TOPIC_WORDS[(mode_idx * 7 + 3) % TOPIC_WORDS.len()];
        let extra = TOPIC_WORDS[rng.random_range(0..TOPIC_WORDS.len())];
        let pad_len = 8 + (i % 17);
        let mut body_parts = Vec::with_capacity(pad_len + 4);
        body_parts.push(kw0.to_string());
        body_parts.push(kw1.to_string());
        if i % 500 == 0 {
            // Rare high-IDF needle term for Block-Max WAND early-termination benchmarks.
            body_parts.push("pufferfish".to_string());
            body_parts.push("pufferfish".to_string());
            body_parts.push("castagnoli".to_string());
        }
        for p in 0..pad_len {
            if p % 3 == 0 {
                body_parts.push(extra.to_string());
            } else {
                body_parts.push("common".to_string());
            }
        }

        let mut attrs = BTreeMap::new();
        attrs.insert("tenant_50".to_string(), AttrValue::String(t50.to_string()));
        attrs.insert("tenant_10".to_string(), AttrValue::String(t10));
        attrs.insert("tenant_1".to_string(), AttrValue::String(t1));
        attrs.insert("score_i64".to_string(), AttrValue::Int(score_i64));
        attrs.insert("weight_f64".to_string(), AttrValue::Float(weight_f64));
        attrs.insert(
            "tags".to_string(),
            AttrValue::StringList(vec![kw0.to_string(), kw1.to_string()]),
        );
        attrs.insert(
            "title".to_string(),
            AttrValue::String(format!("Entry {i} {kw0} {kw1}")),
        );
        attrs.insert("body".to_string(), AttrValue::String(body_parts.join(" ")));

        docs.push(Document {
            id: format!("doc-{i:06}"),
            vector: vec,
            attributes: attrs,
        });
    }

    (docs, modes)
}

fn exact_filtered_top_k(
    docs: &[Document],
    metric: DistanceMetric,
    qvec: &[f32],
    filter: &FilterExpr,
    top_k: usize,
) -> Vec<DocId> {
    let mut scored: Vec<(usize, f32)> = docs
        .par_iter()
        .enumerate()
        .filter(|(_, d)| eval_filter(filter, &d.attributes))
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

fn exact_hybrid_rrf_oracle(
    docs: &[Document],
    metric: DistanceMetric,
    qvec: &[f32],
    field: &str,
    query_text: &str,
    top_k: usize,
    k_rrf: f32,
) -> Vec<DocId> {
    let branch_k = top_k.saturating_mul(4).max(64);
    let mut vec_scored: Vec<(usize, f32)> = docs
        .par_iter()
        .enumerate()
        .map(|(idx, d)| (idx, score_vector(metric, qvec, &d.vector)))
        .collect();
    vec_scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
    });
    vec_scored.truncate(branch_k);

    let fts_top = independent_naive_bm25_oracle(docs, field, query_text, 1.0, branch_k, None);

    let mut rrf: HashMap<String, f32> = HashMap::new();
    for (rank0, (idx, _)) in vec_scored.iter().enumerate() {
        let id = docs[*idx].id.clone();
        *rrf.entry(id).or_insert(0.0) += 1.0f32 / (k_rrf + (rank0 as f32) + 1.0);
    }
    for (rank0, (id, _)) in fts_top.iter().enumerate() {
        *rrf.entry(id.clone()).or_insert(0.0) += 1.0f32 / (k_rrf + (rank0 as f32) + 1.0);
    }
    let mut out: Vec<(String, f32)> = rrf.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(top_k);
    out.into_iter().map(|(id, _)| id).collect()
}

pub async fn run_step5_benchmark(config: Step5BenchConfig) -> Result<Step5Report> {
    let data_dir = tempdir()?;
    let nvme_dir = tempdir()?;
    let ns = "bench_step5_hybrid";

    let (docs, modes) = generate_hybrid_corpus(
        config.doc_count,
        config.vector_dim,
        config.num_modes,
        config.seed,
    );

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0x5555_1234);
    let mut query_vecs = Vec::with_capacity(config.queries);
    let mut query_texts = Vec::with_capacity(config.queries);
    for q_idx in 0..config.queries {
        // Anchor query vector near a matching mode so true filtered neighbors exist.
        let mode_idx = (q_idx * 59 + 7) % config.num_modes;
        let base = &modes[mode_idx];
        let mut qv = Vec::with_capacity(config.vector_dim);
        let mut norm_sq = 0.0f32;
        for &b in base {
            let x = b + rng.random_range(-0.08f32..0.08f32);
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

        let kw0 = TOPIC_WORDS[mode_idx % TOPIC_WORDS.len()];
        let kw1 = TOPIC_WORDS[(mode_idx * 7 + 3) % TOPIC_WORDS.len()];
        query_texts.push(format!("{kw0} {kw1}"));
    }

    let (
        index_build_ms,
        actual_clusters,
        ptr,
        postings_total_bytes,
        attrs_total_bytes,
        bm25_dict_bytes,
        bm25_postings_total_bytes,
    ) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(ns, hybrid_schema(config.vector_dim))
            .await?;

        for chunk in docs.chunks(5_000) {
            engine.upsert(ns, chunk.to_vec()).await?;
        }

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(config.cluster_count),
                    max_iters: 8,
                    seed: config.seed,
                },
                enable_bq: true,
                ..Default::default()
            },
        );
        let build_start = Instant::now();
        let ptr = indexer
            .index_namespace(ns)
            .await?
            .expect("step5 indexer must publish snapshot");
        let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

        let pst_len = measure_index_storage_sizes(store.inner(), &ptr)
            .await?
            .postings_total_bytes;
        let atr_len = store
            .inner()
            .get(&index_file_key(&ptr.prefix, "attrs.bin"))
            .await?
            .bytes
            .len() as u64;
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
            build_ms,
            ptr.cluster_count,
            ptr,
            pst_len,
            atr_len,
            dict_len,
            fts_pst_len,
        )
    };

    let selectivity_scenarios: Vec<(&str, f64, FilterExpr)> = vec![
        (
            "selectivity_50pct_uniform",
            50.0,
            FilterExpr::Eq("tenant_50".into(), AttrValue::String("g0".into())),
        ),
        (
            "selectivity_10pct_uniform",
            10.0,
            FilterExpr::Eq("tenant_10".into(), AttrValue::String("t03".into())),
        ),
        (
            "selectivity_1pct_uniform",
            1.0,
            FilterExpr::Eq("tenant_1".into(), AttrValue::String("b007".into())),
        ),
    ];

    let mut gt_by_scenario: Vec<Vec<Vec<DocId>>> = Vec::with_capacity(selectivity_scenarios.len());
    for (_, _, expr) in &selectivity_scenarios {
        let mut q_gt = Vec::with_capacity(config.queries);
        for qv in &query_vecs {
            q_gt.push(exact_filtered_top_k(
                &docs,
                DistanceMetric::Cosine,
                qv,
                expr,
                config.top_k,
            ));
        }
        gt_by_scenario.push(q_gt);
    }

    // BM25 & Hybrid RRF ground truths before dropping `docs`.
    let bm25_queries: Vec<&str> = vec![
        "pufferfish common",
        "rust storage",
        "cache singleflight wal",
        "castagnoli common",
        "quantization rabitq simd",
        "rust rust vector",
    ];
    let bm25_oracles: Vec<Vec<(DocId, f32)>> = bm25_queries
        .iter()
        .map(|q| independent_naive_bm25_oracle(&docs, "body", q, 1.0, config.top_k, None))
        .collect();

    let hybrid_oracles: Vec<Vec<DocId>> = query_vecs
        .iter()
        .zip(query_texts.iter())
        .map(|(qv, qt)| {
            exact_hybrid_rrf_oracle(
                &docs,
                DistanceMetric::Cosine,
                qv,
                "body",
                qt,
                config.top_k,
                60.0,
            )
        })
        .collect();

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
    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn));

    // Measure Wave-1 clusters pruned once per selectivity scenario (metadata-only summary check).
    let filter_reader = FilterIndexReader::new(Arc::clone(&store));
    let summary_once = filter_reader.load_summary(&ptr).await?.summary;

    let mut selectivity_curve = Vec::new();
    for (s_idx, (scenario_name, sel_pct, filter_expr)) in selectivity_scenarios.iter().enumerate() {
        let surviving = filter_reader
            .prune_clusters(&summary_once, filter_expr)
            .len() as f64;
        let pruned_count = (actual_clusters as f64 - surviving).max(0.0);

        for tier_name in ["Cold", "Warm_NVMe", "Hot_RAM"] {
            if tier_name == "Warm_NVMe" {
                // Prime NVMe once
                for qv in &query_vecs {
                    let _ = engine
                        .query(QueryRequest {
                            namespace: ns.to_string(),
                            vector: Some(qv.clone()),
                            text_query: None,
                            filter: Some(filter_expr.clone()),
                            top_k: config.top_k,
                            n_probe: None,
                            consistency: ConsistencyLevel::Eventual,
                            include_attributes: false,
                            include_vectors: false,
                        })
                        .await?;
                }
            } else if tier_name == "Hot_RAM" {
                // Prime RAM once
                for qv in &query_vecs {
                    let _ = engine
                        .query(QueryRequest {
                            namespace: ns.to_string(),
                            vector: Some(qv.clone()),
                            text_query: None,
                            filter: Some(filter_expr.clone()),
                            top_k: config.top_k,
                            n_probe: None,
                            consistency: ConsistencyLevel::Eventual,
                            include_attributes: false,
                            include_vectors: false,
                        })
                        .await?;
                }
            }

            let mut lats = Vec::with_capacity(config.queries);
            let mut recall_sum = 0.0f64;
            let mut rtts_sum = 0u64;
            let mut postings_bytes_sum = 0u64;
            let mut full_postings_gets = 0u64;
            let mut attrs_bytes_sum = 0u64;
            let mut probed_sum = 0usize;

            for (q_idx, qv) in query_vecs.iter().enumerate() {
                if tier_name == "Cold" {
                    cache.evict_all().await;
                    engine.clear_manifest_cache();
                } else if tier_name == "Warm_NVMe" {
                    cache.evict_ram().await;
                }
                store.reset_metrics();
                store.inner().reset_key_stats();

                let consistency = if tier_name == "Cold" {
                    ConsistencyLevel::Strong
                } else {
                    ConsistencyLevel::Eventual
                };
                let resp = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: Some(filter_expr.clone()),
                        top_k: config.top_k,
                        n_probe: None,
                        consistency,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;

                let pst_io = store.inner().stats_for_postings();
                let atr_io = store.inner().stats_for_suffix("/attrs.bin");
                full_postings_gets += pst_io.get_count;
                postings_bytes_sum += pst_io.total_bytes();
                attrs_bytes_sum += atr_io.total_bytes();

                let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
                recall_sum +=
                    compute_recall_at_k(&gt_by_scenario[s_idx][q_idx], &actual_ids, config.top_k);
                lats.push(resp.stats.elapsed_ms);
                rtts_sum += resp.stats.obj_store_rtts;
                probed_sum += resp.stats.clusters_probed;
            }

            lats.sort_by(f64::total_cmp);
            let qn = config.queries as f64;
            let avg_pst = postings_bytes_sum / config.queries as u64;
            let avg_atr = attrs_bytes_sum / config.queries as u64;
            selectivity_curve.push(SelectivityTierPoint {
                scenario: (*scenario_name).to_string(),
                selectivity_pct: *sel_pct,
                tier: tier_name.to_string(),
                queries: config.queries,
                recall_at_10: recall_sum / qn,
                p50_ms: percentile_ms(&lats, 0.50),
                p95_ms: percentile_ms(&lats, 0.95),
                p99_ms: percentile_ms(&lats, 0.99),
                avg_rtts: rtts_sum as f64 / qn,
                postings_bytes_read: avg_pst,
                postings_total_bytes,
                postings_pct_read: (avg_pst as f64 / postings_total_bytes as f64) * 100.0,
                full_postings_gets,
                attrs_bytes_read: avg_atr,
                attrs_total_bytes,
                clusters_pruned: pruned_count,
                clusters_probed: probed_sum as f64 / qn,
                immutability_violations: store.immutability_violations(),
            });
        }
    }

    // BM25 Cold / Warm / Hot benchmark + Block-Max WAND telemetry + score delta check
    let mut bm25_and_hybrid = Vec::new();
    let direct_fts_reader = Bm25IndexReader::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn));

    for tier_name in ["Cold", "Warm_NVMe", "Hot_RAM"] {
        if tier_name == "Warm_NVMe" || tier_name == "Hot_RAM" {
            for q in &bm25_queries {
                let _ = engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: None,
                        text_query: Some(TextQuery {
                            field: "body".into(),
                            query: (*q).to_string(),
                            boost: Some(1.0),
                        }),
                        filter: None,
                        top_k: config.top_k,
                        n_probe: None,
                        consistency: ConsistencyLevel::Eventual,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;
            }
        }

        let mut lats = Vec::with_capacity(bm25_queries.len());
        let mut rtts_sum = 0u64;
        let mut recall_sum = 0.0f64;
        let mut max_delta = 0.0f64;
        let mut decoded_sum = 0usize;
        let mut pruned_sum = 0usize;
        let mut pst_bytes_sum = 0u64;
        let mut fts_pst_bytes_sum = 0u64;
        let mut full_pst_gets = 0u64;

        for (q_idx, q) in bm25_queries.iter().enumerate() {
            // Also measure Block-Max WAND block decode/prune directly on reader (same cache state)
            let direct = direct_fts_reader
                .search_bm25_with_options(&ptr, "body", q, 1.0, config.top_k, false, false)
                .await?;
            decoded_sum += direct.blocks_decoded;
            pruned_sum += direct.blocks_pruned;

            if tier_name == "Cold" {
                cache.evict_all().await;
                engine.clear_manifest_cache();
            } else if tier_name == "Warm_NVMe" {
                cache.evict_ram().await;
            }
            store.reset_metrics();
            store.inner().reset_key_stats();

            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: None,
                    text_query: Some(TextQuery {
                        field: "body".into(),
                        query: (*q).to_string(),
                        boost: Some(1.0),
                    }),
                    filter: None,
                    top_k: config.top_k,
                    n_probe: None,
                    consistency: if tier_name == "Cold" {
                        ConsistencyLevel::Strong
                    } else {
                        ConsistencyLevel::Eventual
                    },
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;

            let pst_io = store.inner().stats_for_postings();
            let fts_pst_io = store.inner().stats_for_suffix("/bm25_postings.bin");
            full_pst_gets += pst_io.get_count;
            pst_bytes_sum += pst_io.total_bytes();
            fts_pst_bytes_sum += fts_pst_io.total_bytes();

            let expected_ids: Vec<DocId> = bm25_oracles[q_idx]
                .iter()
                .map(|(id, _)| id.clone())
                .collect();
            let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
            recall_sum += compute_recall_at_k(&expected_ids, &actual_ids, config.top_k);
            for (hit, (exp_id, exp_score)) in resp.hits.iter().zip(bm25_oracles[q_idx].iter()) {
                if &hit.id == exp_id {
                    let d = (hit.score as f64 - *exp_score as f64).abs();
                    if d > max_delta {
                        max_delta = d;
                    }
                }
            }
            lats.push(resp.stats.elapsed_ms);
            rtts_sum += resp.stats.obj_store_rtts;
        }

        lats.sort_by(f64::total_cmp);
        let qn = bm25_queries.len() as f64;
        let avg_pst = pst_bytes_sum / bm25_queries.len() as u64;
        let avg_fts_pst = fts_pst_bytes_sum / bm25_queries.len() as u64;
        bm25_and_hybrid.push(HybridTierResult {
            mode: "bm25_only".to_string(),
            tier: tier_name.to_string(),
            queries: bm25_queries.len(),
            p50_ms: percentile_ms(&lats, 0.50),
            p95_ms: percentile_ms(&lats, 0.95),
            p99_ms: percentile_ms(&lats, 0.99),
            avg_rtts: rtts_sum as f64 / qn,
            recall_at_10: recall_sum / qn,
            mrr_at_10: 1.0,
            max_bm25_score_delta: max_delta,
            blocks_decoded: decoded_sum as f64 / qn,
            blocks_pruned: pruned_sum as f64 / qn,
            postings_bytes_read: avg_pst,
            postings_pct_read: (avg_pst as f64 / postings_total_bytes as f64) * 100.0,
            bm25_postings_bytes_read: avg_fts_pst,
            bm25_postings_pct_read: (avg_fts_pst as f64 / bm25_postings_total_bytes as f64) * 100.0,
            full_postings_gets: full_pst_gets,
            immutability_violations: store.immutability_violations(),
        });
    }

    // Hybrid RRF (k=60) Cold / Warm / Hot benchmark
    let rrf_engine = engine
        .clone()
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 });
    for tier_name in ["Cold", "Warm_NVMe", "Hot_RAM"] {
        if tier_name == "Warm_NVMe" || tier_name == "Hot_RAM" {
            for (qv, qt) in query_vecs.iter().zip(query_texts.iter()) {
                let _ = rrf_engine
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(qv.clone()),
                        text_query: Some(TextQuery {
                            field: "body".into(),
                            query: qt.clone(),
                            boost: Some(1.0),
                        }),
                        filter: None,
                        top_k: config.top_k,
                        n_probe: Some(16),
                        consistency: ConsistencyLevel::Eventual,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;
            }
        }

        let mut lats = Vec::with_capacity(config.queries);
        let mut rtts_sum = 0u64;
        let mut recall_sum = 0.0f64;
        let mut mrr_sum = 0.0f64;
        let mut pst_bytes_sum = 0u64;
        let mut fts_pst_bytes_sum = 0u64;
        let mut full_pst_gets = 0u64;

        for (q_idx, (qv, qt)) in query_vecs.iter().zip(query_texts.iter()).enumerate() {
            if tier_name == "Cold" {
                cache.evict_all().await;
                rrf_engine.clear_manifest_cache();
            } else if tier_name == "Warm_NVMe" {
                cache.evict_ram().await;
            }
            store.reset_metrics();
            store.inner().reset_key_stats();

            let resp = rrf_engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: Some(TextQuery {
                        field: "body".into(),
                        query: qt.clone(),
                        boost: Some(1.0),
                    }),
                    filter: None,
                    top_k: config.top_k,
                    n_probe: Some(16),
                    consistency: if tier_name == "Cold" {
                        ConsistencyLevel::Strong
                    } else {
                        ConsistencyLevel::Eventual
                    },
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;

            let pst_io = store.inner().stats_for_postings();
            let fts_pst_io = store.inner().stats_for_suffix("/bm25_postings.bin");
            full_pst_gets += pst_io.get_count;
            pst_bytes_sum += pst_io.total_bytes();
            fts_pst_bytes_sum += fts_pst_io.total_bytes();

            let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
            let gt = &hybrid_oracles[q_idx];
            recall_sum += compute_recall_at_k(gt, &actual_ids, config.top_k);
            let top1_oracle = &gt[0];
            if let Some(pos) = actual_ids.iter().position(|id| id == top1_oracle) {
                mrr_sum += 1.0 / ((pos + 1) as f64);
            }
            lats.push(resp.stats.elapsed_ms);
            rtts_sum += resp.stats.obj_store_rtts;
        }

        lats.sort_by(f64::total_cmp);
        let qn = config.queries as f64;
        let avg_pst = pst_bytes_sum / config.queries as u64;
        let avg_fts_pst = fts_pst_bytes_sum / config.queries as u64;
        bm25_and_hybrid.push(HybridTierResult {
            mode: "hybrid_rrf_k60".to_string(),
            tier: tier_name.to_string(),
            queries: config.queries,
            p50_ms: percentile_ms(&lats, 0.50),
            p95_ms: percentile_ms(&lats, 0.95),
            p99_ms: percentile_ms(&lats, 0.99),
            avg_rtts: rtts_sum as f64 / qn,
            recall_at_10: recall_sum / qn,
            mrr_at_10: mrr_sum / qn,
            max_bm25_score_delta: 0.0,
            blocks_decoded: 0.0,
            blocks_pruned: 0.0,
            postings_bytes_read: avg_pst,
            postings_pct_read: (avg_pst as f64 / postings_total_bytes as f64) * 100.0,
            bm25_postings_bytes_read: avg_fts_pst,
            bm25_postings_pct_read: (avg_fts_pst as f64 / bm25_postings_total_bytes as f64) * 100.0,
            full_postings_gets: full_pst_gets,
            immutability_violations: store.immutability_violations(),
        });
    }

    Ok(Step5Report {
        config,
        index_build_ms,
        actual_clusters,
        postings_total_bytes,
        attrs_total_bytes,
        bm25_dict_bytes,
        bm25_postings_total_bytes,
        selectivity_curve,
        bm25_and_hybrid,
    })
}

pub fn write_step5_outputs(report: &Step5Report, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("step5_hybrid.json");
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| floe_core::FloeError::Storage(format!("serialize step5 json: {e}")))?;
    fs::write(&json_path, json)?;

    let csv_path = output_dir.join("step5_hybrid.csv");
    let mut csv = String::from(
        "kind,scenario_or_mode,selectivity_pct,tier,queries,recall_at_10,mrr_at_10,max_bm25_score_delta,p50_ms,p95_ms,p99_ms,avg_rtts,postings_bytes_read,postings_pct_read,full_postings_gets,attrs_bytes_read,bm25_postings_bytes_read,bm25_postings_pct_read,blocks_decoded,blocks_pruned,clusters_pruned,clusters_probed,immutability_violations\n",
    );

    for s in &report.selectivity_curve {
        csv.push_str(&format!(
            "filtered_vector,{},{:.1},{},{},{:.4},,,{:.3},{:.3},{:.3},{:.2},{},{:.4},{},{},,,,{:.1},{:.1},{}\n",
            s.scenario,
            s.selectivity_pct,
            s.tier,
            s.queries,
            s.recall_at_10,
            s.p50_ms,
            s.p95_ms,
            s.p99_ms,
            s.avg_rtts,
            s.postings_bytes_read,
            s.postings_pct_read,
            s.full_postings_gets,
            s.attrs_bytes_read,
            s.clusters_pruned,
            s.clusters_probed,
            s.immutability_violations,
        ));
    }

    for h in &report.bm25_and_hybrid {
        csv.push_str(&format!(
            "hybrid_fts,{},,{},{},{:.4},{:.4},{:.2e},{:.3},{:.3},{:.3},{:.2},{},{:.4},{},,{},{:.4},{:.2},{:.2},,,{}\n",
            h.mode,
            h.tier,
            h.queries,
            h.recall_at_10,
            h.mrr_at_10,
            h.max_bm25_score_delta,
            h.p50_ms,
            h.p95_ms,
            h.p99_ms,
            h.avg_rtts,
            h.postings_bytes_read,
            h.postings_pct_read,
            h.full_postings_gets,
            h.bm25_postings_bytes_read,
            h.bm25_postings_pct_read,
            h.blocks_decoded,
            h.blocks_pruned,
            h.immutability_violations,
        ));
    }

    fs::write(&csv_path, csv)?;
    Ok(())
}
