# Floe Core Rust Trait & Interface Specification (`spec_traits.md`)

> **Status:** Frozen v2 contract (amend only via Lead Architect approval).
> **Scope:** Cross-crate public types, error taxonomy, async storage/index/query traits, and pluggable `Embedder` trait.

---

## 1. Unified Error Taxonomy (`floe-core`)

```rust
#[derive(Debug, thiserror::Error)]
pub enum FloeError {
    #[error("object not found: {key}")]
    NotFound { key: String },

    #[error("CAS precondition failed for {key} (expected etag {expected:?})")]
    PreconditionFailed { key: String, expected: Option<String> },

    #[error("data corruption detected in {key}: {reason}")]
    CorruptData { key: String, reason: String },

    #[error("schema mismatch in namespace {namespace}: {reason}")]
    SchemaMismatch { namespace: String, reason: String },

    #[error("invalid query or filter: {0}")]
    InvalidQuery(String),

    #[error("namespace already exists: {0}")]
    NamespaceAlreadyExists(String),

    #[error("storage backend error: {0}")]
    Storage(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, FloeError>;
```

---

## 2. Core Domain Types (`floe-core`)

```rust
pub type NamespaceId = String;
pub type DocId = String;
pub type ETag = String;
pub type WalSeq = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    Cosine,
    L2,
    DotProduct,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: DocId,
    pub vector: Vec<f32>,
    pub attributes: BTreeMap<String, AttrValue>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AttrValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    StringList(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum FilterExpr {
    Eq(String, AttrValue),
    Ne(String, AttrValue),
    In(String, Vec<AttrValue>),
    Lt(String, AttrValue),
    Lte(String, AttrValue),
    Gt(String, AttrValue),
    Gte(String, AttrValue),
    And(Vec<FilterExpr>),
    Or(Vec<FilterExpr>),
    Not(Box<FilterExpr>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryRequest {
    pub namespace: NamespaceId,
    pub vector: Option<Vec<f32>>,
    pub text_query: Option<TextQuery>,
    pub filter: Option<FilterExpr>,
    pub top_k: usize,
    pub n_probe: Option<usize>,          // Defaults dynamically based on cluster_count & selectivity
    pub consistency: ConsistencyLevel,   // Strong (default) | Eventual
    pub include_attributes: bool,
    pub include_vectors: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryHit {
    pub id: DocId,
    pub score: f32,
    pub attributes: Option<BTreeMap<String, AttrValue>>,
    pub vector: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    pub hits: Vec<QueryHit>,
    pub stats: QueryExecutionStats,      // elapsed_ms, cache_tier_hits, obj_store_rtts, bytes_read
}
```

---

## 3. Object Storage & Instrumentation (`floe-storage`)

```rust
#[derive(Debug, Clone)]
pub struct GetResult {
    pub bytes: Bytes,
    pub etag: ETag,
}

#[derive(Debug, Clone)]
pub struct PutResult {
    pub etag: ETag,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ObjectStoreMetricsSnapshot {
    pub get_count: u64,
    pub get_range_count: u64,
    pub put_count: u64,
    pub cas_put_count: u64,
    pub cas_conflict_count: u64,
    pub delete_count: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
}

#[async_trait]
pub trait ObjectStore: Send + Sync + 'static {
    async fn get(&self, key: &str) -> Result<GetResult>;
    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes>;
    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult>;

    /// Atomic create-only write (If-None-Match: *). Returns PreconditionFailed if key exists.
    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult>;

    /// Atomic CAS overwrite (If-Match: expected_etag). Returns PreconditionFailed on mismatch.
    async fn put_if_match(&self, key: &str, bytes: Bytes, expected_etag: &str) -> Result<PutResult>;

    async fn delete(&self, key: &str) -> Result<()>;
    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>>;
}
```

`InstrumentedObjectStore<S: ObjectStore>` MUST implement `ObjectStore` and expose:
- `fn snapshot(&self) -> ObjectStoreMetricsSnapshot`
- `fn reset_metrics(&self)`
- Configurable synthetic latency injection (`LatencyProfile { base_rtt, jitter }`).

---

## 4. Three-Tier Cache Layer (`floe-cache`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheTier {
    Ram,
    NvmeDisk,
    ObjectStorage,
}

#[derive(Debug, Clone)]
pub struct CachedRangeResponse {
    pub bytes: Bytes,
    pub served_from: CacheTier,
}

#[async_trait]
pub trait CacheLayer: Send + Sync + 'static {
    /// Fetches an immutable byte range via RAM -> NVMe Chunk Cache -> ObjectStore
    /// with Singleflight deduplication for concurrent misses on identical chunks.
    async fn get_immutable_range(
        &self,
        key: &str,
        range: std::ops::Range<u64>,
    ) -> Result<CachedRangeResponse>;

    async fn get_immutable_full(&self, key: &str) -> Result<CachedRangeResponse>;
    async fn evict_ram(&self);           // Exposed for deterministic Warm-tier benchmarking
    async fn evict_all(&self);           // Exposed for deterministic Cold-tier benchmarking
    fn cache_stats(&self) -> CacheStatsSnapshot;
}
```

---

## 5. WAL, Manifest & Branching (`floe-wal`)

```rust
#[async_trait]
pub trait ManifestStore: Send + Sync + 'static {
    async fn load(&self, ns: &str) -> Result<(Manifest, ETag)>;
    async fn create_if_absent(&self, manifest: &Manifest) -> Result<ETag>;
    async fn commit_cas(&self, manifest: &Manifest, expected_etag: &str) -> Result<ETag>;
}

#[async_trait]
pub trait WalWriter: Send + Sync + 'static {
    /// Group-commits upserts/deletes into an immutable WAL segment and advances manifest via CAS.
    async fn append_batch(&self, ns: &str, ops: Vec<WalOp>) -> Result<WalSeq>;

    /// O(1) Copy-on-Write branch creating dst_ns pointing to src_ns snapshot.
    async fn branch_namespace(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest>;
}
```

---

## 6. Index Readers, Indexer & Query Engine (`floe-index-*`, `floe-indexer`, `floe-query`)

```rust
#[async_trait]
pub trait VectorIndexReader: Send + Sync + 'static {
    async fn search_vector(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<ScoredInternalDoc>>;
}

#[async_trait]
pub trait FtsIndexReader: Send + Sync + 'static {
    async fn search_bm25(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        top_k: usize,
    ) -> Result<Vec<ScoredInternalDoc>>;
}

#[async_trait]
pub trait Indexer: Send + Sync + 'static {
    /// Compacts unindexed WAL segments into an immutable index snapshot (IVF -> SPFresh + BQ + BM25 + Attrs)
    /// and atomically publishes via Manifest CAS.
    async fn index_namespace(&self, ns: &str) -> Result<Option<IndexPointer>>;
}

#[async_trait]
pub trait QueryEngine: Send + Sync + 'static {
    async fn upsert(&self, ns: &str, docs: Vec<Document>) -> Result<WalSeq>;
    async fn delete(&self, ns: &str, ids: Vec<DocId>) -> Result<WalSeq>;
    async fn query(&self, req: QueryRequest) -> Result<QueryResponse>;
    async fn branch(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest>;
}
```

---

## 7. Pluggable Semantic Embedding Providers (`floe-server`, added in v0.7)

```rust
#[async_trait]
pub trait Embedder: Send + Sync + 'static {
    /// Generates one embedding vector per input string in matching order.
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Output vector dimensionality produced by this provider/model.
    fn dim(&self) -> usize;

    /// Canonical provider identifier (`"hash"`, `"openai-compat"`, `"ollama"`).
    fn provider_name(&self) -> &str;
}
```

- Built-in implementations:
  1. `HashEmbedder` (`provider_name() == "hash"`, default `128d` deterministic offline fallback).
  2. `OpenAiCompatEmbedder` (`provider_name() == "openai-compat"`, OpenAI `/v1/embeddings` compatible with batching, concurrency limits, and exponential retry on HTTP 429/5xx).
  3. `OllamaEmbedder` (`provider_name() == "ollama"`, native `/api/embed` batch support).
- MCP `index_directory` MUST initialize new namespace schemas using `embedder.dim()` and validate `manifest.schema.vector_dim == embedder.dim()` on existing namespaces.
