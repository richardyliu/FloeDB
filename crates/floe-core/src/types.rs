use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextQuery {
    pub field: String,
    pub query: String,
    #[serde(default)]
    pub boost: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsistencyLevel {
    #[default]
    Strong,
    Eventual,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionStrategy {
    Rrf {
        k: f32,
    },
    Weighted {
        vector_weight: f32,
        text_weight: f32,
    },
}

impl Default for FusionStrategy {
    fn default() -> Self {
        Self::Rrf { k: 60.0 }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheTierHits {
    pub ram_hits: u64,
    pub nvme_hits: u64,
    pub obj_store_hits: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QueryExecutionStats {
    pub elapsed_ms: f64,
    pub cache_tier_hits: CacheTierHits,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub wal_docs_scanned: usize,
    pub clusters_probed: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryRequest {
    pub namespace: NamespaceId,
    pub vector: Option<Vec<f32>>,
    pub text_query: Option<TextQuery>,
    pub filter: Option<FilterExpr>,
    pub top_k: usize,
    pub n_probe: Option<usize>,
    pub consistency: ConsistencyLevel,
    pub include_attributes: bool,
    pub include_vectors: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryHit {
    pub id: DocId,
    pub score: f32,
    pub attributes: Option<BTreeMap<String, AttrValue>>,
    pub vector: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryResponse {
    pub hits: Vec<QueryHit>,
    pub stats: QueryExecutionStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributeType {
    String,
    I64,
    F64,
    Bool,
    StringList,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttributeSchema {
    #[serde(rename = "type")]
    pub attr_type: AttributeType,
    pub filterable: bool,
    pub fts: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamespaceSchema {
    pub vector_dim: usize,
    pub metric: DistanceMetric,
    pub attributes: BTreeMap<String, AttributeSchema>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexPointer {
    pub index_id: String,
    pub prefix: String,
    pub indexed_wal_seq: WalSeq,
    pub doc_count: u64,
    pub cluster_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParentBranch {
    pub source_namespace: NamespaceId,
    pub branched_at_wal_seq: WalSeq,
    pub branched_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalFileMeta {
    pub seq: WalSeq,
    pub key: String,
    pub byte_len: u64,
    pub op_count: u32,
    pub created_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedIndex {
    pub prefix: String,
    pub retired_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedWal {
    pub key: String,
    pub retired_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema_version: u32,
    pub namespace: NamespaceId,
    pub generation: u64,
    pub latest_wal_seq: WalSeq,
    pub indexed_wal_seq: WalSeq,
    pub schema: NamespaceSchema,
    pub active_index: Option<IndexPointer>,
    pub parent_branch: Option<ParentBranch>,
    pub wal_files: Vec<WalFileMeta>,
    pub retained_indexes: Vec<RetainedIndex>,
    #[serde(default)]
    pub retained_wals: Vec<RetainedWal>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexMeta {
    pub index_id: String,
    pub schema_version: u32,
    pub indexed_wal_seq: WalSeq,
    pub doc_count: u64,
    pub cluster_count: u32,
    pub vector_dim: usize,
    pub metric: DistanceMetric,
    pub quantization: String,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_layout: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WalOp {
    Upsert {
        id: DocId,
        vector: Vec<f32>,
        attributes: BTreeMap<String, AttrValue>,
    },
    DeleteTombstone {
        id: DocId,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WalSegment {
    pub seq: WalSeq,
    pub created_at_ms: u64,
    pub ops: Vec<WalOp>,
}

#[derive(Debug, Clone, Default)]
pub struct ClusterFilterMask {
    pub allowed_clusters: roaring::RoaringBitmap,
    pub per_cluster_slots: BTreeMap<u32, roaring::RoaringBitmap>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoredInternalDoc {
    pub doc_id: DocId,
    pub internal_id: u32,
    pub wal_seq: WalSeq,
    pub score: f32,
    pub attributes: Option<BTreeMap<String, AttrValue>>,
    pub vector: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStatsSnapshot {
    pub ram_hits: u64,
    pub ram_misses: u64,
    pub ram_bytes_used: u64,
    pub nvme_hits: u64,
    pub nvme_misses: u64,
    pub nvme_bytes_used: u64,
    pub obj_store_fetches: u64,
    pub singleflight_coalesced: u64,
}
