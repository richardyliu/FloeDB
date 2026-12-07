use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{ETag, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct GetResult {
    pub bytes: Bytes,
    pub etag: ETag,
}

#[derive(Debug, Clone)]
pub struct PutResult {
    pub etag: ETag,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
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
    async fn put_if_match(&self, key: &str, bytes: Bytes, expected_etag: &str)
        -> Result<PutResult>;

    async fn delete(&self, key: &str) -> Result<()>;
    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>>;
}
