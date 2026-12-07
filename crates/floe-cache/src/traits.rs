use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{CacheStatsSnapshot, Result};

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
    async fn evict_ram(&self);
    async fn evict_all(&self);
    fn cache_stats(&self) -> CacheStatsSnapshot;
}
