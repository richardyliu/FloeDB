use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use dashmap::DashMap;
use floe_core::{is_immutable_key, CacheStatsSnapshot, FloeError, Result};
use floe_storage::{GetResult, ObjectStore, PutResult};
use parking_lot::Mutex;
use tokio::sync::watch;

use crate::lru::ByteBoundedLru;
use crate::nvme::{CacheKey, NvmeChunkStore};
use crate::traits::{CacheLayer, CacheTier, CachedRangeResponse};

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct CacheLine64([u8; 64]);

const _: () = assert!(std::mem::size_of::<CacheLine64>() == 64);
const _: () = assert!(std::mem::align_of::<CacheLine64>() == 64);

struct Aligned64Buffer {
    lines: Vec<CacheLine64>,
    len: usize,
}

impl AsRef<[u8]> for Aligned64Buffer {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        let cap = self.lines.len().saturating_mul(64);
        let len = self.len.min(cap);
        if len == 0 {
            return &[];
        }
        // SAFETY: `CacheLine64` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with size 64
        // and no padding, and `len <= self.lines.len() * 64` initialized bytes.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast::<u8>(), len) }
    }
}

fn copy_to_aligned_64(src: &[u8]) -> Bytes {
    if src.is_empty() {
        return Bytes::new();
    }
    let num_lines = src.len().div_ceil(64);
    let mut lines = vec![CacheLine64([0u8; 64]); num_lines];
    for (dst, chunk) in lines.iter_mut().zip(src.chunks(64)) {
        dst.0[..chunk.len()].copy_from_slice(chunk);
    }
    Bytes::from_owner(Aligned64Buffer {
        lines,
        len: src.len(),
    })
}

#[inline]
fn ensure_aligned_64(bytes: Bytes) -> Bytes {
    if bytes.is_empty() || (bytes.as_ptr() as usize).is_multiple_of(64) {
        bytes
    } else {
        copy_to_aligned_64(&bytes)
    }
}

fn assemble_aligned_64(parts: &[CachedRangeResponse], total_len: usize) -> Bytes {
    if total_len == 0 {
        return Bytes::new();
    }
    let num_lines = total_len.div_ceil(64);
    let mut lines = vec![CacheLine64([0u8; 64]); num_lines];
    let mut offset = 0usize;
    for part in parts {
        let mut slice = part.bytes.as_ref();
        while !slice.is_empty() {
            let line_idx = offset / 64;
            let line_off = offset % 64;
            let take = (64 - line_off).min(slice.len());
            lines[line_idx].0[line_off..line_off + take].copy_from_slice(&slice[..take]);
            slice = &slice[take..];
            offset += take;
        }
    }
    Bytes::from_owner(Aligned64Buffer { lines, len: offset })
}

#[derive(Debug, Clone)]
pub struct TieredCacheConfig {
    pub ram_capacity_bytes: u64,
    pub nvme_capacity_bytes: u64,
    pub nvme_dir: Option<PathBuf>,
    pub chunk_size: u64,
}

impl Default for TieredCacheConfig {
    fn default() -> Self {
        Self {
            ram_capacity_bytes: 512 * 1024 * 1024,
            nvme_capacity_bytes: 4 * 1024 * 1024 * 1024,
            nvme_dir: None,
            chunk_size: 256 * 1024,
        }
    }
}

impl TieredCacheConfig {
    pub fn with_nvme_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.nvme_dir = Some(dir.into());
        self
    }
}

type SharedFetchResult = std::result::Result<Bytes, Arc<FloeError>>;

struct InFlightSlot {
    tx: watch::Sender<Option<SharedFetchResult>>,
}

struct SingleflightLeaderGuard<'a> {
    map: &'a DashMap<CacheKey, Arc<InFlightSlot>>,
    key: &'a CacheKey,
    tx: &'a watch::Sender<Option<SharedFetchResult>>,
    completed: bool,
}

impl Drop for SingleflightLeaderGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.map.remove(self.key);
            let _ = self.tx.send(Some(Err(Arc::new(FloeError::Storage(
                "singleflight leader cancelled".to_string(),
            )))));
        }
    }
}

#[derive(Default)]
struct CacheCounters {
    ram_hits: AtomicU64,
    ram_misses: AtomicU64,
    nvme_hits: AtomicU64,
    nvme_misses: AtomicU64,
    obj_store_fetches: AtomicU64,
    singleflight_coalesced: AtomicU64,
    bytes_from_ram: AtomicU64,
    bytes_from_nvme: AtomicU64,
    bytes_from_obj_store: AtomicU64,
}

/// Three-tier Pufferfish cache (RAM LRU -> Local NVMe Chunk Cache -> ObjectStore)
/// with per-chunk Singleflight coalescing.
pub struct TieredCacheObjectStore<S: ObjectStore> {
    inner: Arc<S>,
    config: TieredCacheConfig,
    ram: Mutex<ByteBoundedLru<CacheKey>>,
    nvme: Option<Arc<NvmeChunkStore>>,
    inflight: DashMap<CacheKey, Arc<InFlightSlot>>,
    counters: CacheCounters,
}

impl<S: ObjectStore> std::fmt::Debug for TieredCacheObjectStore<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TieredCacheObjectStore")
            .field("config", &self.config)
            .field("stats", &self.cache_stats())
            .finish()
    }
}

impl<S: ObjectStore> TieredCacheObjectStore<S> {
    pub fn new(inner: Arc<S>, config: TieredCacheConfig) -> Result<Self> {
        let nvme = match &config.nvme_dir {
            Some(dir) => Some(Arc::new(NvmeChunkStore::new(
                dir.clone(),
                config.nvme_capacity_bytes,
            )?)),
            None => None,
        };
        Ok(Self {
            inner,
            ram: Mutex::new(ByteBoundedLru::new(config.ram_capacity_bytes)),
            config,
            nvme,
            inflight: DashMap::new(),
            counters: CacheCounters::default(),
        })
    }

    pub fn with_ram_only(inner: Arc<S>, ram_capacity_bytes: u64) -> Self {
        Self {
            inner,
            config: TieredCacheConfig {
                ram_capacity_bytes,
                nvme_capacity_bytes: 0,
                nvme_dir: None,
                chunk_size: 256 * 1024,
            },
            ram: Mutex::new(ByteBoundedLru::new(ram_capacity_bytes)),
            nvme: None,
            inflight: DashMap::new(),
            counters: CacheCounters::default(),
        }
    }

    pub fn inner(&self) -> &Arc<S> {
        &self.inner
    }

    pub fn config(&self) -> &TieredCacheConfig {
        &self.config
    }

    pub fn bytes_from_ram(&self) -> u64 {
        self.counters.bytes_from_ram.load(Ordering::Relaxed)
    }

    pub fn bytes_from_nvme(&self) -> u64 {
        self.counters.bytes_from_nvme.load(Ordering::Relaxed)
    }

    pub fn bytes_from_obj_store(&self) -> u64 {
        self.counters.bytes_from_obj_store.load(Ordering::Relaxed)
    }

    pub fn reset_stats(&self) {
        self.counters.ram_hits.store(0, Ordering::Relaxed);
        self.counters.ram_misses.store(0, Ordering::Relaxed);
        self.counters.nvme_hits.store(0, Ordering::Relaxed);
        self.counters.nvme_misses.store(0, Ordering::Relaxed);
        self.counters.obj_store_fetches.store(0, Ordering::Relaxed);
        self.counters
            .singleflight_coalesced
            .store(0, Ordering::Relaxed);
        self.counters.bytes_from_ram.store(0, Ordering::Relaxed);
        self.counters.bytes_from_nvme.store(0, Ordering::Relaxed);
        self.counters
            .bytes_from_obj_store
            .store(0, Ordering::Relaxed);
    }

    async fn fetch_chunk_with_singleflight(
        &self,
        cache_key: CacheKey,
        populate_ram: bool,
    ) -> Result<CachedRangeResponse> {
        // Tier 1: RAM cache check
        if let Some(bytes) = self.ram.lock().get(&cache_key) {
            self.counters.ram_hits.fetch_add(1, Ordering::Relaxed);
            self.counters
                .bytes_from_ram
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return Ok(CachedRangeResponse {
                bytes,
                served_from: CacheTier::Ram,
            });
        }
        self.counters.ram_misses.fetch_add(1, Ordering::Relaxed);

        // Tier 2: Local NVMe chunk cache check
        if let Some(nvme) = &self.nvme {
            let nvme_clone = Arc::clone(nvme);
            let key_clone = cache_key.clone();
            let nvme_hit = tokio::task::spawn_blocking(move || nvme_clone.get(&key_clone))
                .await
                .map_err(|e| FloeError::Storage(format!("NVMe cache task failed: {e}")))?;
            if let Some(bytes) = nvme_hit {
                self.counters.nvme_hits.fetch_add(1, Ordering::Relaxed);
                self.counters
                    .bytes_from_nvme
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
                let aligned = if populate_ram {
                    let a = ensure_aligned_64(bytes);
                    self.ram.lock().insert(cache_key, a.clone());
                    a
                } else {
                    bytes
                };
                return Ok(CachedRangeResponse {
                    bytes: aligned,
                    served_from: CacheTier::NvmeDisk,
                });
            }
            self.counters.nvme_misses.fetch_add(1, Ordering::Relaxed);
        }

        // Tier 3: ObjectStore fallback with Singleflight coalescing
        enum Role {
            Leader(Arc<InFlightSlot>),
            Follower(watch::Receiver<Option<SharedFetchResult>>),
        }

        let role = {
            use dashmap::mapref::entry::Entry;
            match self.inflight.entry(cache_key.clone()) {
                Entry::Occupied(occ) => {
                    let rx = occ.get().tx.subscribe();
                    Role::Follower(rx)
                }
                Entry::Vacant(vac) => {
                    let (tx, _rx) = watch::channel(None);
                    let slot = Arc::new(InFlightSlot { tx });
                    vac.insert(Arc::clone(&slot));
                    Role::Leader(slot)
                }
            }
        };

        match role {
            Role::Follower(mut rx) => {
                self.counters
                    .singleflight_coalesced
                    .fetch_add(1, Ordering::Relaxed);
                let _ = rx.wait_for(|v| v.is_some()).await;
                let res = rx.borrow().clone().ok_or_else(|| {
                    FloeError::Storage("singleflight channel closed without result".to_string())
                })?;
                match res {
                    Ok(bytes) => Ok(CachedRangeResponse {
                        bytes,
                        served_from: CacheTier::ObjectStorage,
                    }),
                    Err(arc_err) => Err(clone_error(&arc_err)),
                }
            }
            Role::Leader(slot) => {
                let mut guard = SingleflightLeaderGuard {
                    map: &self.inflight,
                    key: &cache_key,
                    tx: &slot.tx,
                    completed: false,
                };

                self.counters
                    .obj_store_fetches
                    .fetch_add(1, Ordering::Relaxed);

                let fetch_res: Result<Bytes> = match &cache_key {
                    CacheKey::Full(k) => self.inner.get(k).await.map(|r| r.bytes),
                    CacheKey::Range { key, start, end } => {
                        self.inner.get_range(key, *start..*end).await
                    }
                };

                match fetch_res {
                    Ok(bytes) => {
                        self.counters
                            .bytes_from_obj_store
                            .fetch_add(bytes.len() as u64, Ordering::Relaxed);

                        // Populate NVMe (best effort) and RAM before removing from `inflight`.
                        if let Some(nvme) = &self.nvme {
                            let nvme_clone = Arc::clone(nvme);
                            let key_clone = cache_key.clone();
                            let bytes_clone = bytes.clone();
                            let _ = tokio::task::spawn_blocking(move || {
                                if let Err(e) = nvme_clone.put(&key_clone, &bytes_clone) {
                                    tracing::warn!(error = %e, "failed to write NVMe cache chunk");
                                }
                            })
                            .await;
                        }
                        let aligned = if populate_ram {
                            let a = ensure_aligned_64(bytes);
                            self.ram.lock().insert(cache_key.clone(), a.clone());
                            a
                        } else {
                            bytes
                        };

                        self.inflight.remove(&cache_key);
                        let _ = slot.tx.send(Some(Ok(aligned.clone())));
                        guard.completed = true;

                        Ok(CachedRangeResponse {
                            bytes: aligned,
                            served_from: CacheTier::ObjectStorage,
                        })
                    }
                    Err(err) => {
                        let arc_err = Arc::new(err);
                        self.inflight.remove(&cache_key);
                        let _ = slot.tx.send(Some(Err(Arc::clone(&arc_err))));
                        guard.completed = true;
                        Err(clone_error(&arc_err))
                    }
                }
            }
        }
    }

    fn split_range(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        let len = end.saturating_sub(start);
        if len == 0 {
            return Vec::new();
        }
        let chunk_size = self.config.chunk_size;
        if chunk_size == 0 || len <= chunk_size {
            return vec![(start, end)];
        }
        let mut ranges = Vec::new();
        let mut cur = start;
        while cur < end {
            let next_boundary = ((cur / chunk_size) + 1).saturating_mul(chunk_size);
            let sub_end = next_boundary.min(end);
            ranges.push((cur, sub_end));
            cur = sub_end;
        }
        ranges
    }
}

#[async_trait]
impl<S: ObjectStore> CacheLayer for TieredCacheObjectStore<S> {
    async fn get_immutable_range(
        &self,
        key: &str,
        range: std::ops::Range<u64>,
    ) -> Result<CachedRangeResponse> {
        if range.start > range.end {
            return Err(FloeError::InvalidQuery(format!(
                "invalid byte range {range:?} for {key}"
            )));
        }
        if range.start == range.end {
            return Ok(CachedRangeResponse {
                bytes: Bytes::new(),
                served_from: CacheTier::Ram,
            });
        }

        // Fast-path 1: if the full object is already cached in RAM, slice zero-copy.
        if let Some(full) = self.ram.lock().get(&CacheKey::Full(key.to_string())) {
            let full_len = full.len() as u64;
            if range.end > full_len {
                return Err(FloeError::Storage(format!(
                    "byte range {range:?} exceeds object length {full_len} for {key}"
                )));
            }
            self.counters.ram_hits.fetch_add(1, Ordering::Relaxed);
            let slice = full.slice(range.start as usize..range.end as usize);
            self.counters
                .bytes_from_ram
                .fetch_add(slice.len() as u64, Ordering::Relaxed);
            return Ok(CachedRangeResponse {
                bytes: slice,
                served_from: CacheTier::Ram,
            });
        }

        let sub_ranges = self.split_range(range.start, range.end);
        if sub_ranges.len() == 1 {
            let (s, e) = sub_ranges[0];
            return self
                .fetch_chunk_with_singleflight(
                    CacheKey::Range {
                        key: key.to_string(),
                        start: s,
                        end: e,
                    },
                    true,
                )
                .await;
        }

        // Fast-path 2: check full logical Range in RAM first so hot multi-chunk RAM hits
        // perform a single O(1) lookup + Bytes::clone() with zero chunk splitting/reassembly.
        let logical_key = CacheKey::Range {
            key: key.to_string(),
            start: range.start,
            end: range.end,
        };
        if let Some(bytes) = self.ram.lock().get(&logical_key) {
            self.counters.ram_hits.fetch_add(1, Ordering::Relaxed);
            self.counters
                .bytes_from_ram
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            return Ok(CachedRangeResponse {
                bytes,
                served_from: CacheTier::Ram,
            });
        }

        let total_len = (range.end - range.start) as usize;
        let parts = futures::future::try_join_all(sub_ranges.into_iter().map(|(s, e)| {
            self.fetch_chunk_with_singleflight(
                CacheKey::Range {
                    key: key.to_string(),
                    start: s,
                    end: e,
                },
                false,
            )
        }))
        .await?;

        let mut worst_tier = CacheTier::Ram;
        for part in &parts {
            worst_tier = combine_tier(worst_tier, part.served_from);
        }
        let aligned = assemble_aligned_64(&parts, total_len);
        self.ram.lock().insert(logical_key, aligned.clone());

        Ok(CachedRangeResponse {
            bytes: aligned,
            served_from: worst_tier,
        })
    }

    async fn get_immutable_full(&self, key: &str) -> Result<CachedRangeResponse> {
        self.fetch_chunk_with_singleflight(CacheKey::Full(key.to_string()), true)
            .await
    }

    async fn evict_ram(&self) {
        self.ram.lock().clear();
    }

    async fn evict_all(&self) {
        self.ram.lock().clear();
        if let Some(nvme) = &self.nvme {
            let nvme_clone = Arc::clone(nvme);
            let _ = tokio::task::spawn_blocking(move || nvme_clone.clear()).await;
        }
    }

    fn cache_stats(&self) -> CacheStatsSnapshot {
        CacheStatsSnapshot {
            ram_hits: self.counters.ram_hits.load(Ordering::Relaxed),
            ram_misses: self.counters.ram_misses.load(Ordering::Relaxed),
            ram_bytes_used: self.ram.lock().bytes_used(),
            nvme_hits: self.counters.nvme_hits.load(Ordering::Relaxed),
            nvme_misses: self.counters.nvme_misses.load(Ordering::Relaxed),
            nvme_bytes_used: self.nvme.as_ref().map_or(0, |n| n.bytes_used()),
            obj_store_fetches: self.counters.obj_store_fetches.load(Ordering::Relaxed),
            singleflight_coalesced: self.counters.singleflight_coalesced.load(Ordering::Relaxed),
        }
    }
}

/// Implements [`ObjectStore`] so [`TieredCacheObjectStore`] can transparently accelerate immutable
/// object reads (`*/wal/*`, `*/indexes/*`) while passing mutable `manifest.json` and all writes
/// directly through to the underlying `ObjectStore` (upholding Invariant 4).
#[async_trait]
impl<S: ObjectStore> ObjectStore for TieredCacheObjectStore<S> {
    async fn get(&self, key: &str) -> Result<GetResult> {
        if is_immutable_key(key) {
            let resp = self.get_immutable_full(key).await?;
            Ok(GetResult {
                bytes: resp.bytes,
                etag: "immutable-cached".to_string(),
            })
        } else {
            self.inner.get(key).await
        }
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        if is_immutable_key(key) {
            Ok(self.get_immutable_range(key, range).await?.bytes)
        } else {
            self.inner.get_range(key, range).await
        }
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

fn combine_tier(a: CacheTier, b: CacheTier) -> CacheTier {
    match (a, b) {
        (CacheTier::ObjectStorage, _) | (_, CacheTier::ObjectStorage) => CacheTier::ObjectStorage,
        (CacheTier::NvmeDisk, _) | (_, CacheTier::NvmeDisk) => CacheTier::NvmeDisk,
        _ => CacheTier::Ram,
    }
}

fn clone_error(err: &FloeError) -> FloeError {
    match err {
        FloeError::NotFound { key } => FloeError::NotFound { key: key.clone() },
        FloeError::PreconditionFailed { key, expected } => FloeError::PreconditionFailed {
            key: key.clone(),
            expected: expected.clone(),
        },
        FloeError::CorruptData { key, reason } => FloeError::CorruptData {
            key: key.clone(),
            reason: reason.clone(),
        },
        FloeError::SchemaMismatch { namespace, reason } => FloeError::SchemaMismatch {
            namespace: namespace.clone(),
            reason: reason.clone(),
        },
        FloeError::InvalidQuery(s) => FloeError::InvalidQuery(s.clone()),
        FloeError::NamespaceAlreadyExists(s) => FloeError::NamespaceAlreadyExists(s.clone()),
        FloeError::Storage(s) => FloeError::Storage(s.clone()),
        FloeError::Io(e) => FloeError::Io(std::io::Error::new(e.kind(), e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, ObjectStore};
    use tempfile::tempdir;

    use super::*;

    #[tokio::test]
    async fn multi_chunk_ram_hit_is_single_lookup_and_64_byte_aligned() {
        let dir = tempdir().expect("tempdir");
        let backing = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let key = "namespaces/align/indexes/01ABC/postings.bin";
        let payload = Bytes::from((0..5000u32).map(|i| (i % 251) as u8).collect::<Vec<u8>>());
        backing
            .put_if_not_exists(key, payload.clone())
            .await
            .expect("put");
        backing.reset_metrics();

        let cache = TieredCacheObjectStore::new(
            Arc::clone(&backing),
            TieredCacheConfig {
                ram_capacity_bytes: 1024 * 1024,
                nvme_capacity_bytes: 4 * 1024 * 1024,
                nvme_dir: Some(dir.path().to_path_buf()),
                chunk_size: 1024,
            },
        )
        .expect("cache");

        // Unaligned start/end spanning 3 chunks (501..2703).
        let cold = cache
            .get_immutable_range(key, 501..2703)
            .await
            .expect("cold multi-chunk");
        assert_eq!(cold.served_from, CacheTier::ObjectStorage);
        assert_eq!(cold.bytes, payload.slice(501..2703));
        assert_eq!((cold.bytes.as_ptr() as usize) % 64, 0);
        assert_eq!(backing.snapshot().get_range_count, 3);

        // Hot RAM hit must be a single lookup (ram_hits increases by exactly 1) & 64B-aligned.
        let ram_hits_before = cache.cache_stats().ram_hits;
        let hot = cache
            .get_immutable_range(key, 501..2703)
            .await
            .expect("hot multi-chunk");
        assert_eq!(hot.served_from, CacheTier::Ram);
        assert_eq!(hot.bytes, payload.slice(501..2703));
        assert_eq!((hot.bytes.as_ptr() as usize) % 64, 0);
        assert_eq!(hot.bytes.as_ptr(), cold.bytes.as_ptr());
        assert_eq!(cache.cache_stats().ram_hits, ram_hits_before + 1);
        assert_eq!(backing.snapshot().get_range_count, 3);

        // Evict RAM -> NVMe serves all 3 chunks with 0 ObjectStore calls, re-populating aligned RAM.
        cache.evict_ram().await;
        assert_eq!(cache.cache_stats().ram_bytes_used, 0);
        let warm = cache
            .get_immutable_range(key, 501..2703)
            .await
            .expect("warm multi-chunk");
        assert_eq!(warm.served_from, CacheTier::NvmeDisk);
        assert_eq!(warm.bytes, payload.slice(501..2703));
        assert_eq!((warm.bytes.as_ptr() as usize) % 64, 0);
        assert_eq!(backing.snapshot().get_range_count, 3);
    }
}
