//! Floe 3-tier Pufferfish cache (RAM + NVMe + ObjectStorage) with Singleflight coalescing.

mod lru;
mod nvme;
pub mod tiered;
pub mod traits;

pub use floe_core::CacheStatsSnapshot;
pub use nvme::DEFAULT_NVME_CHUNK_SIZE;
pub use tiered::{TieredCacheConfig, TieredCacheObjectStore};
pub use traits::{CacheLayer, CacheTier, CachedRangeResponse};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;
    use std::time::Duration;

    use bytes::Bytes;
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, LatencyProfile, ObjectStore};
    use tempfile::tempdir;
    use tokio::sync::Barrier;

    use super::*;

    #[tokio::test]
    async fn three_tier_staircase_evict_ram_vs_evict_all() {
        let dir = tempdir().expect("tempdir");
        let backing = Arc::new(InstrumentedObjectStore::with_latency(
            InMemoryObjectStore::new(),
            LatencyProfile::new(Duration::from_millis(15), Duration::from_millis(0)),
        ));
        let key = "namespaces/demo/indexes/01ABC/postings.bin";
        let payload = Bytes::from(vec![0xABu8; 4096]);
        backing
            .put_if_not_exists(key, payload.clone())
            .await
            .expect("put postings");
        backing.reset_metrics();

        let cache = TieredCacheObjectStore::new(
            Arc::clone(&backing),
            TieredCacheConfig {
                ram_capacity_bytes: 1024 * 1024,
                nvme_capacity_bytes: 4 * 1024 * 1024,
                nvme_dir: Some(dir.path().to_path_buf()),
                chunk_size: 256 * 1024,
            },
        )
        .expect("init tiered cache");

        // 1. Cold fetch -> ObjectStorage
        let r_cold = cache
            .get_immutable_range(key, 128..1152)
            .await
            .expect("cold range");
        assert_eq!(r_cold.served_from, CacheTier::ObjectStorage);
        assert_eq!(r_cold.bytes, payload.slice(128..1152));
        assert_eq!(backing.snapshot().get_range_count, 1);

        // 2. Hot fetch -> Ram (0 object store calls)
        let r_hot = cache
            .get_immutable_range(key, 128..1152)
            .await
            .expect("hot range");
        assert_eq!(r_hot.served_from, CacheTier::Ram);
        assert_eq!(r_hot.bytes, payload.slice(128..1152));
        assert_eq!(backing.snapshot().get_range_count, 1);

        // 3. Evict RAM ONLY -> Warm fetch hits NvmeDisk (0 object store calls)
        cache.evict_ram().await;
        assert_eq!(cache.cache_stats().ram_bytes_used, 0);
        assert!(cache.cache_stats().nvme_bytes_used > 0);

        let r_warm = cache
            .get_immutable_range(key, 128..1152)
            .await
            .expect("warm range");
        assert_eq!(r_warm.served_from, CacheTier::NvmeDisk);
        assert_eq!(r_warm.bytes, payload.slice(128..1152));
        assert_eq!(backing.snapshot().get_range_count, 1);

        // 4. Evict ALL -> Cold again -> hits ObjectStorage
        cache.evict_all().await;
        assert_eq!(cache.cache_stats().ram_bytes_used, 0);
        assert_eq!(cache.cache_stats().nvme_bytes_used, 0);

        let r_cold2 = cache
            .get_immutable_range(key, 128..1152)
            .await
            .expect("cold again");
        assert_eq!(r_cold2.served_from, CacheTier::ObjectStorage);
        assert_eq!(backing.snapshot().get_range_count, 2);
    }

    #[tokio::test]
    async fn singleflight_50_way_coalescing_on_cold_miss() {
        let dir = tempdir().expect("tempdir");
        let backing = Arc::new(InstrumentedObjectStore::with_latency(
            InMemoryObjectStore::new(),
            LatencyProfile::new(Duration::from_millis(25), Duration::from_millis(0)),
        ));
        let key = "namespaces/herd/indexes/01XYZ/centroids.bin";
        let payload = Bytes::from(vec![0x5Au8; 16_384]);
        backing
            .put_if_not_exists(key, payload.clone())
            .await
            .expect("put centroids");
        backing.reset_metrics();

        let cache = Arc::new(
            TieredCacheObjectStore::new(
                Arc::clone(&backing),
                TieredCacheConfig::default().with_nvme_dir(dir.path()),
            )
            .expect("cache"),
        );

        let barrier = Arc::new(Barrier::new(50));
        let mut handles = Vec::with_capacity(50);
        for _ in 0..50 {
            let c = Arc::clone(&cache);
            let b = Arc::clone(&barrier);
            handles.push(tokio::spawn(async move {
                b.wait().await;
                c.get_immutable_full(key).await.expect("get_immutable_full")
            }));
        }

        for h in handles {
            let resp = h.await.expect("join");
            assert_eq!(resp.bytes, payload);
        }

        let store_snap = backing.snapshot();
        assert_eq!(
            store_snap.get_count, 1,
            "50-way concurrent cold miss must hit ObjectStore exactly once"
        );
        assert_eq!(store_snap.bytes_read, payload.len() as u64);

        let cache_snap = cache.cache_stats();
        assert_eq!(cache_snap.obj_store_fetches, 1);
        assert_eq!(cache_snap.singleflight_coalesced, 49);
    }

    #[tokio::test]
    async fn nvme_crc32c_corruption_falls_back_to_object_store() {
        let dir = tempdir().expect("tempdir");
        let backing = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let key = "namespaces/corrupt/indexes/01ABC/postings.bin";
        let payload = Bytes::from(vec![0x7Eu8; 2048]);
        backing
            .put_if_not_exists(key, payload.clone())
            .await
            .expect("put");
        backing.reset_metrics();

        let cache = TieredCacheObjectStore::new(
            Arc::clone(&backing),
            TieredCacheConfig::default().with_nvme_dir(dir.path()),
        )
        .expect("cache");

        // Warm NVMe
        let first = cache.get_immutable_range(key, 0..1024).await.expect("cold");
        assert_eq!(first.served_from, CacheTier::ObjectStorage);
        assert_eq!(backing.snapshot().get_range_count, 1);

        // Evict RAM so next read goes to NVMe
        cache.evict_ram().await;

        // Corrupt the .chunk file on NVMe disk
        let mut chunk_files = Vec::new();
        for entry in fs::read_dir(dir.path()).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.extension().and_then(|e| e.to_str()) == Some("chunk") {
                chunk_files.push(p);
            }
        }
        assert_eq!(chunk_files.len(), 1);
        let mut bytes = fs::read(&chunk_files[0]).expect("read chunk");
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        fs::write(&chunk_files[0], &bytes).expect("write corrupt chunk");

        // Read must NOT fail; it deletes the corrupt chunk and refetches cleanly from ObjectStore!
        let recovered = cache
            .get_immutable_range(key, 0..1024)
            .await
            .expect("fallback on corrupt nvme");
        assert_eq!(recovered.served_from, CacheTier::ObjectStorage);
        assert_eq!(recovered.bytes, payload.slice(0..1024));
        assert_eq!(backing.snapshot().get_range_count, 2);

        // Subsequent warm read succeeds from repaired NVMe chunk!
        cache.evict_ram().await;
        let repaired = cache
            .get_immutable_range(key, 0..1024)
            .await
            .expect("repaired nvme");
        assert_eq!(repaired.served_from, CacheTier::NvmeDisk);
        assert_eq!(backing.snapshot().get_range_count, 2);
    }

    #[tokio::test]
    async fn ram_and_nvme_quota_eviction_and_manifest_bypass() {
        let dir = tempdir().expect("tempdir");
        let backing = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let key1 = "namespaces/evict/indexes/01A/postings.bin";
        let key2 = "namespaces/evict/indexes/01B/postings.bin";
        let manifest_k = "namespaces/evict/manifest.json";

        backing
            .put_if_not_exists(key1, Bytes::from(vec![1u8; 600]))
            .await
            .unwrap();
        backing
            .put_if_not_exists(key2, Bytes::from(vec![2u8; 600]))
            .await
            .unwrap();
        backing
            .put(manifest_k, Bytes::from_static(b"{\"generation\":1}"))
            .await
            .unwrap();
        backing.reset_metrics();

        let cache = TieredCacheObjectStore::new(
            Arc::clone(&backing),
            TieredCacheConfig {
                ram_capacity_bytes: 800,
                nvme_capacity_bytes: 900,
                nvme_dir: Some(dir.path().to_path_buf()),
                chunk_size: 256 * 1024,
            },
        )
        .expect("cache");

        cache.get_immutable_full(key1).await.unwrap();
        assert!(cache.cache_stats().ram_bytes_used <= 800);
        assert!(cache.cache_stats().nvme_bytes_used <= 900);

        cache.get_immutable_full(key2).await.unwrap();
        assert!(cache.cache_stats().ram_bytes_used <= 800);
        assert!(cache.cache_stats().nvme_bytes_used <= 900);

        // Mutable manifest.json MUST bypass CacheLayer via ObjectStore trait
        let m1 = cache.get(manifest_k).await.unwrap();
        assert_eq!(m1.bytes, Bytes::from_static(b"{\"generation\":1}"));
        backing
            .put(manifest_k, Bytes::from_static(b"{\"generation\":2}"))
            .await
            .unwrap();
        let m2 = cache.get(manifest_k).await.unwrap();
        assert_eq!(m2.bytes, Bytes::from_static(b"{\"generation\":2}"));
    }
}
