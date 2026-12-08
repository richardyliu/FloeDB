//! Floe object storage adapters, CAS primitives, and instrumentation.

pub mod instrumented;
pub mod local;
pub mod memory;
pub mod remote;
pub mod traits;

pub use instrumented::{InstrumentedObjectStore, LatencyProfile, StragglerProfile};
pub use local::LocalFsObjectStore;
pub use memory::InMemoryObjectStore;
pub use remote::{HedgeConfig, HedgeStatsSnapshot, HedgedObjectStore, RemoteObjectStore, S3Config};
pub use traits::{GetResult, ObjectStore, ObjectStoreMetricsSnapshot, PutResult};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use bytes::Bytes;
    use floe_core::FloeError;
    use tempfile::tempdir;

    use super::*;

    async fn run_cas_contract_suite(store: &dyn ObjectStore) {
        let key = "namespaces/test/manifest.json";
        assert!(matches!(
            store.get(key).await,
            Err(FloeError::NotFound { .. })
        ));

        let put1 = store
            .put_if_not_exists(key, Bytes::from_static(b"v1"))
            .await
            .expect("initial create");

        assert!(matches!(
            store
                .put_if_not_exists(key, Bytes::from_static(b"v1b"))
                .await,
            Err(FloeError::PreconditionFailed { .. })
        ));

        let got1 = store.get(key).await.expect("get v1");
        assert_eq!(got1.bytes, Bytes::from_static(b"v1"));
        assert_eq!(got1.etag, put1.etag);

        assert!(matches!(
            store
                .put_if_match(key, Bytes::from_static(b"bad"), "wrong-etag")
                .await,
            Err(FloeError::PreconditionFailed { .. })
        ));

        let put2 = store
            .put_if_match(key, Bytes::from_static(b"v2-payload"), &put1.etag)
            .await
            .expect("cas v2");
        assert_ne!(put2.etag, put1.etag);

        let range = store.get_range(key, 3..10).await.expect("range read");
        assert_eq!(range, Bytes::from_static(b"payload"));

        let listed = store.list_prefix("namespaces/test/").await.expect("list");
        assert_eq!(listed, vec![key.to_string()]);

        store.delete(key).await.expect("delete");
        assert!(matches!(
            store.get(key).await,
            Err(FloeError::NotFound { .. })
        ));
    }

    #[tokio::test]
    async fn in_memory_cas_and_range() {
        let store = InMemoryObjectStore::new();
        run_cas_contract_suite(&store).await;
    }

    #[tokio::test]
    async fn local_fs_cas_and_concurrent_contention() {
        let dir = tempdir().expect("tempdir");
        let store = Arc::new(LocalFsObjectStore::new(dir.path()).expect("local fs"));
        run_cas_contract_suite(store.as_ref()).await;

        // 32 concurrent put_if_not_exists on same key: exactly 1 succeeds!
        let mut handles = Vec::new();
        for i in 0..32usize {
            let s = Arc::clone(&store);
            handles.push(tokio::spawn(async move {
                s.put_if_not_exists(
                    "namespaces/race/wal/0000000000000001.wal",
                    Bytes::from(format!("writer-{i}")),
                )
                .await
            }));
        }
        let mut successes = 0;
        let mut conflicts = 0;
        for h in handles {
            match h.await.expect("join") {
                Ok(_) => successes += 1,
                Err(FloeError::PreconditionFailed { .. }) => conflicts += 1,
                Err(e) => panic!("unexpected error: {e:?}"),
            }
        }
        assert_eq!(successes, 1);
        assert_eq!(conflicts, 31);

        // 16 concurrent CAS increments on a shared key: exactly 16 monotonic versions.
        let cas_key = "namespaces/race/manifest.json";
        store
            .put_if_not_exists(cas_key, Bytes::from_static(b"0"))
            .await
            .expect("init");
        let mut cas_handles = Vec::new();
        for _ in 0..16 {
            let s = Arc::clone(&store);
            cas_handles.push(tokio::spawn(async move {
                loop {
                    let cur = s.get(cas_key).await.expect("get");
                    let val: u64 = std::str::from_utf8(&cur.bytes)
                        .expect("utf8")
                        .parse()
                        .expect("u64");
                    let next = Bytes::from((val + 1).to_string());
                    match s.put_if_match(cas_key, next, &cur.etag).await {
                        Ok(_) => break,
                        Err(FloeError::PreconditionFailed { .. }) => continue,
                        Err(e) => panic!("unexpected cas err: {e:?}"),
                    }
                }
            }));
        }
        for h in cas_handles {
            h.await.expect("join");
        }
        let final_val: u64 = std::str::from_utf8(&store.get(cas_key).await.expect("get").bytes)
            .expect("utf8")
            .parse()
            .expect("u64");
        assert_eq!(final_val, 16);
    }

    #[tokio::test]
    async fn remote_object_store_with_object_store_in_memory() {
        let backing = Arc::new(object_store::memory::InMemory::new());
        let remote = RemoteObjectStore::new(backing);
        run_cas_contract_suite(&remote).await;
    }

    #[tokio::test]
    async fn instrumented_store_metrics_latency_and_immutability_guard() {
        let inner = InMemoryObjectStore::new();
        let store = InstrumentedObjectStore::with_latency(
            inner,
            LatencyProfile::new(Duration::from_millis(10), Duration::from_millis(2)),
        );

        let start = Instant::now();
        store
            .put(
                "namespaces/ns1/wal/0000000000000001.wal",
                Bytes::from_static(b"wal1"),
            )
            .await
            .expect("first immutable put");
        assert!(start.elapsed() >= Duration::from_millis(7));

        // Second put on same immutable WAL key MUST fail and increment immutability_violations.
        let overwrite = store
            .put(
                "namespaces/ns1/wal/0000000000000001.wal",
                Bytes::from_static(b"wal1-corrupt"),
            )
            .await;
        assert!(overwrite.is_err());
        assert_eq!(store.immutability_violations(), 1);

        // put_if_match on index key MUST fail and increment immutability_violations.
        let idx_overwrite = store
            .put_if_match(
                "namespaces/ns1/indexes/01ABC/centroids.bin",
                Bytes::from_static(b"bad"),
                "etag",
            )
            .await;
        assert!(idx_overwrite.is_err());
        assert_eq!(store.immutability_violations(), 2);

        let snap = store.snapshot();
        assert_eq!(snap.put_count, 2);
        assert_eq!(snap.bytes_written, 4);
    }

    #[test]
    fn remote_object_store_from_s3_minio_http_config() {
        let cfg = S3Config {
            bucket: "floe-test".to_string(),
            endpoint: Some("http://127.0.0.1:9000".to_string()),
            region: Some("us-east-1".to_string()),
            access_key_id: Some("minioadmin".to_string()),
            secret_access_key: Some("minioadmin".to_string()),
            allow_http: true,
        };
        let store = RemoteObjectStore::from_s3(&cfg);
        assert!(store.is_ok(), "from_s3 failed: {store:?}");
    }
}
