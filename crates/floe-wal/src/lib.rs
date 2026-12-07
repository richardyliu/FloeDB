//! Floe CAS manifest store, group-commit WAL, CoW branching, and safe GC.

pub mod gc;
pub mod manifest;
pub mod reader;
pub mod writer;

pub use gc::{gc_sweep, GcConfig, GcReport};
pub use manifest::{ManifestStore, ObjectStoreManifestStore};
pub use reader::WalReader;
pub use writer::{GroupCommitStatsSnapshot, GroupCommitWalConfig, GroupCommitWalWriter, WalWriter};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use bytes::Bytes;
    use floe_core::codec::framing::{
        append_crc32c_footer, extract_centroids_cluster_keys, CommonHeader, CENTROIDS_HEADER_LEN,
        CENTROIDS_V2_HEADER_LEN, FORMAT_VERSION_V2, MAGIC_CENTROIDS,
    };
    use floe_core::{
        cluster_bq_key, cluster_postings_key, index_file_key, index_prefix, manifest_key, wal_key,
        AttrValue, DistanceMetric, FloeError, IndexMeta, IndexPointer, NamespaceSchema,
        RetainedIndex, RetainedWal, WalOp, WalSegment,
    };
    use floe_storage::{
        InMemoryObjectStore, InstrumentedObjectStore, LocalFsObjectStore, ObjectStore,
    };
    use tempfile::tempdir;
    use ulid::Ulid;

    use super::*;

    fn upsert_op(id: &str, v: Vec<f32>, tag: i64) -> WalOp {
        let mut attributes = BTreeMap::new();
        attributes.insert("tag".to_string(), AttrValue::Int(tag));
        WalOp::Upsert {
            id: id.to_string(),
            vector: v,
            attributes,
        }
    }

    #[tokio::test]
    async fn empty_ops_and_schema_mismatch_validation() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));

        // Empty ops on nonexistent namespace is a clean no-op returning 0.
        assert_eq!(writer.append_batch("ns_empty", vec![]).await.unwrap(), 0);

        // First write initializes manifest with dim=3.
        let seq1 = writer
            .append_batch("ns_schema", vec![upsert_op("d1", vec![1.0, 2.0, 3.0], 1)])
            .await
            .unwrap();
        assert_eq!(seq1, 1);

        // Wrong dim alongside a valid concurrent write: only the invalid caller fails!
        let w1 = writer.clone();
        let w2 = writer.clone();
        let (r1, r2) = tokio::join!(
            w1.append_batch("ns_schema", vec![upsert_op("bad", vec![1.0, 2.0], 2)]),
            w2.append_batch("ns_schema", vec![upsert_op("good", vec![4.0, 5.0, 6.0], 3)]),
        );
        assert!(matches!(r1, Err(FloeError::SchemaMismatch { .. })));
        assert_eq!(r2.unwrap(), 2);
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn group_commit_coalescing_and_orphan_wal_recovery() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let config = GroupCommitWalConfig {
            coalesce_window: Duration::from_millis(10),
            ..Default::default()
        };
        let writer = GroupCommitWalWriter::new(Arc::clone(&store), config);
        writer
            .create_namespace(
                "ns_gc",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        // Simulate a crashed writer leaving an orphaned uncommitted seq=1 WAL file.
        store
            .put_if_not_exists(
                &wal_key("ns_gc", 1),
                Bytes::from_static(b"orphaned-uncommitted-wal"),
            )
            .await
            .unwrap();

        // 16 concurrent callers coalesce and automatically skip orphaned seq=1 -> commit seq=2.
        let mut handles = Vec::new();
        for i in 0..16 {
            let w = writer.clone();
            handles.push(tokio::spawn(async move {
                w.append_batch(
                    "ns_gc",
                    vec![upsert_op(&format!("doc-{i}"), vec![i as f32; 4], i)],
                )
                .await
            }));
        }
        let mut seqs = Vec::new();
        for h in handles {
            seqs.push(h.await.unwrap().unwrap());
        }
        assert!(seqs.iter().all(|&s| s >= 2));

        let stats = writer.stats();
        assert!(
            stats.group_commit_batches < 16,
            "expected coalescing, got {} batches for 16 callers",
            stats.group_commit_batches
        );
        assert_eq!(stats.group_commit_ops, 16);
        assert_eq!(store.immutability_violations(), 0);

        let (manifest, _) = writer.manifest_store().load("ns_gc").await.unwrap();
        let reader = WalReader::new(Arc::clone(&store));
        let segs = reader.read_unindexed_wals(&manifest).await.unwrap();
        let total_ops: usize = segs.iter().map(|s| s.ops.len()).sum();
        assert_eq!(total_ops, 16);
    }

    #[tokio::test]
    async fn independent_writers_cas_contention_no_lost_writes() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        // 8 completely independent WalWriter instances (not sharing group-commit queues)
        // racing via CAS on manifest.json!
        let schema = NamespaceSchema {
            vector_dim: 2,
            metric: DistanceMetric::L2,
            attributes: BTreeMap::new(),
        };
        let setup_writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        setup_writer
            .create_namespace("ns_cas", schema)
            .await
            .unwrap();

        let mut handles = Vec::new();
        for writer_id in 0..8usize {
            let s = Arc::clone(&store);
            handles.push(tokio::spawn(async move {
                let w = GroupCommitWalWriter::new(
                    s,
                    GroupCommitWalConfig {
                        coalesce_window: Duration::from_millis(0),
                        ..Default::default()
                    },
                );
                let mut written = Vec::new();
                for j in 0..15usize {
                    let id = format!("w{writer_id}-d{j}");
                    let seq = w
                        .append_batch(
                            "ns_cas",
                            vec![upsert_op(&id, vec![writer_id as f32, j as f32], j as i64)],
                        )
                        .await
                        .unwrap();
                    written.push((id, seq));
                }
                written
            }));
        }

        let mut expected = HashMap::new();
        for h in handles {
            for (id, seq) in h.await.unwrap() {
                expected.insert(id, seq);
            }
        }
        assert_eq!(expected.len(), 120);

        let (manifest, _) = setup_writer.manifest_store().load("ns_cas").await.unwrap();
        assert_eq!(manifest.generation, 1 + manifest.wal_files.len() as u64);

        let reader = WalReader::new(Arc::clone(&store));
        let segs = reader.read_unindexed_wals(&manifest).await.unwrap();
        let mut recovered = HashMap::new();
        for seg in segs {
            for op in seg.ops {
                if let WalOp::Upsert { id, .. } = op {
                    recovered.insert(id, seg.seq);
                }
            }
        }
        assert_eq!(recovered, expected);
        assert_eq!(store.immutability_violations(), 0);
    }

    fn test_now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    async fn put_dummy_index<S: ObjectStore>(
        store: &Arc<S>,
        ns: &str,
        index_id: &str,
        indexed_wal_seq: u64,
        created_at_ms: u64,
    ) -> IndexPointer {
        let prefix = index_prefix(ns, index_id);
        let meta = IndexMeta {
            index_id: index_id.to_string(),
            schema_version: 1,
            indexed_wal_seq,
            doc_count: 10,
            cluster_count: 2,
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            quantization: "rabitq_1bit".to_string(),
            created_at_ms,
            storage_layout: None,
        };
        let meta_bytes = Bytes::from(serde_json::to_vec(&meta).unwrap());
        store
            .put_if_not_exists(&index_file_key(&prefix, "index_meta.json"), meta_bytes)
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "centroids.bin"),
                Bytes::from_static(b"dummy-centroids"),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "postings.bin"),
                Bytes::from_static(b"dummy-postings"),
            )
            .await
            .unwrap();

        IndexPointer {
            index_id: index_id.to_string(),
            prefix,
            indexed_wal_seq,
            doc_count: 10,
            cluster_count: 2,
        }
    }

    #[tokio::test]
    async fn cow_branch_multi_level_and_delete_branch() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        let schema = NamespaceSchema {
            vector_dim: 3,
            metric: DistanceMetric::Cosine,
            attributes: BTreeMap::new(),
        };
        writer.create_namespace("src", schema).await.unwrap();

        assert_eq!(
            writer
                .append_batch("src", vec![upsert_op("d1", vec![1.0, 0.0, 0.0], 1)])
                .await
                .unwrap(),
            1
        );
        assert_eq!(
            writer
                .append_batch("src", vec![upsert_op("d2", vec![0.0, 1.0, 0.0], 2)])
                .await
                .unwrap(),
            2
        );

        // Attach an active_index + retained_* on src to verify CoW field copying & clearing.
        let now = test_now_ms();
        let src_ptr = put_dummy_index(&store, "src", &Ulid::generate().to_string(), 1, now).await;
        let (mut src_manifest, src_etag) = writer.manifest_store().load("src").await.unwrap();
        src_manifest.generation += 1;
        src_manifest.indexed_wal_seq = 1;
        src_manifest.active_index = Some(src_ptr.clone());
        let wal1 = src_manifest.wal_files.remove(0);
        src_manifest.retained_wals.push(RetainedWal {
            key: wal1.key,
            retired_at_ms: now,
        });
        src_manifest.retained_indexes.push(RetainedIndex {
            prefix: index_prefix("src", &Ulid::generate().to_string()),
            retired_at_ms: now,
        });
        writer
            .manifest_store()
            .commit_cas(&src_manifest, &src_etag)
            .await
            .unwrap();

        // Measure bytes written during branch_namespace: only dst1/manifest.json via CAS.
        store.reset_metrics();
        let dst1 = writer.branch_namespace("src", "dst1").await.unwrap();
        let snap = store.snapshot();
        assert_eq!(snap.put_count, 0);
        assert_eq!(snap.cas_put_count, 1);
        assert!(snap.bytes_written < 2048);

        assert_eq!(dst1.namespace, "dst1");
        assert_eq!(dst1.generation, 1);
        assert_eq!(dst1.latest_wal_seq, src_manifest.latest_wal_seq);
        assert_eq!(dst1.indexed_wal_seq, src_manifest.indexed_wal_seq);
        assert_eq!(dst1.active_index, src_manifest.active_index);
        assert_eq!(dst1.wal_files, src_manifest.wal_files);
        assert_eq!(dst1.schema, src_manifest.schema);
        assert!(dst1.retained_indexes.is_empty());
        assert!(dst1.retained_wals.is_empty());
        let parent = dst1.parent_branch.as_ref().expect("parent_branch");
        assert_eq!(parent.source_namespace, "src");
        assert_eq!(parent.branched_at_wal_seq, 2);

        // Error cases.
        assert!(matches!(
            writer.branch_namespace("src", "dst1").await,
            Err(FloeError::NamespaceAlreadyExists(ref ns)) if ns == "dst1"
        ));
        assert!(matches!(
            writer.branch_namespace("nonexistent", "dst_x").await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            writer.branch_namespace("src", "src").await,
            Err(FloeError::InvalidQuery(_))
        ));

        // Append WAL 3 on dst1 -> isolated from src.
        let dst1_seq3 = writer
            .append_batch("dst1", vec![upsert_op("d3", vec![0.0, 0.0, 1.0], 3)])
            .await
            .unwrap();
        assert_eq!(dst1_seq3, 3);
        let (src_after, _) = writer.manifest_store().load("src").await.unwrap();
        assert_eq!(src_after.latest_wal_seq, 2);

        // Multi-level branch: src -> dst1 -> dst2.
        let dst2 = writer.branch_namespace("dst1", "dst2").await.unwrap();
        assert_eq!(dst2.latest_wal_seq, 3);
        assert_eq!(dst2.wal_files.len(), 2); // src wal 2 + dst1 wal 3
        assert_eq!(
            dst2.parent_branch.as_ref().unwrap().source_namespace,
            "dst1"
        );
        let reader = WalReader::new(Arc::clone(&store));
        let dst2_wals = reader.read_unindexed_wals(&dst2).await.unwrap();
        assert_eq!(dst2_wals.len(), 2);
        assert_eq!(dst2_wals[0].seq, 2);
        assert_eq!(dst2_wals[1].seq, 3);

        // Delete dst1: only namespaces/dst1/manifest.json is removed; src & dst2 stay intact.
        writer.delete_branch("dst1").await.unwrap();
        assert!(matches!(
            store.get(&manifest_key("dst1")).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(store.get(&manifest_key("src")).await.is_ok());
        assert!(matches!(
            writer.manifest_store().load("dst1").await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            writer.delete_branch("dst1").await,
            Err(FloeError::NotFound { .. })
        ));

        let (dst2_loaded, _) = writer.manifest_store().load("dst2").await.unwrap();
        let dst2_wals_after = reader.read_unindexed_wals(&dst2_loaded).await.unwrap();
        assert_eq!(dst2_wals_after.len(), 2);
        assert!(store
            .get(&index_file_key(&src_ptr.prefix, "postings.bin"))
            .await
            .is_ok());
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn gc_sweep_reclaims_expired_and_deleted_while_protecting_branches_and_ttl() {
        let dir = tempdir().unwrap();
        let fs = LocalFsObjectStore::new(dir.path()).unwrap();
        let store = Arc::new(InstrumentedObjectStore::new(fs));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        let schema = NamespaceSchema {
            vector_dim: 2,
            metric: DistanceMetric::L2,
            attributes: BTreeMap::new(),
        };
        writer.create_namespace("src", schema).await.unwrap();

        let now = test_now_ms();
        let old_ts = now.saturating_sub(20_000);

        // WAL 1 (shared with branch, later retired on src) & WAL 2 (remains active on src).
        writer
            .append_batch("src", vec![upsert_op("d1", vec![1.0, 0.0], 1)])
            .await
            .unwrap();
        writer
            .append_batch("src", vec![upsert_op("d2", vec![0.0, 1.0], 2)])
            .await
            .unwrap();

        let shared_idx = put_dummy_index(
            &store,
            "src",
            &Ulid::from_parts(old_ts, 1).to_string(),
            1,
            old_ts,
        )
        .await;
        let (mut m, etag) = writer.manifest_store().load("src").await.unwrap();
        m.generation += 1;
        m.indexed_wal_seq = 1;
        m.active_index = Some(shared_idx.clone());
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        // Branch src -> child_keep while child_keep still points to shared_idx and wal 2.
        writer.branch_namespace("src", "child_keep").await.unwrap();

        // Branch src -> child_drop, add an old orphan WAL and old orphan index, then delete child_drop.
        writer.branch_namespace("src", "child_drop").await.unwrap();
        let drop_old_wal_key = wal_key("child_drop", 9);
        let drop_old_wal = WalSegment {
            seq: 9,
            created_at_ms: old_ts,
            ops: vec![upsert_op("orphan", vec![9.0, 9.0], 9)],
        };
        store
            .put_if_not_exists(&drop_old_wal_key, drop_old_wal.encode_bytes().unwrap())
            .await
            .unwrap();
        let drop_old_idx = put_dummy_index(
            &store,
            "child_drop",
            &Ulid::from_parts(old_ts, 2).to_string(),
            9,
            old_ts,
        )
        .await;
        writer.delete_branch("child_drop").await.unwrap();

        // Advance src: retire shared_idx (marked old_ts -> expired on src, BUT protected by child_keep!),
        // plus an unreferenced expired index, an unreferenced fresh index, and expired/fresh retired WALs.
        let expired_idx = put_dummy_index(
            &store,
            "src",
            &Ulid::from_parts(old_ts, 3).to_string(),
            1,
            old_ts,
        )
        .await;
        let fresh_retired_idx =
            put_dummy_index(&store, "src", &Ulid::from_parts(now, 4).to_string(), 1, now).await;
        let active_idx =
            put_dummy_index(&store, "src", &Ulid::from_parts(now, 5).to_string(), 2, now).await;

        let expired_wal_key = wal_key("src", 50);
        store
            .put_if_not_exists(
                &expired_wal_key,
                WalSegment {
                    seq: 50,
                    created_at_ms: old_ts,
                    ops: vec![upsert_op("w50", vec![1.0, 1.0], 50)],
                }
                .encode_bytes()
                .unwrap(),
            )
            .await
            .unwrap();
        let fresh_retired_wal_key = wal_key("src", 51);
        store
            .put_if_not_exists(
                &fresh_retired_wal_key,
                WalSegment {
                    seq: 51,
                    created_at_ms: now,
                    ops: vec![upsert_op("w51", vec![1.0, 1.0], 51)],
                }
                .encode_bytes()
                .unwrap(),
            )
            .await
            .unwrap();

        // Also create an uncommitted orphan WAL within TTL and one past TTL.
        let recent_uncommitted_wal = wal_key("src", 99);
        store
            .put_if_not_exists(
                &recent_uncommitted_wal,
                WalSegment {
                    seq: 99,
                    created_at_ms: now,
                    ops: vec![upsert_op("inflight", vec![2.0, 2.0], 99)],
                }
                .encode_bytes()
                .unwrap(),
            )
            .await
            .unwrap();
        let old_uncommitted_wal = wal_key("src", 98);
        store
            .put_if_not_exists(
                &old_uncommitted_wal,
                WalSegment {
                    seq: 98,
                    created_at_ms: old_ts,
                    ops: vec![upsert_op("stale", vec![3.0, 3.0], 98)],
                }
                .encode_bytes()
                .unwrap(),
            )
            .await
            .unwrap();

        let (mut src_m, src_etag) = writer.manifest_store().load("src").await.unwrap();
        src_m.generation += 1;
        src_m.indexed_wal_seq = 2;
        src_m.active_index = Some(active_idx.clone());
        src_m.retained_indexes = vec![
            RetainedIndex {
                prefix: shared_idx.prefix.clone(),
                retired_at_ms: old_ts,
            },
            RetainedIndex {
                prefix: expired_idx.prefix.clone(),
                retired_at_ms: old_ts,
            },
            RetainedIndex {
                prefix: fresh_retired_idx.prefix.clone(),
                retired_at_ms: now,
            },
        ];
        src_m.retained_wals = vec![
            RetainedWal {
                key: expired_wal_key.clone(),
                retired_at_ms: old_ts,
            },
            RetainedWal {
                key: fresh_retired_wal_key.clone(),
                retired_at_ms: now,
            },
        ];
        writer
            .manifest_store()
            .commit_cas(&src_m, &src_etag)
            .await
            .unwrap();

        // Sweep 1: retention_ttl = 5s.
        let report1 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(report1.manifests_scanned, 2); // src + child_keep
        assert_eq!(report1.manifests_updated, 1); // src pruned expired retentions
        assert_eq!(report1.deleted_wal_objects, 3); // drop_old_wal, expired_wal, old_uncommitted_wal
        assert_eq!(report1.deleted_index_objects, 6); // drop_old_idx (3) + expired_idx (3)

        // Verify expired objects are gone.
        assert!(matches!(
            store.get(&drop_old_wal_key).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&expired_wal_key).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&old_uncommitted_wal).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(store
            .list_prefix(&expired_idx.prefix)
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .list_prefix(&drop_old_idx.prefix)
            .await
            .unwrap()
            .is_empty());

        // Verify TTL-protected and branch-shared objects survive!
        assert!(store.get(&recent_uncommitted_wal).await.is_ok());
        assert!(store.get(&fresh_retired_wal_key).await.is_ok());
        assert!(!store
            .list_prefix(&fresh_retired_idx.prefix)
            .await
            .unwrap()
            .is_empty());
        assert!(!store
            .list_prefix(&shared_idx.prefix)
            .await
            .unwrap()
            .is_empty());
        assert!(store.get(&wal_key("src", 2)).await.is_ok());
        assert!(!store
            .list_prefix(&active_idx.prefix)
            .await
            .unwrap()
            .is_empty());

        // src manifest only retains fresh_retired_idx and fresh_retired_wal_key.
        let (src_after1, _) = writer.manifest_store().load("src").await.unwrap();
        assert_eq!(src_after1.retained_indexes.len(), 1);
        assert_eq!(
            src_after1.retained_indexes[0].prefix,
            fresh_retired_idx.prefix
        );
        assert_eq!(src_after1.retained_wals.len(), 1);
        assert_eq!(src_after1.retained_wals[0].key, fresh_retired_wal_key);

        // Sweep 2: retention_ttl = 0 -> reclaims fresh retired & uncommitted orphan,
        // STILL protects shared_idx (used by child_keep) and active_idx/wal_2 (used by src & child_keep).
        let report2 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::ZERO,
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(report2.manifests_updated, 1);
        assert_eq!(report2.deleted_wal_objects, 2); // fresh_retired_wal_key + recent_uncommitted_wal
        assert_eq!(report2.deleted_index_objects, 3); // fresh_retired_idx
        assert!(!store
            .list_prefix(&shared_idx.prefix)
            .await
            .unwrap()
            .is_empty());
        assert!(store.get(&wal_key("src", 2)).await.is_ok());

        // Delete child_keep, then Sweep 3 with TTL=0 -> now shared_idx and wal_2's child ref are reconciled:
        // shared_idx is reclaimed, while wal_2 (still in src.wal_files) and active_idx remain protected!
        writer.delete_branch("child_keep").await.unwrap();
        let report3 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::ZERO,
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(report3.manifests_scanned, 1);
        assert_eq!(report3.deleted_index_objects, 3); // shared_idx
        assert_eq!(report3.deleted_wal_objects, 0);
        assert!(store
            .list_prefix(&shared_idx.prefix)
            .await
            .unwrap()
            .is_empty());
        assert!(store.get(&wal_key("src", 2)).await.is_ok());
        assert!(!store
            .list_prefix(&active_idx.prefix)
            .await
            .unwrap()
            .is_empty());
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn gc_sweep_protects_concurrently_written_wals_under_cas_contention() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::new(
            Arc::clone(&store),
            GroupCommitWalConfig {
                coalesce_window: Duration::from_millis(0),
                ..Default::default()
            },
        );
        writer
            .create_namespace(
                "ns_conc_gc",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let old_ts = test_now_ms().saturating_sub(60_000);
        let (mut m, etag) = writer.manifest_store().load("ns_conc_gc").await.unwrap();
        m.generation += 1;
        m.retained_indexes.push(RetainedIndex {
            prefix: index_prefix("ns_conc_gc", &Ulid::from_parts(old_ts, 1).to_string()),
            retired_at_ms: old_ts,
        });
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        // Spawn concurrent writers + GC sweep.
        let mut write_handles = Vec::new();
        for i in 0..8usize {
            let w = writer.clone();
            write_handles.push(tokio::spawn(async move {
                let mut seqs = Vec::new();
                for j in 0..10usize {
                    let seq = w
                        .append_batch(
                            "ns_conc_gc",
                            vec![upsert_op(
                                &format!("d-{i}-{j}"),
                                vec![1.0, j as f32],
                                j as i64,
                            )],
                        )
                        .await
                        .unwrap();
                    seqs.push(seq);
                }
                seqs
            }));
        }

        let s = Arc::clone(&store);
        let gc_handle = tokio::spawn(async move {
            gc_sweep(
                &s,
                GcConfig {
                    retention_ttl: Duration::from_secs(5),
                    max_cas_retries: 64,
                },
            )
            .await
        });

        for h in write_handles {
            h.await.unwrap();
        }
        gc_handle.await.unwrap().unwrap();

        // Every committed WAL in manifest must still be readable and intact.
        let (final_m, _) = writer.manifest_store().load("ns_conc_gc").await.unwrap();
        let reader = WalReader::new(Arc::clone(&store));
        let segs = reader.read_unindexed_wals(&final_m).await.unwrap();
        assert_eq!(segs.len(), final_m.wal_files.len());
        let total_ops: usize = segs.iter().map(|s| s.ops.len()).sum();
        assert_eq!(total_ops, 80);
    }

    #[tokio::test]
    async fn gc_sweep_concurrent_branch_delete_churn_never_loses_referenced_objects() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "churn_0",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let old_ts = test_now_ms().saturating_sub(60_000);
        let shared_idx = put_dummy_index(
            &store,
            "churn_0",
            &Ulid::from_parts(old_ts, 10).to_string(),
            0,
            old_ts,
        )
        .await;
        writer
            .append_batch("churn_0", vec![upsert_op("shared-doc", vec![1.0, 0.0], 1)])
            .await
            .unwrap();

        let (mut m0, etag0) = writer.manifest_store().load("churn_0").await.unwrap();
        m0.generation += 1;
        m0.active_index = Some(shared_idx.clone());
        writer
            .manifest_store()
            .commit_cas(&m0, &etag0)
            .await
            .unwrap();

        // Also seed an unreferenced orphan WAL so `gc_sweep` always enters the pre-delete re-scan.
        let orphan_wal = wal_key("orphan_ns", 1);
        store
            .put_if_not_exists(
                &orphan_wal,
                WalSegment {
                    seq: 1,
                    created_at_ms: old_ts,
                    ops: vec![upsert_op("orphan", vec![0.0, 1.0], 2)],
                }
                .encode_bytes()
                .unwrap(),
            )
            .await
            .unwrap();

        const HANDOFFS: usize = 80;
        let w = writer.clone();
        let churn_task = tokio::spawn(async move {
            for i in 0..HANDOFFS {
                let src = format!("churn_{i}");
                let dst = format!("churn_{}", i + 1);
                w.branch_namespace(&src, &dst).await.unwrap();
                w.delete_branch(&src).await.unwrap();
                if i % 4 == 0 {
                    tokio::task::yield_now().await;
                }
            }
        });

        let s = Arc::clone(&store);
        let gc_task = tokio::spawn(async move {
            for _ in 0..25 {
                let _ = gc_sweep(
                    &s,
                    GcConfig {
                        retention_ttl: Duration::ZERO,
                        max_cas_retries: 32,
                    },
                )
                .await
                .unwrap();
                tokio::task::yield_now().await;
            }
        });

        churn_task.await.unwrap();
        gc_task.await.unwrap();

        let final_ns = format!("churn_{HANDOFFS}");
        let (final_m, _) = writer.manifest_store().load(&final_ns).await.unwrap();
        assert_eq!(final_m.active_index.as_ref(), Some(&shared_idx));
        assert_eq!(final_m.wal_files.len(), 1);

        // Shared index and WAL MUST remain 100% intact across all concurrent branch+delete churn.
        assert!(store
            .get(&index_file_key(&shared_idx.prefix, "index_meta.json"))
            .await
            .is_ok());
        assert!(store
            .get(&index_file_key(&shared_idx.prefix, "centroids.bin"))
            .await
            .is_ok());
        assert!(store
            .get(&index_file_key(&shared_idx.prefix, "postings.bin"))
            .await
            .is_ok());
        let reader = WalReader::new(Arc::clone(&store));
        let segs = reader.read_unindexed_wals(&final_m).await.unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].ops.len(), 1);
        assert_eq!(store.immutability_violations(), 0);
    }

    #[derive(Debug)]
    struct PhantomChurnStore {
        inner: InMemoryObjectStore,
        list_calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ObjectStore for PhantomChurnStore {
        async fn get(&self, key: &str) -> floe_core::Result<floe_storage::GetResult> {
            self.inner.get(key).await
        }

        async fn get_range(
            &self,
            key: &str,
            range: std::ops::Range<u64>,
        ) -> floe_core::Result<Bytes> {
            self.inner.get_range(key, range).await
        }

        async fn put(&self, key: &str, bytes: Bytes) -> floe_core::Result<floe_storage::PutResult> {
            self.inner.put(key, bytes).await
        }

        async fn put_if_not_exists(
            &self,
            key: &str,
            bytes: Bytes,
        ) -> floe_core::Result<floe_storage::PutResult> {
            self.inner.put_if_not_exists(key, bytes).await
        }

        async fn put_if_match(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: &str,
        ) -> floe_core::Result<floe_storage::PutResult> {
            self.inner.put_if_match(key, bytes, expected_etag).await
        }

        async fn delete(&self, key: &str) -> floe_core::Result<()> {
            self.inner.delete(key).await
        }

        async fn list_prefix(&self, prefix: &str) -> floe_core::Result<Vec<String>> {
            let mut keys = self.inner.list_prefix(prefix).await?;
            let call = self
                .list_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // After the initial scan (call 0), inject a vanishing manifest key on every re-scan
            // to simulate persistent branch-create/delete churn during re-scan.
            if call >= 1 && prefix == "namespaces/" {
                keys.push(manifest_key("vanishing_branch"));
            }
            Ok(keys)
        }
    }

    #[tokio::test]
    async fn gc_sweep_aborts_deletions_when_rescan_sees_persistent_not_found_churn() {
        let store = Arc::new(PhantomChurnStore {
            inner: InMemoryObjectStore::new(),
            list_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "keep_ns",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::L2,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let old_ts = test_now_ms().saturating_sub(60_000);
        let candidate_wal = wal_key("deleted_branch", 7);
        store
            .put_if_not_exists(
                &candidate_wal,
                WalSegment {
                    seq: 7,
                    created_at_ms: old_ts,
                    ops: vec![upsert_op("c7", vec![1.0, 2.0], 7)],
                }
                .encode_bytes()
                .unwrap(),
            )
            .await
            .unwrap();

        let report = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::ZERO,
                max_cas_retries: 8,
            },
        )
        .await
        .unwrap();

        assert_eq!(report.deleted_wal_objects, 0);
        assert_eq!(report.deleted_index_objects, 0);
        assert!(report.protected_objects >= 1);
        assert!(store.get(&candidate_wal).await.is_ok());
    }

    /// Builds a minimal valid `v1` monolithic `centroids.bin` with CRC32C footer.
    fn encode_v1_centroids(cluster_count: u32, vector_dim: u32) -> Bytes {
        let mut buf = Vec::new();
        CommonHeader::new(MAGIC_CENTROIDS, CENTROIDS_HEADER_LEN).write_to(&mut buf);
        buf.extend_from_slice(&cluster_count.to_le_bytes());
        buf.extend_from_slice(&vector_dim.to_le_bytes());
        buf.push(0); // metric
        buf.push(1); // quant_type
        buf.extend_from_slice(&0u16.to_le_bytes()); // reserved
                                                    // Directory entries (40 bytes each)
        buf.resize(buf.len() + (cluster_count as usize) * 40, 0);
        // Centroid matrix
        for _ in 0..(cluster_count as usize) * (vector_dim as usize) {
            buf.extend_from_slice(&0.5f32.to_le_bytes());
        }
        append_crc32c_footer(&mut buf);
        Bytes::from(buf)
    }

    /// Builds a minimal valid `v2` cluster-sharded `centroids.bin` referencing `(pst_key, bq_key)` pairs.
    fn encode_v2_centroids(cluster_keys: &[(String, String)], vector_dim: u32) -> Bytes {
        let mut key_table = Vec::new();
        let mut dir_entries = Vec::with_capacity(cluster_keys.len());
        for (idx, (pst_key, bq_key)) in cluster_keys.iter().enumerate() {
            let pst_off = key_table.len() as u32;
            let pst_len = pst_key.len() as u16;
            key_table.extend_from_slice(pst_key.as_bytes());
            let bq_off = key_table.len() as u32;
            let bq_len = bq_key.len() as u16;
            key_table.extend_from_slice(bq_key.as_bytes());
            dir_entries.push((idx as u32, pst_off, pst_len, bq_off, bq_len));
        }

        let mut buf = Vec::new();
        CommonHeader::new_versioned(MAGIC_CENTROIDS, FORMAT_VERSION_V2, CENTROIDS_V2_HEADER_LEN)
            .write_to(&mut buf);
        buf.extend_from_slice(&(cluster_keys.len() as u32).to_le_bytes());
        buf.extend_from_slice(&vector_dim.to_le_bytes());
        buf.push(0); // metric
        buf.push(1); // quant_type
        buf.push(1); // storage_layout = ClusterSharded
        buf.push(0); // reserved
        buf.extend_from_slice(&64u32.to_le_bytes()); // bq_padded_bits
        buf.extend_from_slice(&42u64.to_le_bytes()); // bq_rotation_seed
        buf.extend_from_slice(&(key_table.len() as u32).to_le_bytes());

        for (cid, pst_off, pst_len, bq_off, bq_len) in dir_entries {
            buf.extend_from_slice(&cid.to_le_bytes());
            buf.extend_from_slice(&10u32.to_le_bytes()); // doc_count
            buf.extend_from_slice(&16u64.to_le_bytes()); // postings_offset
            buf.extend_from_slice(&64u64.to_le_bytes()); // postings_len
            buf.extend_from_slice(&40u64.to_le_bytes()); // bq_offset
            buf.extend_from_slice(&32u32.to_le_bytes()); // bq_len
            buf.extend_from_slice(&cid.to_le_bytes()); // attr_offset_idx
            buf.extend_from_slice(&pst_off.to_le_bytes());
            buf.extend_from_slice(&pst_len.to_le_bytes());
            buf.extend_from_slice(&bq_len.to_le_bytes());
            buf.extend_from_slice(&bq_off.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        }

        for _ in 0..cluster_keys.len() * (vector_dim as usize) {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }
        buf.extend_from_slice(&key_table);
        append_crc32c_footer(&mut buf);
        Bytes::from(buf)
    }

    async fn put_cluster_pair<S: ObjectStore>(
        store: &Arc<S>,
        ns: &str,
        ulid: &str,
    ) -> (String, String) {
        let pst = cluster_postings_key(ns, ulid);
        let bq = cluster_bq_key(ns, ulid);
        store
            .put_if_not_exists(&pst, Bytes::from_static(b"cluster-postings-data"))
            .await
            .unwrap();
        store
            .put_if_not_exists(&bq, Bytes::from_static(b"cluster-bq-data"))
            .await
            .unwrap();
        (pst, bq)
    }

    async fn put_v2_index<S: ObjectStore>(
        store: &Arc<S>,
        ns: &str,
        index_id: &str,
        indexed_wal_seq: u64,
        created_at_ms: u64,
        clusters: &[(String, String)],
    ) -> IndexPointer {
        let prefix = index_prefix(ns, index_id);
        let meta = IndexMeta {
            index_id: index_id.to_string(),
            schema_version: 1,
            indexed_wal_seq,
            doc_count: (clusters.len() as u64) * 10,
            cluster_count: clusters.len() as u32,
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            quantization: "rabitq_1bit".to_string(),
            created_at_ms,
            storage_layout: Some("cluster_sharded".to_string()),
        };
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "index_meta.json"),
                Bytes::from(serde_json::to_vec(&meta).unwrap()),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "centroids.bin"),
                encode_v2_centroids(clusters, 4),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "attrs.bin"),
                Bytes::from_static(b"dummy-attrs"),
            )
            .await
            .unwrap();
        IndexPointer {
            index_id: index_id.to_string(),
            prefix,
            indexed_wal_seq,
            doc_count: meta.doc_count,
            cluster_count: meta.cluster_count,
        }
    }

    #[tokio::test]
    async fn gc_sweep_v2_shared_clusters_across_generations() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "ns_v2",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let now = test_now_ms();
        let old_ts = now.saturating_sub(30_000);

        let c_shared =
            put_cluster_pair(&store, "ns_v2", &Ulid::from_parts(old_ts, 1).to_string()).await;
        let c_old =
            put_cluster_pair(&store, "ns_v2", &Ulid::from_parts(old_ts, 2).to_string()).await;
        let c_new =
            put_cluster_pair(&store, "ns_v2", &Ulid::from_parts(old_ts, 3).to_string()).await;

        let idx1 = put_v2_index(
            &store,
            "ns_v2",
            &Ulid::from_parts(old_ts, 10).to_string(),
            1,
            old_ts,
            &[c_shared.clone(), c_old.clone()],
        )
        .await;
        let idx2 = put_v2_index(
            &store,
            "ns_v2",
            &Ulid::from_parts(now, 11).to_string(),
            2,
            now,
            &[c_shared.clone(), c_new.clone()],
        )
        .await;

        // First test with idx1 retained WITHIN TTL -> nothing deleted, c_old preserved.
        let (mut m, etag) = writer.manifest_store().load("ns_v2").await.unwrap();
        m.generation += 1;
        m.active_index = Some(idx2.clone());
        m.retained_indexes = vec![RetainedIndex {
            prefix: idx1.prefix.clone(),
            retired_at_ms: now,
        }];
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        let report_fresh = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(10),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(report_fresh.deleted_index_objects, 0);
        assert_eq!(report_fresh.deleted_cluster_objects, 0);
        assert!(store.get(&c_old.0).await.is_ok());
        assert!(store.get(&c_old.1).await.is_ok());

        // Now mark idx1 retired_at_ms = old_ts (expired past TTL = 5s).
        let (mut m2, etag2) = writer.manifest_store().load("ns_v2").await.unwrap();
        m2.generation += 1;
        m2.retained_indexes = vec![RetainedIndex {
            prefix: idx1.prefix.clone(),
            retired_at_ms: old_ts,
        }];
        writer
            .manifest_store()
            .commit_cas(&m2, &etag2)
            .await
            .unwrap();

        let report = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(report.manifests_scanned, 1);
        assert_eq!(report.manifests_updated, 1);
        assert_eq!(report.deleted_index_objects, 3); // idx1: index_meta.json, centroids.bin, attrs.bin
        assert_eq!(report.deleted_cluster_objects, 2); // c_old.pst + c_old.bq

        // idx1 directory and c_old.{pst,bq} are gone.
        assert!(store.list_prefix(&idx1.prefix).await.unwrap().is_empty());
        assert!(matches!(
            store.get(&c_old.0).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&c_old.1).await,
            Err(FloeError::NotFound { .. })
        ));

        // idx2 directory, c_shared.{pst,bq}, and c_new.{pst,bq} are all preserved!
        assert!(!store.list_prefix(&idx2.prefix).await.unwrap().is_empty());
        assert!(store.get(&c_shared.0).await.is_ok());
        assert!(store.get(&c_shared.1).await.is_ok());
        assert!(store.get(&c_new.0).await.is_ok());
        assert!(store.get(&c_new.1).await.is_ok());
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn gc_sweep_v2_cross_branch_cow_shared_clusters() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "parent",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let now = test_now_ms();
        let old_ts = now.saturating_sub(30_000);

        let c1 = put_cluster_pair(&store, "parent", &Ulid::from_parts(old_ts, 1).to_string()).await;
        let c2 = put_cluster_pair(&store, "parent", &Ulid::from_parts(old_ts, 2).to_string()).await;
        let c3 = put_cluster_pair(&store, "parent", &Ulid::from_parts(old_ts, 3).to_string()).await;
        let c4 = put_cluster_pair(&store, "parent", &Ulid::from_parts(old_ts, 4).to_string()).await;

        // parent starts on idx1 -> [c1, c2]
        let idx1 = put_v2_index(
            &store,
            "parent",
            &Ulid::from_parts(old_ts, 10).to_string(),
            1,
            old_ts,
            &[c1.clone(), c2.clone()],
        )
        .await;
        let (mut m, etag) = writer.manifest_store().load("parent").await.unwrap();
        m.generation += 1;
        m.active_index = Some(idx1.clone());
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        // Branch parent -> child_a (points to idx1 -> [c1, c2])
        writer.branch_namespace("parent", "child_a").await.unwrap();

        // parent updates to idx2 -> [c1, c3], retiring idx1 at old_ts
        let idx2 = put_v2_index(
            &store,
            "parent",
            &Ulid::from_parts(old_ts, 20).to_string(),
            2,
            old_ts,
            &[c1.clone(), c3.clone()],
        )
        .await;
        let (mut m, etag) = writer.manifest_store().load("parent").await.unwrap();
        m.generation += 1;
        m.active_index = Some(idx2.clone());
        m.retained_indexes.push(RetainedIndex {
            prefix: idx1.prefix.clone(),
            retired_at_ms: old_ts,
        });
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        // Branch parent -> child_b (points to idx2 -> [c1, c3])
        writer.branch_namespace("parent", "child_b").await.unwrap();

        // parent updates to idx3 -> [c1, c4], retiring idx2 at old_ts
        let idx3 = put_v2_index(
            &store,
            "parent",
            &Ulid::from_parts(now, 30).to_string(),
            3,
            now,
            &[c1.clone(), c4.clone()],
        )
        .await;
        let (mut m, etag) = writer.manifest_store().load("parent").await.unwrap();
        m.generation += 1;
        m.active_index = Some(idx3.clone());
        m.retained_indexes.push(RetainedIndex {
            prefix: idx2.prefix.clone(),
            retired_at_ms: old_ts,
        });
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        // Sweep 1 (past TTL): child_a & child_b still exist -> c1, c2, c3, c4 & idx1, idx2, idx3 ALL preserved!
        let r1 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(r1.manifests_scanned, 3);
        assert_eq!(r1.manifests_updated, 1); // parent pruned expired retained_indexes entries
        assert_eq!(r1.deleted_index_objects, 0);
        assert_eq!(r1.deleted_cluster_objects, 0);
        for (pst, bq) in [&c1, &c2, &c3, &c4] {
            assert!(store.get(pst).await.is_ok());
            assert!(store.get(bq).await.is_ok());
        }

        // Delete child_b + sweep -> c3.{pst,bq} and idx2 reclaimed; c1, c2, c4 & idx1, idx3 preserved!
        writer.delete_branch("child_b").await.unwrap();
        let r2 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(r2.manifests_scanned, 2);
        assert_eq!(r2.deleted_index_objects, 3); // idx2
        assert_eq!(r2.deleted_cluster_objects, 2); // c3.pst + c3.bq
        assert!(store.list_prefix(&idx2.prefix).await.unwrap().is_empty());
        assert!(matches!(
            store.get(&c3.0).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&c3.1).await,
            Err(FloeError::NotFound { .. })
        ));
        for (pst, bq) in [&c1, &c2, &c4] {
            assert!(store.get(pst).await.is_ok());
            assert!(store.get(bq).await.is_ok());
        }
        assert!(!store.list_prefix(&idx1.prefix).await.unwrap().is_empty());
        assert!(!store.list_prefix(&idx3.prefix).await.unwrap().is_empty());

        // Delete child_a + sweep -> c2.{pst,bq} and idx1 reclaimed; c1, c4 & idx3 preserved!
        writer.delete_branch("child_a").await.unwrap();
        let r3 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(r3.manifests_scanned, 1);
        assert_eq!(r3.deleted_index_objects, 3); // idx1
        assert_eq!(r3.deleted_cluster_objects, 2); // c2.pst + c2.bq
        assert!(store.list_prefix(&idx1.prefix).await.unwrap().is_empty());
        assert!(matches!(
            store.get(&c2.0).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&c2.1).await,
            Err(FloeError::NotFound { .. })
        ));
        for (pst, bq) in [&c1, &c4] {
            assert!(store.get(pst).await.is_ok());
            assert!(store.get(bq).await.is_ok());
        }
        assert!(!store.list_prefix(&idx3.prefix).await.unwrap().is_empty());
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn gc_sweep_v2_orphan_cluster_ttl_protection_and_reclamation() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "ns_orphan",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::L2,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let now = test_now_ms();
        let old_ts = now.saturating_sub(30_000);

        let fresh_orphan =
            put_cluster_pair(&store, "ns_orphan", &Ulid::from_parts(now, 1).to_string()).await;
        let old_orphan = put_cluster_pair(
            &store,
            "ns_orphan",
            &Ulid::from_parts(old_ts, 2).to_string(),
        )
        .await;
        let bad_ulid_key = cluster_postings_key("ns_orphan", "not-a-valid-ulid");
        store
            .put_if_not_exists(&bad_ulid_key, Bytes::from_static(b"weird"))
            .await
            .unwrap();

        // Sweep with TTL = 5s: old_orphan reclaimed, fresh_orphan & invalid-ULID protected!
        let r1 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(r1.deleted_cluster_objects, 2); // old_orphan.pst + old_orphan.bq
        assert_eq!(r1.protected_objects, 3); // fresh_orphan.{pst,bq} + bad_ulid_key
        assert!(matches!(
            store.get(&old_orphan.0).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&old_orphan.1).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(store.get(&fresh_orphan.0).await.is_ok());
        assert!(store.get(&fresh_orphan.1).await.is_ok());
        assert!(store.get(&bad_ulid_key).await.is_ok());

        // Sweep with TTL = 0: fresh_orphan and bad_ulid_key reclaimed.
        let r2 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::ZERO,
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(r2.deleted_cluster_objects, 3);
        assert!(matches!(
            store.get(&fresh_orphan.0).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&fresh_orphan.1).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&bad_ulid_key).await,
            Err(FloeError::NotFound { .. })
        ));
    }

    #[tokio::test]
    async fn gc_sweep_v1_monolithic_snapshots_work_identically() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "ns_v1",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let now = test_now_ms();
        let old_ts = now.saturating_sub(30_000);

        let v1_cen = encode_v1_centroids(2, 4);
        assert!(extract_centroids_cluster_keys("centroids.bin", &v1_cen)
            .unwrap()
            .is_empty());

        // Active v1 snapshot + expired v1 snapshot + expired orphan cluster object.
        let active_id = Ulid::from_parts(now, 1).to_string();
        let active_prefix = index_prefix("ns_v1", &active_id);
        let expired_id = Ulid::from_parts(old_ts, 2).to_string();
        let expired_prefix = index_prefix("ns_v1", &expired_id);

        for (id, prefix, ts) in [
            (&active_id, &active_prefix, now),
            (&expired_id, &expired_prefix, old_ts),
        ] {
            let meta = IndexMeta {
                index_id: id.clone(),
                schema_version: 1,
                indexed_wal_seq: 1,
                doc_count: 10,
                cluster_count: 2,
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                quantization: "rabitq_1bit".to_string(),
                created_at_ms: ts,
                storage_layout: Some("monolithic".to_string()),
            };
            store
                .put_if_not_exists(
                    &index_file_key(prefix, "index_meta.json"),
                    Bytes::from(serde_json::to_vec(&meta).unwrap()),
                )
                .await
                .unwrap();
            store
                .put_if_not_exists(&index_file_key(prefix, "centroids.bin"), v1_cen.clone())
                .await
                .unwrap();
            store
                .put_if_not_exists(
                    &index_file_key(prefix, "postings.bin"),
                    Bytes::from_static(b"v1-postings"),
                )
                .await
                .unwrap();
        }

        let old_orphan_cluster =
            put_cluster_pair(&store, "ns_v1", &Ulid::from_parts(old_ts, 9).to_string()).await;

        let (mut m, etag) = writer.manifest_store().load("ns_v1").await.unwrap();
        m.generation += 1;
        m.active_index = Some(IndexPointer {
            index_id: active_id,
            prefix: active_prefix.clone(),
            indexed_wal_seq: 1,
            doc_count: 10,
            cluster_count: 2,
        });
        m.retained_indexes.push(RetainedIndex {
            prefix: expired_prefix.clone(),
            retired_at_ms: old_ts,
        });
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        let report = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(report.manifests_scanned, 1);
        assert_eq!(report.manifests_updated, 1);
        assert_eq!(report.deleted_index_objects, 3); // expired v1 snapshot
        assert_eq!(report.deleted_cluster_objects, 2); // expired orphan cluster pair
        assert!(store.list_prefix(&expired_prefix).await.unwrap().is_empty());
        assert!(!store.list_prefix(&active_prefix).await.unwrap().is_empty());
        assert!(matches!(
            store.get(&old_orphan_cluster.0).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&old_orphan_cluster.1).await,
            Err(FloeError::NotFound { .. })
        ));
    }

    #[tokio::test]
    async fn gc_sweep_protects_all_clusters_when_live_centroids_corrupt_or_missing() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "ns_corrupt",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let old_ts = test_now_ms().saturating_sub(30_000);
        let old_cluster = put_cluster_pair(
            &store,
            "ns_corrupt",
            &Ulid::from_parts(old_ts, 1).to_string(),
        )
        .await;

        // Point active_index at a prefix whose centroids.bin is corrupt.
        let corrupt_idx = put_dummy_index(
            &store,
            "ns_corrupt",
            &Ulid::from_parts(old_ts, 5).to_string(),
            1,
            old_ts,
        )
        .await;
        let (mut m, etag) = writer.manifest_store().load("ns_corrupt").await.unwrap();
        m.generation += 1;
        m.active_index = Some(corrupt_idx);
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        let report_corrupt = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::ZERO,
                max_cas_retries: 8,
            },
        )
        .await
        .unwrap();
        assert_eq!(report_corrupt.deleted_cluster_objects, 0);
        assert!(store.get(&old_cluster.0).await.is_ok());
        assert!(store.get(&old_cluster.1).await.is_ok());

        // Now point active_index at a prefix whose centroids.bin is missing (NotFound).
        let (mut m2, etag2) = writer.manifest_store().load("ns_corrupt").await.unwrap();
        m2.generation += 1;
        m2.active_index = Some(IndexPointer {
            index_id: Ulid::from_parts(old_ts, 6).to_string(),
            prefix: index_prefix("ns_corrupt", &Ulid::from_parts(old_ts, 6).to_string()),
            indexed_wal_seq: 2,
            doc_count: 10,
            cluster_count: 1,
        });
        writer
            .manifest_store()
            .commit_cas(&m2, &etag2)
            .await
            .unwrap();

        let report_missing = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::ZERO,
                max_cas_retries: 8,
            },
        )
        .await
        .unwrap();
        assert_eq!(report_missing.deleted_cluster_objects, 0);
        assert!(store.get(&old_cluster.0).await.is_ok());
        assert!(store.get(&old_cluster.1).await.is_ok());
    }

    #[tokio::test]
    async fn gc_sweep_v2_deduplicates_centroids_fetches_across_shared_branches() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "parent_cache",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let old_ts = test_now_ms().saturating_sub(30_000);
        let c1 = put_cluster_pair(
            &store,
            "parent_cache",
            &Ulid::from_parts(old_ts, 1).to_string(),
        )
        .await;
        let orphan = put_cluster_pair(
            &store,
            "parent_cache",
            &Ulid::from_parts(old_ts, 2).to_string(),
        )
        .await;

        let idx1 = put_v2_index(
            &store,
            "parent_cache",
            &Ulid::from_parts(old_ts, 10).to_string(),
            1,
            old_ts,
            std::slice::from_ref(&c1),
        )
        .await;
        let (mut m, etag) = writer.manifest_store().load("parent_cache").await.unwrap();
        m.generation += 1;
        m.active_index = Some(idx1);
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        // Create 3 sibling branches all pointing to the exact same idx1.
        writer
            .branch_namespace("parent_cache", "child_cache_a")
            .await
            .unwrap();
        writer
            .branch_namespace("parent_cache", "child_cache_b")
            .await
            .unwrap();
        writer
            .branch_namespace("parent_cache", "child_cache_c")
            .await
            .unwrap();

        store.reset_metrics();
        let report = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 8,
            },
        )
        .await
        .unwrap();
        // 4 manifests initial scan + 4 manifests pre-delete re-scan + 1 single centroids.bin GET = 9 GETs total.
        let snap = store.snapshot();
        assert_eq!(report.manifests_scanned, 4);
        assert_eq!(report.deleted_cluster_objects, 2); // orphan.pst + orphan.bq
        assert_eq!(
            snap.get_count, 9,
            "expected 4 initial manifests + 1 cached centroids.bin + 4 rescan manifests = 9 GETs, got {}",
            snap.get_count
        );
        assert!(store.get(&c1.0).await.is_ok());
        assert!(store.get(&c1.1).await.is_ok());
        assert!(matches!(
            store.get(&orphan.0).await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(matches!(
            store.get(&orphan.1).await,
            Err(FloeError::NotFound { .. })
        ));
    }
}
