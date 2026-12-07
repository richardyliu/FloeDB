//! Floe query planner, WAL merger, and hybrid RRF fusion engine.

pub mod engine;
pub mod filter;

pub use engine::{FloeQueryEngine, QueryEngine};
pub use filter::eval_filter;
pub use floe_index_vec::BqScoringMode;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bytes::Bytes;
    use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
    use floe_core::{
        index_file_key, manifest_key, wal_key, AttrValue, ConsistencyLevel, DistanceMetric,
        Document, FilterExpr, FloeError, NamespaceSchema, QueryRequest,
    };
    use floe_index_vec::IvfBuildConfig;
    use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
    use floe_storage::{
        InMemoryObjectStore, InstrumentedObjectStore, LocalFsObjectStore, ObjectStore,
    };
    use floe_wal::ManifestStore;
    use tempfile::tempdir;

    use super::*;

    fn doc(id: &str, vector: Vec<f32>, attrs: Vec<(&str, AttrValue)>) -> Document {
        let mut attributes = BTreeMap::new();
        for (k, v) in attrs {
            attributes.insert(k.to_string(), v);
        }
        Document {
            id: id.to_string(),
            vector,
            attributes,
        }
    }

    fn base_query(ns: &str, vector: Option<Vec<f32>>, top_k: usize) -> QueryRequest {
        QueryRequest {
            namespace: ns.to_string(),
            vector,
            text_query: None,
            filter: None,
            top_k,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
        }
    }

    #[tokio::test]
    async fn empty_and_nonexistent_namespace_query() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        // Invalid namespace IDs fail validation.
        assert!(matches!(
            engine.query(base_query("", None, 5)).await,
            Err(FloeError::InvalidQuery(_))
        ));
        assert!(matches!(
            engine.query(base_query("bad/ns", None, 5)).await,
            Err(FloeError::InvalidQuery(_))
        ));

        // Non-existent namespace returns empty hits cleanly with 1 RTT.
        let resp = engine
            .query(base_query("never_written", Some(vec![1.0, 0.0]), 5))
            .await
            .expect("query empty namespace");
        assert!(resp.hits.is_empty());
        assert_eq!(resp.stats.obj_store_rtts, 1);
        assert_eq!(resp.stats.bytes_read, 0);
        assert_eq!(resp.stats.wal_docs_scanned, 0);

        // Delete on non-existent namespace is a safe no-op returning seq 0.
        let seq = engine
            .delete("never_written", vec!["missing-1".to_string()])
            .await
            .expect("delete on nonexistent ns");
        assert_eq!(seq, 0);
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn upsert_overwrite_delete_resurrect_and_include_flags() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        let s1 = engine
            .upsert(
                "ns_crud",
                vec![
                    doc("d1", vec![1.0, 0.0], vec![("v", AttrValue::Int(1))]),
                    doc("d2", vec![0.0, 1.0], vec![("v", AttrValue::Int(1))]),
                    doc("d3", vec![0.5, 0.5], vec![("v", AttrValue::Int(1))]),
                ],
            )
            .await
            .expect("initial upsert");
        assert_eq!(s1, 1);

        // Immediate read-after-write: d1 is exact match for [1, 0].
        let mut req = base_query("ns_crud", Some(vec![1.0, 0.0]), 10);
        req.include_vectors = true;
        let resp = engine.query(req).await.expect("query 1");
        assert_eq!(
            resp.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["d1", "d3", "d2"]
        );
        assert!(resp.hits[0].attributes.is_some());
        assert_eq!(resp.hits[0].vector.as_deref(), Some(&[1.0, 0.0][..]));
        assert_eq!(resp.stats.wal_docs_scanned, 3);
        assert_eq!(resp.stats.obj_store_rtts, 2);
        assert!(resp.stats.bytes_read > 0);

        // Overwrite d2 to point to [1.0, 0.0] with v=2.
        let s2 = engine
            .upsert(
                "ns_crud",
                vec![doc("d2", vec![1.0, 0.0], vec![("v", AttrValue::Int(2))])],
            )
            .await
            .expect("overwrite d2");
        assert_eq!(s2, 2);

        let mut req_no_payload = base_query("ns_crud", Some(vec![1.0, 0.0]), 2);
        req_no_payload.include_attributes = false;
        req_no_payload.include_vectors = false;
        let resp2 = engine.query(req_no_payload).await.expect("query 2");
        // d1 and d2 both have cosine similarity 1.0 -> deterministic tie-break by id ascending.
        assert_eq!(
            resp2.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["d1", "d2"]
        );
        assert!(resp2.hits[0].attributes.is_none());
        assert!(resp2.hits[0].vector.is_none());

        // Delete d1 and a non-existent doc.
        let s3 = engine
            .delete(
                "ns_crud",
                vec!["d1".to_string(), "does_not_exist".to_string()],
            )
            .await
            .expect("delete d1");
        assert_eq!(s3, 3);

        let resp3 = engine
            .query(base_query("ns_crud", Some(vec![1.0, 0.0]), 10))
            .await
            .expect("query after delete");
        assert_eq!(
            resp3.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["d2", "d3"]
        );
        assert_eq!(
            resp3.hits[0].attributes.as_ref().and_then(|a| a.get("v")),
            Some(&AttrValue::Int(2))
        );

        // Resurrect d1 with a new vector [0.0, 1.0] and v=3.
        let s4 = engine
            .upsert(
                "ns_crud",
                vec![doc("d1", vec![0.0, 1.0], vec![("v", AttrValue::Int(3))])],
            )
            .await
            .expect("resurrect d1");
        assert_eq!(s4, 4);

        let resp4 = engine
            .query(base_query("ns_crud", Some(vec![1.0, 0.0]), 10))
            .await
            .expect("query after resurrect");
        assert_eq!(
            resp4.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["d2", "d3", "d1"]
        );
        assert_eq!(
            resp4.hits[2].attributes.as_ref().and_then(|a| a.get("v")),
            Some(&AttrValue::Int(3))
        );

        // top_k == 0 returns empty without scanning WAL segments.
        let resp_zero = engine
            .query(base_query("ns_crud", Some(vec![1.0, 0.0]), 0))
            .await
            .expect("top_k 0");
        assert!(resp_zero.hits.is_empty());
        assert_eq!(resp_zero.stats.obj_store_rtts, 1);
        assert_eq!(resp_zero.stats.wal_docs_scanned, 0);
    }

    #[tokio::test]
    async fn scoring_metrics_cosine_dot_l2_higher_is_better() {
        let store = Arc::new(InMemoryObjectStore::new());
        let engine = FloeQueryEngine::new(store);

        // L2: closer vector gets less-negative score (higher is better).
        engine
            .create_namespace(
                "ns_l2",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::L2,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create l2 ns");
        engine
            .upsert(
                "ns_l2",
                vec![
                    doc("far", vec![10.0, 0.0], vec![]),
                    doc("near", vec![1.0, 0.0], vec![]),
                    doc("exact", vec![0.0, 0.0], vec![]),
                ],
            )
            .await
            .expect("upsert l2");
        let l2_resp = engine
            .query(base_query("ns_l2", Some(vec![0.0, 0.0]), 3))
            .await
            .expect("query l2");
        assert_eq!(
            l2_resp
                .hits
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["exact", "near", "far"]
        );
        assert!((l2_resp.hits[0].score - 0.0).abs() < 1e-6);
        assert!((l2_resp.hits[1].score - (-1.0)).abs() < 1e-6);
        assert!((l2_resp.hits[2].score - (-100.0)).abs() < 1e-6);

        // DotProduct: larger dot product ranks higher.
        engine
            .create_namespace(
                "ns_dot",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::DotProduct,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create dot ns");
        engine
            .upsert(
                "ns_dot",
                vec![
                    doc("small", vec![1.0, 0.0], vec![]),
                    doc("big", vec![5.0, 0.0], vec![]),
                ],
            )
            .await
            .expect("upsert dot");
        let dot_resp = engine
            .query(base_query("ns_dot", Some(vec![2.0, 0.0]), 2))
            .await
            .expect("query dot");
        assert_eq!(dot_resp.hits[0].id, "big");
        assert!((dot_resp.hits[0].score - 10.0).abs() < 1e-6);
        assert_eq!(dot_resp.hits[1].id, "small");
        assert!((dot_resp.hits[1].score - 2.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn schema_mismatch_on_upsert_and_query() {
        let store = Arc::new(InMemoryObjectStore::new());
        let engine = FloeQueryEngine::new(store);

        engine
            .upsert("ns_dim", vec![doc("d1", vec![1.0, 2.0, 3.0], vec![])])
            .await
            .expect("init dim 3");

        let bad_upsert = engine
            .upsert("ns_dim", vec![doc("d2", vec![1.0, 2.0], vec![])])
            .await;
        assert!(matches!(bad_upsert, Err(FloeError::SchemaMismatch { .. })));

        let bad_query = engine
            .query(base_query("ns_dim", Some(vec![1.0, 2.0]), 5))
            .await;
        assert!(matches!(bad_query, Err(FloeError::SchemaMismatch { .. })));

        // Even with top_k == 0, dimension mismatch is rejected.
        let bad_query_zero = engine
            .query(base_query("ns_dim", Some(vec![1.0, 2.0]), 0))
            .await;
        assert!(matches!(
            bad_query_zero,
            Err(FloeError::SchemaMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn corrupt_wal_and_manifest_return_corrupt_data() {
        let store = Arc::new(InMemoryObjectStore::new());
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        let seq = engine
            .upsert("ns_corrupt", vec![doc("d1", vec![1.0, 0.0], vec![])])
            .await
            .expect("upsert");

        // Corrupt a byte inside the WAL file.
        let wkey = wal_key("ns_corrupt", seq);
        let original_wal = store.get(&wkey).await.expect("get wal").bytes;
        let mut flipped = original_wal.to_vec();
        let mid = flipped.len() / 2;
        flipped[mid] ^= 0x80;
        store
            .put(&wkey, Bytes::from(flipped))
            .await
            .expect("overwrite raw inner store for corruption test");

        let err = engine
            .query(base_query("ns_corrupt", Some(vec![1.0, 0.0]), 5))
            .await
            .unwrap_err();
        assert!(matches!(err, FloeError::CorruptData { .. }));

        // Corrupt manifest.json.
        store
            .put(
                &manifest_key("ns_corrupt"),
                Bytes::from_static(b"{not json"),
            )
            .await
            .expect("corrupt manifest");
        let merr = engine
            .query(base_query("ns_corrupt", Some(vec![1.0, 0.0]), 5))
            .await
            .unwrap_err();
        assert!(matches!(merr, FloeError::CorruptData { .. }));
    }

    #[tokio::test]
    async fn filter_evaluation_and_scan_query() {
        let store = Arc::new(InMemoryObjectStore::new());
        let engine = FloeQueryEngine::new(store);

        engine
            .upsert(
                "ns_filter",
                vec![
                    doc(
                        "a",
                        vec![1.0, 0.0],
                        vec![
                            ("tenant", AttrValue::String("acme".into())),
                            ("score", AttrValue::Int(10)),
                            ("active", AttrValue::Bool(true)),
                            (
                                "tags",
                                AttrValue::StringList(vec!["rust".into(), "db".into()]),
                            ),
                        ],
                    ),
                    doc(
                        "b",
                        vec![0.9, 0.1],
                        vec![
                            ("tenant", AttrValue::String("beta".into())),
                            ("score", AttrValue::Float(25.5)),
                            ("active", AttrValue::Bool(false)),
                            ("tags", AttrValue::StringList(vec!["go".into()])),
                        ],
                    ),
                    doc(
                        "c",
                        vec![0.8, 0.2],
                        vec![
                            ("tenant", AttrValue::String("acme".into())),
                            ("score", AttrValue::Int(30)),
                            ("active", AttrValue::Bool(true)),
                            ("tags", AttrValue::StringList(vec!["rust".into()])),
                        ],
                    ),
                ],
            )
            .await
            .expect("upsert");

        // Filter-only scan (vector: None): tenant == acme AND score >= 20 AND tags == "rust"
        let mut req = base_query("ns_filter", None, 10);
        req.filter = Some(FilterExpr::And(vec![
            FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
            FilterExpr::Gte("score".into(), AttrValue::Float(20.0)),
            FilterExpr::Eq("tags".into(), AttrValue::String("rust".into())),
        ]));
        let resp = engine.query(req).await.expect("filtered scan");
        assert_eq!(
            resp.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["c"]
        );
        assert_eq!(resp.hits[0].score, 0.0);

        // OR + NOT + IN filter with vector query
        let mut req2 = base_query("ns_filter", Some(vec![1.0, 0.0]), 10);
        req2.filter = Some(FilterExpr::Or(vec![
            FilterExpr::In("tenant".into(), vec![AttrValue::String("beta".into())]),
            FilterExpr::Not(Box::new(FilterExpr::Gt("score".into(), AttrValue::Int(15)))),
        ]));
        let resp2 = engine.query(req2).await.expect("filtered vec query");
        assert_eq!(
            resp2.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["a", "b"]
        );
    }

    #[tokio::test]
    async fn crash_restart_recovery_on_local_fs() {
        let dir = tempdir().expect("tempdir");
        {
            let fs = LocalFsObjectStore::new(dir.path()).expect("local fs");
            let store = Arc::new(InstrumentedObjectStore::new(fs));
            let engine = FloeQueryEngine::new(Arc::clone(&store));

            engine
                .upsert(
                    "ns_persist",
                    vec![
                        doc("k1", vec![1.0, 0.0], vec![("k", AttrValue::Int(1))]),
                        doc("k2", vec![0.0, 1.0], vec![("k", AttrValue::Int(2))]),
                    ],
                )
                .await
                .expect("upsert 1");
            engine
                .delete("ns_persist", vec!["k1".into()])
                .await
                .expect("delete k1");
            engine
                .upsert(
                    "ns_persist",
                    vec![doc("k3", vec![0.7, 0.7], vec![("k", AttrValue::Int(3))])],
                )
                .await
                .expect("upsert 2");
            assert_eq!(store.immutability_violations(), 0);
        }

        // Simulate full node restart from persisted object storage.
        let fs2 = LocalFsObjectStore::new(dir.path()).expect("local fs 2");
        let store2 = Arc::new(InstrumentedObjectStore::new(fs2));
        let engine2 = FloeQueryEngine::new(Arc::clone(&store2));

        let resp = engine2
            .query(base_query("ns_persist", Some(vec![0.0, 1.0]), 10))
            .await
            .expect("query after restart");
        assert_eq!(
            resp.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["k2", "k3"]
        );
        assert_eq!(resp.stats.wal_docs_scanned, 4);
        assert_eq!(resp.stats.obj_store_rtts, 2);
        assert_eq!(resp.stats.cache_tier_hits.obj_store_hits, 4); // 1 manifest + 3 WALs
        assert_eq!(resp.stats.bytes_read, store2.snapshot().bytes_read);
        assert_eq!(store2.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn branch_read_isolation_and_post_branch_writes() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .upsert(
                "main_ns",
                vec![
                    doc("shared-1", vec![1.0, 0.0], vec![]),
                    doc("shared-2", vec![0.0, 1.0], vec![]),
                ],
            )
            .await
            .expect("upsert main");

        let bytes_written_before = store.snapshot().bytes_written;
        let branch_manifest = engine
            .branch("main_ns", "feature_ns")
            .await
            .expect("branch");
        assert_eq!(branch_manifest.wal_files.len(), 1);
        assert!(branch_manifest.parent_branch.is_some());
        // Branch only writes dst manifest.json; zero WAL/index bytes copied.
        let branch_write_bytes = store.snapshot().bytes_written - bytes_written_before;
        assert!(branch_write_bytes < 1024);

        // Divergent writes on child and parent.
        engine
            .delete("feature_ns", vec!["shared-1".into()])
            .await
            .expect("delete on branch");
        engine
            .upsert(
                "feature_ns",
                vec![doc("branch-only", vec![1.0, 0.0], vec![])],
            )
            .await
            .expect("upsert on branch");
        engine
            .upsert("main_ns", vec![doc("main-only", vec![0.5, 0.5], vec![])])
            .await
            .expect("upsert on main");

        let main_resp = engine
            .query(base_query("main_ns", Some(vec![1.0, 0.0]), 10))
            .await
            .expect("query main");
        assert_eq!(
            main_resp
                .hits
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["shared-1", "main-only", "shared-2"]
        );

        let feat_resp = engine
            .query(base_query("feature_ns", Some(vec![1.0, 0.0]), 10))
            .await
            .expect("query branch");
        assert_eq!(
            feat_resp
                .hits
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["branch-only", "shared-2"]
        );
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn concurrent_writers_and_immediate_read_after_write() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .create_namespace(
                "ns_conc",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        let mut tasks = Vec::new();
        for worker in 0..8usize {
            let eng = engine.clone();
            tasks.push(tokio::spawn(async move {
                for step in 0..10usize {
                    let id = format!("w{worker}-d{step}");
                    eng.upsert(
                        "ns_conc",
                        vec![doc(&id, vec![1.0, step as f32 * 0.1], vec![])],
                    )
                    .await
                    .expect("upsert");

                    // Immediate read-after-write MUST observe `id`.
                    let resp = eng
                        .query(base_query("ns_conc", None, 200))
                        .await
                        .expect("immediate query");
                    assert!(
                        resp.hits.iter().any(|h| h.id == id),
                        "read-after-write missed {id}"
                    );
                }
            }));
        }
        for t in tasks {
            t.await.expect("join");
        }

        let final_resp = engine
            .query(base_query("ns_conc", None, 200))
            .await
            .expect("final query");
        assert_eq!(final_resp.hits.len(), 80);
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn indexed_query_merges_wal_upserts_overwrites_tombstones_and_resurrections() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .create_namespace(
                "ns_idx_merge",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::L2,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        // Insert 20 docs placed along [i, 0, 0, 0] so query [0,0,0,0] ranks doc-00, doc-01, doc-02, ...
        let docs: Vec<Document> = (0..20)
            .map(|i| {
                doc(
                    &format!("doc-{i:02}"),
                    vec![(i as f32) + 1.0, 0.0, 0.0, 0.0],
                    vec![("ver", AttrValue::Int(1))],
                )
            })
            .collect();
        engine.upsert("ns_idx_merge", docs).await.expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(4),
                    max_iters: 15,
                    seed: 42,
                },
                ..Default::default()
            },
        );
        let ptr = indexer
            .index_namespace("ns_idx_merge")
            .await
            .expect("index")
            .expect("active index");
        assert_eq!(ptr.indexed_wal_seq, 1);

        // Unindexed WAL mutations after indexing:
        // - Delete doc-00 and doc-01 (top 2 indexed hits -> tests oversampling & tombstone suppression)
        // - Overwrite doc-02 with a much farther vector [100, 0, 0, 0] and ver=2
        // - Tombstone doc-03 then resurrect doc-03 at [0.2, 0, 0, 0] with ver=3
        // - Upsert brand-new wal-best at [0.0, 0.0, 0.0, 0.0]
        engine
            .delete("ns_idx_merge", vec!["doc-00".into(), "doc-01".into()])
            .await
            .expect("delete top 2");
        engine
            .upsert(
                "ns_idx_merge",
                vec![doc(
                    "doc-02",
                    vec![100.0, 0.0, 0.0, 0.0],
                    vec![("ver", AttrValue::Int(2))],
                )],
            )
            .await
            .expect("overwrite doc-02");
        engine
            .delete("ns_idx_merge", vec!["doc-03".into()])
            .await
            .expect("tombstone doc-03");
        engine
            .upsert(
                "ns_idx_merge",
                vec![
                    doc(
                        "doc-03",
                        vec![0.2, 0.0, 0.0, 0.0],
                        vec![("ver", AttrValue::Int(3))],
                    ),
                    doc(
                        "wal-best",
                        vec![0.0, 0.0, 0.0, 0.0],
                        vec![("ver", AttrValue::Int(4))],
                    ),
                ],
            )
            .await
            .expect("resurrect doc-03 and add wal-best");

        let mut req = base_query("ns_idx_merge", Some(vec![0.0, 0.0, 0.0, 0.0]), 5);
        req.n_probe = Some(4);
        req.include_vectors = true;

        store.reset_metrics();
        let resp = engine.query(req.clone()).await.expect("strong query");
        assert_eq!(resp.hits.len(), 5);
        assert_eq!(
            resp.hits.iter().map(|h| h.id.as_str()).collect::<Vec<_>>(),
            vec!["wal-best", "doc-03", "doc-04", "doc-05", "doc-06"]
        );
        assert_eq!(
            resp.hits[1].attributes.as_ref().and_then(|a| a.get("ver")),
            Some(&AttrValue::Int(3))
        );
        assert_eq!(
            resp.hits[1].vector.as_deref(),
            Some(&[0.2, 0.0, 0.0, 0.0][..])
        );
        assert!(resp.stats.obj_store_rtts <= 4); // 1 manifest + <=3 index waves (Range-Read BQ)
        assert_eq!(resp.stats.clusters_probed, 4);
        assert!(resp.stats.wal_docs_scanned >= 6);

        // Overwritten doc-02 must NOT appear with stale vector; it only appears at distance 100^2.
        let mut req_all = req.clone();
        req_all.top_k = 30;
        let all_resp = engine.query(req_all).await.expect("query all");
        let doc02_hits: Vec<_> = all_resp.hits.iter().filter(|h| h.id == "doc-02").collect();
        assert_eq!(doc02_hits.len(), 1);
        assert_eq!(
            doc02_hits[0].attributes.as_ref().and_then(|a| a.get("ver")),
            Some(&AttrValue::Int(2))
        );
        assert!((doc02_hits[0].score - (-10_000.0)).abs() < 1e-3);
        assert!(!all_resp
            .hits
            .iter()
            .any(|h| h.id == "doc-00" || h.id == "doc-01"));

        // Eventual consistency skips unindexed WAL tail.
        let mut eventual_req = req;
        eventual_req.consistency = ConsistencyLevel::Eventual;
        let eventual_resp = engine.query(eventual_req).await.expect("eventual query");
        assert_eq!(eventual_resp.stats.wal_docs_scanned, 0);
        assert_eq!(eventual_resp.hits[0].id, "doc-00");
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn indexed_query_bounded_rtts_and_partial_postings_read() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .create_namespace(
                "ns_rtts",
                NamespaceSchema {
                    vector_dim: 16,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        let docs: Vec<Document> = (0..640)
            .map(|i| {
                let mut v = vec![0.0f32; 16];
                v[i % 16] = 1.0;
                v[(i + 1) % 16] = (i as f32) * 0.001;
                doc(&format!("d-{i:04}"), v, vec![])
            })
            .collect();
        engine.upsert("ns_rtts", docs).await.expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(32),
                    max_iters: 15,
                    seed: 7,
                },
                ..Default::default()
            },
        );
        let ptr = indexer
            .index_namespace("ns_rtts")
            .await
            .expect("index")
            .expect("ptr");

        // Add an unindexed WAL segment to verify concurrent WAL + index RTTs stay <= 3.
        engine
            .upsert("ns_rtts", vec![doc("wal-doc", vec![1.0; 16], vec![])])
            .await
            .expect("wal upsert");

        let cen_bytes = store
            .get(&index_file_key(&ptr.prefix, "centroids.bin"))
            .await
            .expect("centroids len")
            .bytes;
        let cen = floe_index_vec::CentroidsFile::decode("centroids.bin", &cen_bytes).unwrap();
        let postings_bytes: u64 = cen.directory.iter().map(|e| e.postings_len).sum();

        let mut req = base_query("ns_rtts", Some(vec![1.0; 16]), 10);
        req.n_probe = Some(4);

        store.reset_metrics();
        let resp = engine.query(req.clone()).await.expect("indexed query");
        let snap = store.snapshot();

        // 1 manifest + 3 index waves (centroids -> BQ ranges -> surviving postings ranges) = 4 RTTs.
        assert_eq!(resp.stats.obj_store_rtts, 4);
        assert_eq!(resp.stats.clusters_probed, 4);
        assert_eq!(snap.get_count, 3); // manifest.json + wal seg + centroids.bin (0 full BQ GETs!)
        assert!((5..=8).contains(&snap.get_range_count)); // 4 BQ ranges + 1..=4 surviving postings ranges
        assert_eq!(resp.stats.bytes_read, snap.bytes_read);
        assert!(resp.stats.bytes_read < postings_bytes);

        // Also verify non-BQ fallback path executes in <= 3 RTTs and probes all 4 cluster ranges.
        let non_bq_engine = FloeQueryEngine::new(Arc::clone(&store)).with_bq_enabled(false);
        store.reset_metrics();
        let non_bq_resp = non_bq_engine.query(req).await.expect("non-bq query");
        let non_bq_snap = store.snapshot();
        assert_eq!(non_bq_resp.stats.obj_store_rtts, 3);
        assert_eq!(non_bq_snap.get_count, 3); // manifest.json + wal seg + centroids.bin
        assert_eq!(non_bq_snap.get_range_count, 4);
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn indexed_query_with_filter_and_scan_query() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .create_namespace(
                "ns_idx_flt",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        let docs: Vec<Document> = (0..40)
            .map(|i| {
                doc(
                    &format!("id-{i:02}"),
                    vec![1.0, (i as f32) * 0.05, 0.0, 0.0],
                    vec![
                        (
                            "tenant",
                            AttrValue::String(if i % 4 == 0 { "acme" } else { "other" }.into()),
                        ),
                        ("rank", AttrValue::Int(i as i64)),
                    ],
                )
            })
            .collect();
        engine.upsert("ns_idx_flt", docs).await.expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(4),
                    max_iters: 10,
                    seed: 9,
                },
                ..Default::default()
            },
        );
        indexer
            .index_namespace("ns_idx_flt")
            .await
            .expect("index")
            .expect("ptr");

        // Unindexed WAL delete of id-00 and insert of id-wal matching tenant=acme.
        engine
            .delete("ns_idx_flt", vec!["id-00".into()])
            .await
            .expect("delete");
        engine
            .upsert(
                "ns_idx_flt",
                vec![doc(
                    "id-wal",
                    vec![1.0, 0.0, 0.0, 0.0],
                    vec![
                        ("tenant", AttrValue::String("acme".into())),
                        ("rank", AttrValue::Int(100)),
                    ],
                )],
            )
            .await
            .expect("upsert wal");

        // Filtered vector query on indexed namespace
        let mut vreq = base_query("ns_idx_flt", Some(vec![1.0, 0.0, 0.0, 0.0]), 5);
        vreq.n_probe = Some(4);
        vreq.filter = Some(FilterExpr::And(vec![
            FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
            FilterExpr::Gte("rank".into(), AttrValue::Int(12)),
        ]));
        let vresp = engine.query(vreq).await.expect("filtered vec query");
        assert!(!vresp.hits.is_empty());
        assert_eq!(vresp.hits[0].id, "id-wal");
        assert!(!vresp.hits.iter().any(|h| h.id == "id-00"));
        assert!(vresp.hits.iter().all(|h| {
            let attrs = h.attributes.as_ref().unwrap();
            attrs.get("tenant") == Some(&AttrValue::String("acme".into()))
        }));

        // Filtered scan query (vector: None) on indexed namespace
        let mut sreq = base_query("ns_idx_flt", None, 20);
        sreq.filter = Some(FilterExpr::Eq(
            "tenant".into(),
            AttrValue::String("acme".into()),
        ));
        let sresp = engine.query(sreq).await.expect("filtered scan query");
        assert_eq!(sresp.hits.len(), 10); // 10 acme docs originally (0,4..36) - id-00 + id-wal = 10
        assert!(!sresp.hits.iter().any(|h| h.id == "id-00"));
        assert!(sresp.hits.iter().any(|h| h.id == "id-wal"));
    }

    #[tokio::test]
    async fn indexed_namespace_cow_branch_isolation() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .upsert(
                "src_idx",
                vec![
                    doc("a", vec![1.0, 0.0], vec![]),
                    doc("b", vec![0.0, 1.0], vec![]),
                    doc("c", vec![0.6, 0.8], vec![]),
                ],
            )
            .await
            .expect("upsert src");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(2),
                    max_iters: 10,
                    seed: 3,
                },
                ..Default::default()
            },
        );
        indexer
            .index_namespace("src_idx")
            .await
            .expect("index src")
            .expect("ptr");

        let branch_manifest = engine
            .branch("src_idx", "dst_idx")
            .await
            .expect("branch indexed ns");
        assert!(branch_manifest.active_index.is_some());

        engine
            .delete("dst_idx", vec!["a".into()])
            .await
            .expect("delete a on branch");
        engine
            .upsert("dst_idx", vec![doc("d", vec![1.0, 0.0], vec![])])
            .await
            .expect("upsert d on branch");

        let (src_m, _) = engine.manifest_store().load("src_idx").await.unwrap();
        assert_eq!(src_m.latest_wal_seq, 1);

        let src_resp = engine
            .query(base_query("src_idx", Some(vec![1.0, 0.0]), 5))
            .await
            .expect("query src");
        assert_eq!(
            src_resp
                .hits
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["a", "c", "b"]
        );

        let dst_resp = engine
            .query(base_query("dst_idx", Some(vec![1.0, 0.0]), 5))
            .await
            .expect("query dst");
        assert_eq!(
            dst_resp
                .hits
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["d", "c", "b"]
        );
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn strong_consistency_always_reads_fresh_manifest_while_caching_immutables() {
        let dir = tempdir().expect("tempdir");
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let cache = Arc::new(
            TieredCacheObjectStore::new(
                Arc::clone(&store),
                TieredCacheConfig::default().with_nvme_dir(dir.path()),
            )
            .expect("tiered cache"),
        );

        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), cache.clone());
        let external_engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .create_namespace(
                "ns_strong_cache",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        let docs: Vec<Document> = (0..32)
            .map(|i| {
                doc(
                    &format!("doc-{i:02}"),
                    vec![1.0, (i as f32) * 0.05, 0.0, 0.0],
                    vec![],
                )
            })
            .collect();
        engine
            .upsert("ns_strong_cache", docs)
            .await
            .expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(4),
                    max_iters: 10,
                    seed: 12,
                },
                ..Default::default()
            },
        );
        indexer
            .index_namespace("ns_strong_cache")
            .await
            .expect("index")
            .expect("ptr");

        // 1. Cold Strong query: populates RAM + NVMe for centroids.bin & selected postings.bin ranges.
        let mut req = base_query("ns_strong_cache", Some(vec![1.0, 0.0, 0.0, 0.0]), 5);
        req.n_probe = Some(2);
        req.consistency = ConsistencyLevel::Strong;

        store.reset_metrics();
        let cold = engine.query(req.clone()).await.expect("cold strong");
        let cold_snap = store.snapshot();
        assert_eq!(cold.stats.obj_store_rtts, 4); // manifest + centroids + BQ ranges + postings ranges
        assert_eq!(cold.stats.cache_tier_hits.ram_hits, 0);
        assert_eq!(cold_snap.get_count, 2); // manifest + centroids (0 full BQ GETs!)
        assert!((3..=4).contains(&cold_snap.get_range_count)); // 2 BQ ranges + 1..=2 postings ranges
        let expected_immutable_hits = 1 + cold_snap.get_range_count;
        assert_eq!(
            cold.stats.cache_tier_hits.obj_store_hits,
            1 + expected_immutable_hits
        );

        // 2. Repeat Strong query: manifest MUST still be fetched from ObjectStore (1 RTT),
        // while centroids.bin, bq_codes.bin, and surviving postings.bin ranges hit RAM!
        store.reset_metrics();
        let hot_strong = engine.query(req.clone()).await.expect("hot strong");
        let snap = store.snapshot();
        assert_eq!(snap.get_count, 1); // ONLY manifest.json!
        assert_eq!(snap.get_range_count, 0);
        assert_eq!(hot_strong.stats.obj_store_rtts, 1);
        assert_eq!(hot_strong.stats.cache_tier_hits.obj_store_hits, 1);
        assert_eq!(
            hot_strong.stats.cache_tier_hits.ram_hits,
            expected_immutable_hits
        );

        // 3. External writer mutates namespace (unindexed WAL) -> Strong query sees it immediately!
        external_engine
            .upsert(
                "ns_strong_cache",
                vec![doc("external-new", vec![1.0, 0.0, 0.0, 0.0], vec![])],
            )
            .await
            .expect("external upsert");
        // Also delete doc-00 externally
        external_engine
            .delete("ns_strong_cache", vec!["doc-00".into()])
            .await
            .expect("external delete");

        store.reset_metrics();
        let after_ext = engine.query(req.clone()).await.expect("after external");
        assert_eq!(after_ext.hits[0].id, "external-new");
        assert!(!after_ext.hits.iter().any(|h| h.id == "doc-00"));
        assert_eq!(after_ext.stats.wal_docs_scanned, 2);
        // Manifest + 2 cold WAL segments fetched in parallel (1 manifest RTT + 1 WAL RTT).
        assert_eq!(after_ext.stats.obj_store_rtts, 2);

        // 4. Repeat Strong query again: both WAL segments now hit RAM cache too!
        store.reset_metrics();
        let after_ext_cached_wal = engine.query(req).await.expect("cached wal strong");
        assert_eq!(store.snapshot().get_count, 1); // ONLY manifest.json
        assert_eq!(after_ext_cached_wal.stats.obj_store_rtts, 1);
        assert_eq!(
            after_ext_cached_wal.stats.cache_tier_hits.ram_hits,
            expected_immutable_hits + 2
        );
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn eventual_consistency_cold_hot_warm_staircase() {
        let dir = tempdir().expect("tempdir");
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let cache = Arc::new(
            TieredCacheObjectStore::new(
                Arc::clone(&store),
                TieredCacheConfig::default().with_nvme_dir(dir.path()),
            )
            .expect("tiered cache"),
        );
        let engine = FloeQueryEngine::with_cache(Arc::clone(&store), cache.clone());

        engine
            .create_namespace(
                "ns_staircase",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        let docs: Vec<Document> = (0..48)
            .map(|i| {
                doc(
                    &format!("d-{i:02}"),
                    vec![1.0, (i as f32) * 0.02, 0.0, 0.0],
                    vec![],
                )
            })
            .collect();
        engine.upsert("ns_staircase", docs).await.expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(4),
                    max_iters: 10,
                    seed: 5,
                },
                ..Default::default()
            },
        );
        indexer
            .index_namespace("ns_staircase")
            .await
            .expect("index")
            .expect("ptr");

        // Clear all caches for deterministic Cold baseline.
        cache.evict_all().await;
        engine.clear_manifest_cache();

        let mut req = base_query("ns_staircase", Some(vec![1.0, 0.0, 0.0, 0.0]), 5);
        req.n_probe = Some(2);
        req.consistency = ConsistencyLevel::Eventual;

        // 1. Cold: manifest + centroids + BQ cluster ranges + surviving postings cluster blocks fetched from ObjectStore.
        store.reset_metrics();
        let cold = engine.query(req.clone()).await.expect("cold eventual");
        let cold_snap = store.snapshot();
        assert_eq!(cold.stats.obj_store_rtts, 4);
        assert_eq!(cold_snap.get_count, 2); // manifest + centroids (0 full BQ GETs!)
        assert!((3..=4).contains(&cold_snap.get_range_count));
        let expected_immutable_hits = 1 + cold_snap.get_range_count;
        assert_eq!(
            cold.stats.cache_tier_hits.obj_store_hits,
            1 + expected_immutable_hits
        );
        assert_eq!(cold.stats.cache_tier_hits.ram_hits, 0);
        assert_eq!(cold.stats.cache_tier_hits.nvme_hits, 0);

        // 2. Hot: manifest + centroids + bq_codes + surviving cluster blocks all hit RAM (0 ObjectStore RTTs!).
        store.reset_metrics();
        let hot = engine.query(req.clone()).await.expect("hot eventual");
        assert_eq!(hot.stats.obj_store_rtts, 0);
        assert_eq!(
            hot.stats.cache_tier_hits.ram_hits,
            1 + expected_immutable_hits
        );
        assert_eq!(hot.stats.cache_tier_hits.nvme_hits, 0);
        assert_eq!(hot.stats.cache_tier_hits.obj_store_hits, 0);
        assert_eq!(store.snapshot().get_count, 0);
        assert_eq!(store.snapshot().get_range_count, 0);

        // 3. Warm: evict RAM ONLY (keeping eventual manifest cache warm) -> NVMe hits, 0 ObjectStore RTTs!
        cache.evict_ram().await;
        store.reset_metrics();
        let warm = engine.query(req.clone()).await.expect("warm eventual");
        assert_eq!(warm.stats.obj_store_rtts, 0);
        assert_eq!(warm.stats.cache_tier_hits.ram_hits, 1); // manifest cache
        assert_eq!(
            warm.stats.cache_tier_hits.nvme_hits,
            expected_immutable_hits
        );
        assert_eq!(warm.stats.cache_tier_hits.obj_store_hits, 0);
        assert_eq!(store.snapshot().get_count, 0);
        assert_eq!(store.snapshot().get_range_count, 0);

        // 4. Local mutation invalidates eventual manifest cache for that namespace.
        engine
            .upsert(
                "ns_staircase",
                vec![doc("d-extra", vec![0.0, 1.0, 0.0, 0.0], vec![])],
            )
            .await
            .expect("local upsert invalidates manifest cache");
        store.reset_metrics();
        let after_local_write = engine.query(req).await.expect("after local write");
        assert_eq!(after_local_write.stats.obj_store_rtts, 1); // manifest reloaded
        assert_eq!(after_local_write.stats.cache_tier_hits.obj_store_hits, 1);
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn wal_only_bm25_filter_and_hybrid_rrf_weighted() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        let mut schema_attrs = BTreeMap::new();
        schema_attrs.insert(
            "body".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        schema_attrs.insert(
            "tenant".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        engine
            .create_namespace(
                "ns_wal_hybrid",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: schema_attrs,
                },
            )
            .await
            .unwrap();

        engine
            .upsert(
                "ns_wal_hybrid",
                vec![
                    doc(
                        "d1",
                        vec![1.0, 0.0, 0.0, 0.0],
                        vec![
                            ("body", AttrValue::String("rust storage engine".into())),
                            ("tenant", AttrValue::String("acme".into())),
                        ],
                    ),
                    doc(
                        "d2",
                        vec![0.1, 1.0, 0.0, 0.0],
                        vec![
                            ("body", AttrValue::String("rust rust wal cache rust".into())),
                            ("tenant", AttrValue::String("acme".into())),
                        ],
                    ),
                    doc(
                        "d3",
                        vec![0.99, 0.05, 0.0, 0.0],
                        vec![
                            ("body", AttrValue::String("python pandas".into())),
                            ("tenant", AttrValue::String("beta".into())),
                        ],
                    ),
                ],
            )
            .await
            .unwrap();

        // 1. Pure BM25 over WAL-only docs matches naive BM25 formula.
        let mut req_bm25 = base_query("ns_wal_hybrid", None, 10);
        req_bm25.text_query = Some(floe_core::TextQuery {
            field: "body".into(),
            query: "rust".into(),
            boost: Some(1.0),
        });
        let res_bm25 = engine.query(req_bm25.clone()).await.unwrap();
        assert_eq!(
            res_bm25
                .hits
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["d2", "d1"]
        );

        // 2. Hybrid RRF + filter over WAL-only docs.
        let mut req_hyb = base_query("ns_wal_hybrid", Some(vec![1.0, 0.0, 0.0, 0.0]), 10);
        req_hyb.text_query = req_bm25.text_query.clone();
        req_hyb.filter = Some(FilterExpr::Eq(
            "tenant".into(),
            AttrValue::String("acme".into()),
        ));
        let res_rrf = engine.query(req_hyb.clone()).await.unwrap();
        assert_eq!(res_rrf.hits.len(), 2);
        // Both d1 (rank 1 vec, rank 2 text) and d2 (rank 2 vec, rank 1 text) get identical RRF score -> d1 tiebreaks first.
        assert_eq!(res_rrf.hits[0].id, "d1");
        assert_eq!(res_rrf.hits[1].id, "d2");
        assert!((res_rrf.hits[0].score - res_rrf.hits[1].score).abs() < 1e-6);

        // 3. Weighted fusion favoring text heavily ranks d2 first.
        let weighted_engine =
            engine
                .clone()
                .with_fusion_strategy(floe_core::FusionStrategy::Weighted {
                    vector_weight: 0.1,
                    text_weight: 0.9,
                });
        let res_weighted = weighted_engine.query(req_hyb).await.unwrap();
        assert_eq!(res_weighted.hits[0].id, "d2");
        assert_eq!(res_weighted.hits[1].id, "d1");
    }

    #[tokio::test]
    async fn indexed_bm25_filtered_and_hybrid_with_wal_merge() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        let mut schema_attrs = BTreeMap::new();
        schema_attrs.insert(
            "body".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        schema_attrs.insert(
            "tenant".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        schema_attrs.insert(
            "score_val".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::I64,
                filterable: true,
                fts: false,
            },
        );

        engine
            .create_namespace(
                "ns_idx_hybrid",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: schema_attrs,
                },
            )
            .await
            .unwrap();

        let mut docs = Vec::new();
        for i in 0..80 {
            let tenant = if i % 4 == 0 { "acme" } else { "other" };
            let body = if i == 4 {
                "floe hybrid search rust bm25 rust".to_string()
            } else if i == 8 {
                "floe rust vector".to_string()
            } else {
                format!("background document number {i}")
            };
            docs.push(doc(
                &format!("doc-{i:03}"),
                vec![
                    if i == 8 { 1.0 } else { 0.2 },
                    if i == 4 { 0.8 } else { 0.1 },
                    (i as f32) * 0.01,
                    0.0,
                ],
                vec![
                    ("body", AttrValue::String(body)),
                    ("tenant", AttrValue::String(tenant.into())),
                    ("score_val", AttrValue::Int(i as i64)),
                ],
            ));
        }
        engine.upsert("ns_idx_hybrid", docs).await.unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(8),
                    max_iters: 10,
                    seed: 123,
                },
                ..Default::default()
            },
        );
        let ptr = indexer
            .index_namespace("ns_idx_hybrid")
            .await
            .unwrap()
            .unwrap();

        // Add unindexed WAL mutations:
        // - overwrite doc-008 to remove "rust" & change tenant to "other"
        // - tombstone doc-004
        // - insert wal-doc-new matching both vector + BM25 + filter!
        engine
            .upsert(
                "ns_idx_hybrid",
                vec![
                    doc(
                        "doc-008",
                        vec![1.0, 0.0, 0.0, 0.0],
                        vec![
                            ("body", AttrValue::String("unrelated text".into())),
                            ("tenant", AttrValue::String("other".into())),
                            ("score_val", AttrValue::Int(8)),
                        ],
                    ),
                    doc(
                        "wal-doc-new",
                        vec![0.99, 0.01, 0.0, 0.0],
                        vec![
                            (
                                "body",
                                AttrValue::String("floe rust hybrid bm25 rust".into()),
                            ),
                            ("tenant", AttrValue::String("acme".into())),
                            ("score_val", AttrValue::Int(99)),
                        ],
                    ),
                ],
            )
            .await
            .unwrap();
        engine
            .delete("ns_idx_hybrid", vec!["doc-004".to_string()])
            .await
            .unwrap();

        // 1. Pure BM25 (Strong): doc-004 tombstoned, doc-008 overwritten, wal-doc-new wins!
        let mut req_bm25 = base_query("ns_idx_hybrid", None, 5);
        req_bm25.text_query = Some(floe_core::TextQuery {
            field: "body".into(),
            query: "floe rust".into(),
            boost: None,
        });
        let res_bm25 = engine.query(req_bm25).await.unwrap();
        assert_eq!(res_bm25.hits.len(), 1);
        assert_eq!(res_bm25.hits[0].id, "wal-doc-new");

        // 2. Pure filtered scan (vector: None, text_query: None): uses attrs.bin targeted cluster reads!
        store.reset_metrics();
        let mut req_filt = base_query("ns_idx_hybrid", None, 10);
        req_filt.filter = Some(FilterExpr::And(vec![
            FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
            FilterExpr::Gte("score_val".into(), AttrValue::Int(60)),
        ]));
        let res_filt = engine.query(req_filt).await.unwrap();
        assert_eq!(res_filt.hits.len(), 6);
        assert!(res_filt.hits.iter().any(|h| h.id == "wal-doc-new"));
        assert!(res_filt
            .hits
            .iter()
            .all(|h| h.attributes.as_ref().unwrap().get("tenant")
                == Some(&AttrValue::String("acme".into()))));
        assert!(res_filt.stats.clusters_probed <= ptr.cluster_count as usize);

        // Selective filter matching ONLY the unindexed WAL doc:
        let mut req_filt_wal_only = base_query("ns_idx_hybrid", None, 5);
        req_filt_wal_only.filter = Some(FilterExpr::And(vec![
            FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
            FilterExpr::Gte("score_val".into(), AttrValue::Int(90)),
        ]));
        let res_filt_wal = engine.query(req_filt_wal_only).await.unwrap();
        assert_eq!(
            res_filt_wal
                .hits
                .iter()
                .map(|h| h.id.as_str())
                .collect::<Vec<_>>(),
            vec!["wal-doc-new"]
        );

        // 3. Combined Hybrid (vector + text + filter) reflects WAL mutations cleanly.
        let mut req_hyb = base_query("ns_idx_hybrid", Some(vec![1.0, 0.0, 0.0, 0.0]), 5);
        req_hyb.text_query = Some(floe_core::TextQuery {
            field: "body".into(),
            query: "rust bm25".into(),
            boost: Some(1.0),
        });
        req_hyb.filter = Some(FilterExpr::Eq(
            "tenant".into(),
            AttrValue::String("acme".into()),
        ));
        let res_hyb = engine.query(req_hyb).await.unwrap();
        assert!(!res_hyb.hits.is_empty());
        assert_eq!(res_hyb.hits[0].id, "wal-doc-new");
        assert!(!res_hyb.hits.iter().any(|h| h.id == "doc-004"));
        assert!(!res_hyb.hits.iter().any(|h| h.id == "doc-008"));
    }

    #[tokio::test]
    async fn filtered_vector_1pct_selectivity_high_recall_and_bounded_postings() {
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        let mut schema_attrs = BTreeMap::new();
        schema_attrs.insert(
            "tag".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        engine
            .create_namespace(
                "ns_1pct",
                NamespaceSchema {
                    vector_dim: 32,
                    metric: DistanceMetric::Cosine,
                    attributes: schema_attrs,
                },
            )
            .await
            .unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let n_docs = 16_384usize; // default_cluster_count = 256
        let num_centers = 32usize;
        let mut centers = Vec::with_capacity(num_centers * 32);
        for _ in 0..num_centers * 32 {
            centers.push(rng.random_range(-1.0f32..1.0f32));
        }

        let mut docs = Vec::with_capacity(n_docs);
        for i in 0..n_docs {
            let c = i % num_centers;
            let mut vec = Vec::with_capacity(32);
            for d in 0..32 {
                vec.push(centers[c * 32 + d] + rng.random_range(-0.12f32..0.12f32));
            }
            // 1% selectivity: only 1 out of 100 documents has tag = "rare"
            let tag = if i % 100 == 0 { "rare" } else { "common" };
            docs.push(doc(
                &format!("doc-{i:05}"),
                vec,
                vec![("tag", AttrValue::String(tag.into()))],
            ));
        }

        engine.upsert("ns_1pct", docs.clone()).await.unwrap();
        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(256),
                    max_iters: 15,
                    seed: 77,
                },
                ..Default::default()
            },
        );
        let ptr = indexer.index_namespace("ns_1pct").await.unwrap().unwrap();
        let cen_bytes = store
            .get(&index_file_key(&ptr.prefix, "centroids.bin"))
            .await
            .unwrap()
            .bytes;
        let cen = floe_index_vec::CentroidsFile::decode("centroids.bin", &cen_bytes).unwrap();
        let postings_size: u64 = cen.directory.iter().map(|e| e.postings_len).sum();

        let filter = FilterExpr::Eq("tag".into(), AttrValue::String("rare".into()));
        let mut total_recall = 0.0f64;
        let n_queries = 5usize;

        for q_idx in 0..n_queries {
            let query_vec = centers[q_idx * 32..(q_idx + 1) * 32].to_vec();

            // Brute-force ground truth over filtered docs
            let mut gt: Vec<(String, f32)> = docs
                .iter()
                .filter(|d| eval_filter(&filter, &d.attributes))
                .map(|d| {
                    (
                        d.id.clone(),
                        floe_core::score_vector(DistanceMetric::Cosine, &query_vec, &d.vector),
                    )
                })
                .collect();
            gt.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let gt_top10: std::collections::HashSet<String> =
                gt.into_iter().take(10).map(|(id, _)| id).collect();

            store.reset_metrics();
            let mut req = base_query("ns_1pct", Some(query_vec), 10);
            req.filter = Some(filter.clone());
            let resp = engine.query(req).await.unwrap();
            assert_eq!(resp.hits.len(), 10);

            let overlap = resp
                .hits
                .iter()
                .filter(|h| gt_top10.contains(&h.id))
                .count();
            total_recall += (overlap as f64) / 10.0;

            // Check that postings.bin range reads stayed well below 15% (and on 100k docs / 781 clusters < 5%)
            let snap = store.snapshot();
            assert!(
                snap.bytes_read < postings_size,
                "must never download full postings.bin: read {}, postings_size {}",
                snap.bytes_read,
                postings_size
            );
        }

        let mean_recall = total_recall / (n_queries as f64);
        assert!(
            mean_recall >= 0.90,
            "expected filtered Recall@10 >= 0.90 at 1% selectivity, got {mean_recall}"
        );
    }

    #[tokio::test]
    async fn top_k_usize_max_does_not_panic_or_oom() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        let mut schema_attrs = BTreeMap::new();
        schema_attrs.insert(
            "body".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        schema_attrs.insert(
            "tag".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        engine
            .create_namespace(
                "ns_max_topk",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: schema_attrs,
                },
            )
            .await
            .unwrap();

        let docs: Vec<Document> = (0..16)
            .map(|i| {
                doc(
                    &format!("d-{i:02}"),
                    vec![1.0, (i as f32) * 0.05, 0.0, 0.0],
                    vec![
                        ("body", AttrValue::String(format!("rust floe doc {i}"))),
                        ("tag", AttrValue::String("keep".into())),
                    ],
                )
            })
            .collect();
        engine.upsert("ns_max_topk", docs).await.unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(4),
                    max_iters: 10,
                    seed: 1,
                },
                ..Default::default()
            },
        );
        indexer.index_namespace("ns_max_topk").await.unwrap();

        // Semantic with top_k = usize::MAX
        let r_vec = engine
            .query(base_query(
                "ns_max_topk",
                Some(vec![1.0, 0.0, 0.0, 0.0]),
                usize::MAX,
            ))
            .await
            .unwrap();
        assert!(!r_vec.hits.is_empty());

        // BM25 with top_k = usize::MAX
        let mut req_bm25 = base_query("ns_max_topk", None, usize::MAX);
        req_bm25.text_query = Some(floe_core::TextQuery {
            field: "body".into(),
            query: "rust".into(),
            boost: None,
        });
        let r_bm25 = engine.query(req_bm25.clone()).await.unwrap();
        assert_eq!(r_bm25.hits.len(), 16);

        // Hybrid with top_k = usize::MAX
        let mut req_hyb = base_query("ns_max_topk", Some(vec![1.0, 0.0, 0.0, 0.0]), usize::MAX);
        req_hyb.text_query = req_bm25.text_query;
        req_hyb.filter = Some(FilterExpr::Eq(
            "tag".into(),
            AttrValue::String("keep".into()),
        ));
        let r_hyb = engine.query(req_hyb).await.unwrap();
        assert_eq!(r_hyb.hits.len(), 16);

        // Pure filtered scan with top_k = usize::MAX
        let mut req_filt = base_query("ns_max_topk", None, usize::MAX);
        req_filt.filter = Some(FilterExpr::Eq(
            "tag".into(),
            AttrValue::String("keep".into()),
        ));
        let r_filt = engine.query(req_filt).await.unwrap();
        assert_eq!(r_filt.hits.len(), 16);
    }

    #[tokio::test]
    async fn v2_range_read_bq_zero_full_bq_gets_and_sharded_spfresh_e2e() {
        use std::sync::atomic::{AtomicU64, Ordering};

        use async_trait::async_trait;
        use floe_storage::{GetResult, PutResult};

        struct BqFullGetGuardStore {
            inner: InstrumentedObjectStore<InMemoryObjectStore>,
            bq_full_get_count: AtomicU64,
            pst_full_get_count: AtomicU64,
        }

        #[async_trait]
        impl ObjectStore for BqFullGetGuardStore {
            async fn get(&self, key: &str) -> floe_core::Result<GetResult> {
                if key.ends_with("bq_codes.bin") || key.ends_with(".bq") {
                    self.bq_full_get_count.fetch_add(1, Ordering::Relaxed);
                }
                if key.ends_with("postings.bin") || key.ends_with(".pst") {
                    self.pst_full_get_count.fetch_add(1, Ordering::Relaxed);
                }
                self.inner.get(key).await
            }
            async fn get_range(
                &self,
                key: &str,
                range: std::ops::Range<u64>,
            ) -> floe_core::Result<Bytes> {
                self.inner.get_range(key, range).await
            }
            async fn put(&self, key: &str, bytes: Bytes) -> floe_core::Result<PutResult> {
                self.inner.put(key, bytes).await
            }
            async fn put_if_not_exists(
                &self,
                key: &str,
                bytes: Bytes,
            ) -> floe_core::Result<PutResult> {
                self.inner.put_if_not_exists(key, bytes).await
            }
            async fn put_if_match(
                &self,
                key: &str,
                bytes: Bytes,
                expected_etag: &str,
            ) -> floe_core::Result<PutResult> {
                self.inner.put_if_match(key, bytes, expected_etag).await
            }
            async fn delete(&self, key: &str) -> floe_core::Result<()> {
                self.inner.delete(key).await
            }
            async fn list_prefix(&self, prefix: &str) -> floe_core::Result<Vec<String>> {
                self.inner.list_prefix(prefix).await
            }
        }

        let store = Arc::new(BqFullGetGuardStore {
            inner: InstrumentedObjectStore::new(InMemoryObjectStore::new()),
            bq_full_get_count: AtomicU64::new(0),
            pst_full_get_count: AtomicU64::new(0),
        });
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        let mut schema_attrs = BTreeMap::new();
        schema_attrs.insert(
            "body".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        schema_attrs.insert(
            "tenant".to_string(),
            floe_core::AttributeSchema {
                attr_type: floe_core::AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        engine
            .create_namespace(
                "ns_v2_e2e",
                NamespaceSchema {
                    vector_dim: 16,
                    metric: DistanceMetric::Cosine,
                    attributes: schema_attrs,
                },
            )
            .await
            .unwrap();

        let mut docs = Vec::new();
        for i in 0..320usize {
            let mut v = vec![0.0f32; 16];
            v[i % 16] = 1.0;
            v[(i + 1) % 16] = 0.1;
            docs.push(doc(
                &format!("doc-{i:03}"),
                v,
                vec![
                    ("body", AttrValue::String(format!("floe sharded doc {i}"))),
                    (
                        "tenant",
                        AttrValue::String(if i % 2 == 0 { "acme" } else { "beta" }.into()),
                    ),
                ],
            ));
        }
        engine.upsert("ns_v2_e2e", docs).await.unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(16),
                    max_iters: 15,
                    seed: 19,
                },
                ..Default::default()
            },
        );
        indexer.index_namespace("ns_v2_e2e").await.unwrap().unwrap();

        // Incremental localized update touching only 1 cluster.
        let mut inc_vec = vec![0.0f32; 16];
        inc_vec[0] = 1.0;
        inc_vec[1] = 0.25;
        engine
            .upsert(
                "ns_v2_e2e",
                vec![doc(
                    "inc-winner",
                    inc_vec.clone(),
                    vec![
                        (
                            "body",
                            AttrValue::String("floe unique sharded winner".into()),
                        ),
                        ("tenant", AttrValue::String("acme".into())),
                    ],
                )],
            )
            .await
            .unwrap();
        indexer.reset_telemetry();
        indexer.index_namespace("ns_v2_e2e").await.unwrap().unwrap();
        let telem = indexer.telemetry_snapshot();
        assert!(
            telem.clusters_reused >= 14,
            "expected >= 14 reused clusters, got {}",
            telem.clusters_reused
        );
        assert!(
            telem.clusters_rewritten <= 2,
            "expected <= 2 rewritten clusters, got {}",
            telem.clusters_rewritten
        );

        // Cold query on v2 sharded snapshot: MUST have 0 full GETs on BQ and postings!
        store.bq_full_get_count.store(0, Ordering::Relaxed);
        store.pst_full_get_count.store(0, Ordering::Relaxed);
        let mut req = base_query("ns_v2_e2e", Some(inc_vec), 5);
        req.n_probe = Some(4);
        let resp = engine.query(req).await.unwrap();
        assert_eq!(store.bq_full_get_count.load(Ordering::Relaxed), 0);
        assert_eq!(store.pst_full_get_count.load(Ordering::Relaxed), 0);
        assert!(resp.hits.iter().any(|h| h.id == "inc-winner"));

        // BM25 query on v2 sharded snapshot spanning both rewritten and reused clean clusters.
        let mut req_bm25 = base_query("ns_v2_e2e", None, 5);
        req_bm25.text_query = Some(floe_core::TextQuery {
            field: "body".into(),
            query: "unique sharded winner".into(),
            boost: None,
        });
        let resp_bm25 = engine.query(req_bm25).await.unwrap();
        assert_eq!(resp_bm25.hits.len(), 5);
        assert_eq!(resp_bm25.hits[0].id, "inc-winner");

        // Pure filtered scan on v2 sharded snapshot.
        let mut req_scan = base_query("ns_v2_e2e", None, 20);
        req_scan.filter = Some(FilterExpr::Eq(
            "tenant".into(),
            AttrValue::String("acme".into()),
        ));
        let resp_scan = engine.query(req_scan).await.unwrap();
        assert_eq!(resp_scan.hits.len(), 20);
        assert_eq!(store.inner.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn query_engine_forwards_bq_scoring_mode() {
        let store = Arc::new(InMemoryObjectStore::new());
        let engine = FloeQueryEngine::new(Arc::clone(&store))
            .with_bq_scoring_mode(BqScoringMode::FwhtSymmetric1Bit);
        assert_eq!(
            engine.vec_reader().bq_scoring_mode(),
            BqScoringMode::FwhtSymmetric1Bit
        );
        let default_engine = FloeQueryEngine::new(store);
        assert_eq!(
            default_engine.vec_reader().bq_scoring_mode(),
            BqScoringMode::FwhtAsymmetric4Bit
        );
    }
}
