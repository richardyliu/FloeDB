use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use floe_bench::step5::KeyTrackingObjectStore;
use floe_cache::TieredCacheConfig;
use floe_core::{
    index_file_key, index_prefix, wal_key, AttrValue, AttributeSchema, AttributeType,
    ConsistencyLevel, DistanceMetric, Document, FilterExpr, FloeError, FusionStrategy, IndexMeta,
    IndexPointer, Manifest, NamespaceSchema, QueryRequest, QueryResponse, TextQuery, WalFileMeta,
    WalOp, WalSegment,
};
use floe_index_vec::{
    build_ivf_index_with_bq, IndexDocument, IvfBuildConfig, DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_server::{
    build_router, serve_mcp_streams, AppState, NamespaceStatsResponse, TriggerIndexResponse,
};
use floe_storage::{InstrumentedObjectStore, LocalFsObjectStore, ObjectStore};
use floe_wal::{gc_sweep, GcConfig, ManifestStore};
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::io::BufReader;

fn make_doc(id: &str, vector: Vec<f32>, attrs: Vec<(&str, AttrValue)>) -> Document {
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

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate6_1m_doc_cow_branch_under_50ms_zero_copied_bytes_and_3_branch_isolation() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::new(tracked));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let parent_ns = "parent_1m";
    let dim = 8usize;
    let doc_count = 1_000_000usize;
    let schema = NamespaceSchema {
        vector_dim: dim,
        metric: DistanceMetric::Cosine,
        attributes: BTreeMap::new(),
    };

    // Build a real 1,000,000-document IVF+BQ snapshot on disk without spinning 1M individual WAL JSON records.
    let mut idx_docs = Vec::with_capacity(doc_count);
    for i in 0..doc_count {
        let mut v = vec![0.0f32; dim];
        let axis = i % dim;
        v[axis] = 0.9;
        v[(axis + 1) % dim] = if i == 0 {
            0.0
        } else {
            0.05 + ((i / dim) % 100) as f32 * 0.004
        };
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        let attrs = if i < 4 {
            let mut m = BTreeMap::new();
            m.insert("anchor".to_string(), AttrValue::Int(i as i64));
            m
        } else {
            BTreeMap::new()
        };
        idx_docs.push(IndexDocument {
            doc_id: format!("d-{i:06}"),
            wal_seq: 1,
            vector: v,
            attributes: attrs,
        });
    }

    let built = tokio::task::spawn_blocking(move || {
        build_ivf_index_with_bq(
            &idx_docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(64),
                max_iters: 1,
                seed: 2026120661,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
    })
    .await
    .expect("join 1m build")
    .expect("build 1m ivf+bq");
    assert_eq!(built.doc_count, doc_count as u64);

    let index_id = "01JEX9K2M4N6P8Q0R2S4T6V8W1".to_string();
    let prefix = index_prefix(parent_ns, &index_id);
    let meta = IndexMeta {
        index_id: index_id.clone(),
        schema_version: 1,
        indexed_wal_seq: 1,
        doc_count: built.doc_count,
        cluster_count: built.cluster_count,
        vector_dim: dim,
        metric: DistanceMetric::Cosine,
        quantization: "rabitq_1bit".to_string(),
        storage_layout: None,
        created_at_ms: now_ms(),
    };
    let meta_bytes = Bytes::from(serde_json::to_vec(&meta).expect("meta json"));

    store
        .put_if_not_exists(
            &index_file_key(&prefix, "centroids.bin"),
            built.centroids_bytes,
        )
        .await
        .expect("put centroids");
    store
        .put_if_not_exists(
            &index_file_key(&prefix, "postings.bin"),
            built.postings_bytes,
        )
        .await
        .expect("put postings");
    store
        .put_if_not_exists(
            &index_file_key(&prefix, "bq_codes.bin"),
            built.bq_bytes.expect("bq"),
        )
        .await
        .expect("put bq");
    store
        .put_if_not_exists(&index_file_key(&prefix, "index_meta.json"), meta_bytes)
        .await
        .expect("put meta");

    // Also include an active unindexed WAL seq=2 on parent so CoW copies both active_index and wal_files refs.
    let wal2 = WalSegment {
        seq: 2,
        created_at_ms: now_ms(),
        ops: vec![WalOp::Upsert {
            id: "shared-wal-doc".to_string(),
            vector: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            attributes: BTreeMap::from([(
                "origin".to_string(),
                AttrValue::String("parent".into()),
            )]),
        }],
    };
    let wal2_bytes = wal2.encode_bytes().expect("wal2 encode");
    let wal2_key = wal_key(parent_ns, 2);
    store
        .put_if_not_exists(&wal2_key, wal2_bytes.clone())
        .await
        .expect("put wal2");

    let parent_manifest = Manifest {
        schema_version: 1,
        namespace: parent_ns.to_string(),
        generation: 2,
        latest_wal_seq: 2,
        indexed_wal_seq: 1,
        schema,
        active_index: Some(IndexPointer {
            index_id,
            prefix: prefix.clone(),
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        }),
        parent_branch: None,
        wal_files: vec![WalFileMeta {
            seq: 2,
            key: wal2_key,
            byte_len: wal2_bytes.len() as u64,
            op_count: 1,
            created_at_ms: wal2.created_at_ms,
        }],
        retained_indexes: Vec::new(),
        retained_wals: Vec::new(),
    };
    engine
        .manifest_store()
        .create_if_absent(&parent_manifest)
        .await
        .expect("create 1m parent manifest");

    // Branch parent -> child_1, child_2, child_3, and multi-level child_1 -> grandchild!
    for (src, dst) in [
        ("parent_1m", "child_1"),
        ("parent_1m", "child_2"),
        ("parent_1m", "child_3"),
        ("child_1", "grandchild"),
    ] {
        store.reset_metrics();
        store.inner().reset_key_stats();

        let t0 = Instant::now();
        let m = engine.branch(src, dst).await.expect("cow branch");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert!(
            elapsed_ms < 50.0,
            "CoW branch {src} -> {dst} took {elapsed_ms:.2}ms (>= 50ms)"
        );
        let snap = store.snapshot();
        assert_eq!(snap.put_count, 0, "branch must not use put()");
        assert_eq!(
            snap.cas_put_count, 1,
            "branch must only write dst manifest.json via create_if_absent"
        );
        assert!(
            snap.bytes_written < 4096,
            "branch wrote {} bytes (> 4096)",
            snap.bytes_written
        );
        assert_eq!(store.inner().stats_for_postings().total_bytes(), 0);
        assert_eq!(
            store
                .inner()
                .stats_for_suffix("/centroids.bin")
                .total_bytes(),
            0
        );
        assert_eq!(store.inner().stats_for_bq().total_bytes(), 0);
        assert_eq!(m.active_index.as_ref().unwrap().doc_count, 1_000_000);
        assert_eq!(m.active_index.as_ref().unwrap().prefix, prefix);
        assert_eq!(m.parent_branch.as_ref().unwrap().source_namespace, src);
    }

    // Divergent writes across parent + 3 child branches + grandchild:
    let qvec = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    // child_1: deletes indexed doc d-000000 and shared-wal-doc, inserts c1-only
    engine
        .delete("child_1", vec!["d-000000".into(), "shared-wal-doc".into()])
        .await
        .expect("child_1 delete");
    engine
        .upsert(
            "child_1",
            vec![make_doc(
                "c1-only",
                qvec.clone(),
                vec![("branch", AttrValue::String("child_1".into()))],
            )],
        )
        .await
        .expect("child_1 upsert");

    // child_2: overwrites d-000000 with opposite vector and inserts c2-only
    engine
        .upsert(
            "child_2",
            vec![
                make_doc(
                    "d-000000",
                    vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    vec![("overwritten", AttrValue::Bool(true))],
                ),
                make_doc(
                    "c2-only",
                    qvec.clone(),
                    vec![("branch", AttrValue::String("child_2".into()))],
                ),
            ],
        )
        .await
        .expect("child_2 upsert");

    // child_3: leaves d-000000 intact, adds c3-only pointing slightly off-axis
    engine
        .upsert(
            "child_3",
            vec![make_doc(
                "c3-only",
                vec![0.999, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![("branch", AttrValue::String("child_3".into()))],
            )],
        )
        .await
        .expect("child_3 upsert");

    // grandchild (branched from child_1 BEFORE child_1's mutations!): still sees d-000000 & shared-wal-doc,
    // plus its own gc-only doc!
    engine
        .upsert(
            "grandchild",
            vec![make_doc(
                "gc-only",
                qvec.clone(),
                vec![("branch", AttrValue::String("grandchild".into()))],
            )],
        )
        .await
        .expect("grandchild upsert");

    // parent_1m gets a post-branch write that MUST NOT leak into any child branch!
    engine
        .upsert(
            "parent_1m",
            vec![make_doc(
                "parent-post-branch",
                qvec.clone(),
                vec![("branch", AttrValue::String("parent".into()))],
            )],
        )
        .await
        .expect("parent post-branch upsert");

    let query_branch = |ns: &str| QueryRequest {
        namespace: ns.to_string(),
        vector: Some(qvec.clone()),
        text_query: None,
        filter: None,
        top_k: 10,
        n_probe: Some(8),
        consistency: ConsistencyLevel::Strong,
        include_attributes: true,
        include_vectors: false,
    };

    let p_hits: HashSet<String> = engine
        .query(query_branch("parent_1m"))
        .await
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert!(p_hits.contains("parent-post-branch"));
    assert!(p_hits.contains("shared-wal-doc"));
    assert!(p_hits.contains("d-000000"));
    assert!(!p_hits.contains("c1-only"));
    assert!(!p_hits.contains("c2-only"));
    assert!(!p_hits.contains("c3-only"));
    assert!(!p_hits.contains("gc-only"));

    let c1_hits: HashSet<String> = engine
        .query(query_branch("child_1"))
        .await
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert!(c1_hits.contains("c1-only"));
    assert!(!c1_hits.contains("d-000000"));
    assert!(!c1_hits.contains("shared-wal-doc"));
    assert!(!c1_hits.contains("parent-post-branch"));
    assert!(!c1_hits.contains("c2-only"));

    let c2_hits: HashSet<String> = engine
        .query(query_branch("child_2"))
        .await
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert!(c2_hits.contains("c2-only"));
    assert!(c2_hits.contains("shared-wal-doc"));
    assert!(!c2_hits.contains("d-000000")); // overwritten to opposite vector!
    assert!(!c2_hits.contains("c1-only"));
    assert!(!c2_hits.contains("parent-post-branch"));

    let c3_hits: HashSet<String> = engine
        .query(query_branch("child_3"))
        .await
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert!(c3_hits.contains("c3-only"));
    assert!(c3_hits.contains("d-000000"));
    assert!(c3_hits.contains("shared-wal-doc"));
    assert!(!c3_hits.contains("c1-only"));
    assert!(!c3_hits.contains("parent-post-branch"));

    let gc_hits: HashSet<String> = engine
        .query(query_branch("grandchild"))
        .await
        .unwrap()
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    assert!(gc_hits.contains("gc-only"));
    assert!(gc_hits.contains("d-000000"));
    assert!(gc_hits.contains("shared-wal-doc"));
    assert!(!gc_hits.contains("c1-only"));
    assert!(!gc_hits.contains("parent-post-branch"));

    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate6_gc_stress_reclaims_orphans_zero_active_or_inflight_data_loss() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = Arc::new(FloeQueryEngine::new(Arc::clone(&store)));
    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 6,
                seed: 2026120662,
            },
            enable_bq: true,
            ..Default::default()
        },
    );

    let parent = "gc_parent";
    engine
        .create_namespace(
            parent,
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .expect("create parent");

    // WAL 1 + Index 1
    engine
        .upsert(
            parent,
            vec![
                make_doc("p1", vec![1.0, 0.0, 0.0, 0.0], vec![]),
                make_doc("p2", vec![0.0, 1.0, 0.0, 0.0], vec![]),
            ],
        )
        .await
        .expect("upsert 1");
    let ptr1 = indexer
        .index_namespace(parent)
        .await
        .expect("index 1")
        .expect("ptr1");

    // Branch `branch_keep` while pointing to Index 1; branch `branch_del` too.
    engine
        .branch(parent, "branch_keep")
        .await
        .expect("branch keep");
    engine
        .branch(parent, "branch_del")
        .await
        .expect("branch del");

    // Write WALs to branch_keep and branch_del, then delete branch_del.
    engine
        .upsert(
            "branch_keep",
            vec![make_doc("keep-doc", vec![0.9, 0.1, 0.0, 0.0], vec![])],
        )
        .await
        .expect("keep upsert");
    engine
        .upsert(
            "branch_del",
            vec![make_doc("del-doc", vec![0.0, 0.0, 1.0, 0.0], vec![])],
        )
        .await
        .expect("del upsert");
    engine
        .delete_branch("branch_del")
        .await
        .expect("delete branch_del");

    // Advance parent: WAL 2 + Index 2 (retires Index 1 & WAL 1/2 in parent's retained_*;
    // note Index 1 is STILL referenced by branch_keep!).
    engine
        .upsert(
            parent,
            vec![make_doc("p3", vec![0.0, 0.0, 0.0, 1.0], vec![])],
        )
        .await
        .expect("upsert 2");
    let ptr2 = indexer
        .index_namespace(parent)
        .await
        .expect("index 2")
        .expect("ptr2");

    // Plant a fresh uncommitted orphan WAL (< retention_ttl) AND an expired uncommitted orphan WAL (> retention_ttl).
    let now = now_ms();
    let fresh_orphan_wal = wal_key(parent, 777);
    store
        .put_if_not_exists(
            &fresh_orphan_wal,
            WalSegment {
                seq: 777,
                created_at_ms: now,
                ops: vec![WalOp::Upsert {
                    id: "inflight-wal".into(),
                    vector: vec![1.0, 1.0, 0.0, 0.0],
                    attributes: BTreeMap::new(),
                }],
            }
            .encode_bytes()
            .expect("encode fresh orphan"),
        )
        .await
        .expect("put fresh orphan");

    let expired_orphan_wal = wal_key(parent, 776);
    store
        .put_if_not_exists(
            &expired_orphan_wal,
            WalSegment {
                seq: 776,
                created_at_ms: now.saturating_sub(60_000),
                ops: vec![WalOp::Upsert {
                    id: "stale-wal".into(),
                    vector: vec![1.0, 0.0, 1.0, 0.0],
                    attributes: BTreeMap::new(),
                }],
            }
            .encode_bytes()
            .expect("encode expired orphan"),
        )
        .await
        .expect("put expired orphan");

    // Phase 1: Stress concurrent writes + queries + gc_sweep with retention_ttl = 10s.
    // Nothing active, branched, or within 10s TTL may be lost!
    let stop = Arc::new(AtomicBool::new(false));
    let mut worker_handles = Vec::new();
    for w in 0..4usize {
        let eng = Arc::clone(&engine);
        let st = Arc::clone(&stop);
        worker_handles.push(tokio::spawn(async move {
            let mut step = 0usize;
            while !st.load(Ordering::Relaxed) {
                let id = format!("conc-{w}-{step}");
                eng.upsert(
                    parent,
                    vec![make_doc(&id, vec![0.5, 0.5, 0.5, 0.5], vec![])],
                )
                .await
                .expect("concurrent write during gc");
                let qr = eng
                    .query(QueryRequest {
                        namespace: "branch_keep".into(),
                        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                        text_query: None,
                        filter: None,
                        top_k: 5,
                        n_probe: Some(4),
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await
                    .expect("concurrent branch_keep query during gc");
                assert!(qr.hits.iter().any(|h| h.id == "p1"));
                assert!(qr.hits.iter().any(|h| h.id == "keep-doc"));
                step += 1;
                if step >= 15 {
                    break;
                }
            }
        }));
    }

    let report1 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_secs(10),
            max_cas_retries: 32,
        },
    )
    .await
    .expect("gc sweep 1");
    stop.store(true, Ordering::Relaxed);
    for h in worker_handles {
        h.await.expect("join worker");
    }

    // Expired orphan WAL was reclaimed; fresh orphan WAL, branch_keep, and parent's retained_* survive!
    assert_eq!(report1.deleted_wal_objects, 1);
    assert_eq!(report1.deleted_index_objects, 0);
    assert!(matches!(
        store.get(&expired_orphan_wal).await,
        Err(FloeError::NotFound { .. })
    ));
    assert!(store.get(&fresh_orphan_wal).await.is_ok());
    assert!(!store
        .list_prefix(&ptr1.prefix)
        .await
        .expect("list ptr1")
        .is_empty());
    assert!(!store
        .list_prefix(&ptr2.prefix)
        .await
        .expect("list ptr2")
        .is_empty());

    // Phase 2: Wait for short retention_ttl (150ms) to elapse, then sweep!
    tokio::time::sleep(Duration::from_millis(200)).await;
    let report2 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_millis(150),
            max_cas_retries: 32,
        },
    )
    .await
    .expect("gc sweep 2");
    assert!(
        report2.deleted_wal_objects >= 4,
        "expected parent retired WALs + branch_del WAL + fresh orphan WAL reclaimed, got {}",
        report2.deleted_wal_objects
    );
    assert!(store
        .list_prefix("namespaces/branch_del/")
        .await
        .expect("list branch_del")
        .is_empty());
    assert!(matches!(
        store.get(&fresh_orphan_wal).await,
        Err(FloeError::NotFound { .. })
    ));

    // ptr1 MUST STILL BE PROTECTED because `branch_keep` still references it!
    assert!(!store
        .list_prefix(&ptr1.prefix)
        .await
        .expect("ptr1 protected by branch_keep")
        .is_empty());

    // Now delete `branch_keep` and run gc_sweep -> ptr1 is finally reclaimed while ptr2 stays intact!
    engine
        .delete_branch("branch_keep")
        .await
        .expect("delete branch_keep");
    let report3 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_millis(150),
            max_cas_retries: 32,
        },
    )
    .await
    .expect("gc sweep 3");
    assert!(
        report3.deleted_index_objects >= 4,
        "expected ptr1 index objects reclaimed after branch_keep deletion, got {}",
        report3.deleted_index_objects
    );
    assert!(store
        .list_prefix(&ptr1.prefix)
        .await
        .expect("ptr1 reclaimed")
        .is_empty());
    assert!(!store
        .list_prefix(&ptr2.prefix)
        .await
        .expect("ptr2 intact")
        .is_empty());

    // Parent remains 100% intact and queryable.
    let parent_resp = engine
        .query(QueryRequest {
            namespace: parent.into(),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            filter: None,
            top_k: 50,
            n_probe: Some(4),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect("parent query post-gc");
    let parent_ids: HashSet<String> = parent_resp.hits.into_iter().map(|h| h.id).collect();
    assert!(parent_ids.contains("p1"));
    assert!(parent_ids.contains("p2"));
    assert!(parent_ids.contains("p3"));
    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test]
async fn gate6_http_rest_and_prometheus_metrics_e2e() {
    let data_dir = tempdir().expect("data dir");
    let nvme_dir = tempdir().expect("nvme dir");
    let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
    let state = AppState::new(
        fs_store,
        Some(TieredCacheConfig::default().with_nvme_dir(nvme_dir.path())),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 6,
                seed: 2026120663,
            },
            ..Default::default()
        },
    )
    .expect("app state");
    let router = build_router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, router).await.expect("serve");
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. /health
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .expect("health")
        .json()
        .await
        .expect("health json");
    assert_eq!(health["status"], "ok");

    // 2. /upsert
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    attributes.insert(
        "tenant".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    let schema = NamespaceSchema {
        vector_dim: 4,
        metric: DistanceMetric::Cosine,
        attributes,
    };

    let upsert_resp = client
        .post(format!("{base}/v1/namespaces/http_ns/upsert"))
        .json(&json!({
            "schema": schema,
            "docs": [
                make_doc("h1", vec![1.0, 0.0, 0.0, 0.0], vec![("body", AttrValue::String("rust floe storage".into())), ("tenant", AttrValue::String("acme".into()))]),
                make_doc("h2", vec![0.0, 1.0, 0.0, 0.0], vec![("body", AttrValue::String("python pandas".into())), ("tenant", AttrValue::String("beta".into()))]),
                make_doc("h3", vec![0.9, 0.1, 0.0, 0.0], vec![("body", AttrValue::String("rust hybrid bm25 cache".into())), ("tenant", AttrValue::String("acme".into()))]),
            ]
        }))
        .send()
        .await
        .expect("upsert");
    assert_eq!(upsert_resp.status(), reqwest::StatusCode::OK);

    // 3. /index
    let idx_resp: TriggerIndexResponse = client
        .post(format!("{base}/v1/namespaces/http_ns/index"))
        .send()
        .await
        .expect("index")
        .json()
        .await
        .expect("index json");
    assert_eq!(idx_resp.indexed.expect("ptr").doc_count, 3);

    // 4. /query across semantic, BM25, filtered, and hybrid
    let sem_q: QueryResponse = client
        .post(format!("{base}/v1/namespaces/http_ns/query"))
        .json(&json!({ "vector": [1.0, 0.0, 0.0, 0.0], "top_k": 3 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sem_q.hits[0].id, "h1");

    let bm25_q: QueryResponse = client
        .post(format!("{base}/v1/namespaces/http_ns/query"))
        .json(&json!({
            "text_query": TextQuery { field: "body".into(), query: "bm25 cache".into(), boost: None },
            "top_k": 3
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bm25_q.hits.len(), 1);
    assert_eq!(bm25_q.hits[0].id, "h3");

    let flt_q: QueryResponse = client
        .post(format!("{base}/v1/namespaces/http_ns/query"))
        .json(&json!({
            "filter": FilterExpr::Eq("tenant".into(), AttrValue::String("beta".into())),
            "top_k": 3
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(flt_q.hits.len(), 1);
    assert_eq!(flt_q.hits[0].id, "h2");

    let hyb_q: QueryResponse = client
        .post(format!("{base}/v1/namespaces/http_ns/query"))
        .json(&json!({
            "vector": [1.0, 0.0, 0.0, 0.0],
            "text_query": TextQuery { field: "body".into(), query: "rust".into(), boost: Some(1.0) },
            "filter": FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
            "top_k": 5,
            "fusion": FusionStrategy::Rrf { k: 60.0 },
            "include_attributes": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hyb_q.hits.len(), 2);
    assert_eq!(hyb_q.hits[0].id, "h1");

    // 5. /branch + /delete + /stats + DELETE /v1/namespaces/{ns}
    let br_resp = client
        .post(format!("{base}/v1/namespaces/http_ns/branch"))
        .json(&json!({ "dst_namespace": "http_branch" }))
        .send()
        .await
        .unwrap();
    assert_eq!(br_resp.status(), reqwest::StatusCode::CREATED);

    let del_resp = client
        .post(format!("{base}/v1/namespaces/http_branch/delete"))
        .json(&json!({ "ids": ["h1"] }))
        .send()
        .await
        .unwrap();
    assert_eq!(del_resp.status(), reqwest::StatusCode::OK);

    let stats: NamespaceStatsResponse = client
        .get(format!("{base}/v1/namespaces/http_ns/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats.namespace, "http_ns");
    assert_eq!(stats.indexed_wal_seq, 1);

    let del_br = client
        .delete(format!("{base}/v1/namespaces/http_branch"))
        .send()
        .await
        .unwrap();
    assert_eq!(del_br.status(), reqwest::StatusCode::OK);
    assert_eq!(
        client
            .get(format!("{base}/v1/namespaces/http_branch/stats"))
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::NOT_FOUND
    );

    // 6. /metrics Prometheus text exposition
    let metrics_resp = client.get(format!("{base}/metrics")).send().await.unwrap();
    assert_eq!(metrics_resp.status(), reqwest::StatusCode::OK);
    let ct = metrics_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    assert!(ct.starts_with("text/plain"));
    let body = metrics_resp.text().await.unwrap();
    assert!(body.contains("floe_http_requests_total"));
    assert!(body.contains("floe_query_requests_total 4"));
    assert!(body.contains("floe_upsert_docs_total 3"));
    assert!(body.contains("floe_delete_docs_total 1"));
    assert!(body.contains("floe_branch_requests_total 1"));
    assert!(body.contains("floe_query_duration_ms_count 4"));

    server_handle.abort();
}

#[tokio::test]
async fn gate6_mcp_stdio_tools_e2e() {
    let repo_dir = tempdir().expect("repo dir");
    let src_dir = repo_dir.path().join("src");
    std::fs::create_dir_all(&src_dir).expect("mkdir src");
    std::fs::create_dir_all(repo_dir.path().join(".git")).expect("mkdir .git");
    std::fs::create_dir_all(repo_dir.path().join("target")).expect("mkdir target");
    std::fs::write(repo_dir.path().join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
    std::fs::write(repo_dir.path().join("target/ignored.rs"), "fn skip_me() {}").unwrap();
    std::fs::write(
        src_dir.join("raftless_cas.rs"),
        "pub fn commit_manifest_cas(gen: u64) -> u64 {\n    // atomic put_if_match etag guard\n    gen + 1\n}\n",
    )
    .unwrap();
    std::fs::write(
        src_dir.join("bm25_wand.rs"),
        "pub fn block_max_wand_upper_bound(tf: u32) -> f32 {\n    tf as f32\n}\n",
    )
    .unwrap();
    std::fs::write(
        repo_dir.path().join("README.md"),
        "# Floe\nObject-storage-native hybrid search engine.\n",
    )
    .unwrap();

    let data_dir = tempdir().expect("data dir");
    let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
    let state = AppState::new(fs_store, None, IndexerConfig::default()).expect("app state");

    let requests = vec![
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized", "params": {} }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "index_directory",
                "arguments": {
                    "path": repo_dir.path().to_string_lossy(),
                    "namespace": "code_main"
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "search_codebase",
                "arguments": {
                    "namespace": "code_main",
                    "query": "put_if_match etag guard",
                    "top_k": 3,
                    "language": "rust",
                    "path_prefix": "src/"
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "create_branch",
                "arguments": {
                    "src_namespace": "code_main",
                    "dst_namespace": "code_feat"
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "search_codebase",
                "arguments": {
                    "namespace": "code_feat",
                    "query": "block_max_wand_upper_bound",
                    "top_k": 2
                }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "delete_branch",
                "arguments": { "namespace": "code_feat" }
            }
        }),
    ];

    let input: String = requests.into_iter().map(|v| format!("{v}\n")).collect();
    let mut output = Vec::new();
    serve_mcp_streams(state.clone(), BufReader::new(input.as_bytes()), &mut output)
        .await
        .expect("serve mcp");

    let lines: Vec<Value> = String::from_utf8(output)
        .expect("utf8")
        .lines()
        .map(|l| serde_json::from_str(l).expect("jsonrpc line"))
        .collect();
    assert_eq!(lines.len(), 7);
    assert_eq!(lines[0]["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 4);

    let idx_payload: Value =
        serde_json::from_str(lines[2]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(idx_payload["files_indexed"], 3); // .git & target skipped!

    let search1: Value =
        serde_json::from_str(lines[3]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let hits1 = search1["hits"].as_array().unwrap();
    assert!(!hits1.is_empty());
    assert_eq!(hits1[0]["file_path"], "src/raftless_cas.rs");

    assert_eq!(lines[4]["result"]["isError"], false);

    let search2: Value =
        serde_json::from_str(lines[5]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let hits2 = search2["hits"].as_array().unwrap();
    assert_eq!(hits2[0]["file_path"], "src/bm25_wand.rs");

    assert_eq!(lines[6]["result"]["isError"], false);
    assert!(matches!(
        state.engine.namespace_stats("code_feat").await,
        Err(FloeError::NotFound { .. })
    ));
    assert!(state.engine.namespace_stats("code_main").await.is_ok());
}
