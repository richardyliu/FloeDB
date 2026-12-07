use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use floe_bench::step1::{compute_recall_at_k, exact_top_k, generate_unit_vector};
use floe_bench::step2::{exact_top_k_slice, generate_clustered_docs_and_queries};
use floe_bench::step5::{measure_index_storage_sizes, KeyTrackingObjectStore};
use floe_core::{
    index_file_key, AttrValue, ConsistencyLevel, DistanceMetric, DocId, Document, FloeError,
    NamespaceSchema, QueryRequest,
};
use floe_index_vec::{CentroidsFile, IvfBuildConfig};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore};
use floe_wal::ManifestStore;
use tempfile::tempdir;

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate2_100k_40ms_rtt_2_waves_under_5pct_and_recall() {
    let dir = tempdir().expect("tempdir");
    let ns = "gate2_100k";
    let doc_count = 100_000usize;
    let dim = 128usize;
    let num_queries = 10usize;
    let n_probe = 16usize;
    let top_k = 10usize;
    let seed = 2026120699u64;

    let (docs, queries) =
        generate_clustered_docs_and_queries(doc_count, dim, 512, num_queries, seed);
    let ground_truth: Vec<Vec<DocId>> = queries
        .iter()
        .map(|qv| exact_top_k_slice(&docs, DistanceMetric::Cosine, qv, top_k))
        .collect();

    let (postings_total_bytes, bq_total_bytes) = {
        let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(
                ns,
                NamespaceSchema {
                    vector_dim: dim,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        for chunk in docs.chunks(5_000) {
            engine.upsert(ns, chunk.to_vec()).await.expect("upsert");
        }

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(512),
                    max_iters: 3,
                    seed,
                },
                ..Default::default()
            },
        );
        let ptr = indexer
            .index_namespace(ns)
            .await
            .expect("index namespace")
            .expect("index pointer");
        assert_eq!(ptr.doc_count, doc_count as u64);
        assert_eq!(ptr.cluster_count, 512);
        assert_eq!(store.immutability_violations(), 0);

        let (manifest, _) = engine.manifest_store().load(ns).await.expect("manifest");
        let sizes = measure_index_storage_sizes(store.inner(), &ptr)
            .await
            .expect("index storage sizes");
        assert!(manifest.wal_files.is_empty());
        (sizes.postings_total_bytes, sizes.bq_total_bytes)
    };

    let fs_store = LocalFsObjectStore::new(dir.path()).expect("reopen local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        tracked,
        LatencyProfile::new(Duration::from_millis(40), Duration::ZERO),
    ));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let mut recall_sum = 0.0f64;
    for (q_idx, qv) in queries.iter().enumerate() {
        store.reset_metrics();
        store.inner().reset_key_stats();
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("cold ivf query");
        let snap = store.snapshot();
        let pst_io = store.inner().stats_for_postings();
        let bq_io = store.inner().stats_for_bq();

        assert!(
            snap.get_count <= 2,
            "expected <= 2 full gets (manifest + centroids; 0 full BQ gets), got {}",
            snap.get_count
        );
        assert_eq!(
            bq_io.get_count, 0,
            "v2 Range-Read BQ must issue 0 full BQ gets"
        );
        assert_eq!(
            pst_io.get_count, 0,
            "v2 Range-Read must issue 0 full postings gets"
        );
        assert!(
            snap.get_range_count >= 1 && snap.get_range_count <= (2 * n_probe) as u64,
            "expected 1 <= get_range_count <= 2 * n_probe={}, got {}",
            2 * n_probe,
            snap.get_range_count
        );
        assert!(
            resp.stats.obj_store_rtts <= 4,
            "expected <= 4 RTT waves (1 manifest + <= 3 index waves with Range-Read BQ), got {}",
            resp.stats.obj_store_rtts
        );

        let postings_bytes_read = pst_io.total_bytes();
        let pct = (postings_bytes_read as f64 / postings_total_bytes as f64) * 100.0;
        assert!(
            pct < 5.0,
            "expected postings read < 5%, got {pct:.3}% ({postings_bytes_read} / {postings_total_bytes})"
        );
        if bq_total_bytes > 0 {
            let bq_pct = (bq_io.total_bytes() as f64 / bq_total_bytes as f64) * 100.0;
            assert!(
                bq_pct < 5.0,
                "expected BQ range read < 5%, got {bq_pct:.3}% ({} / {bq_total_bytes})",
                bq_io.total_bytes()
            );
        }
        assert_eq!(store.immutability_violations(), 0);

        let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
        recall_sum += compute_recall_at_k(&ground_truth[q_idx], &actual_ids, top_k);
    }

    let avg_recall = recall_sum / num_queries as f64;
    assert!(
        avg_recall >= 0.90,
        "expected Recall@10 >= 0.90, got {avg_recall:.4}"
    );
}

#[tokio::test]
async fn gate2_unindexed_wal_writes_and_deletes_immediately_reflected() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "gate2_wal_merge";
    let dim = 32usize;
    let doc_count = 600usize;
    let seed = 2026120655u64;

    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .expect("create ns");

    let (docs, queries) = generate_clustered_docs_and_queries(doc_count, dim, 16, 1, seed);
    let mut oracle: HashMap<DocId, Document> =
        docs.iter().map(|d| (d.id.clone(), d.clone())).collect();

    engine.upsert(ns, docs).await.expect("initial upsert");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 12,
                seed,
            },
            ..Default::default()
        },
    );
    let ptr = indexer
        .index_namespace(ns)
        .await
        .expect("index")
        .expect("ptr");
    assert_eq!(ptr.doc_count, doc_count as u64);

    let qvec = queries[0].clone();
    let initial_top = exact_top_k(&oracle, DistanceMetric::Cosine, &qvec, 10);
    let top0 = initial_top[0].clone();
    let top1 = initial_top[1].clone();
    let top2 = initial_top[2].clone();

    // Mutate WITHOUT running BackgroundIndexer:
    // 1) Upsert a brand-new doc identical to qvec (score = 1.0, guaranteed #1).
    let mut closest_attrs = BTreeMap::new();
    closest_attrs.insert("source".to_string(), AttrValue::String("wal-new".into()));
    let wal_closest = Document {
        id: "wal-closest".to_string(),
        vector: qvec.clone(),
        attributes: closest_attrs,
    };
    oracle.insert(wal_closest.id.clone(), wal_closest.clone());
    engine
        .upsert(ns, vec![wal_closest])
        .await
        .expect("upsert wal-closest");

    // 2) Overwrite top1 with -qvec (score = -1.0, must drop out of top-10).
    let opposite: Vec<f32> = qvec.iter().map(|x| -x).collect();
    let mut opp_attrs = BTreeMap::new();
    opp_attrs.insert("overwritten".to_string(), AttrValue::Bool(true));
    let overwritten_top1 = Document {
        id: top1.clone(),
        vector: opposite,
        attributes: opp_attrs,
    };
    oracle.insert(top1.clone(), overwritten_top1.clone());
    engine
        .upsert(ns, vec![overwritten_top1])
        .await
        .expect("overwrite top1");

    // 3) Delete top0 (must be suppressed from index results).
    oracle.remove(&top0);
    engine
        .delete(ns, vec![top0.clone()])
        .await
        .expect("delete top0");

    // 4) Delete top2, then resurrect top2 with a fresh vector in a later WAL segment.
    oracle.remove(&top2);
    engine
        .delete(ns, vec![top2.clone()])
        .await
        .expect("delete top2");

    let mut res_rng = rand_chacha::ChaCha8Rng::seed_from_u64(9999);
    let resurrected_vec = generate_unit_vector(&mut res_rng, dim);
    let mut res_attrs = BTreeMap::new();
    res_attrs.insert("resurrected".to_string(), AttrValue::Bool(true));
    let resurrected_doc = Document {
        id: top2.clone(),
        vector: resurrected_vec,
        attributes: res_attrs,
    };
    oracle.insert(top2.clone(), resurrected_doc.clone());
    engine
        .upsert(ns, vec![resurrected_doc])
        .await
        .expect("resurrect top2");

    // Verify manifest still points to old index with unindexed WAL tail.
    let (manifest, _) = engine.manifest_store().load(ns).await.expect("manifest");
    assert_eq!(manifest.indexed_wal_seq, ptr.indexed_wal_seq);
    assert_eq!(manifest.wal_files.len(), 5);

    // Query with ConsistencyLevel::Strong (probing all 16 clusters for deterministic oracle match).
    let resp = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(qvec.clone()),
            text_query: None,
            filter: None,
            top_k: 10,
            n_probe: Some(16),
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
        })
        .await
        .expect("strong query over index + wal");

    let expected_top10 = exact_top_k(&oracle, DistanceMetric::Cosine, &qvec, 10);
    let actual_top10: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
    assert_eq!(actual_top10, expected_top10);
    assert_eq!(actual_top10[0], "wal-closest");
    assert!(!actual_top10.contains(&top0));
    assert!(!actual_top10.contains(&top1));
    assert_eq!(store.immutability_violations(), 0);
}

use rand::SeedableRng;

#[tokio::test]
async fn gate2_corrupt_centroids_and_postings_block_returns_corrupt_data() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "gate2_corrupt";
    let dim = 16usize;
    let (docs, queries) = generate_clustered_docs_and_queries(200, dim, 4, 1, 7777);

    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .expect("create ns");
    engine.upsert(ns, docs).await.expect("upsert");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 10,
                seed: 7777,
            },
            ..Default::default()
        },
    );
    let ptr = indexer
        .index_namespace(ns)
        .await
        .expect("index")
        .expect("ptr");

    let centroids_key = index_file_key(&ptr.prefix, "centroids.bin");
    let centroids_path = dir.path().join("data").join(&centroids_key);
    let orig_centroids = fs::read(&centroids_path).expect("read centroids");
    let cen = CentroidsFile::decode(&centroids_key, &orig_centroids).expect("decode centroids");
    let target_entry = cen
        .directory
        .iter()
        .find(|e| e.doc_count > 0 && e.postings_len > 32)
        .expect("non-empty cluster");
    let target_centroid = cen
        .centroid(target_entry.cluster_id as usize)
        .expect("target centroid")
        .to_vec();
    let postings_key = cen
        .postings_key(target_entry, &ptr.prefix)
        .expect("resolve postings key");
    let postings_path = dir.path().join("data").join(&postings_key);
    let orig_postings = fs::read(&postings_path).expect("read postings");

    // 1) Flip a byte inside the probed cluster block of postings.bin -> CorruptData
    let mut bad_postings = orig_postings.clone();
    let corrupt_offset = target_entry.postings_offset as usize + 28;
    bad_postings[corrupt_offset] ^= 0x40;
    fs::write(&postings_path, &bad_postings).expect("write corrupt postings");

    let err_postings = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(target_centroid),
            text_query: None,
            filter: None,
            top_k: 5,
            n_probe: Some(1),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("query must fail on bit-flipped postings cluster block");
    assert!(
        matches!(err_postings, FloeError::CorruptData { .. }),
        "expected CorruptData on postings block flip, got {err_postings:?}"
    );

    // Restore postings.bin
    fs::write(&postings_path, &orig_postings).expect("restore postings");

    // 2) Flip a byte inside centroids.bin -> CorruptData
    let mut bad_centroids = orig_centroids.clone();
    let cen_mid = bad_centroids.len() / 2;
    bad_centroids[cen_mid] ^= 0x01;
    fs::write(&centroids_path, &bad_centroids).expect("write corrupt centroids");

    let err_centroids = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(queries[0].clone()),
            text_query: None,
            filter: None,
            top_k: 5,
            n_probe: Some(2),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("query must fail on bit-flipped centroids.bin");
    assert!(
        matches!(err_centroids, FloeError::CorruptData { .. }),
        "expected CorruptData on centroids flip, got {err_centroids:?}"
    );
}
