use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use floe_bench::step1::{compute_recall_at_k, percentile_ms};
use floe_bench::step2::{exact_top_k_slice, generate_clustered_docs_and_queries};
use floe_bench::step3::EngineNodeHandler;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    ConsistencyLevel, DistanceMetric, DocId, NamespaceSchema, QueryRequest, QueryResponse,
};
use floe_index_vec::IvfBuildConfig;
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_router::{NodeEndpoint, QueryNodeServer, RendezvousRouter, RouterConfig, RouterServer};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore};
use tempfile::tempdir;
use tokio::sync::Barrier;

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate3_pufferfish_three_tier_staircase() {
    let data_dir = tempdir().expect("data tempdir");
    let nvme_dir = tempdir().expect("nvme tempdir");
    let ns = "gate3_staircase";
    let doc_count = 10_000usize;
    let dim = 64usize;
    let num_queries = 15usize;
    let n_probe = 4usize;
    let top_k = 10usize;
    let seed = 2026120631u64;

    let (docs, queries) =
        generate_clustered_docs_and_queries(doc_count, dim, 128, num_queries, seed);
    let ground_truth: Vec<Vec<DocId>> = queries
        .iter()
        .map(|qv| exact_top_k_slice(&docs, DistanceMetric::Cosine, qv, top_k))
        .collect();

    {
        let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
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

        for chunk in docs.chunks(2_500) {
            engine.upsert(ns, chunk.to_vec()).await.expect("upsert");
        }

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(128),
                    max_iters: 6,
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
    }
    drop(docs);

    let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("reopen local fs");
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        fs_store,
        LatencyProfile::new(Duration::from_millis(40), Duration::ZERO),
    ));
    let cache = Arc::new(
        TieredCacheObjectStore::new(
            Arc::clone(&store),
            TieredCacheConfig {
                ram_capacity_bytes: 256 * 1024 * 1024,
                nvme_capacity_bytes: 1024 * 1024 * 1024,
                nvme_dir: Some(nvme_dir.path().to_path_buf()),
                chunk_size: 128 * 1024,
            },
        )
        .expect("cache"),
    );
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), cache_dyn);

    // 1. Cold tier (evict_all + clear_manifest_cache before each query)
    let mut cold_latencies = Vec::with_capacity(num_queries);
    let mut cold_hits_per_q = Vec::with_capacity(num_queries);
    let mut cold_recall_sum = 0.0f64;
    for (q_idx, qv) in queries.iter().enumerate() {
        cache.evict_all().await;
        engine.clear_manifest_cache();
        store.reset_metrics();

        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("cold query");
        let snap = store.snapshot();
        assert!(resp.stats.obj_store_rtts >= 2 && resp.stats.obj_store_rtts <= 4);
        assert_eq!(snap.get_count, 2);
        assert!(snap.get_range_count >= 1 && snap.get_range_count <= (2 * n_probe) as u64);
        assert_eq!(resp.stats.cache_tier_hits.ram_hits, 0);
        assert_eq!(resp.stats.cache_tier_hits.nvme_hits, 0);

        let ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
        cold_recall_sum += compute_recall_at_k(&ground_truth[q_idx], &ids, top_k);
        cold_hits_per_q.push(ids);
        cold_latencies.push(resp.stats.elapsed_ms);
    }
    cold_latencies.sort_by(f64::total_cmp);
    let cold_p50 = percentile_ms(&cold_latencies, 0.50);
    assert!(
        cold_p50 >= 100.0,
        "expected cold p50 >= 100ms, got {cold_p50:.2}"
    );
    let cold_recall = cold_recall_sum / num_queries as f64;
    assert!(
        cold_recall >= 0.90,
        "expected recall >= 0.90, got {cold_recall:.4}"
    );

    // Prime NVMe across all queries
    for qv in &queries {
        engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("prime nvme");
    }

    // 2. Warm NVMe tier (evict_ram before each query -> < 25ms p50, 0 ObjectStore calls)
    let mut warm_latencies = Vec::with_capacity(num_queries);
    for (q_idx, qv) in queries.iter().enumerate() {
        cache.evict_ram().await;
        store.reset_metrics();

        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("warm query");
        let snap = store.snapshot();
        assert_eq!(snap.get_count, 0, "warm query must not hit ObjectStore get");
        assert_eq!(
            snap.get_range_count, 0,
            "warm query must not hit ObjectStore get_range"
        );
        assert_eq!(resp.stats.obj_store_rtts, 0);
        assert!(resp.stats.cache_tier_hits.nvme_hits > 0);
        let ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
        assert_eq!(
            ids, cold_hits_per_q[q_idx],
            "warm hits must match cold hits"
        );
        warm_latencies.push(resp.stats.elapsed_ms);
    }
    warm_latencies.sort_by(f64::total_cmp);
    let warm_p50 = percentile_ms(&warm_latencies, 0.50);
    assert!(
        warm_p50 < 25.0,
        "expected Warm NVMe p50 < 25ms, got {warm_p50:.2}ms"
    );

    // Prime RAM across all queries
    for qv in &queries {
        engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("prime ram");
    }

    // 3. Hot RAM tier (< 5ms p50, 0 ObjectStore calls)
    let mut hot_latencies = Vec::with_capacity(num_queries);
    for (q_idx, qv) in queries.iter().enumerate() {
        store.reset_metrics();
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("hot query");
        let snap = store.snapshot();
        assert_eq!(snap.get_count, 0);
        assert_eq!(snap.get_range_count, 0);
        assert_eq!(resp.stats.obj_store_rtts, 0);
        assert!(resp.stats.cache_tier_hits.ram_hits > 0);
        assert_eq!(resp.stats.cache_tier_hits.nvme_hits, 0);
        let ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
        assert_eq!(ids, cold_hits_per_q[q_idx], "hot hits must match cold hits");
        hot_latencies.push(resp.stats.elapsed_ms);
    }
    hot_latencies.sort_by(f64::total_cmp);
    let hot_p50 = percentile_ms(&hot_latencies, 0.50);
    assert!(
        hot_p50 < 5.0,
        "expected Hot RAM p50 < 5ms, got {hot_p50:.2}ms"
    );
    assert!(cold_p50 > warm_p50 && warm_p50 > hot_p50);
    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate3_50_way_singleflight_coalescing() {
    let data_dir = tempdir().expect("data tempdir");
    let nvme_dir = tempdir().expect("nvme tempdir");
    let ns = "gate3_singleflight";
    let doc_count = 5_000usize;
    let dim = 64usize;
    let n_probe = 8usize;
    let seed = 2026120632u64;

    let (docs, queries) = generate_clustered_docs_and_queries(doc_count, dim, 64, 1, seed);
    {
        let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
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
        engine.upsert(ns, docs).await.expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(64),
                    max_iters: 8,
                    seed,
                },
                ..Default::default()
            },
        );
        indexer
            .index_namespace(ns)
            .await
            .expect("index")
            .expect("ptr");
    }

    let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("reopen local fs");
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        fs_store,
        LatencyProfile::new(Duration::from_millis(40), Duration::ZERO),
    ));
    let cache = Arc::new(
        TieredCacheObjectStore::new(
            Arc::clone(&store),
            TieredCacheConfig {
                ram_capacity_bytes: 64 * 1024 * 1024,
                nvme_capacity_bytes: 256 * 1024 * 1024,
                nvme_dir: Some(nvme_dir.path().to_path_buf()),
                chunk_size: 128 * 1024,
            },
        )
        .expect("cache"),
    );
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let engine = Arc::new(FloeQueryEngine::with_cache(Arc::clone(&store), cache_dyn));

    let req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(queries[0].clone()),
        text_query: None,
        filter: None,
        top_k: 10,
        n_probe: Some(n_probe),
        consistency: ConsistencyLevel::Eventual,
        include_attributes: false,
        include_vectors: false,
    };

    // Prime eventual manifest cache once, then measure single cold query baseline.
    let baseline_warmup = engine.query(req.clone()).await.expect("warmup");
    let expected_ids: Vec<DocId> = baseline_warmup.hits.iter().map(|h| h.id.clone()).collect();

    cache.evict_all().await;
    store.reset_metrics();
    cache.reset_stats();
    let _ = engine.query(req.clone()).await.expect("single baseline");
    let single_snap = store.snapshot();
    assert!(
        single_snap.get_count == 1 || single_snap.get_count == 2,
        "expected 1 or 2 full gets (centroids + optional bq_codes), got {}",
        single_snap.get_count
    );
    assert!(
        single_snap.get_range_count >= 1 && single_snap.get_range_count <= (2 * n_probe) as u64,
        "expected 1 <= get_range_count <= {}, got {}",
        2 * n_probe,
        single_snap.get_range_count
    );

    // Barrier-synchronize 50 concurrent cold queries!
    cache.evict_all().await;
    store.reset_metrics();
    cache.reset_stats();

    let barrier = Arc::new(Barrier::new(50));
    let mut handles = Vec::with_capacity(50);
    for _ in 0..50 {
        let e = Arc::clone(&engine);
        let b = Arc::clone(&barrier);
        let r = req.clone();
        handles.push(tokio::spawn(async move {
            b.wait().await;
            e.query(r).await
        }));
    }

    for h in handles {
        let resp = h.await.expect("join").expect("50-way query ok");
        let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
        assert_eq!(ids, expected_ids);
    }

    let burst_snap = store.snapshot();
    let cache_stats = cache.cache_stats();
    assert_eq!(
        burst_snap.get_count, single_snap.get_count,
        "50-way burst must fetch centroids.bin exactly 1x, got {}",
        burst_snap.get_count
    );
    assert_eq!(
        burst_snap.get_range_count, single_snap.get_range_count,
        "50-way burst must fetch postings chunks exactly 1x, got {} vs {}",
        burst_snap.get_range_count, single_snap.get_range_count
    );
    assert_eq!(
        burst_snap.bytes_read, single_snap.bytes_read,
        "50-way burst bytes_read must be exactly 1x single query ({} vs {})",
        burst_snap.bytes_read, single_snap.bytes_read
    );
    assert!(
        cache_stats.singleflight_coalesced > 0,
        "expected singleflight_coalesced > 0, got 0"
    );
    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate3_3node_rendezvous_kill_one_zero_errors() {
    let data_dir = tempdir().expect("data tempdir");
    let ns = "gate3_failover_ns";
    let doc_count = 1_000usize;
    let dim = 32usize;
    let seed = 2026120633u64;

    let (docs, queries) = generate_clustered_docs_and_queries(doc_count, dim, 16, 1, seed);
    let expected_top10 = exact_top_k_slice(&docs, DistanceMetric::Cosine, &queries[0], 10);

    {
        let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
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
        engine.upsert(ns, docs).await.expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(16),
                    max_iters: 10,
                    seed,
                },
                ..Default::default()
            },
        );
        indexer
            .index_namespace(ns)
            .await
            .expect("index")
            .expect("ptr");
    }

    let addr_any: SocketAddr = "127.0.0.1:0".parse().expect("loopback");
    let nvme_dirs = [
        tempdir().expect("nvme1"),
        tempdir().expect("nvme2"),
        tempdir().expect("nvme3"),
    ];
    let mut caches = Vec::with_capacity(3);
    let mut node_handles = Vec::with_capacity(3);
    let mut endpoints = Vec::with_capacity(3);

    for (idx, nvme_dir) in nvme_dirs.iter().enumerate() {
        let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
        let inst = Arc::new(InstrumentedObjectStore::new(fs_store));
        let cache = Arc::new(
            TieredCacheObjectStore::new(
                Arc::clone(&inst),
                TieredCacheConfig {
                    ram_capacity_bytes: 32 * 1024 * 1024,
                    nvme_capacity_bytes: 64 * 1024 * 1024,
                    nvme_dir: Some(nvme_dir.path().to_path_buf()),
                    chunk_size: 128 * 1024,
                },
            )
            .expect("cache"),
        );
        let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
        let engine = Arc::new(FloeQueryEngine::with_cache(inst, cache_dyn));
        let handler = Arc::new(EngineNodeHandler { engine });
        let (addr, handle) = QueryNodeServer::bind_and_serve(addr_any, handler)
            .await
            .expect("bind query node");
        let id = format!("node-{}", idx + 1);
        endpoints.push(NodeEndpoint {
            id: id.clone(),
            base_url: format!("http://{addr}"),
        });
        caches.push((id.clone(), cache));
        node_handles.push((id, handle));
    }

    let router = Arc::new(
        RendezvousRouter::new(RouterConfig {
            nodes: endpoints,
            health_check_interval: Duration::from_millis(50),
            ..Default::default()
        })
        .expect("router"),
    );
    let (router_addr, router_handle) = RouterServer::bind_and_serve(addr_any, Arc::clone(&router))
        .await
        .expect("bind router");

    let primary = router.select_node(ns).expect("primary node");
    let secondary = router
        .ranked_nodes(ns)
        .into_iter()
        .find(|n| n.id != primary.id)
        .expect("secondary node");

    let client = reqwest::Client::new();
    let req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(queries[0].clone()),
        text_query: None,
        filter: None,
        top_k: 10,
        n_probe: Some(16),
        consistency: ConsistencyLevel::Strong,
        include_attributes: false,
        include_vectors: false,
    };

    // Send 10 requests -> all must hit `primary` ONLY
    for _ in 0..10 {
        let http_resp = client
            .post(format!("http://{router_addr}/query"))
            .json(&req)
            .send()
            .await
            .expect("send pre-kill");
        assert_eq!(http_resp.status(), reqwest::StatusCode::OK);
        let qr: QueryResponse = http_resp.json().await.expect("decode pre-kill");
        let ids: Vec<DocId> = qr.hits.into_iter().map(|h| h.id).collect();
        assert_eq!(ids, expected_top10);
    }

    for (id, cache) in &caches {
        let stats = cache.cache_stats();
        if id == &primary.id {
            assert!(stats.ram_hits > 0 && stats.obj_store_fetches > 0);
        } else {
            assert_eq!(stats.obj_store_fetches, 0);
            assert_eq!(stats.ram_hits, 0);
        }
    }

    // Kill the primary node!
    for (id, handle) in &node_handles {
        if id == &primary.id {
            handle.abort();
        }
    }
    tokio::time::sleep(Duration::from_millis(20)).await;

    // Immediately fire 20 queries -> 0 errors, transparent failover to secondary!
    for _ in 0..20 {
        let http_resp = client
            .post(format!("http://{router_addr}/query"))
            .json(&req)
            .send()
            .await
            .expect("send post-kill");
        assert_eq!(
            http_resp.status(),
            reqwest::StatusCode::OK,
            "failover query returned non-200 status"
        );
        let qr: QueryResponse = http_resp.json().await.expect("decode post-kill");
        let ids: Vec<DocId> = qr.hits.into_iter().map(|h| h.id).collect();
        assert_eq!(ids, expected_top10);
    }

    assert!(!router.is_healthy(&primary.id));
    assert!(router.is_healthy(&secondary.id));
    let sec_cache = &caches.iter().find(|(id, _)| id == &secondary.id).unwrap().1;
    assert!(sec_cache.cache_stats().obj_store_fetches > 0);
    assert!(sec_cache.cache_stats().ram_hits > 0);

    router_handle.abort();
    for (_, handle) in node_handles {
        handle.abort();
    }
}

#[tokio::test]
async fn gate3_nvme_crc_corruption_recovers_from_object_store() {
    let data_dir = tempdir().expect("data tempdir");
    let nvme_dir = tempdir().expect("nvme tempdir");
    let ns = "gate3_nvme_corrupt";
    let dim = 16usize;
    let seed = 2026120634u64;

    let (docs, queries) = generate_clustered_docs_and_queries(300, dim, 8, 1, seed);
    let expected_top10 = exact_top_k_slice(&docs, DistanceMetric::Cosine, &queries[0], 10);

    let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let cache = Arc::new(
        TieredCacheObjectStore::new(
            Arc::clone(&store),
            TieredCacheConfig {
                ram_capacity_bytes: 16 * 1024 * 1024,
                nvme_capacity_bytes: 64 * 1024 * 1024,
                nvme_dir: Some(nvme_dir.path().to_path_buf()),
                chunk_size: 128 * 1024,
            },
        )
        .expect("cache"),
    );
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), cache_dyn);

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
                cluster_count: Some(8),
                max_iters: 10,
                seed,
            },
            ..Default::default()
        },
    );
    indexer
        .index_namespace(ns)
        .await
        .expect("index")
        .expect("ptr");

    let req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(queries[0].clone()),
        text_query: None,
        filter: None,
        top_k: 10,
        n_probe: Some(8),
        consistency: ConsistencyLevel::Strong,
        include_attributes: false,
        include_vectors: false,
    };

    // Populate NVMe cache
    let resp1 = engine.query(req.clone()).await.expect("cold query");
    let ids1: Vec<DocId> = resp1.hits.into_iter().map(|h| h.id).collect();
    assert_eq!(ids1, expected_top10);

    // Evict RAM so next query reads from NVMe
    cache.evict_ram().await;

    // Corrupt every .chunk file on NVMe disk
    let mut corrupted_count = 0usize;
    for entry in fs::read_dir(nvme_dir.path()).expect("read nvme dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("chunk") {
            let mut bytes = fs::read(&path).expect("read chunk");
            let mid = bytes.len() / 2;
            bytes[mid] ^= 0x5A;
            fs::write(&path, &bytes).expect("write corrupt chunk");
            corrupted_count += 1;
        }
    }
    assert!(corrupted_count > 0, "expected NVMe chunk files on disk");

    // Query MUST recover seamlessly from ObjectStore without failing or panicking
    store.reset_metrics();
    let resp2 = engine
        .query(req.clone())
        .await
        .expect("must recover from corrupt NVMe chunk");
    let ids2: Vec<DocId> = resp2.hits.into_iter().map(|h| h.id).collect();
    assert_eq!(ids2, expected_top10);
    let snap2 = store.snapshot();
    assert!(snap2.get_count >= 2);
    assert!(snap2.get_range_count >= 1 && snap2.get_range_count <= 16);

    // Repaired NVMe cache serves subsequent warm reads with 0 immutable ObjectStore fetches
    cache.evict_ram().await;
    store.reset_metrics();
    let resp3 = engine.query(req).await.expect("repaired NVMe warm query");
    let ids3: Vec<DocId> = resp3.hits.into_iter().map(|h| h.id).collect();
    assert_eq!(ids3, expected_top10);
    let snap3 = store.snapshot();
    assert_eq!(snap3.get_count, 1); // manifest.json only (ConsistencyLevel::Strong)
    assert_eq!(snap3.get_range_count, 0);
    assert!(resp3.stats.cache_tier_hits.nvme_hits > 0);
    assert_eq!(store.immutability_violations(), 0);
}
