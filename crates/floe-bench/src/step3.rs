use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    ConsistencyLevel, DistanceMetric, DocId, Document, Manifest, NamespaceSchema, QueryRequest,
    QueryResponse, Result, WalSeq,
};
use floe_index_vec::IvfBuildConfig;
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_router::{
    NodeEndpoint, QueryNodeHandler, QueryNodeServer, RendezvousRouter, RouterConfig, RouterServer,
};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore, ObjectStore};
use serde::{Deserialize, Serialize};
use tempfile::tempdir;
use tokio::sync::Barrier;

use crate::step1::{compute_recall_at_k, percentile_ms};
use crate::step2::{exact_top_k_slice, generate_clustered_docs_and_queries};
use crate::step5::measure_index_storage_sizes;

/// Reusable [`QueryNodeHandler`] adapter wrapping [`FloeQueryEngine`] for Step 3 HTTP nodes.
pub struct EngineNodeHandler<S: ObjectStore> {
    pub engine: Arc<FloeQueryEngine<S>>,
}

#[async_trait]
impl<S: ObjectStore> QueryNodeHandler for EngineNodeHandler<S> {
    async fn upsert(&self, ns: &str, docs: Vec<Document>) -> Result<WalSeq> {
        self.engine.upsert(ns, docs).await
    }

    async fn delete(&self, ns: &str, ids: Vec<DocId>) -> Result<WalSeq> {
        self.engine.delete(ns, ids).await
    }

    async fn query(&self, req: QueryRequest) -> Result<QueryResponse> {
        self.engine.query(req).await
    }

    async fn branch(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest> {
        self.engine.branch(src_ns, dst_ns).await
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step3BenchConfig {
    pub seed: u64,
    pub doc_count: usize,
    pub vector_dim: usize,
    pub num_modes: usize,
    pub cluster_count: Option<u32>,
    pub max_iters: usize,
    pub batch_size: usize,
    pub queries: usize,
    pub top_k: usize,
    pub n_probe: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    pub singleflight_concurrency: usize,
}

impl Default for Step3BenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026120603,
            doc_count: 500_000,
            vector_dim: 128,
            num_modes: 2048,
            cluster_count: Some(1024),
            max_iters: 5,
            batch_size: 10_000,
            queries: 20,
            top_k: 10,
            n_probe: 16,
            synthetic_rtt_ms: 40,
            chunk_size: 128 * 1024,
            singleflight_concurrency: 50,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierBenchResult {
    pub tier: String,
    pub consistency: String,
    pub queries: usize,
    pub n_probe: usize,
    pub recall_at_10: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub avg_rtts: f64,
    pub avg_ram_hits: f64,
    pub avg_nvme_hits: f64,
    pub avg_obj_store_hits: f64,
    pub avg_obj_bytes_read: u64,
    pub avg_logical_bytes_read: u64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleflightBenchResult {
    pub concurrency: usize,
    pub single_query_obj_bytes: u64,
    pub burst_obj_bytes: u64,
    pub amplification_ratio: f64,
    pub single_query_obj_ops: u64,
    pub burst_obj_ops: u64,
    pub obj_store_fetches: u64,
    pub singleflight_coalesced: u64,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailoverBenchResult {
    pub node_count: usize,
    pub primary_node: String,
    pub failover_node: String,
    pub pre_kill_queries: usize,
    pub post_kill_queries: usize,
    pub errors: usize,
    pub post_kill_p50_ms: f64,
    pub post_kill_p99_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step3Report {
    pub config: Step3BenchConfig,
    pub index_build_ms: f64,
    pub actual_clusters: u32,
    pub centroids_bytes: u64,
    pub postings_total_bytes: u64,
    pub tiers: Vec<TierBenchResult>,
    pub singleflight: SingleflightBenchResult,
    pub failover: FailoverBenchResult,
}

#[allow(clippy::too_many_arguments)]
async fn measure_tier(
    tier_name: &str,
    consistency: ConsistencyLevel,
    ns: &str,
    queries: &[Vec<f32>],
    ground_truth: &[Vec<DocId>],
    top_k: usize,
    n_probe: usize,
    evict_all_each: bool,
    evict_ram_each: bool,
    clear_manifest_each: bool,
    engine: &FloeQueryEngine<InstrumentedObjectStore<LocalFsObjectStore>>,
    cache: &TieredCacheObjectStore<InstrumentedObjectStore<LocalFsObjectStore>>,
    store: &InstrumentedObjectStore<LocalFsObjectStore>,
) -> Result<TierBenchResult> {
    let mut latencies_ms = Vec::with_capacity(queries.len());
    let mut recall_sum = 0.0f64;
    let mut rtts_sum = 0u64;
    let mut ram_hits_sum = 0u64;
    let mut nvme_hits_sum = 0u64;
    let mut obj_hits_sum = 0u64;
    let mut obj_bytes_sum = 0u64;
    let mut logical_bytes_sum = 0u64;

    for (q_idx, qv) in queries.iter().enumerate() {
        if evict_all_each {
            cache.evict_all().await;
        } else if evict_ram_each {
            cache.evict_ram().await;
        }
        if clear_manifest_each {
            engine.clear_manifest_cache();
        }

        store.reset_metrics();
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k,
                n_probe: Some(n_probe),
                consistency,
                include_attributes: false,
                include_vectors: false,
            })
            .await?;
        let snap = store.snapshot();

        let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
        recall_sum += compute_recall_at_k(&ground_truth[q_idx], &actual_ids, top_k);
        latencies_ms.push(resp.stats.elapsed_ms);
        rtts_sum += resp.stats.obj_store_rtts;
        ram_hits_sum += resp.stats.cache_tier_hits.ram_hits;
        nvme_hits_sum += resp.stats.cache_tier_hits.nvme_hits;
        obj_hits_sum += resp.stats.cache_tier_hits.obj_store_hits;
        obj_bytes_sum += snap.bytes_read;
        logical_bytes_sum += resp.stats.bytes_read;
    }

    latencies_ms.sort_by(f64::total_cmp);
    let qn = queries.len() as f64;
    let consistency_str = match consistency {
        ConsistencyLevel::Strong => "strong",
        ConsistencyLevel::Eventual => "eventual",
    };

    Ok(TierBenchResult {
        tier: tier_name.to_string(),
        consistency: consistency_str.to_string(),
        queries: queries.len(),
        n_probe,
        recall_at_10: recall_sum / qn,
        p50_ms: percentile_ms(&latencies_ms, 0.50),
        p95_ms: percentile_ms(&latencies_ms, 0.95),
        p99_ms: percentile_ms(&latencies_ms, 0.99),
        avg_rtts: rtts_sum as f64 / qn,
        avg_ram_hits: ram_hits_sum as f64 / qn,
        avg_nvme_hits: nvme_hits_sum as f64 / qn,
        avg_obj_store_hits: obj_hits_sum as f64 / qn,
        avg_obj_bytes_read: obj_bytes_sum / queries.len() as u64,
        avg_logical_bytes_read: logical_bytes_sum / queries.len() as u64,
        immutability_violations: store.immutability_violations(),
    })
}

pub async fn run_step3_benchmark(config: Step3BenchConfig) -> Result<Step3Report> {
    let data_dir = tempdir()?;
    let nvme_dir = tempdir()?;
    let ns = "bench_step3_pufferfish";

    let (docs, queries) = generate_clustered_docs_and_queries(
        config.doc_count,
        config.vector_dim,
        config.num_modes,
        config.queries,
        config.seed,
    );
    let ground_truth: Vec<Vec<DocId>> = queries
        .iter()
        .map(|qv| exact_top_k_slice(&docs, DistanceMetric::Cosine, qv, config.top_k))
        .collect();

    let (index_build_ms, actual_clusters, centroids_bytes, postings_total_bytes) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(
                ns,
                NamespaceSchema {
                    vector_dim: config.vector_dim,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await?;

        for chunk in docs.chunks(config.batch_size) {
            engine.upsert(ns, chunk.to_vec()).await?;
        }

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: config.cluster_count,
                    max_iters: config.max_iters,
                    seed: config.seed,
                },
                ..Default::default()
            },
        );
        let build_start = Instant::now();
        let ptr = indexer
            .index_namespace(ns)
            .await?
            .expect("indexer should publish IVF index");
        let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

        let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;
        (
            build_ms,
            ptr.cluster_count,
            sizes.centroids_bytes,
            sizes.postings_total_bytes,
        )
    };
    drop(docs);

    let fs_store = LocalFsObjectStore::new(data_dir.path())?;
    let latency = LatencyProfile::new(
        Duration::from_millis(config.synthetic_rtt_ms),
        Duration::ZERO,
    );
    let store = Arc::new(InstrumentedObjectStore::with_latency(fs_store, latency));
    let cache = Arc::new(TieredCacheObjectStore::new(
        Arc::clone(&store),
        TieredCacheConfig {
            ram_capacity_bytes: 512 * 1024 * 1024,
            nvme_capacity_bytes: 4 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size: config.chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), cache_dyn);

    let mut tiers = Vec::with_capacity(6);

    // 1. Cold (Strong)
    tiers.push(
        measure_tier(
            "cold",
            ConsistencyLevel::Strong,
            ns,
            &queries,
            &ground_truth,
            config.top_k,
            config.n_probe,
            true,
            false,
            true,
            &engine,
            &cache,
            &store,
        )
        .await?,
    );

    // 2. Cold (Eventual) — also primes NVMe and manifest cache for Warm pass
    tiers.push(
        measure_tier(
            "cold",
            ConsistencyLevel::Eventual,
            ns,
            &queries,
            &ground_truth,
            config.top_k,
            config.n_probe,
            true,
            false,
            true,
            &engine,
            &cache,
            &store,
        )
        .await?,
    );

    // Prime all queries into NVMe once so every query in Warm hits NVMe
    for qv in &queries {
        engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: config.top_k,
                n_probe: Some(config.n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await?;
    }

    // 3. Warm NVMe (Eventual): evict_ram() before each query, manifest cached -> < 25ms p50
    tiers.push(
        measure_tier(
            "warm_nvme",
            ConsistencyLevel::Eventual,
            ns,
            &queries,
            &ground_truth,
            config.top_k,
            config.n_probe,
            false,
            true,
            false,
            &engine,
            &cache,
            &store,
        )
        .await?,
    );

    // 4. Warm NVMe (Strong): evict_ram() before each query, manifest fetched from ObjectStore
    tiers.push(
        measure_tier(
            "warm_nvme",
            ConsistencyLevel::Strong,
            ns,
            &queries,
            &ground_truth,
            config.top_k,
            config.n_probe,
            false,
            true,
            false,
            &engine,
            &cache,
            &store,
        )
        .await?,
    );

    // Prime all queries into RAM once so every query in Hot hits RAM
    for qv in &queries {
        engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: config.top_k,
                n_probe: Some(config.n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await?;
    }

    // 5. Hot RAM (Eventual): < 5ms p50
    tiers.push(
        measure_tier(
            "hot_ram",
            ConsistencyLevel::Eventual,
            ns,
            &queries,
            &ground_truth,
            config.top_k,
            config.n_probe,
            false,
            false,
            false,
            &engine,
            &cache,
            &store,
        )
        .await?,
    );

    // 6. Hot RAM (Strong): manifest fetched from ObjectStore + RAM cache hits
    tiers.push(
        measure_tier(
            "hot_ram",
            ConsistencyLevel::Strong,
            ns,
            &queries,
            &ground_truth,
            config.top_k,
            config.n_probe,
            false,
            false,
            false,
            &engine,
            &cache,
            &store,
        )
        .await?,
    );

    // 7. 50-way Singleflight thundering-herd burst
    let burst_req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(queries[0].clone()),
        text_query: None,
        filter: None,
        top_k: config.top_k,
        n_probe: Some(config.n_probe),
        consistency: ConsistencyLevel::Eventual,
        include_attributes: false,
        include_vectors: false,
    };
    // Warm eventual manifest cache once, then clear data caches to measure single cold fetch.
    let _ = engine.query(burst_req.clone()).await?;
    cache.evict_all().await;
    store.reset_metrics();
    cache.reset_stats();
    let _ = engine.query(burst_req.clone()).await?;
    let single_snap = store.snapshot();
    let single_query_obj_bytes = single_snap.bytes_read;
    let single_query_obj_ops = single_snap.get_count + single_snap.get_range_count;

    // Now run 50 barrier-synchronized concurrent cold queries on the same query
    cache.evict_all().await;
    store.reset_metrics();
    cache.reset_stats();
    let concurrency = config.singleflight_concurrency;
    let barrier = Arc::new(Barrier::new(concurrency));
    let eng_arc = Arc::new(engine);
    let mut handles = Vec::with_capacity(concurrency);
    let sf_start = Instant::now();
    for _ in 0..concurrency {
        let e = Arc::clone(&eng_arc);
        let b = Arc::clone(&barrier);
        let r = burst_req.clone();
        handles.push(tokio::spawn(async move {
            b.wait().await;
            e.query(r).await
        }));
    }
    for h in handles {
        let _ = h
            .await
            .map_err(|e| floe_core::FloeError::Storage(format!("singleflight join err: {e}")))??;
    }
    let sf_elapsed_ms = sf_start.elapsed().as_secs_f64() * 1000.0;
    let burst_snap = store.snapshot();
    let burst_cache_stats = cache.cache_stats();
    let burst_obj_bytes = burst_snap.bytes_read;
    let burst_obj_ops = burst_snap.get_count + burst_snap.get_range_count;
    let amplification_ratio = if single_query_obj_bytes > 0 {
        burst_obj_bytes as f64 / single_query_obj_bytes as f64
    } else {
        0.0
    };
    let singleflight = SingleflightBenchResult {
        concurrency,
        single_query_obj_bytes,
        burst_obj_bytes,
        amplification_ratio,
        single_query_obj_ops,
        burst_obj_ops,
        obj_store_fetches: burst_cache_stats.obj_store_fetches,
        singleflight_coalesced: burst_cache_stats.singleflight_coalesced,
        elapsed_ms: sf_elapsed_ms,
    };

    // 8. 3-node Rendezvous failover benchmark (using 3 independent QueryNodeServer HTTP nodes)
    let failover = run_3node_failover_bench(
        data_dir.path(),
        ns,
        &queries[0],
        &ground_truth[0],
        config.top_k,
        config.n_probe,
        config.synthetic_rtt_ms,
        config.chunk_size,
    )
    .await?;

    Ok(Step3Report {
        config,
        index_build_ms,
        actual_clusters,
        centroids_bytes,
        postings_total_bytes,
        tiers,
        singleflight,
        failover,
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_3node_failover_bench(
    data_path: &Path,
    ns: &str,
    qvec: &[f32],
    expected_top10: &[DocId],
    top_k: usize,
    n_probe: usize,
    rtt_ms: u64,
    chunk_size: u64,
) -> Result<FailoverBenchResult> {
    let addr_any: SocketAddr = "127.0.0.1:0".parse().expect("valid loopback addr");
    let nvme_dirs = [tempdir()?, tempdir()?, tempdir()?];
    let mut node_handles = Vec::with_capacity(3);
    let mut endpoints = Vec::with_capacity(3);

    for (idx, nvme_dir) in nvme_dirs.iter().enumerate() {
        let fs_store = LocalFsObjectStore::new(data_path)?;
        let inst = Arc::new(InstrumentedObjectStore::with_latency(
            fs_store,
            LatencyProfile::new(Duration::from_millis(rtt_ms), Duration::ZERO),
        ));
        let cache = Arc::new(TieredCacheObjectStore::new(
            Arc::clone(&inst),
            TieredCacheConfig {
                ram_capacity_bytes: 128 * 1024 * 1024,
                nvme_capacity_bytes: 512 * 1024 * 1024,
                nvme_dir: Some(nvme_dir.path().to_path_buf()),
                chunk_size,
            },
        )?);
        let cache_dyn: Arc<dyn CacheLayer> = cache;
        let engine = Arc::new(FloeQueryEngine::with_cache(inst, cache_dyn));
        let handler = Arc::new(EngineNodeHandler { engine });
        let (addr, handle) = QueryNodeServer::bind_and_serve(addr_any, handler).await?;
        endpoints.push(NodeEndpoint {
            id: format!("node-{}", idx + 1),
            base_url: format!("http://{addr}"),
        });
        node_handles.push((format!("node-{}", idx + 1), handle));
    }

    let router = Arc::new(RendezvousRouter::new(RouterConfig {
        nodes: endpoints,
        health_check_interval: Duration::from_millis(50),
        ..Default::default()
    })?);
    let (router_addr, router_handle) =
        RouterServer::bind_and_serve(addr_any, Arc::clone(&router)).await?;

    let primary = router
        .select_node(ns)
        .ok_or_else(|| floe_core::FloeError::Storage("no healthy node".into()))?;
    let failover_node = router
        .ranked_nodes(ns)
        .into_iter()
        .find(|n| n.id != primary.id)
        .ok_or_else(|| floe_core::FloeError::Storage("no secondary node".into()))?;

    let client = reqwest::Client::new();
    let req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(qvec.to_vec()),
        text_query: None,
        filter: None,
        top_k,
        n_probe: Some(n_probe),
        consistency: ConsistencyLevel::Strong,
        include_attributes: false,
        include_vectors: false,
    };

    let pre_kill_queries = 10usize;
    let mut errors = 0usize;
    for _ in 0..pre_kill_queries {
        match client
            .post(format!("http://{router_addr}/query"))
            .json(&req)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => {
                let qr: QueryResponse = r
                    .json()
                    .await
                    .map_err(|e| floe_core::FloeError::Storage(e.to_string()))?;
                let ids: Vec<DocId> = qr.hits.into_iter().map(|h| h.id).collect();
                if ids != expected_top10 {
                    errors += 1;
                }
            }
            _ => errors += 1,
        }
    }

    // Kill primary node!
    for (id, handle) in &node_handles {
        if id == &primary.id {
            handle.abort();
        }
    }
    tokio::time::sleep(Duration::from_millis(20)).await;

    let post_kill_queries = 20usize;
    let mut post_latencies_ms = Vec::with_capacity(post_kill_queries);
    for _ in 0..post_kill_queries {
        let t0 = Instant::now();
        match client
            .post(format!("http://{router_addr}/query"))
            .json(&req)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => {
                let qr: QueryResponse = r
                    .json()
                    .await
                    .map_err(|e| floe_core::FloeError::Storage(e.to_string()))?;
                post_latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                let ids: Vec<DocId> = qr.hits.into_iter().map(|h| h.id).collect();
                if ids != expected_top10 {
                    errors += 1;
                }
            }
            _ => errors += 1,
        }
    }

    router_handle.abort();
    for (_, handle) in node_handles {
        handle.abort();
    }

    post_latencies_ms.sort_by(f64::total_cmp);
    Ok(FailoverBenchResult {
        node_count: 3,
        primary_node: primary.id,
        failover_node: failover_node.id,
        pre_kill_queries,
        post_kill_queries,
        errors,
        post_kill_p50_ms: percentile_ms(&post_latencies_ms, 0.50),
        post_kill_p99_ms: percentile_ms(&post_latencies_ms, 0.99),
    })
}

pub fn write_step3_outputs(report: &Step3Report, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("step3_pufferfish.json");
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| floe_core::FloeError::Storage(format!("serialize step3 json: {e}")))?;
    fs::write(&json_path, json)?;

    let csv_path = output_dir.join("step3_pufferfish.csv");
    let mut csv = String::from(
        "kind,tier,consistency,queries,n_probe,recall_at_10,p50_ms,p95_ms,p99_ms,avg_rtts,avg_ram_hits,avg_nvme_hits,avg_obj_store_hits,avg_obj_bytes_read,amplification_ratio,errors,immutability_violations\n",
    );
    for t in &report.tiers {
        csv.push_str(&format!(
            "tier,{},{},{},{},{:.4},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{:.2},{},,,{}\n",
            t.tier,
            t.consistency,
            t.queries,
            t.n_probe,
            t.recall_at_10,
            t.p50_ms,
            t.p95_ms,
            t.p99_ms,
            t.avg_rtts,
            t.avg_ram_hits,
            t.avg_nvme_hits,
            t.avg_obj_store_hits,
            t.avg_obj_bytes_read,
            t.immutability_violations,
        ));
    }
    csv.push_str(&format!(
        "singleflight,burst_50,eventual,{},{},,{:.3},,,,,,,{},{:.4},0,0\n",
        report.singleflight.concurrency,
        report.config.n_probe,
        report.singleflight.elapsed_ms,
        report.singleflight.burst_obj_bytes,
        report.singleflight.amplification_ratio,
    ));
    csv.push_str(&format!(
        "failover,kill_1_of_3,strong,{},{},,{:.3},,{:.3},,,,,,,{},0\n",
        report.failover.post_kill_queries,
        report.config.n_probe,
        report.failover.post_kill_p50_ms,
        report.failover.post_kill_p99_ms,
        report.failover.errors,
    ));

    fs::write(&csv_path, csv)?;
    Ok(())
}
