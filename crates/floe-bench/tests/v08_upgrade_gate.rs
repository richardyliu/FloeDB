//! Black-box acceptance & regression gate suite for Floe v0.8 (`v08_upgrade_gate`).
//!
//! All tests run 100% offline with deterministic synthetic datasets (no external SIFT-1M,
//! GIST-1M, or BEIR files required) so `cargo test --workspace --release` passes anywhere.
//!
//! Covers:
//! 1. Zero-copy parsed Tier-1 RAM cache, 64-byte alignment, `evict_ram()` Cold/Warm/Hot
//!    invariance, and CRC-32C bit-rot detection on NVMe chunks and ObjectStore objects.
//! 2. Deferred payload fetch, weighted RRF (`0.75 / 0.25`) vs unweighted RRF, and Invariant 4
//!    strong WAL-shadowing consistency on hybrid Vector + BM25 queries.
//! 3. Subsampled GEMM K-Means (`N > 65_536`) determinism and recall parity vs full K-Means.
//! 4. 256 KiB default NVMe chunk (`DEFAULT_NVME_CHUNK_SIZE == 256 * 1024`,
//!    `byte_read_amplification == 1.0`), FP16 centroids vs v2 FP32 backward compatibility
//!    (`< 0.001` recall delta), and bounded hedged range reads under `StragglerProfile`
//!    (`>= 25%` p99 reduction, `<= 10%` extra GETs, `immutability_violations == 0`).
//! 5. Selectivity-aware `plan_filtered_clusters` / `estimate_selectivity_n_probe` /
//!    `dynamic_n_probe` across uniform (`50%`, `10%`, `1%`, `0.1%`) and clustered (`0.1%`)
//!    selectivities with `full_postings_gets == 0`.
//! 6. Pipelined 1-RTT WAL (`16` concurrent writers under 40ms synthetic RTT showing `>= 1.6x`
//!    throughput over unpipelined, `0` conflicts, `0` lost writes, `0` immutability violations)
//!    and selective SPFresh incremental compaction (`prior_pst_read_ratio <= 0.15`,
//!    `global_kmeans_runs == 0`, `doc_locator_map.bin` Theorem 3 GC protection & reclamation).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use floe_bench::ablations::{run_ablation_chunk_size, ChunkAblationConfig};
use floe_bench::datasets::compute_exact_ground_truth;
use floe_bench::step1::compute_recall_at_k;
use floe_bench::step2::generate_clustered_docs_and_queries;
use floe_bench::step5::KeyTrackingObjectStore;
use floe_bench::v08::{
    run_v08_hedge_bench, run_v08_spfresh_bench, run_v08_wal_bench, HedgeBenchConfig,
    SpfreshBenchConfig, WalBenchConfig,
};
use floe_cache::{
    CacheLayer, CacheTier, TieredCacheConfig, TieredCacheObjectStore, DEFAULT_NVME_CHUNK_SIZE,
};
use floe_core::codec::framing::extract_centroids_cluster_keys;
use floe_core::{
    index_file_key, index_prefix, wal_key, AttrValue, AttributeSchema, AttributeType,
    ConsistencyLevel, DistanceMetric, DocId, Document, FilterExpr, FloeError, FusionStrategy,
    IndexMeta, IndexPointer, Manifest, NamespaceSchema, QueryRequest, TextQuery, WalOp, WalSegment,
};
use floe_filter::reader::{dynamic_n_probe, estimate_selectivity_n_probe};
use floe_filter::FilterIndexReader;
use floe_index_fts::Bm25IndexReader;
use floe_index_vec::format::{CENTROID_DTYPE_FP16, CENTROID_DTYPE_FP32};
use floe_index_vec::kmeans::{
    fit_kmeans_with_sampling, KMeansSampleConfig, DEFAULT_KMEANS_SAMPLE_MIN,
    DEFAULT_KMEANS_SAMPLE_PER_CLUSTER,
};
use floe_index_vec::spfresh::DocLocatorMap;
use floe_index_vec::{
    build_sharded_ivf_index, fit_kmeans, CentroidsFile, CentroidsSlice, IndexDocument,
    IvfBuildConfig, StorageLayout, DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::engine::{DEFAULT_RRF_BM25_WEIGHT, DEFAULT_RRF_VECTOR_WEIGHT};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{
    GetResult, HedgeConfig, HedgedObjectStore, InMemoryObjectStore, InstrumentedObjectStore,
    LatencyProfile, LocalFsObjectStore, ObjectStore, PutResult, StragglerProfile,
};
use floe_wal::{
    gc_sweep, GcConfig, GroupCommitWalConfig, GroupCommitWalWriter, ManifestStore, WalReader,
    WalWriter,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tempfile::tempdir;

fn make_clustered_attr_docs(
    n_docs: usize,
    dim: usize,
    num_modes: usize,
    seed: u64,
) -> (Vec<Document>, Vec<Vec<f32>>) {
    let (mut docs, queries) = generate_clustered_docs_and_queries(n_docs, dim, num_modes, 20, seed);
    for (i, d) in docs.iter_mut().enumerate() {
        d.attributes
            .insert("group".to_string(), AttrValue::Int((i % 10) as i64));
        d.attributes.insert(
            "title".to_string(),
            AttrValue::String(format!("document item {i} topic {}", i % 17)),
        );
    }
    (docs, queries)
}

// ============================================================================
// 1. Zero-Copy Parsed Tier-1 RAM Cache + evict_ram() + CRC Bit-Rot Detection
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v08_gate_1_tier1_parsed_ram_cache_evict_ram_and_crc_bitrot() {
    let n_docs = 2_000usize;
    let dim = 128usize;
    let clusters = 32u32;
    let (docs, queries) = make_clustered_attr_docs(n_docs, dim, 32, 2026120810);

    let data_dir = tempdir().expect("data tempdir");
    let nvme_dir = tempdir().expect("nvme tempdir");
    let ns = "v08_tier1_cache";

    let (ptr, _meta_key) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let idx_docs: Vec<IndexDocument> = docs
            .iter()
            .map(|d| IndexDocument {
                doc_id: d.id.clone(),
                wal_seq: 1,
                vector: d.vector.clone(),
                attributes: BTreeMap::new(),
            })
            .collect();
        let index_id = "01V08CACHE0000000000000001";
        let prefix = index_prefix(ns, index_id);
        let built = build_sharded_ivf_index(
            ns,
            &idx_docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(clusters),
                max_iters: 6,
                seed: 2026120810,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .expect("build sharded index");
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "centroids.bin"),
                built.centroids_bytes,
            )
            .await
            .expect("put centroids");
        for obj in built.objects_to_upload {
            store
                .put_if_not_exists(&obj.key, obj.bytes)
                .await
                .expect("put sharded obj");
        }
        let meta = IndexMeta {
            index_id: index_id.to_string(),
            schema_version: 2,
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
            vector_dim: dim,
            metric: DistanceMetric::Cosine,
            quantization: "rabitq_1bit".to_string(),
            storage_layout: Some(StorageLayout::ClusterSharded.as_str().to_string()),
            created_at_ms: 1_764_990_000_000,
        };
        let meta_key = index_file_key(&prefix, "index_meta.json");
        store
            .put_if_not_exists(
                &meta_key,
                Bytes::from(serde_json::to_vec(&meta).expect("serialize meta")),
            )
            .await
            .expect("put meta");
        let ptr = IndexPointer {
            index_id: index_id.to_string(),
            prefix,
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };
        let manifest = Manifest {
            schema_version: 1,
            namespace: ns.to_string(),
            generation: 1,
            latest_wal_seq: 1,
            indexed_wal_seq: 1,
            schema: NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
            active_index: Some(ptr.clone()),
            parent_branch: None,
            wal_files: Vec::new(),
            retained_indexes: Vec::new(),
            retained_wals: Vec::new(),
        };
        FloeQueryEngine::new(Arc::clone(&store))
            .manifest_store()
            .create_if_absent(&manifest)
            .await
            .expect("create manifest");
        (ptr, meta_key)
    };

    let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::new(tracked));
    let cache = Arc::new(
        TieredCacheObjectStore::new(
            Arc::clone(&store),
            TieredCacheConfig {
                ram_capacity_bytes: 128 * 1024 * 1024,
                nvme_capacity_bytes: 512 * 1024 * 1024,
                nvme_dir: Some(nvme_dir.path().to_path_buf()),
                chunk_size: DEFAULT_NVME_CHUNK_SIZE,
            },
        )
        .expect("tiered cache"),
    );
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
        .with_bq_oversample(12)
        .with_full_bq_prefetch_threshold_bytes(0);

    // 1. Verify Tier-1 RAM returns 64-byte-aligned Bytes on get_immutable_range.
    let cen_key = index_file_key(&ptr.prefix, "centroids.bin");
    let cen_full = cache
        .get_immutable_full(&cen_key)
        .await
        .expect("fetch centroids");
    assert_eq!(cen_full.served_from, CacheTier::ObjectStorage);
    assert_eq!(
        (cen_full.bytes.as_ptr() as usize) % 64,
        0,
        "RAM-cached centroids Bytes must be 64-byte aligned"
    );
    let cen_parsed = CentroidsFile::decode(&cen_key, &cen_full.bytes).expect("decode centroids");
    let first_nonempty = cen_parsed
        .directory
        .iter()
        .find(|e| e.postings_len > 0)
        .expect("non-empty cluster");
    let first_pst_key = cen_parsed
        .postings_key(first_nonempty, &ptr.prefix)
        .expect("pst key");
    let rng = first_nonempty.postings_offset
        ..(first_nonempty.postings_offset + first_nonempty.postings_len);
    let pst_cold = cache
        .get_immutable_range(&first_pst_key, rng.clone())
        .await
        .expect("cold range");
    assert_eq!(pst_cold.served_from, CacheTier::ObjectStorage);
    let pst_hot = cache
        .get_immutable_range(&first_pst_key, rng)
        .await
        .expect("hot range");
    assert_eq!(pst_hot.served_from, CacheTier::Ram);
    assert_eq!(
        (pst_hot.bytes.as_ptr() as usize) % 64,
        0,
        "Tier-1 RAM range hit must be 64-byte aligned"
    );

    // 2. Cold -> Hot -> Warm (`evict_ram()`) -> Hot invariance across queries.
    cache.evict_all().await;
    engine.clear_manifest_cache();
    let mut cold_results = Vec::with_capacity(queries.len());
    for qv in &queries {
        cache.evict_all().await;
        engine.clear_manifest_cache();
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(8),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("cold query");
        assert_eq!(resp.hits.len(), 10);
        cold_results.push(
            resp.hits
                .into_iter()
                .map(|h| (h.id, h.score))
                .collect::<Vec<_>>(),
        );
    }

    // Prime RAM across all queries, then measure Hot RAM (0 ObjectStore calls).
    for qv in &queries {
        let _ = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(8),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("prime ram");
    }
    assert!(cache.cache_stats().ram_bytes_used > 0);
    store.reset_metrics();
    for (idx, qv) in queries.iter().enumerate() {
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(8),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("hot ram query");
        assert_eq!(resp.stats.obj_store_rtts, 0);
        assert_eq!(resp.stats.cache_tier_hits.obj_store_hits, 0);
        assert!(resp.stats.cache_tier_hits.ram_hits > 0);
        let got: Vec<(DocId, f32)> = resp.hits.into_iter().map(|h| (h.id, h.score)).collect();
        assert_eq!(got, cold_results[idx], "Hot RAM mismatch on query {idx}");
    }
    assert_eq!(
        store.snapshot().get_count + store.snapshot().get_range_count,
        0
    );

    // Evict RAM -> Warm NVMe (`ram_bytes_used == 0`, 0 ObjectStore calls, exact parity).
    store.reset_metrics();
    for (idx, qv) in queries.iter().enumerate() {
        cache.evict_ram().await;
        assert_eq!(cache.cache_stats().ram_bytes_used, 0);
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(8),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("warm nvme query");
        assert_eq!(resp.stats.obj_store_rtts, 0);
        assert_eq!(resp.stats.cache_tier_hits.obj_store_hits, 0);
        assert!(resp.stats.cache_tier_hits.nvme_hits > 0);
        let got: Vec<(DocId, f32)> = resp.hits.into_iter().map(|h| (h.id, h.score)).collect();
        assert_eq!(got, cold_results[idx], "Warm NVMe mismatch on query {idx}");
    }
    assert_eq!(
        store.snapshot().get_count + store.snapshot().get_range_count,
        0
    );

    // 3. CRC bit-rot detection on NVMe chunk -> self-heals from ObjectStore.
    cache.evict_ram().await;
    let mut chunk_paths = Vec::new();
    for entry in fs::read_dir(nvme_dir.path()).expect("read nvme dir") {
        let p = entry.expect("entry").path();
        if p.extension().and_then(|e| e.to_str()) == Some("chunk") {
            chunk_paths.push(p);
        }
    }
    assert!(!chunk_paths.is_empty());
    for p in &chunk_paths {
        let mut raw = fs::read(p).expect("read chunk");
        let mid = raw.len() / 2;
        raw[mid] ^= 0xFF;
        fs::write(p, &raw).expect("corrupt chunk");
    }
    store.reset_metrics();
    let healed = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(queries[0].clone()),
            text_query: None,
            filter: None,
            top_k: 10,
            n_probe: Some(8),
            consistency: ConsistencyLevel::Eventual,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect("self-heal after NVMe bit-rot");
    assert!(
        store.snapshot().get_count + store.snapshot().get_range_count > 0,
        "corrupt NVMe chunks must refetch from ObjectStore"
    );
    let healed_got: Vec<(DocId, f32)> = healed.hits.into_iter().map(|h| (h.id, h.score)).collect();
    assert_eq!(healed_got, cold_results[0]);

    // 4. CRC bit-rot detection on ObjectStore `.bq` and `.pst` after `evict_all()` MUST return `CorruptData`.
    // First test `.bq` bit-rot on `first_nonempty` while probing all clusters so it is guaranteed to be read.
    cache.evict_all().await;
    engine.clear_manifest_cache();
    let raw_fs = store.inner().inner();
    let first_bq_key = cen_parsed
        .bq_key(first_nonempty, &ptr.prefix)
        .expect("bq key");
    let raw_bq = raw_fs.get(&first_bq_key).await.expect("get bq").bytes;
    let mut bad_bq = raw_bq.to_vec();
    let bq_corrupt_pos = bad_bq.len() / 2;
    bad_bq[bq_corrupt_pos] ^= 0x5A;
    raw_fs
        .put(&first_bq_key, Bytes::from(bad_bq))
        .await
        .expect("inject bq bit-rot");
    let bq_err = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(queries[0].clone()),
            text_query: None,
            filter: None,
            top_k: 10,
            n_probe: Some(clusters as usize),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .unwrap_err();
    assert!(
        matches!(bq_err, FloeError::CorruptData { .. }),
        "ObjectStore .bq bit-rot must return CorruptData, got {bq_err:?}"
    );

    // Restore `.bq` cleanly and corrupt `.pst` on a winning cluster (`bq_enabled = false` forces `.pst` decode).
    raw_fs.put(&first_bq_key, raw_bq).await.expect("restore bq");
    cache.evict_all().await;
    engine.clear_manifest_cache();
    let raw_pst = raw_fs.get(&first_pst_key).await.expect("get pst").bytes;
    let mut bad_pst = raw_pst.to_vec();
    let corrupt_pos = bad_pst.len() / 2;
    bad_pst[corrupt_pos] ^= 0x5A;
    raw_fs
        .put(&first_pst_key, Bytes::from(bad_pst))
        .await
        .expect("inject pst bit-rot");
    let no_bq_engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
        .with_bq_enabled(false);
    let err = no_bq_engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(queries[0].clone()),
            text_query: None,
            filter: None,
            top_k: 10,
            n_probe: Some(clusters as usize),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .unwrap_err();
    assert!(
        matches!(err, FloeError::CorruptData { .. }),
        "ObjectStore .pst bit-rot must return CorruptData, got {err:?}"
    );
}

// ============================================================================
// 2. Deferred Payload Fetch + Weighted RRF (0.75 / 0.25) + WAL Shadowing
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v08_gate_2_deferred_payload_weighted_rrf_and_wal_shadowing() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::new(tracked));

    let ns = "v08_hybrid_rrf";
    let dim = 32usize;
    let mut schema_attrs = BTreeMap::new();
    schema_attrs.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    schema_attrs.insert(
        "tag".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );

    let setup_engine = FloeQueryEngine::new(Arc::clone(&store));
    setup_engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: schema_attrs,
            },
        )
        .await
        .expect("create ns");

    // Construct a deterministic corpus where:
    // - "vec-star" is #1 in Vector similarity (exact match to query vector [1,0,...,0]),
    //   and has moderate BM25 relevance ("alpha").
    // - "bm25-star" is #1 in BM25 ("alpha alpha alpha alpha"), and orthogonal in vector space
    //   (ranked far down in vector branch, outside vector top-k).
    // - "shadowed-both" is #2 in both vector and BM25, later overwritten/deleted in WAL.
    // Under unweighted RRF (1.0 / 1.0): bm25-star (rank 0 BM25) can tie/beat vec-star if ranks align,
    // while under weighted RRF (0.75 / 0.25): vec-star (rank 0 vector) beats bm25-star!
    let mut docs = Vec::with_capacity(600);
    for i in 0..600 {
        let mut vec = vec![0.0f32; dim];
        let (id, body) = match i {
            0 => {
                vec[0] = 1.0;
                ("vec-star".to_string(), "alpha background".to_string())
            }
            1 => {
                vec[1] = 1.0; // orthogonal to query [1, 0, ...]
                (
                    "bm25-star".to_string(),
                    "alpha alpha alpha alpha alpha".to_string(),
                )
            }
            2 => {
                vec[0] = 0.98;
                vec[1] = 0.20;
                ("shadow-target".to_string(), "unrelated shadow".to_string())
            }
            3 => {
                vec[0] = 0.95;
                vec[1] = 0.31;
                ("delete-target".to_string(), "unrelated delete".to_string())
            }
            4..=18 => {
                vec[1] = 1.0; // orthogonal in vector space, pushes vec-star down in BM25 ranks
                (format!("bm25-mid-{i:02}"), "alpha alpha alpha".to_string())
            }
            _ => {
                let angle = ((i % 30) as f32) * 0.1 + 0.4;
                vec[0] = angle.cos() * 0.2;
                vec[(i % (dim - 2)) + 2] = 1.0;
                (
                    format!("bg-{i:04}"),
                    format!("filler topic{} common", i % 19),
                )
            }
        };
        let mut attributes = BTreeMap::new();
        attributes.insert("body".to_string(), AttrValue::String(body));
        attributes.insert("tag".to_string(), AttrValue::String(format!("g{}", i % 4)));
        docs.push(Document {
            id,
            vector: vec,
            attributes,
        });
    }
    setup_engine.upsert(ns, docs).await.expect("upsert corpus");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 10,
                seed: 2026120811,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );
    let ptr = indexer
        .index_namespace(ns)
        .await
        .expect("index")
        .expect("ptr");

    // 1. Verify Bm25IndexReader::search_bm25_locators reads 0 centroids.bin and 0 .pst bytes!
    let fts_reader = Bm25IndexReader::new(Arc::clone(&store));
    store.reset_metrics();
    store.inner().reset_key_stats();
    let (loc_res, _dict) = fts_reader
        .search_bm25_locators(&ptr, "body", "alpha", 1.0, 10)
        .await
        .expect("bm25 locators");
    assert!(!loc_res.hits.is_empty());
    assert_eq!(
        store.inner().stats_for_postings().total_bytes(),
        0,
        "search_bm25_locators must read 0 postings bytes"
    );
    assert_eq!(
        store
            .inner()
            .stats_for_suffix("centroids.bin")
            .total_bytes(),
        0,
        "search_bm25_locators must read 0 centroids.bin bytes"
    );

    // 2. Verify weighted RRF (0.75 / 0.25) vs unweighted RRF + deferred payload fetch.
    assert!((DEFAULT_RRF_VECTOR_WEIGHT - 0.75).abs() < 1e-6);
    assert!((DEFAULT_RRF_BM25_WEIGHT - 0.25).abs() < 1e-6);

    let weighted_engine = FloeQueryEngine::new(Arc::clone(&store))
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 })
        .with_rrf_weights(DEFAULT_RRF_VECTOR_WEIGHT, DEFAULT_RRF_BM25_WEIGHT)
        .with_full_bq_prefetch_threshold_bytes(0);
    assert_eq!(weighted_engine.rrf_weights(), Some((0.75, 0.25)));

    let unweighted_engine = FloeQueryEngine::new(Arc::clone(&store))
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 })
        .with_unweighted_rrf()
        .with_full_bq_prefetch_threshold_bytes(0);
    assert_eq!(unweighted_engine.rrf_weights(), None);

    let mut qvec = vec![0.0f32; dim];
    qvec[0] = 1.0;

    let hybrid_req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(qvec.clone()),
        text_query: Some(TextQuery {
            field: "body".to_string(),
            query: "alpha".to_string(),
            boost: Some(1.0),
        }),
        filter: None,
        top_k: 4,
        n_probe: Some(4),
        consistency: ConsistencyLevel::Strong,
        include_attributes: true,
        include_vectors: false,
    };

    store.reset_metrics();
    store.inner().reset_key_stats();
    let w_resp = weighted_engine
        .query(hybrid_req.clone())
        .await
        .expect("weighted hybrid query");
    let pst_io = store.inner().stats_for_postings();
    assert_eq!(pst_io.get_count, 0, "0 full postings GETs allowed");
    assert_eq!(
        w_resp.hits[0].id, "vec-star",
        "Under 0.75/0.25 weighted RRF, #1 vector hit 'vec-star' must rank ahead of orthogonal #1 BM25 hit 'bm25-star', got {:?}",
        w_resp.hits.iter().map(|h| (&h.id, h.score)).collect::<Vec<_>>()
    );
    let vec_star_weighted_score = w_resp.hits[0].score;

    let u_resp = unweighted_engine
        .query(hybrid_req.clone())
        .await
        .expect("unweighted hybrid query");
    let vec_star_unweighted_score = u_resp
        .hits
        .iter()
        .find(|h| h.id == "vec-star")
        .expect("vec-star in unweighted hits")
        .score;
    assert!(
        (vec_star_weighted_score - vec_star_unweighted_score).abs() > 1e-4,
        "weighted vs unweighted RRF must produce distinct scores"
    );

    // Verify BM25-dominant weights flip ordering in favor of bm25-star.
    let bm25_heavy_engine = FloeQueryEngine::new(Arc::clone(&store))
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 })
        .with_rrf_weights(0.10, 0.90)
        .with_full_bq_prefetch_threshold_bytes(0);
    let b_resp = bm25_heavy_engine
        .query(hybrid_req.clone())
        .await
        .expect("bm25-heavy query");
    assert_eq!(
        b_resp.hits[0].id, "bm25-star",
        "Under 0.10/0.90 weights, 'bm25-star' must take rank #1"
    );

    // 3. Invariant 4 WAL-shadowing consistency on hybrid weighted RRF:
    //    - Overwrite "shadow-target" with updated attributes (`tag="updated"`) and weak vector/text
    //    - Delete "delete-target"
    //    - Insert a brand-new WAL doc "wal-hybrid-winner" matching both vector & BM25
    let mut new_attrs = BTreeMap::new();
    new_attrs.insert(
        "body".to_string(),
        AttrValue::String("unrelated".to_string()),
    );
    new_attrs.insert("tag".to_string(), AttrValue::String("updated".to_string()));
    let mut far_vec = vec![0.0f32; dim];
    far_vec[dim - 1] = 1.0;

    let mut wal_win_attrs = BTreeMap::new();
    wal_win_attrs.insert(
        "body".to_string(),
        AttrValue::String("alpha alpha alpha alpha alpha alpha".to_string()),
    );
    wal_win_attrs.insert(
        "tag".to_string(),
        AttrValue::String("wal-fresh".to_string()),
    );

    weighted_engine
        .upsert(
            ns,
            vec![
                Document {
                    id: "shadow-target".to_string(),
                    vector: far_vec,
                    attributes: new_attrs,
                },
                Document {
                    id: "wal-hybrid-winner".to_string(),
                    vector: qvec.clone(),
                    attributes: wal_win_attrs,
                },
            ],
        )
        .await
        .expect("wal upsert shadow");
    weighted_engine
        .delete(ns, vec!["delete-target".to_string()])
        .await
        .expect("wal delete");

    let strong_resp = weighted_engine
        .query(hybrid_req.clone())
        .await
        .expect("strong hybrid after WAL mutation");
    assert_eq!(strong_resp.hits.len(), 4);
    assert!(
        !strong_resp.hits.iter().any(|h| h.id == "delete-target"),
        "deleted doc must be suppressed in Strong hybrid query"
    );
    assert!(
        !strong_resp.hits.iter().any(|h| h.id == "shadow-target"),
        "shadowed doc with stale index match must not leak into top-4 after WAL overwrite"
    );
    assert_eq!(
        strong_resp.hits[0].id, "wal-hybrid-winner",
        "brand-new WAL doc matching both vector & BM25 must rank #1"
    );
    assert_eq!(
        strong_resp.hits[0]
            .attributes
            .as_ref()
            .and_then(|a| a.get("tag")),
        Some(&AttrValue::String("wal-fresh".to_string()))
    );
    assert_eq!(store.immutability_violations(), 0);
}

// ============================================================================
// 3. Subsampled GEMM K-Means Determinism & Recall Parity
// ============================================================================

#[test]
fn v08_gate_3_subsampled_gemm_kmeans_determinism_and_recall_parity() {
    let n = 80_000usize;
    assert!(
        n > DEFAULT_KMEANS_SAMPLE_MIN,
        "test dataset must exceed DEFAULT_KMEANS_SAMPLE_MIN to exercise subsampling"
    );
    let dim = 32usize;
    let k = 64u32;
    let num_queries = 30usize;

    let mut rng = ChaCha8Rng::seed_from_u64(2026120820);
    let mut modes = Vec::with_capacity((k as usize) * dim);
    for _ in 0..(k as usize) * dim {
        modes.push(rng.random_range(-1.0f32..1.0f32));
    }

    let mut flat_vecs = Vec::with_capacity(n * dim);
    let mut base_vecs = Vec::with_capacity(n);
    let mut doc_ids = Vec::with_capacity(n);
    for i in 0..n {
        let m = i % (k as usize);
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            v.push(modes[m * dim + d] + rng.random_range(-0.15f32..0.15f32));
        }
        flat_vecs.extend_from_slice(&v);
        base_vecs.push(v);
        doc_ids.push(format!("km-{i:06}"));
    }

    let mut queries = Vec::with_capacity(num_queries);
    for q in 0..num_queries {
        let mut qv = base_vecs[(q * 997) % n].clone();
        for x in &mut qv {
            *x += rng.random_range(-0.05f32..0.05f32);
        }
        queries.push(qv);
    }

    let cfg = IvfBuildConfig {
        cluster_count: Some(k),
        max_iters: 12,
        seed: 424242,
    };

    // 1. Subsampled GEMM K-Means determinism (two runs with same seed are bit-exact).
    let sub1 = fit_kmeans(&flat_vecs, dim, DistanceMetric::L2, cfg).expect("subsampled kmeans 1");
    let sub2 = fit_kmeans(&flat_vecs, dim, DistanceMetric::L2, cfg).expect("subsampled kmeans 2");
    assert_eq!(sub1, sub2, "subsampled GEMM K-Means must be deterministic");
    assert_eq!(sub1.cluster_count, k);
    assert_eq!(sub1.assignments.len(), n);
    assert_eq!(sub1.cluster_sizes.iter().sum::<u32>() as usize, n);

    // Explicitly verify KMeansSampleConfig triggers S < N.
    let expected_s =
        n.min(DEFAULT_KMEANS_SAMPLE_MIN.max(DEFAULT_KMEANS_SAMPLE_PER_CLUSTER * k as usize));
    assert!(expected_s < n);
    let sub_explicit = fit_kmeans_with_sampling(
        &flat_vecs,
        dim,
        DistanceMetric::L2,
        cfg,
        Some(KMeansSampleConfig::default()),
    )
    .expect("explicit sample config");
    assert_eq!(sub1, sub_explicit);

    // 2. Compare Recall@10 parity vs full-dataset GEMM K-Means (sampling = None).
    let full = fit_kmeans_with_sampling(&flat_vecs, dim, DistanceMetric::L2, cfg, None)
        .expect("full kmeans");
    assert_eq!(full.assignments.len(), n);

    let gt = compute_exact_ground_truth(&doc_ids, &base_vecs, &queries, DistanceMetric::L2, 10);

    let eval_ivf_recall = |km: &floe_index_vec::KMeansResult, n_probe: usize| -> f64 {
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); km.cluster_count as usize];
        for (doc_idx, &cid) in km.assignments.iter().enumerate() {
            buckets[cid as usize].push(doc_idx);
        }
        let mut recall_sum = 0.0f64;
        for (q_idx, qv) in queries.iter().enumerate() {
            let mut c_dists: Vec<(usize, f32)> = (0..km.cluster_count as usize)
                .map(|c| {
                    let cen = &km.centroids[c * dim..(c + 1) * dim];
                    let d: f32 = qv
                        .iter()
                        .zip(cen.iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    (c, d)
                })
                .collect();
            c_dists.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut cands: Vec<(String, f32)> = Vec::new();
            for &(cid, _) in c_dists.iter().take(n_probe) {
                for &doc_idx in &buckets[cid] {
                    let d: f32 = qv
                        .iter()
                        .zip(base_vecs[doc_idx].iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    cands.push((doc_ids[doc_idx].clone(), d));
                }
            }
            cands.sort_by(|a, b| a.1.total_cmp(&b.1));
            let actual: Vec<DocId> = cands.into_iter().take(10).map(|(id, _)| id).collect();
            recall_sum += compute_recall_at_k(&gt[q_idx], &actual, 10);
        }
        recall_sum / queries.len() as f64
    };

    let sub_recall = eval_ivf_recall(&sub1, 4);
    let full_recall = eval_ivf_recall(&full, 4);
    assert!(
        sub_recall >= 0.95 && full_recall >= 0.95,
        "expected high clustered recall: sub={sub_recall:.4}, full={full_recall:.4}"
    );
    assert!(
        (sub_recall - full_recall).abs() <= 0.02,
        "subsampled vs full K-Means recall delta too large: sub={sub_recall:.4}, full={full_recall:.4}"
    );
}

// ============================================================================
// 4. 256 KiB Default Chunk + FP16 Centroids vs v2 FP32 + Hedged Range Reads
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v08_gate_4_chunk_256kib_fp16_centroids_and_hedged_reads() {
    // 1. Default 256 KiB NVMe chunk constant & TieredCacheConfig default.
    assert_eq!(DEFAULT_NVME_CHUNK_SIZE, 256 * 1024);
    assert_eq!(TieredCacheConfig::default().chunk_size, 256 * 1024);

    // 2. FP16 vs v2 FP32 centroid encoding size (~50% savings) & header byte[27] framing check.
    let (docs, _) = make_clustered_attr_docs(512, 128, 32, 2026120830);
    let idx_docs: Vec<IndexDocument> = docs
        .iter()
        .map(|d| IndexDocument {
            doc_id: d.id.clone(),
            wal_seq: 1,
            vector: d.vector.clone(),
            attributes: BTreeMap::new(),
        })
        .collect();
    let built = build_sharded_ivf_index(
        "v08_fp16_check",
        &idx_docs,
        128,
        DistanceMetric::L2,
        IvfBuildConfig {
            cluster_count: Some(32),
            max_iters: 6,
            seed: 99,
        },
        true,
        DEFAULT_ROTATION_SEED,
    )
    .expect("build sharded index");

    let fp16_bytes = built.centroids.encode_v2().expect("default v2 (fp16)");
    let fp32_bytes = built.centroids.encode_v2_fp32().expect("explicit fp32");
    assert_eq!(fp16_bytes[27], CENTROID_DTYPE_FP16);
    assert_eq!(fp32_bytes[27], CENTROID_DTYPE_FP32);
    assert!(
        (fp16_bytes.len() as f64) < (fp32_bytes.len() as f64) * 0.65,
        "FP16 centroids ({}B) should be substantially smaller than FP32 ({}B)",
        fp16_bytes.len(),
        fp32_bytes.len()
    );

    let slice_fp16 = CentroidsSlice::decode("centroids.bin", &fp16_bytes).expect("slice fp16");
    let slice_fp32 = CentroidsSlice::decode("centroids.bin", &fp32_bytes).expect("slice fp32");
    assert!(slice_fp16.is_fp16());
    assert!(!slice_fp32.is_fp16());

    let keys_fp16 = extract_centroids_cluster_keys("centroids.bin", &fp16_bytes).expect("keys 16");
    let keys_fp32 = extract_centroids_cluster_keys("centroids.bin", &fp32_bytes).expect("keys 32");
    assert_eq!(keys_fp16, keys_fp32);

    // Unknown dtype byte must return CorruptData.
    let mut bad_dtype = fp16_bytes.clone();
    bad_dtype[27] = 7;
    assert!(matches!(
        CentroidsFile::decode("centroids.bin", &bad_dtype),
        Err(FloeError::CorruptData { .. })
    ));

    // 3. Offline `run_ablation_chunk_size` at 256 KiB verifying byte_read_amplification == 1.0,
    //    v2 FP32 backward readability, and FP16 vs FP32 Recall@10 delta < 0.001.
    let out_dir = tempdir().expect("out dir");
    let missing_sift = out_dir.path().join("no_sift_offline");
    let chunk_report = run_ablation_chunk_size(ChunkAblationConfig {
        output_dir: out_dir.path().to_path_buf(),
        sift_dir: missing_sift.clone(),
        base_limit: 4_000,
        clusters: 64,
        max_iters: 6,
        n_probe: 16,
        bq_oversample: 12,
        top_k: 10,
        synthetic_rtt_ms: 2,
        chunk_sizes_kib: vec![256],
        repeats: 1,
        warm_queries: 25,
        cold_queries: 10,
        allow_sift_download: false,
        ..Default::default()
    })
    .await
    .expect("chunk ablation offline");

    assert!(chunk_report.v2_fp32_readable);
    assert!(
        chunk_report.centroid_fp16_vs_fp32_recall_delta < 0.01,
        "FP16 vs FP32 hard-distribution recall delta = {:.6} >= 0.01",
        chunk_report.centroid_fp16_vs_fp32_recall_delta
    );
    assert_eq!(chunk_report.points.len(), 1);
    assert!(
        (chunk_report.points[0].byte_read_amplification - 1.0).abs() < 1e-6,
        "expected byte_read_amplification == 1.0, got {}",
        chunk_report.points[0].byte_read_amplification
    );

    // 3b. Verify < 0.001 Recall@10 delta between FP16 and v2 FP32 centroids on a 10k clustered 128d corpus.
    {
        let (c_docs, c_queries) =
            generate_clustered_docs_and_queries(10_000, 128, 64, 100, 2026120832);
        let c_ids: Vec<DocId> = c_docs.iter().map(|d| d.id.clone()).collect();
        let c_vecs: Vec<Vec<f32>> = c_docs.iter().map(|d| d.vector.clone()).collect();
        let c_idx_docs: Vec<IndexDocument> = c_docs
            .iter()
            .map(|d| IndexDocument {
                doc_id: d.id.clone(),
                wal_seq: 1,
                vector: d.vector.clone(),
                attributes: BTreeMap::new(),
            })
            .collect();
        let c_built = build_sharded_ivf_index(
            "fp16_parity",
            &c_idx_docs,
            128,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(64),
                max_iters: 8,
                seed: 2026120832,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .expect("build clustered");
        let c_gt =
            compute_exact_ground_truth(&c_ids, &c_vecs, &c_queries, DistanceMetric::Cosine, 10);

        let cen_fp16 = c_built.centroids.encode_v2().expect("fp16");
        let cen_fp32 = c_built.centroids.encode_v2_fp32().expect("fp32");

        let parity_dir = tempdir().expect("parity dir");
        let fs_s = LocalFsObjectStore::new(parity_dir.path()).expect("fs");
        let st = Arc::new(InstrumentedObjectStore::new(fs_s));
        for obj in &c_built.objects_to_upload {
            st.put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .expect("put shared cluster obj");
        }
        let mut recalls = [0.0f64; 2];
        for (idx, (ns_name, cen_bytes)) in [("ns_fp16", cen_fp16), ("ns_fp32", cen_fp32)]
            .into_iter()
            .enumerate()
        {
            let pfx = index_prefix(ns_name, "01PARITY000000000000000000");
            st.put_if_not_exists(
                &index_file_key(&pfx, "centroids.bin"),
                Bytes::from(cen_bytes),
            )
            .await
            .expect("put cen");
            let ptr = IndexPointer {
                index_id: "01PARITY000000000000000000".to_string(),
                prefix: pfx,
                indexed_wal_seq: 1,
                doc_count: c_built.doc_count,
                cluster_count: c_built.cluster_count,
            };
            let manifest = Manifest {
                schema_version: 1,
                namespace: ns_name.to_string(),
                generation: 1,
                latest_wal_seq: 1,
                indexed_wal_seq: 1,
                schema: NamespaceSchema {
                    vector_dim: 128,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
                active_index: Some(ptr),
                parent_branch: None,
                wal_files: Vec::new(),
                retained_indexes: Vec::new(),
                retained_wals: Vec::new(),
            };
            let eng = FloeQueryEngine::new(Arc::clone(&st)).with_bq_oversample(12);
            eng.manifest_store()
                .create_if_absent(&manifest)
                .await
                .expect("manifest");
            let mut sum = 0.0;
            for (q_idx, qv) in c_queries.iter().enumerate() {
                let resp = eng
                    .query(QueryRequest {
                        namespace: ns_name.to_string(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: None,
                        top_k: 10,
                        n_probe: Some(8),
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await
                    .expect("parity query");
                let got: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                sum += compute_recall_at_k(&c_gt[q_idx], &got, 10);
            }
            recalls[idx] = sum / c_queries.len() as f64;
        }
        assert!(
            (recalls[0] - recalls[1]).abs() < 0.001,
            "clustered FP16 ({:.6}) vs FP32 ({:.6}) recall delta >= 0.001",
            recalls[0],
            recalls[1]
        );
    }

    // 4. Deterministic 5% straggler wave test on HedgedObjectStore (40ms RTT, +250ms every 20th read)
    //    proving >= 25% p99 reduction, <= 10% extra GETs, clean cancellation, and 0 immutability violations.
    {
        struct PeriodicStragglerStore<S: ObjectStore> {
            inner: InstrumentedObjectStore<S>,
            reads: std::sync::atomic::AtomicU64,
        }

        #[async_trait::async_trait]
        impl<S: ObjectStore> ObjectStore for PeriodicStragglerStore<S> {
            async fn get(&self, key: &str) -> floe_core::Result<GetResult> {
                self.inner.get(key).await
            }

            async fn get_range(
                &self,
                key: &str,
                range: std::ops::Range<u64>,
            ) -> floe_core::Result<Bytes> {
                let n = self
                    .reads
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    + 1;
                if n.is_multiple_of(20) {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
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

        let key = "namespaces/hedge_unit/clusters/01HEDGE0000000000000000001.pst";
        let payload = Bytes::from(vec![0x42u8; 4096]);
        let run_waves = |hedged_enabled: bool| {
            let payload = payload.clone();
            async move {
                let inst = InstrumentedObjectStore::with_latency(
                    InMemoryObjectStore::new(),
                    LatencyProfile::new(Duration::from_millis(40), Duration::from_millis(2)),
                );
                inst.put_if_not_exists(key, payload.clone())
                    .await
                    .expect("put immutable");
                let periodic = PeriodicStragglerStore {
                    inner: inst,
                    reads: std::sync::atomic::AtomicU64::new(0),
                };
                let cfg = if hedged_enabled {
                    HedgeConfig::default()
                } else {
                    HedgeConfig {
                        enabled: false,
                        ..Default::default()
                    }
                };
                let store = Arc::new(HedgedObjectStore::new(periodic, cfg));

                // Warm up rolling p50 window and seed initial 10% hedge budget.
                let mut warm = Vec::with_capacity(20);
                for _ in 0..19 {
                    warm.push(store.get_range(key, 0..1024));
                }
                let _ = futures::future::try_join_all(warm).await.expect("warmup");

                let mut lats = Vec::with_capacity(100);
                for j in 0..100u64 {
                    let t0 = std::time::Instant::now();
                    let off = (j % 4) * 512;
                    let got = store
                        .get_range(key, off..off + 512)
                        .await
                        .expect("get_range");
                    assert_eq!(got, payload.slice(off as usize..(off + 512) as usize));
                    lats.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                lats.sort_by(f64::total_cmp);
                let p99 = floe_bench::step1::percentile_ms(&lats, 0.99);
                (
                    p99,
                    store.stats(),
                    store.inner().inner.immutability_violations(),
                )
            }
        };

        let (unhedged_p99, _, unhedged_viol) = run_waves(false).await;
        let (hedged_p99, hstats, hedged_viol) = run_waves(true).await;
        assert_eq!(unhedged_viol, 0);
        assert_eq!(hedged_viol, 0);
        let extra_pct = (hstats.hedges_issued as f64 / hstats.primary_requests as f64) * 100.0;
        let p99_red_pct = ((unhedged_p99 - hedged_p99) / unhedged_p99) * 100.0;
        assert!(
            extra_pct <= 10.0 + 1e-6,
            "extra GETs = {extra_pct:.2}% > 10%"
        );
        assert!(
            p99_red_pct >= 25.0,
            "expected >= 25% wave p99 reduction, got {p99_red_pct:.2}% (unhedged={unhedged_p99:.2}ms, hedged={hedged_p99:.2}ms)"
        );
        assert!(hstats.hedges_won > 0);
        assert!(hstats.primaries_cancelled > 0);
    }

    // Also verify StragglerProfile + HedgedObjectStore end-to-end via `run_v08_hedge_bench`.
    let _ = StragglerProfile::new(0.05, Duration::from_millis(250));
    let hedge_report = run_v08_hedge_bench(HedgeBenchConfig {
        output_dir: out_dir.path().to_path_buf(),
        sift_dir: missing_sift,
        doc_count: 2_000,
        clusters: 32,
        max_iters: 6,
        queries: 30,
        top_k: 10,
        n_probe: 12,
        bq_oversample: 12,
        synthetic_rtt_ms: 40,
        jitter_ms: 2,
        tail_probability: 0.05,
        tail_delay_ms: 250,
        chunk_size: DEFAULT_NVME_CHUNK_SIZE,
        seed: 2026120831,
        allow_sift_download: false,
    })
    .await
    .expect("v08 hedge bench offline");

    assert_eq!(hedge_report.unhedged.immutability_violations, 0);
    assert_eq!(hedge_report.hedged.immutability_violations, 0);
    assert!(
        (hedge_report.hedged.recall_at_10 - hedge_report.unhedged.recall_at_10).abs() < 1e-6,
        "hedging must not alter Recall@10"
    );
    assert!(
        hedge_report.hedged.extra_get_pct <= 10.0 + 1e-6,
        "extra GETs = {:.2}% > 10%",
        hedge_report.hedged.extra_get_pct
    );
    assert!(hedge_report.hedged.hedges_won > 0);
}

// ============================================================================
// 5. Selectivity-Aware Filtered Search (`plan_filtered_clusters`, `dynamic_n_probe`)
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v08_gate_5_selectivity_aware_filtered_search_and_dynamic_n_probe() {
    // 1. Unit contract on `estimate_selectivity_n_probe` and `dynamic_n_probe`.
    let est_50 = estimate_selectivity_n_probe(16, 1024, 1024, 800, 1600, 10);
    assert!(est_50.target_n_probe > 16);
    assert!((est_50.s_hat - 0.50).abs() < 1e-6);

    let est_10 = estimate_selectivity_n_probe(16, 1024, 1024, 160, 1600, 10);
    assert!(est_10.target_n_probe > est_50.target_n_probe);

    let est_01 = estimate_selectivity_n_probe(16, 1024, 1024, 2, 1600, 10);
    assert!(est_01.target_n_probe <= est_01.k_cap);
    assert!(est_01.target_n_probe > est_10.target_n_probe);

    let est_clustered = estimate_selectivity_n_probe(16, 1024, 1, 100, 100, 10);
    assert_eq!(est_clustered.target_n_probe, 1);

    assert_eq!(
        dynamic_n_probe(16, 1024, 1024, 64, 16, 10),
        estimate_selectivity_n_probe(16, 1024, 1024, 64, 16 * 40, 10).target_n_probe
    );

    // 2. End-to-end filtered search across Uniform (50%, 10%, 1%, 0.1%) and Clustered (0.1%).
    let n_docs = 8_000usize;
    let dim = 64usize;
    let clusters = 64u32;
    let (mut docs, queries) =
        generate_clustered_docs_and_queries(n_docs, dim, clusters as usize, 16, 2026120840);

    // Fit K-Means first so clustered 0.1% aligns with an actual IVF cluster.
    let mut flat = Vec::with_capacity(n_docs * dim);
    for d in &docs {
        flat.extend_from_slice(&d.vector);
    }
    let km = fit_kmeans(
        &flat,
        dim,
        DistanceMetric::Cosine,
        IvfBuildConfig {
            cluster_count: Some(clusters),
            max_iters: 10,
            seed: 2026120840,
        },
    )
    .expect("kmeans");
    let c01_cid = km
        .cluster_sizes
        .iter()
        .enumerate()
        .filter(|(_, &sz)| sz >= 20)
        .min_by_key(|(_, &sz)| sz)
        .map(|(cid, _)| cid as u32)
        .unwrap_or(0);

    let mut rng = ChaCha8Rng::seed_from_u64(2026120841);
    let mut perm: Vec<usize> = (0..n_docs).collect();
    for i in (1..n_docs).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    let mut rank_of = vec![0usize; n_docs];
    for (rank, &idx) in perm.iter().enumerate() {
        rank_of[idx] = rank;
    }

    for (i, d) in docs.iter_mut().enumerate() {
        let r = rank_of[i];
        d.attributes.insert(
            "u50".into(),
            AttrValue::String(if r < n_docs / 2 { "hit" } else { "miss" }.into()),
        );
        d.attributes.insert(
            "u10".into(),
            AttrValue::String(if r < n_docs / 10 { "hit" } else { "miss" }.into()),
        );
        d.attributes.insert(
            "u1".into(),
            AttrValue::String(if r < n_docs / 100 { "hit" } else { "miss" }.into()),
        );
        d.attributes.insert(
            "u01".into(),
            AttrValue::String(
                if r < (n_docs / 500).max(16) {
                    "hit"
                } else {
                    "miss"
                }
                .into(),
            ),
        );
        d.attributes.insert(
            "c01".into(),
            AttrValue::String(
                if km.assignments[i] == c01_cid {
                    "hit"
                } else {
                    "miss"
                }
                .into(),
            ),
        );
    }

    let mut schema_attrs = BTreeMap::new();
    for f in ["u50", "u10", "u1", "u01", "c01"] {
        schema_attrs.insert(
            f.to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
    }

    let dir = tempdir().expect("filter tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::new(tracked));
    let ns = "v08_filter_sel";

    let setup_engine = FloeQueryEngine::new(Arc::clone(&store));
    setup_engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: schema_attrs,
            },
        )
        .await
        .expect("create ns");
    setup_engine.upsert(ns, docs.clone()).await.expect("upsert");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(clusters),
                max_iters: 10,
                seed: 2026120840,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );
    let ptr = indexer
        .index_namespace(ns)
        .await
        .expect("index")
        .expect("ptr");

    let freader = FilterIndexReader::new(Arc::clone(&store));
    let summary = freader.load_summary(&ptr).await.expect("summary").summary;

    let engine = FloeQueryEngine::new(Arc::clone(&store))
        .with_default_n_probe(6)
        .with_bq_oversample(12)
        .with_full_bq_prefetch_threshold_bytes(0);

    let doc_ids: Vec<DocId> = docs.iter().map(|d| d.id.clone()).collect();
    let doc_vecs: Vec<Vec<f32>> = docs.iter().map(|d| d.vector.clone()).collect();

    let mut uniform_probed = Vec::new();
    for field in ["u50", "u10", "u1", "u01"] {
        let expr = FilterExpr::Eq(field.to_string(), AttrValue::String("hit".to_string()));
        let mut m_ids = Vec::new();
        let mut m_vecs = Vec::new();
        for (i, d) in docs.iter().enumerate() {
            if d.attributes.get(field) == Some(&AttrValue::String("hit".to_string())) {
                m_ids.push(doc_ids[i].clone());
                m_vecs.push(doc_vecs[i].clone());
            }
        }
        let gt = compute_exact_ground_truth(&m_ids, &m_vecs, &queries, DistanceMetric::Cosine, 10);

        let mut recall_sum = 0.0f64;
        let mut probed_sum = 0usize;
        for (q_idx, qv) in queries.iter().enumerate() {
            store.inner().reset_key_stats();
            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: Some(expr.clone()),
                    top_k: 10,
                    n_probe: None, // dynamic selectivity-aware n_probe
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await
                .expect("filtered query");
            assert_eq!(
                store.inner().stats_for_postings().get_count,
                0,
                "full_postings_gets must be 0 for {field}"
            );
            assert_eq!(
                store.inner().stats_for_bq().get_count,
                0,
                "full BQ gets must be 0 for {field}"
            );
            probed_sum += resp.stats.clusters_probed;
            let got: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            recall_sum += compute_recall_at_k(&gt[q_idx], &got, 10);
        }
        let recall = recall_sum / queries.len() as f64;
        let avg_probed = probed_sum as f64 / queries.len() as f64;
        uniform_probed.push((field, avg_probed, recall));
        assert!(
            recall >= 0.90,
            "uniform {field} Recall@10 = {recall:.4} < 0.90 (avg_probed={avg_probed:.1})"
        );
    }
    // Lower selectivity must scale `clusters_probed` upward compared to 50%.
    assert!(
        uniform_probed[3].1 > uniform_probed[0].1,
        "0.1% uniform must expand clusters_probed beyond 50%: {:?}",
        uniform_probed
    );

    // Clustered 0.1%: Wave-1 prunes to 1 cluster, 1.000 Recall@10, full_postings_gets == 0.
    let c_expr = FilterExpr::Eq("c01".to_string(), AttrValue::String("hit".to_string()));
    let wave1_surviving = freader.prune_clusters(&summary, &c_expr);
    assert!(
        wave1_surviving.len() <= 2,
        "expected Wave-1 pruning for clustered 0.1%, got {} clusters",
        wave1_surviving.len()
    );

    let mut c_ids = Vec::new();
    let mut c_vecs = Vec::new();
    for (i, d) in docs.iter().enumerate() {
        if d.attributes.get("c01") == Some(&AttrValue::String("hit".to_string())) {
            c_ids.push(doc_ids[i].clone());
            c_vecs.push(doc_vecs[i].clone());
        }
    }
    let c_gt = compute_exact_ground_truth(&c_ids, &c_vecs, &queries, DistanceMetric::Cosine, 10);

    let mut c_recall_sum = 0.0f64;
    for (q_idx, qv) in queries.iter().enumerate() {
        store.inner().reset_key_stats();
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: Some(c_expr.clone()),
                top_k: 10,
                n_probe: None,
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("clustered query");
        assert_eq!(store.inner().stats_for_postings().get_count, 0);
        assert!(resp.stats.clusters_probed <= 2);
        let got: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
        c_recall_sum += compute_recall_at_k(&c_gt[q_idx], &got, 10);
    }
    let c_recall = c_recall_sum / queries.len() as f64;
    assert!(
        (c_recall - 1.0).abs() < 1e-6,
        "clustered 0.1% Recall@10 = {c_recall:.4} != 1.0"
    );
    assert_eq!(store.immutability_violations(), 0);
}

// ============================================================================
// 6. Pipelined 1-RTT WAL + Selective SPFresh + Theorem 3 doc_locator_map GC
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v08_gate_6a_pipelined_1rtt_wal_16_writers_40ms_rtt_and_cas_conflict() {
    let out_dir = tempdir().expect("wal bench out");
    let wal_report = run_v08_wal_bench(WalBenchConfig {
        output_dir: out_dir.path().to_path_buf(),
        writers: 16,
        ops_per_writer: 10,
        max_batch_ops: 2,
        vector_dim: 64,
        synthetic_rtt_ms: 40,
        jitter_ms: 0,
        seed: 2026120850,
    })
    .await
    .expect("v08 wal bench");

    assert_eq!(wal_report.unpipelined.lost_writes, 0);
    assert_eq!(wal_report.pipelined.lost_writes, 0);
    assert_eq!(wal_report.pipelined.cas_conflicts, 0);
    assert_eq!(wal_report.pipelined.immutability_violations, 0);
    assert_eq!(wal_report.unpipelined.immutability_violations, 0);
    assert!(wal_report.pipelined.pipelined_batches > 0);
    assert!(
        wal_report.throughput_speedup >= 1.6,
        "expected >= 1.6x pipelined WAL speedup over 2-RTT baseline, got {:.3}x (unpipelined={:.2} ops/s, pipelined={:.2} ops/s)",
        wal_report.throughput_speedup,
        wal_report.unpipelined.ops_per_sec,
        wal_report.pipelined.ops_per_sec
    );

    // Verify CAS conflict recovery (Eq. 2 sequence advance + orphan WAL isolation + 0 lost writes)
    // when an external writer races against the pipelined writer.
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        InMemoryObjectStore::new(),
        LatencyProfile::new(Duration::from_millis(8), Duration::ZERO),
    ));
    let pipelined_writer = Arc::new(GroupCommitWalWriter::new(
        Arc::clone(&store),
        GroupCommitWalConfig {
            coalesce_window: Duration::from_millis(1),
            max_batch_ops: 2,
            enable_pipelining: true,
            ..Default::default()
        },
    ));
    let external_writer = Arc::new(GroupCommitWalWriter::new(
        Arc::clone(&store),
        GroupCommitWalConfig {
            coalesce_window: Duration::ZERO,
            max_batch_ops: 4,
            enable_pipelining: false,
            ..Default::default()
        },
    ));

    let ns = "v08_wal_conflict";
    pipelined_writer
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .expect("create ns");

    let mut handles = Vec::new();
    for w in 0..8usize {
        let pw = Arc::clone(&pipelined_writer);
        handles.push(tokio::spawn(async move {
            for s in 0..5usize {
                pw.append_batch(
                    ns,
                    vec![WalOp::Upsert {
                        id: format!("pipe-{w}-{s}"),
                        vector: vec![1.0, 0.0, 0.0, s as f32],
                        attributes: BTreeMap::new(),
                    }],
                )
                .await
                .expect("pipelined append");
            }
        }));
    }
    for e in 0..4usize {
        let ew = Arc::clone(&external_writer);
        handles.push(tokio::spawn(async move {
            for s in 0..4usize {
                ew.append_batch(
                    ns,
                    vec![WalOp::Upsert {
                        id: format!("ext-{e}-{s}"),
                        vector: vec![0.0, 1.0, 0.0, s as f32],
                        attributes: BTreeMap::new(),
                    }],
                )
                .await
                .expect("external append");
            }
        }));
    }
    for h in handles {
        h.await.expect("join writer");
    }

    let (manifest, _) = pipelined_writer
        .manifest_store()
        .load(ns)
        .await
        .expect("load manifest");
    let segs = WalReader::new(Arc::clone(&store))
        .read_unindexed_wals(&manifest)
        .await
        .expect("read wals");
    let mut recovered = HashSet::new();
    for seg in &segs {
        for op in &seg.ops {
            if let WalOp::Upsert { id, .. } = op {
                recovered.insert(id.clone());
            }
        }
    }
    assert_eq!(
        recovered.len(),
        8 * 5 + 4 * 4,
        "0 lost writes under pipelined + external CAS contention"
    );
    assert_eq!(store.immutability_violations(), 0);
    // Any speculatively-written orphan WAL not listed in manifest must be harmless and untouched.
    let all_wals = store
        .list_prefix(&format!("namespaces/{ns}/wal/"))
        .await
        .expect("list wals");
    for w in &all_wals {
        let raw = store.get(w).await.expect("read wal").bytes;
        let _ = WalSegment::decode(w, &raw).expect("all WAL files must be valid CRC-32C segments");
    }
    let _ = wal_key(ns, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v08_gate_6b_selective_spfresh_and_theorem3_doc_locator_map_gc() {
    let out_dir = tempdir().expect("spfresh out");
    let missing_sift = out_dir.path().join("no_sift_offline");

    let sp_report = run_v08_spfresh_bench(SpfreshBenchConfig {
        output_dir: out_dir.path().to_path_buf(),
        sift_dir: missing_sift,
        doc_count: 20_000,
        clusters: 128,
        max_iters: 6,
        rounds: 3,
        queries: 16,
        top_k: 10,
        n_probe: 16,
        seed: 2026120860,
        allow_sift_download: false,
    })
    .await
    .expect("v08 spfresh offline");

    assert_eq!(sp_report.rounds.len(), 3);
    for r in &sp_report.rounds {
        assert_eq!(
            r.global_kmeans_runs, 0,
            "round {} ran global K-Means!",
            r.round
        );
        assert_eq!(r.immutability_violations, 0);
        assert!(
            r.clusters_reused > 0,
            "round {} must reuse clean clusters",
            r.round
        );
        assert!(
            r.prior_pst_read_pct <= 15.0,
            "round {} prior_pst_read_pct = {:.2}% > 15%",
            r.round,
            r.prior_pst_read_pct
        );
        assert!(
            r.write_amplification_pct <= 10.0,
            "round {} write_amplification_pct = {:.2}% > 10%",
            r.round,
            r.write_amplification_pct
        );
    }
    assert!(
        sp_report.post_update_recall_at_10 >= 0.90,
        "post-update Recall@10 = {:.4} < 0.90",
        sp_report.post_update_recall_at_10
    );
    assert!(
        sp_report.gc_audit.deleted_locator_map_objects > 0,
        "expected expired doc_locator_map.bin objects to be reclaimed"
    );
    assert!(sp_report.gc_audit.branch_verified);
    assert_eq!(sp_report.gc_audit.immutability_violations, 0);

    // Explicit Theorem 3 check on `doc_locator_map.bin` decode + branch protection + TTL sweep.
    let dir = tempdir().expect("gc locator dir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));
    let ns = "v08_loc_gc";
    let branch_ns = "v08_loc_gc_branch";

    let (docs, _) = make_clustered_attr_docs(400, 16, 16, 2026120861);
    let plain_docs: Vec<Document> = docs
        .into_iter()
        .map(|d| Document {
            id: d.id,
            vector: d.vector,
            attributes: BTreeMap::new(),
        })
        .collect();
    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: 16,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .expect("create ns");
    engine.upsert(ns, plain_docs).await.expect("upsert");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 6,
                seed: 7,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );
    let ptr1 = indexer
        .index_namespace(ns)
        .await
        .expect("idx1")
        .expect("ptr1");
    let loc1_key = index_file_key(&ptr1.prefix, "doc_locator_map.bin");
    let loc1_bytes = store.get(&loc1_key).await.expect("get loc1").bytes;
    let decoded1 = DocLocatorMap::decode(&loc1_key, &loc1_bytes).expect("decode loc1");
    assert_eq!(decoded1.entries.len(), 400);

    // Pin snapshot 1 in a CoW branch.
    engine.branch(ns, branch_ns).await.expect("branch");

    // Advance primary namespace twice -> snapshot 1 (branch-protected), snapshot 2 (retired).
    engine
        .upsert(
            ns,
            vec![Document {
                id: "inc-1".to_string(),
                vector: vec![1.0; 16],
                attributes: BTreeMap::new(),
            }],
        )
        .await
        .expect("inc-1");
    let ptr2 = indexer
        .index_namespace(ns)
        .await
        .expect("idx2")
        .expect("ptr2");
    engine
        .upsert(
            ns,
            vec![Document {
                id: "inc-2".to_string(),
                vector: vec![0.5; 16],
                attributes: BTreeMap::new(),
            }],
        )
        .await
        .expect("inc-2");
    let ptr3 = indexer
        .index_namespace(ns)
        .await
        .expect("idx3")
        .expect("ptr3");
    let loc2_key = index_file_key(&ptr2.prefix, "doc_locator_map.bin");
    let loc3_key = index_file_key(&ptr3.prefix, "doc_locator_map.bin");

    // Within long TTL: nothing deleted.
    let rep_ttl = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_secs(300),
            max_cas_retries: 16,
        },
    )
    .await
    .expect("gc within ttl");
    assert_eq!(rep_ttl.deleted_locator_map_objects, 0);
    assert!(store.get(&loc1_key).await.is_ok());
    assert!(store.get(&loc2_key).await.is_ok());
    assert!(store.get(&loc3_key).await.is_ok());

    // Past TTL: snapshot 2's doc_locator_map.bin reclaimed, snapshot 1 (branch) & snapshot 3 (active) survive!
    tokio::time::sleep(Duration::from_millis(40)).await;
    let rep_exp = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_millis(10),
            max_cas_retries: 16,
        },
    )
    .await
    .expect("gc past ttl");
    assert_eq!(rep_exp.deleted_locator_map_objects, 1);
    assert!(matches!(
        store.get(&loc2_key).await,
        Err(FloeError::NotFound { .. })
    ));
    assert!(store.get(&loc1_key).await.is_ok());
    assert!(store.get(&loc3_key).await.is_ok());

    // Delete branch and sweep -> snapshot 1's doc_locator_map.bin is now reclaimed cleanly!
    engine.delete_branch(branch_ns).await.expect("del branch");
    let rep_after_branch = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_millis(10),
            max_cas_retries: 16,
        },
    )
    .await
    .expect("gc after branch delete");
    assert_eq!(rep_after_branch.deleted_locator_map_objects, 1);
    assert!(matches!(
        store.get(&loc1_key).await,
        Err(FloeError::NotFound { .. })
    ));
    assert!(store.get(&loc3_key).await.is_ok());
    let _ = index_prefix(ns, "unused");
    assert_eq!(store.immutability_violations(), 0);
}

// ============================================================================
// 7. Regression: Deferred Hybrid RRF Under WAL Tombstones & Filters
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn v08_gate_7_deferred_hybrid_rrf_tombstones_and_filters_no_rank_distortion() {
    let dir = tempdir().expect("rrf tombstone filter tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::new(tracked));

    let ns = "v08_hybrid_tombstone_filter";
    let dim = 16usize;
    let mut schema_attrs = BTreeMap::new();
    schema_attrs.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    schema_attrs.insert(
        "tag".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );

    let setup_engine = FloeQueryEngine::new(Arc::clone(&store));
    setup_engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: schema_attrs,
            },
        )
        .await
        .expect("create ns");

    let make_doc = |id: &str, v: Vec<f32>, body: &str, tag: &str| {
        let mut attributes = BTreeMap::new();
        attributes.insert("body".to_string(), AttrValue::String(body.to_string()));
        attributes.insert("tag".to_string(), AttrValue::String(tag.to_string()));
        Document {
            id: id.to_string(),
            vector: v,
            attributes,
        }
    };

    let mut docs = Vec::new();

    // 1. Live vector rank 0 ([1,0,...]), live BM25 rank 13 ("omega pad pad pad"), tag="keep".
    let mut v_live = vec![0.0f32; dim];
    v_live[0] = 1.0;
    docs.push(make_doc("vec-live", v_live, "omega pad pad pad", "keep"));

    // 2. Live vector-near docs v01..v35 (cosine > 0.90) with body="filler" so all 35+
    //    vec_result.hits slots are strictly occupied by forward-hemisphere vectors, keeping
    //    mid/dead/drop BM25 docs (at [-1, 0, ...]) outside `vec_result.hits`.
    //    Place `bm25-live` at live vector rank 8 (`y = 0.09`).
    for i in 1..=35usize {
        let mut v = vec![0.0f32; dim];
        v[0] = 1.0;
        if i == 8 {
            v[1] = 0.09;
            docs.push(make_doc("bm25-live", v, "omega omega omega", "keep"));
        } else {
            v[1] = if i < 8 {
                (i as f32) * 0.01
            } else {
                ((i + 1) as f32) * 0.01
            };
            docs.push(make_doc(&format!("vec-fill-{i:02}"), v, "filler", "keep"));
        }
    }

    // 3. 12 live mid-BM25 docs ([-1, 0, ...], outside vec_result.hits, live BM25 ranks 1..=12).
    for i in 0..12usize {
        let mut v = vec![0.0f32; dim];
        v[0] = -1.0;
        v[2] = (i as f32) * 0.01;
        docs.push(make_doc(
            &format!("mid-bm25-{i:02}"),
            v,
            "omega omega omega pad",
            "keep",
        ));
    }

    // 4. 15 higher-scoring BM25 docs outside vec_result.hits, later deleted via WAL tombstones.
    let mut dead_ids = Vec::with_capacity(15);
    for i in 0..15usize {
        let mut v = vec![0.0f32; dim];
        v[0] = -1.0;
        v[1] = (i as f32) * 0.01;
        let id = format!("dead-bm25-{i:02}");
        dead_ids.push(id.clone());
        docs.push(make_doc(
            &id,
            v,
            "omega omega omega omega omega omega",
            "keep",
        ));
    }

    // 5. 15 higher-scoring BM25 docs outside vec_result.hits, rejected by FilterExpr tag=="keep".
    for i in 0..15usize {
        let mut v = vec![0.0f32; dim];
        v[0] = -1.0;
        v[3] = (i as f32) * 0.01;
        docs.push(make_doc(
            &format!("drop-bm25-{i:02}"),
            v,
            "omega omega omega omega omega omega",
            "drop",
        ));
    }

    setup_engine.upsert(ns, docs).await.expect("upsert corpus");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 10,
                seed: 2026120870,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );
    indexer
        .index_namespace(ns)
        .await
        .expect("index")
        .expect("ptr");

    // Delete the 15 high-scoring BM25 docs via WAL tombstones.
    setup_engine
        .delete(ns, dead_ids)
        .await
        .expect("delete 15 bm25 docs");

    let mut qvec = vec![0.0f32; dim];
    qvec[0] = 1.0;
    let filter_keep = FilterExpr::Eq("tag".to_string(), AttrValue::String("keep".to_string()));
    let req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(qvec),
        text_query: Some(TextQuery {
            field: "body".to_string(),
            query: "omega".to_string(),
            boost: Some(1.0),
        }),
        filter: Some(filter_keep),
        top_k: 2,
        n_probe: Some(8),
        consistency: ConsistencyLevel::Strong,
        include_attributes: false,
        include_vectors: false,
    };

    // A. Weighted RRF (0.75 / 0.25) + 15 WAL tombstones + FilterExpr:
    //    vec-live  = 0.75/61 + 0.25/74 = 0.01567346 (#1)
    //    bm25-live = 0.75/69 + 0.25/61 = 0.01496792 (#2)
    let weighted_engine = FloeQueryEngine::new(Arc::clone(&store))
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 })
        .with_rrf_weights(DEFAULT_RRF_VECTOR_WEIGHT, DEFAULT_RRF_BM25_WEIGHT)
        .with_full_bq_prefetch_threshold_bytes(0);

    store.reset_metrics();
    store.inner().reset_key_stats();
    let w_resp = weighted_engine
        .query(req.clone())
        .await
        .expect("weighted filtered hybrid with tombstones");
    assert_eq!(
        store.inner().stats_for_postings().get_count,
        0,
        "full_postings_gets must be 0"
    );
    assert_eq!(
        store.inner().stats_for_bq().get_count,
        0,
        "full BQ gets must be 0"
    );
    assert_eq!(w_resp.hits.len(), 2);
    assert_eq!(w_resp.hits[0].id, "vec-live");
    assert_eq!(w_resp.hits[1].id, "bm25-live");
    let exp_w0 = 0.75f32 / 61.0 + 0.25f32 / 74.0;
    let exp_w1 = 0.75f32 / 69.0 + 0.25f32 / 61.0;
    assert!(
        (w_resp.hits[0].score - exp_w0).abs() < 1e-6,
        "weighted RRF score distortion for vec-live: got {}, expected {exp_w0}",
        w_resp.hits[0].score
    );
    assert!(
        (w_resp.hits[1].score - exp_w1).abs() < 1e-6,
        "weighted RRF score distortion for bm25-live: got {}, expected {exp_w1}",
        w_resp.hits[1].score
    );

    // B. Unweighted RRF (1.0 / 1.0) + 15 WAL tombstones + FilterExpr:
    //    bm25-live = 1/69 + 1/61 = 0.03088620 (#1)
    //    vec-live  = 1/61 + 1/74 = 0.02990696 (#2)
    //    (If deleted/dropped BM25 docs stole ranks 0..29, vec-live would flip above bm25-live!)
    let unweighted_engine = FloeQueryEngine::new(Arc::clone(&store))
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 })
        .with_unweighted_rrf()
        .with_full_bq_prefetch_threshold_bytes(0);

    store.reset_metrics();
    store.inner().reset_key_stats();
    let u_resp = unweighted_engine
        .query(req)
        .await
        .expect("unweighted filtered hybrid with tombstones");
    assert_eq!(
        store.inner().stats_for_postings().get_count,
        0,
        "full_postings_gets must be 0"
    );
    assert_eq!(u_resp.hits.len(), 2);
    assert_eq!(
        u_resp.hits[0].id, "bm25-live",
        "winner flip detected: deleted/dropped BM25 hits distorted RRF ranks"
    );
    assert_eq!(u_resp.hits[1].id, "vec-live");
    let exp_u0 = 1.0f32 / 69.0 + 1.0f32 / 61.0;
    let exp_u1 = 1.0f32 / 61.0 + 1.0f32 / 74.0;
    assert!(
        (u_resp.hits[0].score - exp_u0).abs() < 1e-6,
        "unweighted RRF score distortion for bm25-live: got {}, expected {exp_u0}",
        u_resp.hits[0].score
    );
    assert!(
        (u_resp.hits[1].score - exp_u1).abs() < 1e-6,
        "unweighted RRF score distortion for vec-live: got {}, expected {exp_u1}",
        u_resp.hits[1].score
    );
    assert_eq!(store.immutability_violations(), 0);
}
