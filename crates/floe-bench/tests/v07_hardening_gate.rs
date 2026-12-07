//! Independent Adversarial QA Gate Suite for Floe milestone `v0.7-production-hardening`.
//!
//! Enforces Gates A–E via black-box integration tests with strict quantitative assertions:
//! - Gate B: `.fvecs`/`.ivecs` codec & corruption safety + SIFT-1M real-world subset Recall@10
//!   (>= 0.90, < 5% postings, < 5% BQ, 0 full BQ gets) + Hard-Distribution non-triviality check.
//! - Gate C: 500,000-vector (128d, K=1024) Range-Read BQ byte budget (< 5% BQ, < 5% postings,
//!   0 full BQ/postings GETs, <= 3 cold RTTs / <= 2 cached-centroids RTTs), Warm NVMe p50 < 25ms,
//!   Hot RAM p50 < 5ms, AND legacy `v1` monolithic backward compatibility with Range-Read BQ.
//! - Gate D: 200,000-vector (128d, K=1024) SPFresh ClusterSharded write amplification (< 10% WA,
//!   0 global K-Means, splits & merges, clusters reused, post-update Recall@10 >= 0.90) +
//!   cross-branch shared-cluster GC chaos test under concurrent vector + BM25 + filter queries
//!   with 100% unreferenced dirty-cluster reclamation after deleting a branch.
//! - Gate E: Pluggable MCP embedders (`openai-compat` 768d with multi-batch & 429 retry,
//!   `ollama` 768d `/api/embed`, `hash` 128d), `SchemaMismatch` dimension protection, and real
//!   `index_directory` + `search_codebase` over Floe's own Rust source code.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use bytes::Bytes;
use floe_bench::datasets::{
    compute_exact_ground_truth, generate_hard_distribution, load_texmex_dataset, read_fvecs,
    read_ivecs, write_fvecs, write_ivecs,
};
use floe_bench::step1::{compute_recall_at_k, percentile_ms};
use floe_bench::step2::generate_clustered_docs_and_queries;
use floe_bench::step5::{measure_index_storage_sizes, KeyTrackingObjectStore};
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::codec::framing::{extract_centroids_cluster_keys, FORMAT_VERSION};
use floe_core::{
    index_file_key, index_prefix, AttrValue, AttributeSchema, AttributeType, ConsistencyLevel,
    DistanceMetric, DocId, Document, FilterExpr, FloeError, IndexMeta, IndexPointer, Manifest,
    NamespaceSchema, QueryRequest, TextQuery,
};
use floe_index_vec::{
    build_ivf_index_with_bq, build_sharded_ivf_index, CentroidsFile, IndexDocument, IvfBuildConfig,
    IvfIndexReader, SpfreshConfig, StorageLayout, DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_server::{
    embed_code_text, handle_jsonrpc_request, AppState, Embedder, HashEmbedder, OllamaConfig,
    OllamaEmbedder, OpenAiCompatConfig, OpenAiCompatEmbedder,
};
use floe_storage::{
    InMemoryObjectStore, InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore, ObjectStore,
};
use floe_wal::{gc_sweep, GcConfig, ManifestStore};
use futures::stream::{self, TryStreamExt};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tempfile::tempdir;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("floe-bench must live under <workspace>/crates/floe-bench")
        .to_path_buf()
}

fn sift1m_dir() -> PathBuf {
    workspace_root().join(".floe-data/datasets/sift1m")
}

#[allow(clippy::too_many_arguments)]
async fn publish_sharded_v2_index<S: ObjectStore>(
    store: &Arc<S>,
    ns: &str,
    index_id: &str,
    doc_ids: &[DocId],
    vectors: &[Vec<f32>],
    dim: usize,
    metric: DistanceMetric,
    cluster_count: u32,
    max_iters: usize,
    seed: u64,
) -> IndexPointer {
    let idx_docs: Vec<IndexDocument> = doc_ids
        .iter()
        .zip(vectors.iter())
        .map(|(id, v)| IndexDocument {
            doc_id: id.clone(),
            wal_seq: 1,
            vector: v.clone(),
            attributes: BTreeMap::new(),
        })
        .collect();

    let effective_k = (cluster_count as usize).min(idx_docs.len().max(1)) as u32;
    let ivf_cfg = IvfBuildConfig {
        cluster_count: Some(effective_k),
        max_iters,
        seed,
    };
    let prefix = index_prefix(ns, index_id);
    let ns_owned = ns.to_string();

    let built = tokio::task::spawn_blocking(move || {
        build_sharded_ivf_index(
            &ns_owned,
            &idx_docs,
            dim,
            metric,
            ivf_cfg,
            true,
            DEFAULT_ROTATION_SEED,
        )
    })
    .await
    .expect("join sharded build")
    .expect("build sharded v2 index");

    store
        .put_if_not_exists(
            &index_file_key(&prefix, "centroids.bin"),
            built.centroids_bytes,
        )
        .await
        .expect("put centroids.bin");

    let store_ref = Arc::clone(store);
    stream::iter(built.objects_to_upload.into_iter().map(Ok))
        .try_for_each_concurrent(64, |obj| {
            let s = Arc::clone(&store_ref);
            async move {
                s.put_if_not_exists(&obj.key, obj.bytes).await?;
                Ok::<(), FloeError>(())
            }
        })
        .await
        .expect("upload sharded cluster objects");

    let meta = IndexMeta {
        index_id: index_id.to_string(),
        schema_version: 2,
        indexed_wal_seq: 1,
        doc_count: built.doc_count,
        cluster_count: built.cluster_count,
        vector_dim: dim,
        metric,
        quantization: "rabitq_1bit".to_string(),
        storage_layout: Some(StorageLayout::ClusterSharded.as_str().to_string()),
        created_at_ms: 1_764_990_000_000,
    };
    store
        .put_if_not_exists(
            &index_file_key(&prefix, "index_meta.json"),
            Bytes::from(serde_json::to_vec(&meta).expect("serialize meta")),
        )
        .await
        .expect("put index_meta.json");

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
            metric,
            attributes: BTreeMap::new(),
        },
        active_index: Some(ptr.clone()),
        parent_branch: None,
        wal_files: Vec::new(),
        retained_indexes: Vec::new(),
        retained_wals: Vec::new(),
    };

    let engine = FloeQueryEngine::new(Arc::clone(store));
    engine
        .manifest_store()
        .create_if_absent(&manifest)
        .await
        .expect("create manifest");

    ptr
}

// ============================================================================
// GATE B: `.fvecs`/`.ivecs` Codec + Real SIFT-1M Subset + Hard Distribution
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_b_fvecs_ivecs_parser_and_real_or_hard_distribution_recall() {
    // 1. Verify `.fvecs` / `.ivecs` roundtrip AND strict corruption detection (-> CorruptData).
    let codec_dir = tempdir().expect("codec tempdir");
    let fvecs_path = codec_dir.path().join("sample.fvecs");
    let ivecs_path = codec_dir.path().join("sample.ivecs");

    let sample_vecs = vec![
        vec![1.0f32, -2.5, 3.25, 0.0],
        vec![-0.125, 4.5, 9.0, 1.5],
        vec![0.5, 0.5, 0.5, 0.5],
    ];
    write_fvecs(&fvecs_path, &sample_vecs).expect("write fvecs");
    let (dim, decoded_vecs) = read_fvecs(&fvecs_path, None).expect("read fvecs");
    assert_eq!(dim, 4);
    assert_eq!(decoded_vecs, sample_vecs);
    let (dim_lim, lim_vecs) = read_fvecs(&fvecs_path, Some(2)).expect("read fvecs limit=2");
    assert_eq!(dim_lim, 4);
    assert_eq!(lim_vecs.len(), 2);

    let sample_ids = vec![vec![0u32, 2, 1], vec![1, 0, 2], vec![2, 1, 0]];
    write_ivecs(&ivecs_path, &sample_ids).expect("write ivecs");
    let (k_len, decoded_ids) = read_ivecs(&ivecs_path, None).expect("read ivecs");
    assert_eq!(k_len, 3);
    assert_eq!(decoded_ids, sample_ids);

    // Truncated .fvecs -> CorruptData
    let raw_fvecs = fs::read(&fvecs_path).expect("read raw fvecs");
    for cut in [0usize, 2, 7, raw_fvecs.len() - 1] {
        let bad_path = codec_dir.path().join(format!("trunc_{cut}.fvecs"));
        fs::write(&bad_path, &raw_fvecs[..cut]).expect("write trunc fvecs");
        let err = read_fvecs(&bad_path, None).unwrap_err();
        assert!(
            matches!(err, FloeError::CorruptData { .. }),
            "truncated .fvecs ({cut}B) must return CorruptData, got {err:?}"
        );
    }

    // Bit-flipped dim header at record 1 in .fvecs -> CorruptData
    let mut bad_dim_fvecs = raw_fvecs.clone();
    bad_dim_fvecs[20] ^= 0x01; // record 1 starts at byte 20 (4 + 4*4)
    let bad_dim_path = codec_dir.path().join("bad_dim.fvecs");
    fs::write(&bad_dim_path, &bad_dim_fvecs).expect("write bad dim fvecs");
    assert!(matches!(
        read_fvecs(&bad_dim_path, None),
        Err(FloeError::CorruptData { .. })
    ));

    // Bit-flipped NaN float in .fvecs -> CorruptData
    let mut nan_fvecs = raw_fvecs.clone();
    nan_fvecs[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
    let nan_path = codec_dir.path().join("nan.fvecs");
    fs::write(&nan_path, &nan_fvecs).expect("write nan fvecs");
    assert!(matches!(
        read_fvecs(&nan_path, None),
        Err(FloeError::CorruptData { .. })
    ));

    // Truncated, inconsistent k, and negative ID in .ivecs -> CorruptData
    let raw_ivecs = fs::read(&ivecs_path).expect("read raw ivecs");
    let trunc_ivecs = codec_dir.path().join("trunc.ivecs");
    fs::write(&trunc_ivecs, &raw_ivecs[..raw_ivecs.len() - 3]).expect("write trunc ivecs");
    assert!(matches!(
        read_ivecs(&trunc_ivecs, None),
        Err(FloeError::CorruptData { .. })
    ));

    let mut bad_k_ivecs = raw_ivecs.clone();
    bad_k_ivecs[16] ^= 0x02; // record 1 starts at byte 16 (4 + 3*4)
    let bad_k_path = codec_dir.path().join("bad_k.ivecs");
    fs::write(&bad_k_path, &bad_k_ivecs).expect("write bad k ivecs");
    assert!(matches!(
        read_ivecs(&bad_k_path, None),
        Err(FloeError::CorruptData { .. })
    ));

    let mut neg_ivecs = raw_ivecs;
    neg_ivecs[4..8].copy_from_slice(&(-5i32).to_le_bytes());
    let neg_path = codec_dir.path().join("neg.ivecs");
    fs::write(&neg_path, &neg_ivecs).expect("write neg ivecs");
    assert!(matches!(
        read_ivecs(&neg_path, None),
        Err(FloeError::CorruptData { .. })
    ));

    // 2. Real SIFT-1M subset (50,000 vectors x 128d L2, 50 queries, K=512) if present on disk.
    let sift_root = sift1m_dir();
    let sift_base = sift_root.join("sift_base.fvecs");
    let sift_query = sift_root.join("sift_query.fvecs");
    let sift_gt = sift_root.join("sift_groundtruth.ivecs");

    if sift_base.is_file() && sift_query.is_file() {
        let ds = load_texmex_dataset(
            "sift50k_l2",
            &sift_base,
            &sift_query,
            sift_gt.is_file().then_some(sift_gt.as_path()),
            DistanceMetric::L2,
            Some(50_000),
            Some(50),
            10,
        )
        .expect("load 50k SIFT-1M subset");
        assert_eq!(ds.len(), 50_000);
        assert_eq!(ds.dim, 128);
        assert_eq!(ds.queries.len(), 50);

        let data_dir = tempdir().expect("sift data dir");
        let ns = "gate_b_sift50k";
        let ptr = {
            let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
            let store = Arc::new(InstrumentedObjectStore::new(fs_store));
            publish_sharded_v2_index(
                &store,
                ns,
                "01JEX9K2M4N6P8Q0R2S4T6GB01",
                &ds.doc_ids,
                &ds.base_vectors,
                ds.dim,
                DistanceMetric::L2,
                512,
                8,
                2026120611,
            )
            .await
        };

        let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
        let tracked = KeyTrackingObjectStore::new(fs_store);
        let store = Arc::new(InstrumentedObjectStore::new(tracked));
        let sizes = measure_index_storage_sizes(store.inner(), &ptr)
            .await
            .expect("measure sizes");
        let engine = FloeQueryEngine::new(Arc::clone(&store))
            .with_bq_oversample(12)
            .with_full_bq_prefetch_threshold_bytes(0);

        // n_probe=18 out of K=512 (~3.52% of clusters) stays strictly < 5% BQ & postings bytes
        // even under SIFT-1M's natural cluster-size skew while still achieving >= 0.90 Recall@10.
        let n_probe = 18usize;
        let mut recall_sum = 0.0f64;
        let mut bq_bytes_sum = 0u64;
        let mut pst_bytes_sum = 0u64;
        let mut bq_full_gets = 0u64;
        let mut pst_full_gets = 0u64;

        for (q_idx, qv) in ds.queries.iter().enumerate() {
            store.reset_metrics();
            store.inner().reset_key_stats();

            let resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: 10,
                    n_probe: Some(n_probe),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await
                .expect("sift50k query");

            let bq_io = store.inner().stats_for_bq();
            let pst_io = store.inner().stats_for_postings();
            bq_full_gets += bq_io.get_count;
            pst_full_gets += pst_io.get_count;
            bq_bytes_sum += bq_io.total_bytes();
            pst_bytes_sum += pst_io.total_bytes();

            let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
            recall_sum += compute_recall_at_k(&ds.ground_truth[q_idx], &ids, 10);
        }

        let recall = recall_sum / ds.queries.len() as f64;
        let avg_bq_pct =
            (bq_bytes_sum as f64 / ds.queries.len() as f64) / sizes.bq_total_bytes as f64;
        let avg_pst_pct =
            (pst_bytes_sum as f64 / ds.queries.len() as f64) / sizes.postings_total_bytes as f64;
        eprintln!(
            "[Gate B SIFT-50k] n_probe={n_probe} Recall@10={recall:.4} BQ={:.2}% Postings={:.2}% bq_gets={bq_full_gets} pst_gets={pst_full_gets}",
            avg_bq_pct * 100.0,
            avg_pst_pct * 100.0
        );

        assert_eq!(bq_full_gets, 0, "Gate B: 0 full-file BQ GETs allowed");
        assert_eq!(
            pst_full_gets, 0,
            "Gate B: 0 full-file postings GETs allowed"
        );
        assert!(
            recall >= 0.90,
            "Gate B: SIFT-1M 50k Recall@10 = {recall:.4} < 0.90 (n_probe={n_probe})"
        );
        assert!(
            avg_bq_pct < 0.05,
            "Gate B: SIFT-1M 50k BQ bytes read = {:.2}% >= 5%",
            avg_bq_pct * 100.0
        );
        assert!(
            avg_pst_pct < 0.05,
            "Gate B: SIFT-1M 50k postings bytes read = {:.2}% >= 5%",
            avg_pst_pct * 100.0
        );
        assert_eq!(store.immutability_violations(), 0);
    }

    // 3. Adversarial Hard-Distribution (16,000 x 128d Cosine):
    //    n_probe=4 MUST drop < 0.70 (proving non-triviality), while n_probe=64 MUST reach >= 0.90.
    let hard = generate_hard_distribution(16_000, 128, 30, 10, 2026120612);
    let hard_dir = tempdir().expect("hard tempdir");
    let hard_ns = "gate_b_hard16k";
    {
        let fs_store = LocalFsObjectStore::new(hard_dir.path()).expect("local fs");
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        publish_sharded_v2_index(
            &store,
            hard_ns,
            "01JEX9K2M4N6P8Q0R2S4T6GB02",
            &hard.doc_ids,
            &hard.base_vectors,
            hard.dim,
            DistanceMetric::Cosine,
            256,
            8,
            2026120612,
        )
        .await;
    }

    let fs_store = LocalFsObjectStore::new(hard_dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    // 128d heavy isotropic Gaussian noise has tighter cosine gaps than real SIFT/768d embeddings,
    // so give Stage-1 1-bit BQ sufficient candidate headroom while still enforcing n_probe=4 < 0.70.
    let engine = FloeQueryEngine::new(Arc::clone(&store))
        .with_bq_oversample(48)
        .with_full_bq_prefetch_threshold_bytes(0);

    let eval_recall = |n_probe: usize| {
        let eng = engine.clone();
        let queries = hard.queries.clone();
        let gt = hard.ground_truth.clone();
        async move {
            let mut sum = 0.0f64;
            for (q_idx, qv) in queries.iter().enumerate() {
                let resp = eng
                    .query(QueryRequest {
                        namespace: hard_ns.to_string(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: None,
                        top_k: 10,
                        n_probe: Some(n_probe),
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await
                    .expect("hard query");
                let ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                sum += compute_recall_at_k(&gt[q_idx], &ids, 10);
            }
            sum / queries.len() as f64
        }
    };

    let recall_low_probe = eval_recall(4).await;
    let recall_high_probe = eval_recall(64).await;
    eprintln!(
        "[Gate B Hard-16k] n_probe=4 Recall@10={recall_low_probe:.4} | n_probe=64 Recall@10={recall_high_probe:.4}"
    );

    assert!(
        recall_low_probe < 0.70,
        "Gate B: Hard-Distribution n_probe=4 Recall@10 = {recall_low_probe:.4} >= 0.70 (distribution too trivial!)"
    );
    assert!(
        recall_high_probe >= 0.90,
        "Gate B: Hard-Distribution n_probe=64 Recall@10 = {recall_high_probe:.4} < 0.90"
    );
    assert_eq!(store.immutability_violations(), 0);
}

// ============================================================================
// GATE C: 500k Range-Read BQ Byte Budget, Latency Tiers, & v1 Backward Compat
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_c_range_read_bq_byte_budget_and_latency_tiers() {
    // Part 1: 500,000-vector (128d, K=1024) v2 ClusterSharded namespace with 40ms synthetic RTT.
    let n_docs = 500_000usize;
    let dim = 128usize;
    let clusters = 1024u32;
    let num_queries = 15usize;
    let ns = "gate_c_500k";

    let (doc_ids, vectors, queries, metric) = {
        let sift_root = sift1m_dir();
        let sift_base = sift_root.join("sift_base.fvecs");
        let sift_query = sift_root.join("sift_query.fvecs");
        if sift_base.is_file() && sift_query.is_file() {
            let (b_dim, base_vecs) = read_fvecs(&sift_base, Some(n_docs)).expect("read sift 500k");
            let (_q_dim, q_vecs) =
                read_fvecs(&sift_query, Some(num_queries)).expect("read sift queries");
            assert_eq!(b_dim, dim);
            let ids: Vec<DocId> = (0..base_vecs.len())
                .map(|i| format!("vec-{i:07}"))
                .collect();
            (ids, base_vecs, q_vecs, DistanceMetric::L2)
        } else {
            let (docs, qs) =
                generate_clustered_docs_and_queries(n_docs, dim, 64, num_queries, 2026120621);
            let ids: Vec<DocId> = docs.iter().map(|d| d.id.clone()).collect();
            let vecs: Vec<Vec<f32>> = docs.into_iter().map(|d| d.vector).collect();
            (ids, vecs, qs, DistanceMetric::Cosine)
        }
    };

    let data_dir = tempdir().expect("gate c data dir");
    let nvme_dir = tempdir().expect("gate c nvme dir");

    let (ptr, postings_total_bytes, bq_total_bytes) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let ptr = publish_sharded_v2_index(
            &store,
            ns,
            "01JEX9K2M4N6P8Q0R2S4T6GC01",
            &doc_ids,
            &vectors,
            dim,
            metric,
            clusters,
            4,
            2026120621,
        )
        .await;
        let sizes = measure_index_storage_sizes(store.inner(), &ptr)
            .await
            .expect("measure 500k sizes");
        (ptr, sizes.postings_total_bytes, sizes.bq_total_bytes)
    };
    drop(doc_ids);
    drop(vectors);

    let fs_store = LocalFsObjectStore::new(data_dir.path()).expect("local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        tracked,
        LatencyProfile::new(Duration::from_millis(40), Duration::ZERO),
    ));
    let cache = Arc::new(
        TieredCacheObjectStore::new(
            Arc::clone(&store),
            TieredCacheConfig {
                ram_capacity_bytes: 512 * 1024 * 1024,
                nvme_capacity_bytes: 2 * 1024 * 1024 * 1024,
                nvme_dir: Some(nvme_dir.path().to_path_buf()),
                chunk_size: 512 * 1024,
            },
        )
        .expect("tiered cache"),
    );
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
        .with_bq_oversample(12)
        .with_full_bq_prefetch_threshold_bytes(0);

    let n_probe = 24usize;
    let centroids_key = index_file_key(&ptr.prefix, "centroids.bin");

    // Prime Eventual manifest cache once before cold Eventual tests.
    let _ = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(queries[0].clone()),
            text_query: None,
            filter: None,
            top_k: 10,
            n_probe: Some(n_probe),
            consistency: ConsistencyLevel::Eventual,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect("prime manifest cache");

    // 1A. Cold BQ query (Eventual with cached manifest, completely cold index cache):
    //     <= 3 RTTs, 0 full BQ GETs, 0 full postings GETs, < 5% BQ bytes, < 5% postings bytes.
    for qv in queries.iter().take(5) {
        cache.evict_all().await;
        store.reset_metrics();
        store.inner().reset_key_stats();

        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("cold eventual query");

        let bq_io = store.inner().stats_for_bq();
        let pst_io = store.inner().stats_for_postings();
        assert_eq!(resp.hits.len(), 10);
        assert_eq!(
            bq_io.get_count, 0,
            "Gate C: 0 full-file GETs on BQ objects allowed"
        );
        assert_eq!(
            pst_io.get_count, 0,
            "Gate C: 0 full-file GETs on postings objects allowed"
        );
        let bq_pct = bq_io.total_bytes() as f64 / bq_total_bytes as f64;
        let pst_pct = pst_io.total_bytes() as f64 / postings_total_bytes as f64;
        assert!(
            bq_pct < 0.05,
            "Gate C: BQ read {:.2}% >= 5% ({} / {})",
            bq_pct * 100.0,
            bq_io.total_bytes(),
            bq_total_bytes
        );
        assert!(
            pst_pct < 0.05,
            "Gate C: postings read {:.2}% >= 5% ({} / {})",
            pst_pct * 100.0,
            pst_io.total_bytes(),
            postings_total_bytes
        );
        assert!(
            resp.stats.obj_store_rtts <= 3,
            "Gate C: cold Eventual RTTs {} > 3",
            resp.stats.obj_store_rtts
        );
    }

    // 1B. Cold BQ query with cached manifest & warm centroids (Eventual -> <= 2 RTTs; Strong -> <= 3 RTTs).
    for &consistency in &[ConsistencyLevel::Eventual, ConsistencyLevel::Strong] {
        cache.evict_all().await;
        let _ = cache
            .get_immutable_full(&centroids_key)
            .await
            .expect("warm centroids");
        store.reset_metrics();
        store.inner().reset_key_stats();

        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(queries[1].clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(n_probe),
                consistency,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("warm-centroids cold query");

        let bq_io = store.inner().stats_for_bq();
        let pst_io = store.inner().stats_for_postings();
        assert_eq!(bq_io.get_count, 0);
        assert_eq!(pst_io.get_count, 0);
        assert!((bq_io.total_bytes() as f64 / bq_total_bytes as f64) < 0.05);
        assert!((pst_io.total_bytes() as f64 / postings_total_bytes as f64) < 0.05);
        let max_rtts = if consistency == ConsistencyLevel::Eventual {
            2
        } else {
            3
        };
        assert!(
            resp.stats.obj_store_rtts <= max_rtts,
            "Gate C ({consistency:?} warm centroids): RTTs {} > {max_rtts}",
            resp.stats.obj_store_rtts
        );
    }

    // 1C. Prime NVMe + RAM across all queries, then measure Warm NVMe tier (evict_ram, Eventual).
    for qv in &queries {
        let _ = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("prime nvme");
    }

    store.reset_metrics();
    let mut warm_lats = Vec::with_capacity(queries.len());
    for qv in &queries {
        cache.evict_ram().await;
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("warm nvme query");
        assert_eq!(resp.stats.obj_store_rtts, 0);
        warm_lats.push(resp.stats.elapsed_ms);
    }
    let warm_snap = store.snapshot();
    assert_eq!(
        warm_snap.get_count + warm_snap.get_range_count,
        0,
        "Gate C: Warm NVMe tier must issue 0 ObjectStore calls"
    );
    warm_lats.sort_by(f64::total_cmp);
    let warm_p50 = percentile_ms(&warm_lats, 0.50);
    assert!(
        warm_p50 < 25.0,
        "Gate C: Warm NVMe p50 = {warm_p50:.2}ms >= 25ms"
    );

    // 1D. Prime RAM across all queries, then measure Hot RAM tier (Eventual).
    for qv in &queries {
        let _ = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("prime ram");
    }

    store.reset_metrics();
    let mut hot_lats = Vec::with_capacity(queries.len());
    for qv in &queries {
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(n_probe),
                consistency: ConsistencyLevel::Eventual,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("hot ram query");
        assert_eq!(resp.stats.obj_store_rtts, 0);
        hot_lats.push(resp.stats.elapsed_ms);
    }
    let hot_snap = store.snapshot();
    assert_eq!(
        hot_snap.get_count + hot_snap.get_range_count,
        0,
        "Gate C: Hot RAM tier must issue 0 ObjectStore calls"
    );
    hot_lats.sort_by(f64::total_cmp);
    let hot_p50 = percentile_ms(&hot_lats, 0.50);
    eprintln!("[Gate C 500k] Warm NVMe p50={warm_p50:.2}ms | Hot RAM p50={hot_p50:.2}ms");
    assert!(hot_p50 < 5.0, "Gate C: Hot RAM p50 = {hot_p50:.2}ms >= 5ms");
    assert_eq!(store.immutability_violations(), 0);

    // Part 2: Legacy v1 monolithic backward compatibility with Range-Read BQ (`threshold = 0`).
    let (v1_docs, v1_queries) = generate_clustered_docs_and_queries(2_000, 64, 32, 20, 2026120622);
    let v1_idx_docs: Vec<IndexDocument> = v1_docs
        .iter()
        .map(|d| IndexDocument {
            doc_id: d.id.clone(),
            wal_seq: 1,
            vector: d.vector.clone(),
            attributes: d.attributes.clone(),
        })
        .collect();
    let built_mono = build_ivf_index_with_bq(
        &v1_idx_docs,
        64,
        DistanceMetric::Cosine,
        IvfBuildConfig {
            cluster_count: Some(32),
            max_iters: 12,
            seed: 2026120622,
        },
        true,
        DEFAULT_ROTATION_SEED,
    )
    .expect("build monolithic index");

    // Explicitly encode centroids.bin in legacy format_version = 1 (28B header, 40B dir entries).
    let v1_centroids_bytes = Bytes::from(
        built_mono
            .centroids
            .encode_v1()
            .expect("encode v1 centroids"),
    );
    let decoded_v1 =
        CentroidsFile::decode("centroids.bin", &v1_centroids_bytes).expect("decode v1 centroids");
    assert_eq!(decoded_v1.format_version, FORMAT_VERSION);
    assert_eq!(decoded_v1.storage_layout, StorageLayout::Monolithic);
    assert!(
        extract_centroids_cluster_keys("centroids.bin", &v1_centroids_bytes)
            .expect("extract v1 keys")
            .is_empty()
    );

    let v1_tracked = KeyTrackingObjectStore::new(InMemoryObjectStore::new());
    let v1_store = Arc::new(InstrumentedObjectStore::new(v1_tracked));
    let v1_prefix = "namespaces/legacy_v1/indexes/01JEX9K2M4N6P8Q0R2S4T6V100";
    v1_store
        .put_if_not_exists(
            &index_file_key(v1_prefix, "centroids.bin"),
            v1_centroids_bytes,
        )
        .await
        .expect("put v1 centroids");
    v1_store
        .put_if_not_exists(
            &index_file_key(v1_prefix, "postings.bin"),
            built_mono.postings_bytes,
        )
        .await
        .expect("put v1 postings");
    v1_store
        .put_if_not_exists(
            &index_file_key(v1_prefix, "bq_codes.bin"),
            built_mono.bq_bytes.expect("bq bytes"),
        )
        .await
        .expect("put v1 bq_codes");

    let v1_ptr = IndexPointer {
        index_id: "01JEX9K2M4N6P8Q0R2S4T6V100".to_string(),
        prefix: v1_prefix.to_string(),
        indexed_wal_seq: 1,
        doc_count: built_mono.doc_count,
        cluster_count: built_mono.cluster_count,
    };

    // Default IvfIndexReader has full_bq_prefetch_threshold_bytes == 0 -> Range-Read BQ on v1!
    let v1_reader = IvfIndexReader::new(Arc::clone(&v1_store)).with_bq_oversample(12);
    let v1_ids: Vec<DocId> = v1_docs.iter().map(|d| d.id.clone()).collect();
    let v1_vecs: Vec<Vec<f32>> = v1_docs.iter().map(|d| d.vector.clone()).collect();
    let v1_gt =
        compute_exact_ground_truth(&v1_ids, &v1_vecs, &v1_queries, DistanceMetric::Cosine, 10);

    let mut v1_recall_sum = 0.0f64;
    for (q_idx, qv) in v1_queries.iter().enumerate() {
        v1_store.reset_metrics();
        v1_store.inner().reset_key_stats();

        let res = v1_reader
            .search_vector_with_stats(&v1_ptr, qv, 10, 8, None)
            .await
            .expect("v1 range-read bq query");

        let bq_io = v1_store.inner().stats_for_bq();
        let pst_io = v1_store.inner().stats_for_postings();
        assert_eq!(
            bq_io.get_count, 0,
            "Gate C v1 compat: Range-Read BQ must issue 0 full-file GETs on v1 bq_codes.bin"
        );
        assert!(
            bq_io.get_range_count >= 2,
            "Gate C v1 compat: expected header [0..40] + cluster BQ range reads"
        );
        assert_eq!(pst_io.get_count, 0);
        assert!(res.obj_store_rtts <= 3);

        let got_ids: Vec<DocId> = res.hits.into_iter().map(|h| h.doc_id).collect();
        v1_recall_sum += compute_recall_at_k(&v1_gt[q_idx], &got_ids, 10);
    }
    let v1_recall = v1_recall_sum / v1_queries.len() as f64;
    eprintln!("[Gate C v1 Compat] Recall@10={v1_recall:.4}");
    assert!(
        v1_recall >= 0.90,
        "Gate C v1 compat Recall@10 = {v1_recall:.4} < 0.90"
    );
    assert_eq!(v1_store.immutability_violations(), 0);
}

// ============================================================================
// GATE D: SPFresh Write Amplification (200k) & Cross-Branch Shared-Cluster GC
// ============================================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_d_spfresh_write_amplification_and_shared_cluster_gc_chaos() {
    // Part 1: SPFresh Write Amplification on 200,000 vectors (128d, K=1024), 1.5% updates over 2 rounds.
    let n_init = 200_000usize;
    let dim = 128usize;
    let init_k = 1024u32;
    let seed = 2026120631u64;

    let (init_ids, init_vecs, eval_queries, metric) = {
        let sift_root = sift1m_dir();
        let sift_base = sift_root.join("sift_base.fvecs");
        let sift_query = sift_root.join("sift_query.fvecs");
        if sift_base.is_file() && sift_query.is_file() {
            let (b_dim, base_vecs) = read_fvecs(&sift_base, Some(n_init)).expect("read sift 200k");
            let (_q_dim, q_vecs) = read_fvecs(&sift_query, Some(25)).expect("read sift queries");
            assert_eq!(b_dim, dim);
            let ids: Vec<DocId> = (0..base_vecs.len())
                .map(|i| format!("vec-{i:07}"))
                .collect();
            (ids, base_vecs, q_vecs, DistanceMetric::L2)
        } else {
            // Match mode count to `init_k` (1024) so K-Means does not over-fragment
            // a tiny number of modes into heavily overlapping sub-clusters when SIFT-1M is absent.
            let (docs, qs) =
                generate_clustered_docs_and_queries(n_init, dim, init_k as usize, 25, seed);
            let ids: Vec<DocId> = docs.iter().map(|d| d.id.clone()).collect();
            let vecs: Vec<Vec<f32>> = docs.into_iter().map(|d| d.vector).collect();
            (ids, vecs, qs, DistanceMetric::Cosine)
        }
    };

    let wa_dir = tempdir().expect("wa tempdir");
    let wa_ns = "gate_d_spfresh_200k";
    let fs_store = LocalFsObjectStore::new(wa_dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));

    let init_ptr = publish_sharded_v2_index(
        &store,
        wa_ns,
        "01JEX9K2M4N6P8Q0R2S4T6GD01",
        &init_ids,
        &init_vecs,
        dim,
        metric,
        init_k,
        5,
        seed,
    )
    .await;

    let init_sizes = measure_index_storage_sizes(store.inner(), &init_ptr)
        .await
        .expect("measure 200k sizes");
    let total_index_bytes =
        init_sizes.centroids_bytes + init_sizes.postings_total_bytes + init_sizes.bq_total_bytes;

    // Inspect initial centroids.bin to pick ~1% hot clusters (splits) & ~0.5% cold clusters (merges).
    let cen_bytes = store
        .inner()
        .get(&index_file_key(&init_ptr.prefix, "centroids.bin"))
        .await
        .expect("get centroids")
        .bytes;
    let cen = CentroidsFile::decode("centroids.bin", &cen_bytes).expect("decode centroids");
    let mut size_order: Vec<(usize, u32)> = cen
        .directory
        .iter()
        .enumerate()
        .map(|(idx, e)| (idx, e.doc_count))
        .collect();
    size_order.sort_by_key(|&(_, dc)| dc);

    let max_initial_size = size_order.last().map(|&(_, dc)| dc as usize).unwrap_or(250);
    let min_nonzero_size = size_order
        .iter()
        .find(|&&(_, dc)| dc >= 16)
        .map(|&(_, dc)| dc as usize)
        .unwrap_or(32);

    // 1.5% incremental ops = 3,000 ops (2,400 localized upserts + 600 localized deletes) across
    // 2 rounds: Round 1 concentrates 1,200 upserts into the top 2 clusters (`hot_clusters[0..2]`,
    // +600/cluster), Round 2 concentrates 1,200 upserts into the next 2 clusters (`hot_clusters[2..4]`,
    // +600/cluster), guaranteeing localized splits above `s_max` in both rounds while >98% of
    // clusters stay untouched!
    let total_upserts = 2_400usize;
    let target_deletes = 600usize;
    let hot_clusters: Vec<usize> = size_order
        .iter()
        .rev()
        .take(4)
        .map(|&(idx, _)| idx)
        .collect();
    let cold_clusters: Vec<usize> = size_order
        .iter()
        .filter(|&&(idx, dc)| dc >= 16 && !hot_clusters.contains(&idx))
        .take(6)
        .map(|&(idx, _)| idx)
        .collect();

    let s_max = max_initial_size + 40;
    let s_min = (min_nonzero_size / 2).clamp(4, 32);

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xD00D_1234);
    let mut new_docs = Vec::with_capacity(total_upserts);
    let spread = if metric == DistanceMetric::L2 {
        1.5f32
    } else {
        0.02f32
    };
    let half_upserts = total_upserts / 2;
    for i in 0..total_upserts {
        let round_slice = if i < half_upserts {
            &hot_clusters[..2]
        } else {
            &hot_clusters[2..]
        };
        let cidx = round_slice[i % round_slice.len()];
        let centroid = cen.centroid(cidx).expect("hot centroid");
        let mut v: Vec<f32> = centroid
            .iter()
            .map(|&x| x + rng.random_range(-spread..spread))
            .collect();
        if metric == DistanceMetric::Cosine {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut v {
                    *x /= norm;
                }
            }
        }
        new_docs.push(Document {
            id: format!("spfresh-inc-{i:06}"),
            vector: v,
            attributes: BTreeMap::new(),
        });
    }

    // Collect doc IDs from the 6 cold clusters so deleting them forces localized merges.
    let mut del_ids: Vec<DocId> = Vec::new();
    for &cidx in &cold_clusters {
        let entry = &cen.directory[cidx];
        let pst_key = cen
            .postings_key(entry, &init_ptr.prefix)
            .expect("cold pst key");
        let blk_bytes = store
            .inner()
            .get_range(
                &pst_key,
                entry.postings_offset..entry.postings_offset + entry.postings_len,
            )
            .await
            .expect("read cold cluster");
        let blk = floe_index_vec::ClusterBlock::decode(
            &pst_key,
            &blk_bytes,
            Some(entry.cluster_id),
            None,
        )
        .expect("decode cold cluster");
        let keep = (s_min / 3).max(1);
        for doc_id in blk
            .doc_ids
            .iter()
            .take(blk.doc_count().saturating_sub(keep))
        {
            if del_ids.len() >= target_deletes {
                break;
            }
            del_ids.push(doc_id.clone());
        }
    }

    let engine = FloeQueryEngine::new(Arc::clone(&store));
    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(init_k),
                max_iters: 5,
                seed,
            },
            spfresh: SpfreshConfig {
                s_max,
                s_min,
                tombstone_ratio_threshold: 0.25,
                seed: seed ^ 0x50F2,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );
    indexer.reset_telemetry();

    let rounds = 2usize;
    let u_per_round = new_docs.len().div_ceil(rounds);
    let d_per_round = del_ids.len().div_ceil(rounds);
    let mut bytes_written_incremental = 0u64;
    let mut final_ptr = init_ptr;

    for r in 0..rounds {
        let us = r * u_per_round;
        let ue = (us + u_per_round).min(new_docs.len());
        if us < ue {
            engine
                .upsert(wa_ns, new_docs[us..ue].to_vec())
                .await
                .expect("incremental upsert");
        }
        let ds = r * d_per_round;
        let de = (ds + d_per_round).min(del_ids.len());
        if ds < de {
            engine
                .delete(wa_ns, del_ids[ds..de].to_vec())
                .await
                .expect("incremental delete");
        }

        store.reset_metrics();
        final_ptr = indexer
            .index_namespace(wa_ns)
            .await
            .expect("incremental index")
            .expect("new snapshot");
        bytes_written_incremental += store.snapshot().bytes_written;
    }

    let telem = indexer.telemetry_snapshot();
    let wa_ratio = bytes_written_incremental as f64 / total_index_bytes as f64;
    eprintln!(
        "[Gate D SPFresh 200k] WA={:.2}% (written={bytes_written_incremental} / index={total_index_bytes}) kmeans={} splits={} merges={} reused={} rewritten={}",
        wa_ratio * 100.0,
        telem.global_kmeans_runs,
        telem.splits_triggered,
        telem.merges_triggered,
        telem.clusters_reused,
        telem.clusters_rewritten
    );
    assert_eq!(
        telem.global_kmeans_runs, 0,
        "Gate D: global_kmeans_runs must be 0 during incremental SPFresh updates"
    );
    assert!(
        telem.splits_triggered >= 1,
        "Gate D: expected splits_triggered >= 1, got {}",
        telem.splits_triggered
    );
    assert!(
        telem.merges_triggered >= 1,
        "Gate D: expected merges_triggered >= 1, got {}",
        telem.merges_triggered
    );
    assert!(
        telem.clusters_reused > 0,
        "Gate D: expected clean clusters reused > 0"
    );
    assert!(
        wa_ratio < 0.10,
        "Gate D: cumulative write amplification {:.2}% >= 10% (written={} / index={})",
        wa_ratio * 100.0,
        bytes_written_incremental,
        total_index_bytes
    );
    assert_eq!(
        final_ptr.doc_count as usize,
        n_init + new_docs.len() - del_ids.len()
    );

    // Build exact post-update ground truth and assert Recall@10 >= 0.90.
    let mut oracle: HashMap<DocId, Vec<f32>> =
        init_ids.into_iter().zip(init_vecs.into_iter()).collect();
    for d in &new_docs {
        oracle.insert(d.id.clone(), d.vector.clone());
    }
    for id in &del_ids {
        oracle.remove(id);
    }
    let post_ids: Vec<DocId> = oracle.keys().cloned().collect();
    let post_vecs: Vec<Vec<f32>> = post_ids.iter().map(|id| oracle[id].clone()).collect();
    let post_gt = compute_exact_ground_truth(&post_ids, &post_vecs, &eval_queries, metric, 10);
    drop(oracle);
    drop(post_ids);
    drop(post_vecs);

    let mut post_recall_sum = 0.0f64;
    for (q_idx, qv) in eval_queries.iter().enumerate() {
        let resp = engine
            .query(QueryRequest {
                namespace: wa_ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: None,
                top_k: 10,
                n_probe: Some(48),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("post-spfresh query");
        let got: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
        post_recall_sum += compute_recall_at_k(&post_gt[q_idx], &got, 10);
    }
    let post_recall = post_recall_sum / eval_queries.len() as f64;
    eprintln!("[Gate D SPFresh 200k] post-update Recall@10={post_recall:.4}");
    assert!(
        post_recall >= 0.90,
        "Gate D: post-update SPFresh Recall@10 = {post_recall:.4} < 0.90"
    );
    assert_eq!(store.immutability_violations(), 0);

    // Part 2: Cross-Branch Shared-Cluster GC Chaos Test (vector + BM25 + filter).
    let gc_dir = tempdir().expect("gc chaos tempdir");
    let gc_fs = LocalFsObjectStore::new(gc_dir.path()).expect("local fs");
    let gc_store = Arc::new(InstrumentedObjectStore::new(gc_fs));
    let gc_engine = Arc::new(FloeQueryEngine::new(Arc::clone(&gc_store)));

    let parent = "gate_d_parent";
    let child_a = "gate_d_child_a";
    let child_b = "gate_d_child_b";
    let gc_dim = 64usize;

    let mut attr_schema = BTreeMap::new();
    attr_schema.insert(
        "tenant".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attr_schema.insert(
        "score_i64".to_string(),
        AttributeSchema {
            attr_type: AttributeType::I64,
            filterable: true,
            fts: false,
        },
    );
    attr_schema.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    gc_engine
        .create_namespace(
            parent,
            NamespaceSchema {
                vector_dim: gc_dim,
                metric: DistanceMetric::Cosine,
                attributes: attr_schema,
            },
        )
        .await
        .expect("create parent ns");

    let (mut gc_docs, gc_queries) =
        generate_clustered_docs_and_queries(2_000, gc_dim, 32, 6, 2026120632);
    let words = ["aurora", "nebula", "quasar", "pulsar", "zenith", "horizon"];
    for (i, d) in gc_docs.iter_mut().enumerate() {
        let tenant = format!("t{}", i % 4);
        let w0 = words[i % words.len()];
        let w1 = words[(i * 5 + 1) % words.len()];
        d.attributes
            .insert("tenant".to_string(), AttrValue::String(tenant));
        d.attributes
            .insert("score_i64".to_string(), AttrValue::Int((i % 100) as i64));
        d.attributes.insert(
            "body".to_string(),
            AttrValue::String(format!("doc {i} {w0} {w1} shared_corpus")),
        );
    }
    gc_engine
        .upsert(parent, gc_docs)
        .await
        .expect("upsert parent");

    let gc_indexer = BackgroundIndexer::new(
        Arc::clone(&gc_store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(32),
                max_iters: 8,
                seed: 2026120632,
            },
            spfresh: SpfreshConfig {
                s_max: 90,
                s_min: 12,
                tombstone_ratio_threshold: 0.25,
                seed: 2026120632,
            },
            enable_bq: true,
            storage_layout: StorageLayout::ClusterSharded,
            ..Default::default()
        },
    );

    let ptr0 = gc_indexer
        .index_namespace(parent)
        .await
        .expect("index parent 0")
        .expect("ptr0");

    // Branch parent -> child_a (pins ptr0).
    gc_engine
        .branch(parent, child_a)
        .await
        .expect("branch child_a");

    // SPFresh incremental update #1 on parent (mutates cluster 0, shares clean clusters with child_a).
    let cen0_bytes = gc_store
        .inner()
        .get(&index_file_key(&ptr0.prefix, "centroids.bin"))
        .await
        .expect("get cen0")
        .bytes;
    let cen0 = CentroidsFile::decode("centroids.bin", &cen0_bytes).expect("decode cen0");
    let c0_vec = cen0.centroid(0).expect("c0").to_vec();

    let make_delta_batch = |tag: &str, count: usize, salt: usize| -> Vec<Document> {
        (0..count)
            .map(|i| {
                let mut v = c0_vec.clone();
                v[(i + salt) % gc_dim] += 0.002 * ((i % 5) as f32);
                let mut attributes = BTreeMap::new();
                attributes.insert(
                    "tenant".to_string(),
                    AttrValue::String(format!("t{}", i % 4)),
                );
                attributes.insert(
                    "score_i64".to_string(),
                    AttrValue::Int(((i + salt) % 100) as i64),
                );
                attributes.insert(
                    "body".to_string(),
                    AttrValue::String(format!("{tag} aurora quasar item {i}")),
                );
                Document {
                    id: format!("{tag}-{i:04}"),
                    vector: v,
                    attributes,
                }
            })
            .collect()
    };

    gc_engine
        .upsert(parent, make_delta_batch("round1", 70, 1))
        .await
        .expect("upsert round1");
    let _ptr1 = gc_indexer
        .index_namespace(parent)
        .await
        .expect("index parent 1")
        .expect("ptr1");

    // Branch parent -> child_b (pins ptr1).
    gc_engine
        .branch(parent, child_b)
        .await
        .expect("branch child_b");

    // SPFresh incremental update #2 on parent (produces ptr2; ptr1 still pinned by child_b).
    gc_engine
        .upsert(parent, make_delta_batch("round2", 70, 3))
        .await
        .expect("upsert round2");
    let _ptr2 = gc_indexer
        .index_namespace(parent)
        .await
        .expect("index parent 2")
        .expect("ptr2");

    // Helper running vector + BM25 + filtered vector queries on a branch and returning IDs.
    let run_branch_suite =
        |eng: Arc<FloeQueryEngine<InstrumentedObjectStore<LocalFsObjectStore>>>,
         ns: String,
         qv: Vec<f32>| async move {
            let vec_resp = eng
                .query(QueryRequest {
                    namespace: ns.clone(),
                    vector: Some(qv.clone()),
                    text_query: None,
                    filter: None,
                    top_k: 10,
                    n_probe: Some(8),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await?;
            let bm25_resp = eng
                .query(QueryRequest {
                    namespace: ns.clone(),
                    vector: None,
                    text_query: Some(TextQuery {
                        field: "body".to_string(),
                        query: "aurora quasar".to_string(),
                        boost: None,
                    }),
                    filter: None,
                    top_k: 10,
                    n_probe: None,
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: true,
                    include_vectors: false,
                })
                .await?;
            let flt_resp = eng
                .query(QueryRequest {
                    namespace: ns,
                    vector: Some(qv),
                    text_query: None,
                    filter: Some(FilterExpr::And(vec![
                        FilterExpr::Eq("tenant".to_string(), AttrValue::String("t1".to_string())),
                        FilterExpr::Gte("score_i64".to_string(), AttrValue::Int(20)),
                    ])),
                    top_k: 10,
                    n_probe: Some(8),
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: true,
                    include_vectors: false,
                })
                .await?;

            Ok::<(Vec<DocId>, Vec<DocId>, Vec<DocId>), FloeError>((
                vec_resp.hits.into_iter().map(|h| h.id).collect(),
                bm25_resp.hits.into_iter().map(|h| h.id).collect(),
                flt_resp.hits.into_iter().map(|h| h.id).collect(),
            ))
        };

    // Record exact baselines before GC on all 3 branches.
    let mut baselines = HashMap::new();
    for ns in [parent, child_a, child_b] {
        let res = run_branch_suite(
            Arc::clone(&gc_engine),
            ns.to_string(),
            gc_queries[0].clone(),
        )
        .await
        .expect("baseline suite");
        assert!(!res.0.is_empty());
        assert!(!res.1.is_empty());
        assert!(!res.2.is_empty());
        baselines.insert(ns, res);
    }

    let ttl = Duration::from_millis(50);
    tokio::time::sleep(Duration::from_millis(90)).await;

    // Concurrent vector + BM25 + filter queries across all 3 branches WHILE gc_sweep runs!
    let stop = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicU64::new(0));
    let errors = Arc::new(AtomicU64::new(0));
    let mut readers = Vec::new();
    for branch_ns in [parent, child_a, child_b] {
        let eng = Arc::clone(&gc_engine);
        let stp = Arc::clone(&stop);
        let done = Arc::clone(&completed);
        let errs = Arc::clone(&errors);
        let qs = gc_queries.clone();
        let ns_owned = branch_ns.to_string();
        readers.push(tokio::spawn(async move {
            let mut idx = 0usize;
            while !stp.load(Ordering::Relaxed) {
                let qv = qs[idx % qs.len()].clone();
                idx += 1;
                match run_branch_suite(Arc::clone(&eng), ns_owned.clone(), qv).await {
                    Ok((v, b, f)) if !v.is_empty() && !b.is_empty() && !f.is_empty() => {
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    let _gc_r1 = gc_sweep(
        &gc_store,
        GcConfig {
            retention_ttl: ttl,
            max_cas_retries: 32,
        },
    )
    .await
    .expect("gc sweep 1");
    tokio::time::sleep(Duration::from_millis(25)).await;
    let _gc_r2 = gc_sweep(
        &gc_store,
        GcConfig {
            retention_ttl: ttl,
            max_cas_retries: 32,
        },
    )
    .await
    .expect("gc sweep 2");

    stop.store(true, Ordering::Relaxed);
    for h in readers {
        h.await.expect("join reader");
    }

    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "Gate D: concurrent GC chaos must produce 0 query errors across all 3 branches"
    );
    assert!(completed.load(Ordering::Relaxed) > 0);

    for ns in [parent, child_a, child_b] {
        let post = run_branch_suite(
            Arc::clone(&gc_engine),
            ns.to_string(),
            gc_queries[0].clone(),
        )
        .await
        .expect("post-gc1 suite");
        assert_eq!(
            post, baselines[ns],
            "Gate D: branch {ns} results changed after GC sweep"
        );
    }

    // Now delete child_b and run gc_sweep past retention_ttl -> 100% of truly unreferenced
    // superseded dirty clusters (pinned only by child_b's ptr1) MUST be reclaimed!
    gc_engine
        .delete_branch(child_b)
        .await
        .expect("delete child_b");
    tokio::time::sleep(Duration::from_millis(90)).await;

    let gc_after_del = gc_sweep(
        &gc_store,
        GcConfig {
            retention_ttl: ttl,
            max_cas_retries: 32,
        },
    )
    .await
    .expect("gc sweep after deleting child_b");
    assert!(
        gc_after_del.deleted_cluster_objects > 0,
        "Gate D: deleting child_b must allow GC to reclaim superseded dirty cluster objects, got {:?}",
        gc_after_del
    );

    // Verify 100% reclamation: remaining cluster objects on disk MUST equal the exact set
    // referenced by live manifests (parent + child_a).
    let mut expected_live_clusters = HashSet::new();
    for live_ns in [parent, child_a] {
        let m = gc_engine
            .namespace_stats(live_ns)
            .await
            .expect("live manifest");
        if let Some(ref active) = m.active_index {
            let cen_k = index_file_key(&active.prefix, "centroids.bin");
            let cen_b = gc_store.inner().get(&cen_k).await.expect("live cen").bytes;
            for ck in extract_centroids_cluster_keys(&cen_k, &cen_b).expect("extract keys") {
                expected_live_clusters.insert(ck);
            }
        }
        for ret in &m.retained_indexes {
            let cen_k = index_file_key(&ret.prefix, "centroids.bin");
            let cen_b = gc_store.inner().get(&cen_k).await.expect("ret cen").bytes;
            for ck in extract_centroids_cluster_keys(&cen_k, &cen_b).expect("extract keys") {
                expected_live_clusters.insert(ck);
            }
        }
    }

    let remaining_cluster_objects: HashSet<String> = gc_store
        .inner()
        .list_prefix("namespaces/")
        .await
        .expect("list all keys")
        .into_iter()
        .filter(|k| k.contains("/clusters/") && (k.ends_with(".pst") || k.ends_with(".bq")))
        .collect();
    assert_eq!(
        remaining_cluster_objects, expected_live_clusters,
        "Gate D: 100% of unreferenced superseded dirty cluster objects must be reclaimed (0 leaked, 0 missing)"
    );

    // Verify parent and child_a remain 100% queryable with exact baseline results!
    for live_ns in [parent, child_a] {
        let post = run_branch_suite(
            Arc::clone(&gc_engine),
            live_ns.to_string(),
            gc_queries[0].clone(),
        )
        .await
        .expect("post-delete live query");
        assert_eq!(
            post, baselines[live_ns],
            "Gate D: live branch {live_ns} corrupted after deleting child_b + GC"
        );
    }
    assert_eq!(gc_store.immutability_violations(), 0);
}

// ============================================================================
// GATE E: Pluggable MCP Embedders (openai-compat, ollama, hash) & Real Search
// ============================================================================

#[derive(Clone)]
struct MockOpenAiState {
    dim: usize,
    fail_429_remaining: Arc<AtomicUsize>,
    total_requests: Arc<AtomicUsize>,
    successful_batches: Arc<AtomicUsize>,
    expected_auth: Option<String>,
}

#[derive(Deserialize)]
struct MockOpenAiReq {
    #[allow(dead_code)]
    model: String,
    input: Vec<String>,
    #[allow(dead_code)]
    dimensions: Option<usize>,
}

#[derive(Serialize)]
struct MockOpenAiResp {
    data: Vec<MockOpenAiItem>,
}

#[derive(Serialize)]
struct MockOpenAiItem {
    index: usize,
    embedding: Vec<f32>,
}

async fn mock_openai_embeddings(
    State(st): State<MockOpenAiState>,
    headers: HeaderMap,
    Json(req): Json<MockOpenAiReq>,
) -> impl IntoResponse {
    st.total_requests.fetch_add(1, Ordering::SeqCst);

    if let Some(ref expected) = st.expected_auth {
        let got = headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        if got != Some(expected.as_str()) {
            return (
                StatusCode::UNAUTHORIZED,
                [(axum::http::header::RETRY_AFTER, "0")],
                Json(json!({ "error": "unauthorized" })),
            );
        }
    }

    // Atomically decrement fail_429_remaining while > 0 to deterministically trigger 429 retries.
    let prev = st
        .fail_429_remaining
        .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| {
            if v > 0 {
                Some(v - 1)
            } else {
                None
            }
        });
    if prev.is_ok() {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            [(axum::http::header::RETRY_AFTER, "0")],
            Json(json!({ "error": "rate limited" })),
        );
    }

    st.successful_batches.fetch_add(1, Ordering::SeqCst);

    // Return embeddings in reverse index order to verify response index reordering.
    let mut data: Vec<MockOpenAiItem> = req
        .input
        .iter()
        .enumerate()
        .map(|(index, text)| MockOpenAiItem {
            index,
            embedding: embed_code_text(text, st.dim),
        })
        .collect();
    data.reverse();

    (
        StatusCode::OK,
        [(axum::http::header::RETRY_AFTER, "0")],
        Json(serde_json::to_value(MockOpenAiResp { data }).expect("serialize openai resp")),
    )
}

#[derive(Clone)]
struct MockOllamaState {
    dim: usize,
    requests: Arc<AtomicUsize>,
}

#[derive(Deserialize)]
struct MockOllamaReq {
    #[allow(dead_code)]
    model: String,
    input: Vec<String>,
}

#[derive(Serialize)]
struct MockOllamaResp {
    embeddings: Vec<Vec<f32>>,
}

async fn mock_ollama_embed(
    State(st): State<MockOllamaState>,
    Json(req): Json<MockOllamaReq>,
) -> impl IntoResponse {
    st.requests.fetch_add(1, Ordering::SeqCst);
    let embeddings: Vec<Vec<f32>> = req
        .input
        .iter()
        .map(|t| embed_code_text(t, st.dim))
        .collect();
    (StatusCode::OK, Json(MockOllamaResp { embeddings }))
}

async fn spawn_mock_openai_server(state: MockOpenAiState) -> String {
    let app = Router::new()
        .route("/v1/embeddings", post(mock_openai_embeddings))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock openai");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

async fn spawn_mock_ollama_server(state: MockOllamaState) -> String {
    let app = Router::new()
        .route("/api/embed", post(mock_ollama_embed))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock ollama");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

async fn mcp_call_tool<S: ObjectStore>(
    state: &AppState<S>,
    id: u64,
    tool_name: &str,
    arguments: Value,
) -> (bool, String) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments
        }
    });
    let raw_resp = handle_jsonrpc_request(state, &req.to_string())
        .await
        .expect("MCP JSON-RPC response");
    let parsed: Value = serde_json::from_str(&raw_resp).expect("parse JSON-RPC resp");
    assert!(
        parsed.get("error").is_none(),
        "unexpected JSON-RPC protocol error: {parsed}"
    );
    let result = parsed.get("result").expect("result field");
    let is_error = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let text = result["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .to_string();
    (is_error, text)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate_e_mcp_pluggable_embedders_and_real_codebase_search() {
    let root = workspace_root();
    let floe_wal_src = root.join("crates/floe-wal/src");
    let floe_core_src = root.join("crates/floe-core/src");
    assert!(floe_wal_src.is_dir());
    assert!(floe_core_src.is_dir());

    // 1. OpenAI-compat at 768d: multi-batch embedding + HTTP 429 retry/backoff recovery +
    //    real `index_directory` & `search_codebase` over `crates/floe-wal/src`.
    let oai_state = MockOpenAiState {
        dim: 768,
        fail_429_remaining: Arc::new(AtomicUsize::new(2)),
        total_requests: Arc::new(AtomicUsize::new(0)),
        successful_batches: Arc::new(AtomicUsize::new(0)),
        expected_auth: Some("Bearer test-floe-key".to_string()),
    };
    let oai_url = spawn_mock_openai_server(oai_state.clone()).await;

    let oai_embedder = Arc::new(
        OpenAiCompatEmbedder::new(OpenAiCompatConfig {
            base_url: oai_url,
            model: "text-embedding-3-small".to_string(),
            dim: 768,
            api_key: Some("test-floe-key".to_string()),
            batch_size: 4, // Force multi-batch requests across floe-wal chunks
            max_concurrency: 2,
            max_retries: 4,
            base_retry_delay: Duration::from_millis(5),
            send_dimensions: true,
        })
        .expect("create OpenAiCompatEmbedder"),
    );
    assert_eq!(oai_embedder.provider_name(), "openai-compat");
    assert_eq!(oai_embedder.dim(), 768);

    let oai_app = AppState::new(InMemoryObjectStore::new(), None, IndexerConfig::default())
        .expect("oai app")
        .with_embedder(oai_embedder.clone());

    // MCP handshake: initialize + tools/list
    let init_raw = handle_jsonrpc_request(
        &oai_app,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).to_string(),
    )
    .await
    .expect("initialize resp");
    assert!(init_raw.contains("floe-mcp"));

    let (idx_err, idx_text) = mcp_call_tool(
        &oai_app,
        2,
        "index_directory",
        json!({
            "path": floe_wal_src.to_string_lossy(),
            "namespace": "code_wal_oai768",
            "extensions": ["rs"]
        }),
    )
    .await;
    assert!(!idx_err, "openai-compat index_directory failed: {idx_text}");
    let idx_json: Value = serde_json::from_str(&idx_text).expect("parse index_directory payload");
    assert_eq!(idx_json["embed_provider"], "openai-compat");
    assert_eq!(idx_json["embed_dim"], 768);
    assert!(idx_json["chunks_indexed"].as_u64().unwrap_or(0) >= 10);
    assert_eq!(
        oai_state.fail_429_remaining.load(Ordering::SeqCst),
        0,
        "Gate E: both injected HTTP 429 responses must be hit and recovered"
    );
    assert!(
        oai_state.successful_batches.load(Ordering::SeqCst) >= 3,
        "Gate E: expected multi-batch embedding requests >= 3, got {}",
        oai_state.successful_batches.load(Ordering::SeqCst)
    );
    assert!(
        oai_state.total_requests.load(Ordering::SeqCst)
            >= oai_state.successful_batches.load(Ordering::SeqCst) + 2
    );

    let (search_err, search_text) = mcp_call_tool(
        &oai_app,
        3,
        "search_codebase",
        json!({
            "namespace": "code_wal_oai768",
            "query": "gc_sweep retention_ttl active_clusters centroids",
            "top_k": 5,
            "language": "rust"
        }),
    )
    .await;
    assert!(
        !search_err,
        "openai-compat search_codebase failed: {search_text}"
    );
    let search_json: Value = serde_json::from_str(&search_text).expect("parse search payload");
    assert_eq!(search_json["embed_provider"], "openai-compat");
    assert_eq!(search_json["embed_dim"], 768);
    let hits = search_json["hits"].as_array().expect("hits array");
    assert!(!hits.is_empty(), "Gate E: expected real Rust search hits");
    assert!(
        hits.iter().any(|h| {
            h["file_path"]
                .as_str()
                .is_some_and(|p| p.ends_with("gc.rs"))
        }),
        "Gate E: expected gc.rs in top hits for gc_sweep query, got {hits:?}"
    );

    // 2. Ollama `/api/embed` at 768d over `crates/floe-core/src`.
    let ollama_state = MockOllamaState {
        dim: 768,
        requests: Arc::new(AtomicUsize::new(0)),
    };
    let ollama_url = spawn_mock_ollama_server(ollama_state.clone()).await;
    let ollama_embedder = Arc::new(
        OllamaEmbedder::new(OllamaConfig {
            base_url: ollama_url,
            model: "nomic-embed-text".to_string(),
            dim: 768,
            batch_size: 8,
            max_concurrency: 2,
            max_retries: 2,
            base_retry_delay: Duration::from_millis(5),
        })
        .expect("create OllamaEmbedder"),
    );
    assert_eq!(ollama_embedder.provider_name(), "ollama");
    assert_eq!(ollama_embedder.dim(), 768);

    let ollama_app = AppState::new(InMemoryObjectStore::new(), None, IndexerConfig::default())
        .expect("ollama app")
        .with_embedder(ollama_embedder.clone());

    let (ol_idx_err, ol_idx_text) = mcp_call_tool(
        &ollama_app,
        10,
        "index_directory",
        json!({
            "path": floe_core_src.to_string_lossy(),
            "namespace": "code_core_ollama768",
            "extensions": ["rs"]
        }),
    )
    .await;
    assert!(!ol_idx_err, "ollama index_directory failed: {ol_idx_text}");
    let ol_idx_json: Value = serde_json::from_str(&ol_idx_text).expect("parse ollama index json");
    assert_eq!(ol_idx_json["embed_provider"], "ollama");
    assert_eq!(ol_idx_json["embed_dim"], 768);
    assert!(ollama_state.requests.load(Ordering::SeqCst) >= 2);

    let (ol_s_err, ol_s_text) = mcp_call_tool(
        &ollama_app,
        11,
        "search_codebase",
        json!({
            "namespace": "code_core_ollama768",
            "query": "extract_centroids_cluster_keys CommonHeader decode_versioned",
            "top_k": 5,
            "language": "rust"
        }),
    )
    .await;
    assert!(!ol_s_err, "ollama search_codebase failed: {ol_s_text}");
    let ol_s_json: Value = serde_json::from_str(&ol_s_text).expect("parse ollama search json");
    let ol_hits = ol_s_json["hits"].as_array().expect("ollama hits");
    assert!(
        ol_hits.iter().any(|h| {
            h["file_path"]
                .as_str()
                .is_some_and(|p| p.ends_with("framing.rs"))
        }),
        "Gate E: expected framing.rs in Ollama top hits, got {ol_hits:?}"
    );

    // 3. Hash embedder at 128d + Dimension mismatch (`SchemaMismatch`) protection!
    let shared_store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
    let hash_app =
        AppState::from_instrumented(Arc::clone(&shared_store), None, IndexerConfig::default())
            .expect("hash app")
            .with_embedder(Arc::new(HashEmbedder::new(128)));

    let (h_idx_err, h_idx_text) = mcp_call_tool(
        &hash_app,
        20,
        "index_directory",
        json!({
            "path": floe_wal_src.to_string_lossy(),
            "namespace": "code_wal_hash128",
            "extensions": ["rs"]
        }),
    )
    .await;
    assert!(!h_idx_err, "hash index_directory failed: {h_idx_text}");
    let h_idx_json: Value = serde_json::from_str(&h_idx_text).expect("parse hash index");
    assert_eq!(h_idx_json["embed_provider"], "hash");
    assert_eq!(h_idx_json["embed_dim"], 128);

    let (h_s_err, h_s_text) = mcp_call_tool(
        &hash_app,
        21,
        "search_codebase",
        json!({
            "namespace": "code_wal_hash128",
            "query": "GroupCommitWalWriter append_batch",
            "top_k": 5,
            "language": "rust"
        }),
    )
    .await;
    assert!(!h_s_err, "hash search_codebase failed: {h_s_text}");
    let h_s_json: Value = serde_json::from_str(&h_s_text).expect("parse hash search");
    assert!(!h_s_json["hits"].as_array().expect("hash hits").is_empty());

    // Now attach a 768d embedder to the SAME store containing the 128d namespace ->
    // BOTH search_codebase AND re-indexing index_directory MUST fail cleanly with SchemaMismatch!
    let mismatched_app =
        AppState::from_instrumented(Arc::clone(&shared_store), None, IndexerConfig::default())
            .expect("mismatched app")
            .with_embedder(oai_embedder);

    let (mm_search_err, mm_search_text) = mcp_call_tool(
        &mismatched_app,
        30,
        "search_codebase",
        json!({
            "namespace": "code_wal_hash128",
            "query": "GroupCommitWalWriter"
        }),
    )
    .await;
    assert!(
        mm_search_err,
        "Gate E: querying 128d namespace with 768d embedder must fail with SchemaMismatch"
    );
    assert!(
        mm_search_text.contains("schema mismatch")
            && mm_search_text.contains("128")
            && mm_search_text.contains("768"),
        "Gate E: unexpected SchemaMismatch message on search: {mm_search_text}"
    );

    let (mm_idx_err, mm_idx_text) = mcp_call_tool(
        &mismatched_app,
        31,
        "index_directory",
        json!({
            "path": floe_wal_src.to_string_lossy(),
            "namespace": "code_wal_hash128",
            "extensions": ["rs"]
        }),
    )
    .await;
    assert!(
        mm_idx_err,
        "Gate E: re-indexing 128d namespace with 768d embedder must fail with SchemaMismatch"
    );
    assert!(
        mm_idx_text.contains("schema mismatch")
            && mm_idx_text.contains("128")
            && mm_idx_text.contains("768"),
        "Gate E: unexpected SchemaMismatch message on re-index: {mm_idx_text}"
    );

    // Direct provider dimension-mismatch check: server returns 64d when client expects 768d -> SchemaMismatch.
    let bad_dim_url = spawn_mock_ollama_server(MockOllamaState {
        dim: 64,
        requests: Arc::new(AtomicUsize::new(0)),
    })
    .await;
    let bad_dim_client = OllamaEmbedder::new(OllamaConfig {
        base_url: bad_dim_url,
        model: "wrong-dim".to_string(),
        dim: 768,
        ..Default::default()
    })
    .expect("create bad dim client");
    let dim_err = bad_dim_client
        .embed_batch(&["hello world".to_string()])
        .await
        .unwrap_err();
    assert!(
        matches!(dim_err, FloeError::SchemaMismatch { .. }),
        "Gate E: wrong response vector dim must return FloeError::SchemaMismatch, got {dim_err:?}"
    );
    assert_eq!(shared_store.immutability_violations(), 0);
}
