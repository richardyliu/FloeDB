use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use floe_bench::step4::{measure_bq_footprint, run_spfresh_streaming_workload};
use floe_core::{
    index_file_key, ConsistencyLevel, DistanceMetric, FloeError, NamespaceSchema, QueryRequest,
};
use floe_index_vec::{
    bq_xor_popcount_batch_scalar, bq_xor_popcount_batch_simd, bq_xor_popcount_scalar,
    bq_xor_popcount_simd, padded_bits_for_dim, score_fp32_batch_scalar, score_fp32_batch_simd,
    score_fp32_scalar, score_vector_simd, BqClusterBlockSlice, BqCodesSlice, CentroidsFile,
    IvfBuildConfig, SpfreshConfig,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LocalFsObjectStore};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tempfile::tempdir;

#[test]
fn gate4_bq_memory_footprint_at_least_16x() {
    for dim in [128usize, 768usize] {
        let fp = measure_bq_footprint(2_000, dim, 2026120641 + dim as u64).expect("footprint");
        assert!(
            fp.total_compression_ratio >= 16.0,
            "dim={dim} total BQ compression ratio {:.2}x < 16x (fp32={}, bq_total={})",
            fp.total_compression_ratio,
            fp.fp32_bytes,
            fp.bq_total_bytes
        );
        assert!(
            fp.code_compression_ratio >= 16.0,
            "dim={dim} code BQ compression ratio {:.2}x < 16x",
            fp.code_compression_ratio
        );
    }
}

#[test]
fn gate4_simd_matches_scalar_within_epsilon() {
    let mut rng = ChaCha8Rng::seed_from_u64(2026120642);
    for dim in [1usize, 7, 16, 64, 128, 768] {
        let a: Vec<f32> = (0..dim)
            .map(|_| rng.random_range(-3.0f32..3.0f32))
            .collect();
        let b: Vec<f32> = (0..dim)
            .map(|_| rng.random_range(-3.0f32..3.0f32))
            .collect();

        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let scalar = score_fp32_scalar(metric, &a, &b);
            let simd = score_vector_simd(metric, &a, &b);
            let tol = 1e-4 * scalar.abs().max(1.0);
            assert!(
                (scalar - simd).abs() <= tol,
                "single {metric:?} dim={dim}: scalar={scalar} simd={simd}"
            );
        }

        let words = (padded_bits_for_dim(dim).expect("padded_bits") as usize) / 64;
        let ca: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
        let cb: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
        assert_eq!(
            bq_xor_popcount_scalar(&ca, &cb),
            bq_xor_popcount_simd(&ca, &cb),
            "single BQ popcount mismatch dim={dim}"
        );

        let batch_n = 17usize;
        let mat: Vec<f32> = (0..batch_n * dim)
            .map(|_| rng.random_range(-3.0f32..3.0f32))
            .collect();
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let mut s_out = vec![0.0f32; batch_n];
            let mut v_out = vec![0.0f32; batch_n];
            score_fp32_batch_scalar(metric, &a, &mat, dim, &mut s_out);
            score_fp32_batch_simd(metric, &a, &mat, dim, &mut v_out);
            for i in 0..batch_n {
                let tol = 1e-4 * s_out[i].abs().max(1.0);
                assert!(
                    (s_out[i] - v_out[i]).abs() <= tol,
                    "batch {metric:?} dim={dim} idx={i}: scalar={} simd={}",
                    s_out[i],
                    v_out[i]
                );
            }
        }

        let flat_codes: Vec<u64> = (0..batch_n * words).map(|_| rng.random::<u64>()).collect();
        let mut bs = vec![0u32; batch_n];
        let mut bv = vec![0u32; batch_n];
        bq_xor_popcount_batch_scalar(&ca, &flat_codes, words, &mut bs);
        bq_xor_popcount_batch_simd(&ca, &flat_codes, words, &mut bv);
        assert_eq!(bs, bv, "batch BQ popcount mismatch dim={dim}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate4_spfresh_streaming_50k_upserts_10k_deletes_zero_global_kmeans() {
    let res = run_spfresh_streaming_workload(
        20_000,
        50_000,
        10_000,
        5,
        32,
        128,
        SpfreshConfig {
            s_max: 240,
            s_min: 48,
            tombstone_ratio_threshold: 0.30,
            seed: 2026120643,
        },
        2026120643,
        15,
        16,
    )
    .await
    .expect("spfresh streaming workload");

    assert_eq!(
        res.global_kmeans_runs, 0,
        "Invariant 7 violated: global_kmeans_runs={} != 0",
        res.global_kmeans_runs
    );
    assert_eq!(res.incremental_updates, 5);
    assert!(
        res.splits_triggered > 0,
        "expected localized SPFresh splits > 0, got 0"
    );
    assert!(
        res.merges_triggered > 0,
        "expected localized SPFresh merges > 0, got 0"
    );
    assert_eq!(res.final_doc_count, 60_000);
    assert_eq!(res.immutability_violations, 0);
    assert!(
        res.recall_at_10 >= 0.90,
        "expected post-SPFresh Recall@10 >= 0.90, got {:.4}",
        res.recall_at_10
    );
}

#[tokio::test]
async fn gate4_bq_bit_flip_corruption_returns_corrupt_data() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "gate4_bq_corrupt";
    let dim = 64usize;
    let (docs, queries) =
        floe_bench::step2::generate_clustered_docs_and_queries(300, dim, 8, 1, 2026120644);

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
                max_iters: 8,
                seed: 2026120644,
            },
            enable_bq: true,
            ..Default::default()
        },
    );
    let ptr = indexer
        .index_namespace(ns)
        .await
        .expect("index")
        .expect("ptr");

    let cen_key = index_file_key(&ptr.prefix, "centroids.bin");
    let cen_bytes = fs::read(dir.path().join("data").join(&cen_key)).expect("read centroids");
    let cen = CentroidsFile::decode(&cen_key, &cen_bytes).expect("decode centroids");
    let target_entry = cen
        .directory
        .iter()
        .find(|e| e.doc_count > 0 && e.bq_len > 16)
        .expect("non-empty bq block");
    let bq_key = cen
        .bq_key(target_entry, &ptr.prefix)
        .expect("resolve target bq key");

    let bq_path = dir.path().join("data").join(&bq_key);
    let orig_bq = fs::read(&bq_path).expect("read bq_codes");

    // 1) Flip a byte inside a BQ cluster block -> CorruptData (file CRC or block_crc catches it)
    let mut bad_bq = orig_bq.clone();
    let offset = target_entry.bq_offset as usize + 10;
    bad_bq[offset] ^= 0x80;
    fs::write(&bq_path, &bad_bq).expect("write corrupt bq");

    let err = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(queries[0].clone()),
            text_query: None,
            filter: None,
            top_k: 5,
            n_probe: Some(8),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("query must fail on bit-flipped BQ block");
    assert!(
        matches!(err, FloeError::CorruptData { .. }),
        "expected CorruptData on BQ block flip, got {err:?}"
    );

    // 2) Truncate BQ block & file -> CorruptData at codec layer, and live query rejects truncated object
    let bq_block_slice = &orig_bq[target_entry.bq_offset as usize
        ..(target_entry.bq_offset as usize + target_entry.bq_len as usize)];
    let err_trunc_block = BqClusterBlockSlice::decode(
        &bq_key,
        &bq_block_slice[..bq_block_slice.len() - 8],
        cen.bq_padded_bits,
    )
    .expect_err("truncated BQ cluster block must fail");
    assert!(
        matches!(err_trunc_block, FloeError::CorruptData { .. }),
        "expected CorruptData on truncated BQ cluster block, got {err_trunc_block:?}"
    );

    let err_trunc_file = BqCodesSlice::decode(&bq_key, &orig_bq[..orig_bq.len() - 8])
        .expect_err("truncated BQ file must fail");
    assert!(
        matches!(err_trunc_file, FloeError::CorruptData { .. }),
        "expected CorruptData on truncated BQ file, got {err_trunc_file:?}"
    );

    fs::write(&bq_path, &orig_bq[..orig_bq.len() - 8]).expect("truncate bq");
    let err_trunc = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(queries[0].clone()),
            text_query: None,
            filter: None,
            top_k: 5,
            n_probe: Some(8),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("query must fail on truncated BQ object");
    assert!(
        matches!(err_trunc, FloeError::CorruptData { .. } | FloeError::Storage(_)),
        "expected CorruptData or range-bounds Storage error on truncated BQ object, got {err_trunc:?}"
    );
}
