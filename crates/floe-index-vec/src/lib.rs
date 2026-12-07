//! Floe vector clustering, SPFresh, 1-bit BQ, SIMD kernels, SoA codecs, and 2-RTT reader.

pub mod bq;
pub mod builder;
pub mod format;
pub mod kmeans;
pub mod reader;
pub mod simd;
pub mod spfresh;

pub use bq::{
    padded_bits_for_dim, BqClusterBlock, BqClusterBlockSlice, BqCodesFile, BqCodesHeader,
    BqCodesSlice, BqScoringMode, EncodedBqCodes, Query4BitPlanes, RabitqRotator,
    DEFAULT_ROTATION_SEED,
};
pub use builder::{
    build_ivf_index, build_ivf_index_with_bq, build_ivf_index_with_bq_options,
    build_sharded_ivf_index, build_sharded_ivf_index_with_options, BuiltIvfIndex,
    BuiltShardedIvfIndex, IndexDocument, ShardedObjectUpload,
};
pub use format::{
    CentroidsFile, CentroidsSlice, ClusterBlock, ClusterBlockSlice, ClusterByteRange,
    ClusterDirectoryEntry, EncodedPostings, PostingsFile, QuantType, SelectedCluster,
    StorageLayout, CLUSTER_ALIGNMENT, CLUSTER_BLOCK_HEADER_LEN, CLUSTER_DIRECTORY_ENTRY_LEN,
    CLUSTER_DIRECTORY_ENTRY_V2_LEN,
};
pub use kmeans::{default_cluster_count, fit_kmeans, IvfBuildConfig, KMeansResult};
pub use reader::{
    IvfIndexReader, LoadedVectorWave1, VectorIndexReader, VectorSearchResult,
    DEFAULT_BQ_OVERSAMPLE_FACTOR,
};
pub use simd::{
    bq_and_popcount_4bit_batch_scalar, bq_and_popcount_4bit_batch_simd, bq_hamming_agree_scalar,
    bq_hamming_agree_simd, bq_score_4bit_batch, bq_score_batch, bq_xor_popcount_batch_scalar,
    bq_xor_popcount_batch_simd, bq_xor_popcount_scalar, bq_xor_popcount_simd,
    cosine_similarity_scalar, cosine_similarity_simd, dot_product_scalar, dot_product_simd,
    l2_squared_scalar, l2_squared_simd, score_fp32_batch_scalar, score_fp32_batch_simd,
    score_fp32_scalar, score_vector_simd,
};
pub use spfresh::{
    apply_spfresh_update, apply_spfresh_update_sharded, PriorClusterState, ReusableClusterRef,
    SpfreshConfig, SpfreshShardedUpdateOutput, SpfreshTelemetry, SpfreshUpdateOutput, WalDeltaOp,
};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Arc;

    use bytes::Bytes;
    use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
    use floe_core::{
        index_file_key, score_vector, AttrValue, ClusterFilterMask, DistanceMetric, FloeError,
        IndexPointer,
    };
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, ObjectStore};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use roaring::RoaringBitmap;
    use tempfile::tempdir;

    use super::*;

    fn sample_docs(n: usize, dim: usize, num_centers: usize, seed: u64) -> Vec<IndexDocument> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut centers = Vec::with_capacity(num_centers * dim);
        for _ in 0..num_centers * dim {
            centers.push(rng.random_range(-1.0f32..1.0f32));
        }

        let mut docs = Vec::with_capacity(n);
        for i in 0..n {
            let c = i % num_centers;
            let mut vec = Vec::with_capacity(dim);
            for d in 0..dim {
                let base = centers[c * dim + d];
                let noise = rng.random_range(-0.12f32..0.12f32);
                vec.push(base + noise);
            }
            let mut attributes = BTreeMap::new();
            attributes.insert("group".to_string(), AttrValue::Int((c % 5) as i64));
            attributes.insert(
                "label".to_string(),
                AttrValue::String(format!("lbl-{}", i % 7)),
            );
            attributes.insert("active".to_string(), AttrValue::Bool(i % 2 == 0));
            docs.push(IndexDocument {
                doc_id: format!("doc-{i:06}"),
                wal_seq: (i as u64) + 1,
                vector: vec,
                attributes,
            });
        }
        docs
    }

    #[test]
    fn soa_roundtrip_and_64_byte_alignment() {
        let docs = sample_docs(200, 17, 6, 42);
        let built = build_ivf_index(
            &docs,
            17,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 15,
                seed: 7,
            },
        )
        .expect("build ivf index");

        assert_eq!(built.doc_count, 200);
        assert_eq!(built.cluster_count, 8);

        let centroids =
            CentroidsFile::decode("centroids.bin", &built.centroids_bytes).expect("decode cen");
        assert_eq!(centroids.cluster_count, 8);
        assert_eq!(centroids.vector_dim, 17);
        assert_eq!(centroids.metric, DistanceMetric::Cosine);
        assert_eq!(centroids.quant_type, QuantType::None);

        for entry in &centroids.directory {
            assert_eq!(
                entry.postings_offset % 64,
                0,
                "cluster {} postings_offset {} must be 64-byte aligned",
                entry.cluster_id,
                entry.postings_offset
            );
            let pre_pad = 24 + 12 * (entry.doc_count as usize);
            let pad = (64 - (pre_pad % 64)) % 64;
            assert_eq!(
                (entry.postings_offset as usize + pre_pad + pad) % 64,
                0,
                "cluster {} vectors array must be 64-byte aligned",
                entry.cluster_id
            );
        }

        let blocks = PostingsFile::decode(
            "postings.bin",
            &built.postings_bytes,
            Some(&centroids.directory),
        )
        .expect("decode postings with dir");
        let blocks_seq =
            PostingsFile::decode("postings.bin", &built.postings_bytes, None).expect("seq decode");
        assert_eq!(blocks, blocks_seq);

        let mut recovered = BTreeMap::new();
        for block in &blocks {
            for slot in 0..block.doc_count() {
                let id = block.doc_ids[slot].clone();
                let seq = block.wal_seqs[slot];
                let vec = block.vectors[slot * 17..(slot + 1) * 17].to_vec();
                let attrs = block.attributes[slot].clone();
                recovered.insert(id, (seq, vec, attrs));
            }
        }
        assert_eq!(recovered.len(), docs.len());
        for doc in &docs {
            let (seq, vec, attrs) = &recovered[&doc.doc_id];
            assert_eq!(*seq, doc.wal_seq);
            assert_eq!(vec, &doc.vector);
            assert_eq!(attrs, &doc.attributes);
        }
    }

    #[test]
    fn unaligned_bytes_decoding_succeeds_without_panics() {
        let docs = sample_docs(40, 13, 2, 123);
        let built = build_ivf_index(
            &docs,
            13,
            DistanceMetric::L2,
            IvfBuildConfig {
                cluster_count: Some(2),
                max_iters: 10,
                seed: 99,
            },
        )
        .unwrap();

        let centroids = CentroidsFile::decode("centroids.bin", &built.centroids_bytes).unwrap();
        let entry = centroids.directory[0];
        let start = entry.postings_offset as usize;
        let end = start + entry.postings_len as usize;
        let aligned_block = &built.postings_bytes[start..end];
        let query = vec![0.25f32; 13];

        let aligned_view = ClusterBlockSlice::decode(
            "postings.bin",
            aligned_block,
            Some(entry.cluster_id),
            Some(13),
        )
        .unwrap();
        let expected_scores = aligned_view
            .score_top_k(DistanceMetric::L2, &query, None, 5)
            .unwrap();

        for shift in 1..=3usize {
            let mut raw = vec![0xAAu8; shift + aligned_block.len() + 7];
            raw[shift..shift + aligned_block.len()].copy_from_slice(aligned_block);
            let unaligned_bytes = Bytes::from(raw).slice(shift..shift + aligned_block.len());
            assert_ne!((unaligned_bytes.as_ptr() as usize) % 4, 0);

            let view = ClusterBlockSlice::decode(
                "postings.bin",
                &unaligned_bytes,
                Some(entry.cluster_id),
                Some(13),
            )
            .unwrap();
            let got_scores = view
                .score_top_k(DistanceMetric::L2, &query, None, 5)
                .unwrap();
            assert_eq!(got_scores, expected_scores);

            for &(slot, score) in &got_scores {
                let doc = view.extract_scored_doc(slot, score).unwrap();
                assert_eq!(doc.vector.as_ref().unwrap().len(), 13);
            }
        }
    }

    #[test]
    fn bit_flip_and_truncation_corruption_returns_corrupt_data() {
        let docs = sample_docs(25, 8, 2, 55);
        let built = build_ivf_index(
            &docs,
            8,
            DistanceMetric::DotProduct,
            IvfBuildConfig {
                cluster_count: Some(2),
                max_iters: 10,
                seed: 55,
            },
        )
        .unwrap();

        // 1. Every bit-flip and truncation in centroids.bin
        let cen = built.centroids_bytes.to_vec();
        for i in 0..cen.len() {
            let mut bad = cen.clone();
            bad[i] ^= 0x01;
            let err = CentroidsFile::decode("centroids.bin", &bad).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "centroids bit flip at {i} did not return CorruptData: {err:?}"
            );
        }
        for len in 0..cen.len() {
            let err = CentroidsFile::decode("centroids.bin", &cen[..len]).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }

        // 2. Every bit-flip and truncation in a single ClusterBlock (via block_crc)
        let decoded_cen = CentroidsFile::decode("centroids.bin", &cen).unwrap();
        let entry = decoded_cen.directory[0];
        let block = &built.postings_bytes
            [entry.postings_offset as usize..(entry.postings_offset + entry.postings_len) as usize];
        for i in 0..block.len() {
            let mut bad = block.to_vec();
            bad[i] ^= 0x80;
            let err = ClusterBlockSlice::decode("postings.bin", &bad, None, None).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "block bit flip at {i} did not return CorruptData: {err:?}"
            );
        }
        for len in 0..block.len() {
            let err =
                ClusterBlockSlice::decode("postings.bin", &block[..len], None, None).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }

        // 3. Full postings.bin CRC + truncation
        let pst = built.postings_bytes.to_vec();
        for i in [0, 15, pst.len() / 2, pst.len() - 1] {
            let mut bad = pst.clone();
            bad[i] ^= 0x01;
            let err = PostingsFile::decode("postings.bin", &bad, None).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }
    }

    #[test]
    fn kmeans_determinism_and_empty_cluster_splitting() {
        let identical = vec![1.0f32; 50 * 16];
        let res1 = fit_kmeans(
            &identical,
            16,
            DistanceMetric::L2,
            IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 10,
                seed: 1234,
            },
        )
        .unwrap();
        let res2 = fit_kmeans(
            &identical,
            16,
            DistanceMetric::L2,
            IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 10,
                seed: 1234,
            },
        )
        .unwrap();
        assert_eq!(res1, res2);
        assert_eq!(res1.cluster_count, 8);
        assert_eq!(res1.cluster_sizes.iter().sum::<u32>(), 50);
        assert!(res1.cluster_sizes.iter().all(|&c| c > 0));
    }

    #[tokio::test]
    async fn ivf_2rtt_recall_and_bounded_reads_all_metrics() {
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let dim = 64;
            let n = 2000;
            let docs = sample_docs(n, dim, 32, 9001);
            let built = build_ivf_index(
                &docs,
                dim,
                metric,
                IvfBuildConfig {
                    cluster_count: Some(64),
                    max_iters: 25,
                    seed: 42,
                },
            )
            .unwrap();

            let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
            let prefix = "namespaces/test/indexes/idx1";
            store
                .put_if_not_exists(
                    &index_file_key(prefix, "centroids.bin"),
                    built.centroids_bytes.clone(),
                )
                .await
                .unwrap();
            store
                .put_if_not_exists(
                    &index_file_key(prefix, "postings.bin"),
                    built.postings_bytes.clone(),
                )
                .await
                .unwrap();

            let ptr = IndexPointer {
                index_id: "idx1".to_string(),
                prefix: prefix.to_string(),
                indexed_wal_seq: 1,
                doc_count: built.doc_count,
                cluster_count: built.cluster_count,
            };
            let reader = IvfIndexReader::new(Arc::clone(&store)).with_bq_enabled(false);

            let mut rng = ChaCha8Rng::seed_from_u64(777);
            let top_k = 10usize;
            let n_probe = 8usize;
            let num_queries = 25usize;
            let mut recall_sum = 0.0f64;

            for q_idx in 0..num_queries {
                let base = &docs[(q_idx * 73) % n].vector;
                let query: Vec<f32> = base
                    .iter()
                    .map(|&v| v + rng.random_range(-0.08f32..0.08f32))
                    .collect();

                store.reset_metrics();
                let res = reader
                    .search_vector_with_stats(&ptr, &query, top_k, n_probe, None)
                    .await
                    .unwrap();
                let snap = store.snapshot();

                // Strictly <= 2 index RTT waves: 1 get (centroids.bin) + 1 parallel get_range wave.
                assert_eq!(res.obj_store_rtts, 2);
                assert_eq!(snap.get_count, 1);
                assert_eq!(snap.get_range_count, res.clusters_probed as u64);
                assert!(res.clusters_probed <= n_probe);
                assert_eq!(res.bytes_read, snap.bytes_read);

                let postings_bytes_read = snap.bytes_read - built.centroids_bytes.len() as u64;
                assert!(
                    postings_bytes_read < built.postings_bytes.len() as u64 / 3,
                    "expected partial postings.bin read, got {postings_bytes_read} / {}",
                    built.postings_bytes.len()
                );

                // Ground-truth exact top-K
                let mut truth: Vec<(String, f32)> = docs
                    .iter()
                    .map(|d| (d.doc_id.clone(), score_vector(metric, &query, &d.vector)))
                    .collect();
                truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let truth_set: HashSet<String> =
                    truth.into_iter().take(top_k).map(|(id, _)| id).collect();
                let got_set: HashSet<String> = res.hits.iter().map(|h| h.doc_id.clone()).collect();
                let overlap = truth_set.intersection(&got_set).count();
                recall_sum += (overlap as f64) / (top_k as f64);
            }

            let avg_recall = recall_sum / (num_queries as f64);
            assert!(
                avg_recall >= 0.90,
                "metric {metric:?} Recall@10 = {avg_recall:.3} < 0.90"
            );
        }
    }

    #[tokio::test]
    async fn cluster_filter_mask_and_empty_index_edge_cases() {
        let docs = sample_docs(60, 8, 4, 11);
        let built = build_ivf_index(
            &docs,
            8,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 10,
                seed: 11,
            },
        )
        .unwrap();

        let store = Arc::new(InMemoryObjectStore::new());
        let prefix = "namespaces/flt/indexes/idx1";
        store
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(prefix, "postings.bin"),
                built.postings_bytes.clone(),
            )
            .await
            .unwrap();

        let ptr = IndexPointer {
            index_id: "idx1".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };
        let reader = IvfIndexReader::new(Arc::clone(&store));

        // Restrict to cluster 1, slot 0 only.
        let mut allowed_clusters = RoaringBitmap::new();
        allowed_clusters.insert(1);
        let mut per_cluster_slots = BTreeMap::new();
        let mut slots = RoaringBitmap::new();
        slots.insert(0);
        per_cluster_slots.insert(1, slots);
        let mask = ClusterFilterMask {
            allowed_clusters,
            per_cluster_slots,
        };

        let hits = reader
            .search_vector(&ptr, &docs[0].vector, 10, 4, Some(&mask))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);

        // Empty index returns 0 hits cleanly.
        let empty_ptr = IndexPointer {
            index_id: "empty".to_string(),
            prefix: "namespaces/flt/indexes/empty".to_string(),
            indexed_wal_seq: 1,
            doc_count: 0,
            cluster_count: 0,
        };
        let empty_res = reader
            .search_vector_with_stats(&empty_ptr, &docs[0].vector, 10, 4, None)
            .await
            .unwrap();
        assert!(empty_res.hits.is_empty());
        assert_eq!(empty_res.obj_store_rtts, 0);

        // search_vector_with_options(false, false) omits attributes and vectors on winners.
        let minimal = reader
            .search_vector_with_options(&ptr, &docs[0].vector, 5, 4, None, false, false)
            .await
            .unwrap();
        assert_eq!(minimal.hits.len(), 5);
        for h in &minimal.hits {
            assert!(h.attributes.is_none());
            assert!(h.vector.is_none());
            assert!(!h.doc_id.is_empty());
        }

        // CentroidsSlice unaligned buffer handling.
        let mut raw = vec![0xBBu8; 3 + built.centroids_bytes.len() + 5];
        raw[3..3 + built.centroids_bytes.len()].copy_from_slice(&built.centroids_bytes);
        let unaligned_cen = Bytes::from(raw).slice(3..3 + built.centroids_bytes.len());
        let cen_slice = CentroidsSlice::decode("centroids.bin", &unaligned_cen).unwrap();
        let top = cen_slice
            .select_top_clusters(&docs[0].vector, 2, None)
            .unwrap();
        assert_eq!(top.len(), 2);
    }

    #[tokio::test]
    async fn three_tier_cache_cold_warm_hot_staircase() {
        let dir = tempdir().expect("tempdir");
        let docs = sample_docs(400, 16, 16, 2026);
        let built = build_ivf_index(
            &docs,
            16,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 15,
                seed: 2026,
            },
        )
        .unwrap();

        let backing = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/cached/indexes/idx1";
        backing
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        backing
            .put_if_not_exists(
                &index_file_key(prefix, "postings.bin"),
                built.postings_bytes.clone(),
            )
            .await
            .unwrap();
        backing.reset_metrics();

        let cache = Arc::new(
            TieredCacheObjectStore::new(
                Arc::clone(&backing),
                TieredCacheConfig::default().with_nvme_dir(dir.path()),
            )
            .expect("tiered cache"),
        );

        let reader =
            IvfIndexReader::with_cache(Arc::clone(&backing), cache.clone()).with_bq_enabled(false);
        let ptr = IndexPointer {
            index_id: "idx1".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };
        let query = &docs[0].vector;

        // 1. Cold query -> ObjectStorage
        let cold = reader
            .search_vector_with_stats(&ptr, query, 10, 4, None)
            .await
            .unwrap();
        assert_eq!(cold.obj_store_rtts, 2);
        assert_eq!(cold.clusters_probed, 4);
        assert_eq!(cold.cache_tier_hits.obj_store_hits, 5);
        assert_eq!(cold.cache_tier_hits.nvme_hits, 0);
        assert_eq!(cold.cache_tier_hits.ram_hits, 0);
        let after_cold = backing.snapshot();
        assert_eq!(after_cold.get_count, 1);
        assert_eq!(after_cold.get_range_count, 4);

        // 2. Hot query -> RAM (0 object store calls)
        let hot = reader
            .search_vector_with_stats(&ptr, query, 10, 4, None)
            .await
            .unwrap();
        assert_eq!(hot.hits, cold.hits);
        assert_eq!(hot.obj_store_rtts, 0);
        assert_eq!(hot.cache_tier_hits.ram_hits, 5);
        assert_eq!(hot.cache_tier_hits.nvme_hits, 0);
        assert_eq!(hot.cache_tier_hits.obj_store_hits, 0);
        let after_hot = backing.snapshot();
        assert_eq!(after_hot.get_count, 1);
        assert_eq!(after_hot.get_range_count, 4);

        // 3. Evict RAM -> Warm query -> NVMe (0 object store calls)
        cache.evict_ram().await;
        let warm = reader
            .search_vector_with_stats(&ptr, query, 10, 4, None)
            .await
            .unwrap();
        assert_eq!(warm.hits, cold.hits);
        assert_eq!(warm.obj_store_rtts, 0);
        assert_eq!(warm.cache_tier_hits.nvme_hits, 5);
        assert_eq!(warm.cache_tier_hits.ram_hits, 0);
        assert_eq!(warm.cache_tier_hits.obj_store_hits, 0);
        let after_warm = backing.snapshot();
        assert_eq!(after_warm.get_count, 1);
        assert_eq!(after_warm.get_range_count, 4);
    }

    #[test]
    fn simd_matches_scalar_across_odd_and_large_dimensions() {
        let mut rng = ChaCha8Rng::seed_from_u64(31415);
        for dim in [1usize, 3, 7, 16, 63, 128, 768, 1536] {
            let a: Vec<f32> = (0..dim)
                .map(|_| rng.random_range(-5.0f32..5.0f32))
                .collect();
            let b: Vec<f32> = (0..dim)
                .map(|_| rng.random_range(-5.0f32..5.0f32))
                .collect();

            for metric in [
                DistanceMetric::Cosine,
                DistanceMetric::L2,
                DistanceMetric::DotProduct,
            ] {
                let s = score_fp32_scalar(metric, &a, &b);
                let v = score_vector_simd(metric, &a, &b);
                let tol = 1e-3 * s.abs().max(1.0);
                assert!(
                    (s - v).abs() <= tol,
                    "metric {metric:?} dim {dim}: scalar={s}, simd={v}"
                );
            }

            let words = (padded_bits_for_dim(dim).unwrap() as usize) / 64;
            let ca: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
            let cb: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
            assert_eq!(
                bq_xor_popcount_scalar(&ca, &cb),
                bq_xor_popcount_simd(&ca, &cb),
                "BQ popcount mismatch for dim {dim}"
            );
        }

        for dim in [64usize, 128, 768, 1536, 4096] {
            let batch_count = 11usize;
            let q: Vec<f32> = (0..dim)
                .map(|_| rng.random_range(-2.0f32..2.0f32))
                .collect();
            let mat: Vec<f32> = (0..batch_count * dim)
                .map(|_| rng.random_range(-2.0f32..2.0f32))
                .collect();
            for metric in [
                DistanceMetric::Cosine,
                DistanceMetric::L2,
                DistanceMetric::DotProduct,
            ] {
                let mut s_out = vec![0.0f32; batch_count];
                let mut v_out = vec![0.0f32; batch_count];
                score_fp32_batch_scalar(metric, &q, &mat, dim, &mut s_out);
                score_fp32_batch_simd(metric, &q, &mat, dim, &mut v_out);
                for i in 0..batch_count {
                    let tol = 1e-3 * s_out[i].abs().max(1.0);
                    assert!(
                        (s_out[i] - v_out[i]).abs() <= tol,
                        "batch {metric:?} dim {dim} idx {i}: scalar={}, simd={}",
                        s_out[i],
                        v_out[i]
                    );
                }
            }

            let words = (padded_bits_for_dim(dim).unwrap() as usize) / 64;
            let qc: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
            let flat: Vec<u64> = (0..batch_count * words)
                .map(|_| rng.random::<u64>())
                .collect();
            let mut bs = vec![0u32; batch_count];
            let mut bv = vec![0u32; batch_count];
            bq_xor_popcount_batch_scalar(&qc, &flat, words, &mut bs);
            bq_xor_popcount_batch_simd(&qc, &flat, words, &mut bv);
            assert_eq!(bs, bv, "batch BQ mismatch for dim {dim}");

            let p0: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
            let p1: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
            let p2: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
            let p3: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
            let mut ws = vec![0u32; batch_count];
            let mut ps = vec![0u32; batch_count];
            let mut wv = vec![0u32; batch_count];
            let mut pv = vec![0u32; batch_count];
            bq_and_popcount_4bit_batch_scalar(&p0, &p1, &p2, &p3, &flat, words, &mut ws, &mut ps);
            bq_and_popcount_4bit_batch_simd(&p0, &p1, &p2, &p3, &flat, words, &mut wv, &mut pv);
            assert_eq!(ws, wv, "batch 4-bit BQ weighted mismatch for dim {dim}");
            assert_eq!(ps, pv, "batch 4-bit BQ pop_bx mismatch for dim {dim}");
        }
    }

    #[tokio::test]
    async fn bq_two_stage_recall_footprint_and_corruption() {
        let dim = 128usize;
        let n = 2000usize;
        let docs = sample_docs(n, dim, 32, 4242);

        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let built = build_ivf_index_with_bq(
                &docs,
                dim,
                metric,
                IvfBuildConfig {
                    cluster_count: Some(64),
                    max_iters: 25,
                    seed: 42,
                },
                true,
                DEFAULT_ROTATION_SEED,
            )
            .unwrap();

            let bq_bytes = built.bq_bytes.as_ref().expect("bq_bytes present");
            let fp32_bytes = n * dim * 4;
            let compression = (fp32_bytes as f64) / (bq_bytes.len() as f64);
            assert!(
                compression >= 16.0,
                "BQ footprint compression {compression:.2}x < 16x (fp32={fp32_bytes}, bq={})",
                bq_bytes.len()
            );

            // Roundtrip + corruption checks on bq_codes.bin
            let cen = CentroidsFile::decode("centroids.bin", &built.centroids_bytes).unwrap();
            let decoded_bq =
                BqCodesFile::decode("bq_codes.bin", bq_bytes, Some(&cen.directory)).unwrap();
            assert_eq!(decoded_bq.vector_dim, dim as u32);
            assert_eq!(decoded_bq.padded_bits, 128);

            // File-level bit flip and truncation -> CorruptData
            for pos in [0, 12, 20, bq_bytes.len() / 2, bq_bytes.len() - 1] {
                let mut bad = bq_bytes.to_vec();
                bad[pos] ^= 0x01;
                let err =
                    BqCodesFile::decode("bq_codes.bin", &bad, Some(&cen.directory)).unwrap_err();
                assert!(matches!(err, FloeError::CorruptData { .. }));
            }

            // Per-cluster block_crc bit flip -> CorruptData
            let bq_slice = BqCodesSlice::decode("bq_codes.bin", bq_bytes).unwrap();
            let entry0 = cen.directory[0];
            let block_raw = &bq_bytes
                [entry0.bq_offset as usize..(entry0.bq_offset + entry0.bq_len as u64) as usize];
            for pos in [0, 4, block_raw.len() / 2, block_raw.len() - 1] {
                let mut bad_blk = block_raw.to_vec();
                bad_blk[pos] ^= 0x80;
                let err = BqClusterBlockSlice::decode("bq_codes.bin", &bad_blk, 128).unwrap_err();
                assert!(matches!(err, FloeError::CorruptData { .. }));
            }
            assert_eq!(bq_slice.cluster_count, 64);

            let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
            let prefix = "namespaces/bq/indexes/idx1";
            store
                .put_if_not_exists(
                    &index_file_key(prefix, "centroids.bin"),
                    built.centroids_bytes.clone(),
                )
                .await
                .unwrap();
            store
                .put_if_not_exists(&index_file_key(prefix, "bq_codes.bin"), bq_bytes.clone())
                .await
                .unwrap();
            store
                .put_if_not_exists(
                    &index_file_key(prefix, "postings.bin"),
                    built.postings_bytes.clone(),
                )
                .await
                .unwrap();

            let ptr = IndexPointer {
                index_id: "idx1".to_string(),
                prefix: prefix.to_string(),
                indexed_wal_seq: 1,
                doc_count: built.doc_count,
                cluster_count: built.cluster_count,
            };
            let reader = IvfIndexReader::new(Arc::clone(&store)).with_bq_oversample(12);

            let mut rng = ChaCha8Rng::seed_from_u64(9001);
            let top_k = 10usize;
            let n_probe = 8usize;
            let num_queries = 25usize;
            let mut recall_sum = 0.0f64;

            for q_idx in 0..num_queries {
                let base = &docs[(q_idx * 79) % n].vector;
                let query: Vec<f32> = base
                    .iter()
                    .map(|&v| v + rng.random_range(-0.08f32..0.08f32))
                    .collect();

                store.reset_metrics();
                let res = reader
                    .search_vector_with_stats(&ptr, &query, top_k, n_probe, None)
                    .await
                    .unwrap();
                let snap = store.snapshot();

                // Wave 1 (centroids.bin only) + Wave 2 (n_probe BQ ranges) + Wave 3 (surviving postings ranges) = 3 RTTs.
                // 0 full-file GETs on bq_codes.bin!
                assert_eq!(res.obj_store_rtts, 3);
                assert_eq!(snap.get_count, 1);
                assert!(snap.get_range_count >= n_probe as u64);
                assert!(snap.get_range_count <= (n_probe * 2) as u64);

                let mut truth: Vec<(String, f32)> = docs
                    .iter()
                    .map(|d| (d.doc_id.clone(), score_vector(metric, &query, &d.vector)))
                    .collect();
                truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let truth_set: HashSet<String> =
                    truth.into_iter().take(top_k).map(|(id, _)| id).collect();
                let got_set: HashSet<String> = res.hits.iter().map(|h| h.doc_id.clone()).collect();
                let overlap = truth_set.intersection(&got_set).count();
                recall_sum += (overlap as f64) / (top_k as f64);
            }

            let avg_recall = recall_sum / (num_queries as f64);
            assert!(
                avg_recall >= 0.90,
                "BQ 2-stage metric {metric:?} Recall@10 = {avg_recall:.3} < 0.90"
            );
        }
    }

    #[test]
    fn spfresh_localized_split_and_merge_without_global_kmeans() {
        let dim = 16usize;
        let initial_docs = sample_docs(120, dim, 4, 555);
        let built = build_ivf_index_with_bq(
            &initial_docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 15,
                seed: 555,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        let cen = CentroidsFile::decode("centroids.bin", &built.centroids_bytes).unwrap();
        let blocks =
            PostingsFile::decode("postings.bin", &built.postings_bytes, Some(&cen.directory))
                .unwrap();

        let prior: Vec<PriorClusterState> = blocks
            .into_iter()
            .enumerate()
            .map(|(cid, blk)| {
                let mut docs = Vec::with_capacity(blk.doc_count());
                for slot in 0..blk.doc_count() {
                    docs.push(IndexDocument {
                        doc_id: blk.doc_ids[slot].clone(),
                        wal_seq: blk.wal_seqs[slot],
                        vector: blk.vectors[slot * dim..(slot + 1) * dim].to_vec(),
                        attributes: blk.attributes[slot].clone(),
                    });
                }
                PriorClusterState {
                    cluster_id: blk.cluster_id,
                    centroid: cen.centroid(cid).unwrap().to_vec(),
                    docs,
                    prior_internal_ids: blk.internal_ids,
                    prior_ref: None,
                }
            })
            .collect();

        // Delete > 40% of cluster 0 (trigger merge/reassignment) and insert 120 docs near cluster 1 (trigger split).
        let mut deltas = Vec::new();
        let delete_count = (prior[0].docs.len() / 2).max(1);
        for d in prior[0].docs.iter().take(delete_count) {
            deltas.push(WalDeltaOp::Delete {
                doc_id: d.doc_id.clone(),
                wal_seq: 1000,
            });
        }
        let target_vec = prior[1].docs[0].vector.clone();
        for i in 0..120usize {
            let mut v = target_vec.clone();
            v[i % dim] += 0.05 * ((i as f32) % 5.0 - 2.0);
            deltas.push(WalDeltaOp::Upsert(IndexDocument {
                doc_id: format!("new-{i:04}"),
                wal_seq: 1001,
                vector: v,
                attributes: BTreeMap::new(),
            }));
        }

        let out = apply_spfresh_update(
            prior,
            deltas,
            dim,
            DistanceMetric::Cosine,
            SpfreshConfig {
                s_max: 64,
                s_min: 10,
                tombstone_ratio_threshold: 0.30,
                seed: 77,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        assert!(out.merges_triggered >= 1, "expected localized merge");
        assert!(out.splits_triggered >= 1, "expected localized split");
        assert_eq!(out.index.doc_count, (120 - delete_count + 120) as u64);
        assert!(out.index.bq_bytes.is_some());
        assert!(out
            .index
            .centroids
            .directory
            .iter()
            .all(|e| e.doc_count <= 64));
        let decoded_blocks = PostingsFile::decode(
            "postings.bin",
            &out.index.postings_bytes,
            Some(&out.index.centroids.directory),
        )
        .unwrap();
        assert_eq!(out.index.blocks, decoded_blocks);
    }

    #[tokio::test]
    async fn wave1_preload_and_empty_per_cluster_slots_skip_postings_reads() {
        let dim = 64usize;
        let docs = sample_docs(160, dim, 8, 2027);
        let built = build_ivf_index_with_bq(
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 15,
                seed: 2027,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        let decoded_blocks = PostingsFile::decode(
            "postings.bin",
            &built.postings_bytes,
            Some(&built.centroids.directory),
        )
        .unwrap();
        assert_eq!(built.blocks, decoded_blocks);

        let bq_bytes = built.bq_bytes.as_ref().expect("bq_bytes present");
        let bq_slice = BqCodesSlice::decode("bq_codes.bin", bq_bytes).unwrap();
        let entry0 = built.centroids.directory[0];
        let bq_block0 = bq_slice
            .cluster_block(entry0.bq_offset, entry0.bq_len)
            .unwrap();
        let rotator = RabitqRotator::new(dim, bq_slice.rotation_seed).unwrap();
        let q_planes = rotator.quantize_query_4bit(&docs[0].vector);
        let empty_slots = RoaringBitmap::new();
        assert!(bq_block0
            .score_candidates_4bit(DistanceMetric::Cosine, &q_planes, 1.0, Some(&empty_slots),)
            .unwrap()
            .is_empty());
        assert!(bq_block0
            .score_candidates(
                DistanceMetric::Cosine,
                &q_planes.p0,
                1.0,
                1.0,
                1.0,
                Some(&empty_slots),
            )
            .unwrap()
            .is_empty());

        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/wave1/indexes/idx1";
        store
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(&index_file_key(prefix, "bq_codes.bin"), bq_bytes.clone())
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(prefix, "postings.bin"),
                built.postings_bytes.clone(),
            )
            .await
            .unwrap();

        let ptr = IndexPointer {
            index_id: "idx1".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };
        let reader = IvfIndexReader::new(Arc::clone(&store));
        let query = &docs[0].vector;

        // 1. Preloaded Wave-1 matches search_vector_with_options without double-fetching Wave 1.
        store.reset_metrics();
        let wave1 = reader.load_wave1(&ptr).await.unwrap();
        let selected = wave1.select_top_clusters(query, 4, None).unwrap();
        assert_eq!(selected.len(), 4);

        let mut mask = ClusterFilterMask::default();
        for (i, sc) in selected.iter().enumerate() {
            mask.allowed_clusters.insert(sc.entry.cluster_id);
            if i == 0 {
                let mut slots = RoaringBitmap::new();
                slots.insert(0);
                mask.per_cluster_slots.insert(sc.entry.cluster_id, slots);
            } else {
                // Empty per-cluster slot bitmap: must produce 0 Stage-1 candidates and
                // trigger 0 postings.bin get_range calls for these clusters.
                mask.per_cluster_slots
                    .insert(sc.entry.cluster_id, RoaringBitmap::new());
            }
        }

        let res = reader
            .search_vector_from_wave1(&ptr, &wave1, query, 5, 4, Some(&mask), true, false)
            .await
            .unwrap();
        let snap = store.snapshot();
        assert_eq!(
            snap.get_count, 1,
            "Wave 1 fetched ONLY centroids.bin (0 full GETs on bq_codes.bin)"
        );
        assert_eq!(
            snap.get_range_count, 2,
            "only the single cluster with non-empty slots should trigger 1 BQ range + 1 postings range"
        );
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.obj_store_rtts, 3);

        // 2. When ALL selected clusters have empty per_cluster_slots, 0 postings.bin get_range calls occur.
        let mut all_empty = ClusterFilterMask::default();
        for sc in &selected {
            all_empty.allowed_clusters.insert(sc.entry.cluster_id);
            all_empty
                .per_cluster_slots
                .insert(sc.entry.cluster_id, RoaringBitmap::new());
        }
        store.reset_metrics();
        let res_empty = reader
            .search_vector_from_wave1(&ptr, &wave1, query, 5, 4, Some(&all_empty), true, false)
            .await
            .unwrap();
        let snap_empty = store.snapshot();
        assert!(res_empty.hits.is_empty());
        assert_eq!(snap_empty.get_count, 0);
        assert_eq!(snap_empty.get_range_count, 0);

        // 3. Same check with BQ disabled (non-BQ fallback path).
        let non_bq_reader = IvfIndexReader::new(Arc::clone(&store)).with_bq_enabled(false);
        store.reset_metrics();
        let non_bq_wave1 = non_bq_reader.load_wave1(&ptr).await.unwrap();
        let res_non_bq = non_bq_reader
            .search_vector_from_wave1(&ptr, &non_bq_wave1, query, 5, 4, Some(&mask), true, false)
            .await
            .unwrap();
        let snap_non_bq = store.snapshot();
        assert_eq!(snap_non_bq.get_count, 1);
        assert_eq!(snap_non_bq.get_range_count, 1);
        assert_eq!(res_non_bq.hits.len(), 1);
    }

    #[tokio::test]
    async fn filtered_bq_caps_wave2_clusters_under_5_percent_when_cluster_count_ge_256() {
        let dim = 64usize;
        let num_clusters = 256usize;
        let docs = sample_docs(1024, dim, 64, 7777);
        let built = build_ivf_index_with_bq(
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(num_clusters as u32),
                max_iters: 10,
                seed: 7777,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();
        assert_eq!(built.cluster_count, 256);

        let bq_bytes = built.bq_bytes.as_ref().expect("bq_bytes present");
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/budget/indexes/idx256";
        store
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(&index_file_key(prefix, "bq_codes.bin"), bq_bytes.clone())
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(prefix, "postings.bin"),
                built.postings_bytes.clone(),
            )
            .await
            .unwrap();

        let ptr = IndexPointer {
            index_id: "idx256".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };
        let reader = IvfIndexReader::new(Arc::clone(&store)).with_bq_oversample(12);

        // Build a filter mask allowing slot 0 across 64 clusters so m_oversample=120
        // spans 64 clusters, exceeding max_clusters = (256 * 45 / 1000).max(10) = 11.
        let mut mask = ClusterFilterMask::default();
        for entry in built.centroids.directory.iter().take(64) {
            mask.allowed_clusters.insert(entry.cluster_id);
            let mut slots = RoaringBitmap::new();
            slots.insert(0);
            mask.per_cluster_slots.insert(entry.cluster_id, slots);
        }

        store.reset_metrics();
        let res = reader
            .search_vector_with_options(&ptr, &docs[0].vector, 10, 256, Some(&mask), false, false)
            .await
            .unwrap();
        let snap = store.snapshot();
        let max_clusters = (num_clusters * 45 / 1000).max(10);
        // Range-Read BQ issues 64 BQ ranges (for the 64 allowed clusters) + <= max_clusters postings ranges.
        assert_eq!(snap.get_count, 1, "only centroids.bin full GET");
        assert!(
            snap.get_range_count <= (64 + max_clusters) as u64,
            "expected <= {} total range reads (64 BQ + <= {max_clusters} postings), got {}",
            64 + max_clusters,
            snap.get_range_count
        );
        let bq_range_bytes: u64 = built
            .centroids
            .directory
            .iter()
            .take(64)
            .map(|e| e.bq_len as u64)
            .sum();
        let postings_bytes_read =
            snap.bytes_read - built.centroids_bytes.len() as u64 - bq_range_bytes;
        assert!(
            postings_bytes_read * 100 < built.postings_bytes.len() as u64 * 5,
            "expected < 5% postings.bin read, got {postings_bytes_read} / {}",
            built.postings_bytes.len()
        );
        assert_eq!(res.hits.len(), 10);
    }

    #[tokio::test]
    async fn v1_monolithic_backward_compat_range_read_bq_zero_full_gets() {
        let dim = 64usize;
        let docs = sample_docs(400, dim, 16, 3030);
        let built = build_ivf_index_with_bq(
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 15,
                seed: 3030,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        // Explicitly encode centroids.bin in legacy format_version = 1!
        let v1_centroids_bytes = Bytes::from(built.centroids.encode_v1().unwrap());
        let decoded_v1 = CentroidsFile::decode("centroids.bin", &v1_centroids_bytes).unwrap();
        assert_eq!(decoded_v1.format_version, 1);
        assert_eq!(decoded_v1.storage_layout, StorageLayout::Monolithic);
        assert_eq!(decoded_v1.bq_padded_bits, 0);

        let bq_bytes = built.bq_bytes.as_ref().expect("bq_bytes present");
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/legacy_v1/indexes/idx1";
        store
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                v1_centroids_bytes.clone(),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(&index_file_key(prefix, "bq_codes.bin"), bq_bytes.clone())
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(prefix, "postings.bin"),
                built.postings_bytes.clone(),
            )
            .await
            .unwrap();

        let ptr = IndexPointer {
            index_id: "idx1".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };
        let reader = IvfIndexReader::new(Arc::clone(&store)).with_bq_oversample(12);

        store.reset_metrics();
        let res = reader
            .search_vector_with_stats(&ptr, &docs[0].vector, 10, 4, None)
            .await
            .unwrap();
        let snap = store.snapshot();

        // Wave 1: centroids.bin ONLY (get_count == 1 -> 0 full GETs on bq_codes.bin!)
        // Wave 2: 40B BQ header range + 4 BQ cluster ranges in parallel
        // Wave 3: <= 4 postings ranges in parallel
        assert_eq!(snap.get_count, 1, "must never full-GET bq_codes.bin on v1");
        assert_eq!(res.obj_store_rtts, 3);
        assert!(snap.get_range_count >= 5 && snap.get_range_count <= 9);
        assert_eq!(res.hits.len(), 10);
        assert_eq!(res.hits[0].doc_id, docs[0].doc_id);

        // Also test optional full_bq_prefetch_threshold_bytes on monolithic v1.
        let prefetch_reader = IvfIndexReader::new(Arc::clone(&store))
            .with_bq_oversample(12)
            .with_full_bq_prefetch_threshold_bytes(u64::MAX);
        store.reset_metrics();
        let res_pre = prefetch_reader
            .search_vector_with_stats(&ptr, &docs[0].vector, 10, 4, None)
            .await
            .unwrap();
        let snap_pre = store.snapshot();
        assert_eq!(
            snap_pre.get_count, 2,
            "prefetch mode GETs centroids + bq_codes"
        );
        assert_eq!(res_pre.hits, res.hits);
    }

    #[tokio::test]
    async fn v2_cluster_sharded_spfresh_reuse_and_range_read_bq() {
        let dim = 32usize;
        let docs = sample_docs(320, dim, 16, 8080);
        let initial = build_sharded_ivf_index(
            "sharded_ns",
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 15,
                seed: 8080,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        assert_eq!(initial.centroids.format_version, 2);
        assert_eq!(
            initial.centroids.storage_layout,
            StorageLayout::ClusterSharded
        );
        assert_eq!(initial.clusters_reused, 0);
        assert_eq!(initial.clusters_rewritten, 16);
        assert_eq!(initial.objects_to_upload.len(), 32); // 16 .pst + 16 .bq

        // Verify floe_core::codec::framing::extract_centroids_cluster_keys parses our v2 centroids.bin!
        let extracted_keys = floe_core::codec::framing::extract_centroids_cluster_keys(
            "centroids.bin",
            &initial.centroids_bytes,
        )
        .unwrap();
        assert_eq!(extracted_keys.len(), 32);

        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix1 = "namespaces/sharded_ns/indexes/idx1";
        store
            .put_if_not_exists(
                &index_file_key(prefix1, "centroids.bin"),
                initial.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        for obj in &initial.objects_to_upload {
            store
                .put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .unwrap();
        }

        // Build PriorClusterState from initial sharded snapshot.
        let mut prior = Vec::with_capacity(initial.blocks.len());
        for (idx, blk) in initial.blocks.iter().enumerate() {
            let entry = initial.centroids.directory[idx];
            let pst_key = initial.centroids.postings_key(&entry, prefix1).unwrap();
            let bq_key = initial.centroids.bq_key(&entry, prefix1).unwrap();
            let mut cdocs = Vec::with_capacity(blk.doc_count());
            for slot in 0..blk.doc_count() {
                cdocs.push(IndexDocument {
                    doc_id: blk.doc_ids[slot].clone(),
                    wal_seq: blk.wal_seqs[slot],
                    vector: blk.vectors[slot * dim..(slot + 1) * dim].to_vec(),
                    attributes: blk.attributes[slot].clone(),
                });
            }
            prior.push(PriorClusterState {
                cluster_id: blk.cluster_id,
                centroid: initial.centroids.centroid(idx).unwrap().to_vec(),
                docs: cdocs,
                prior_internal_ids: blk.internal_ids.clone(),
                prior_ref: Some(ReusableClusterRef {
                    postings_key: pst_key,
                    postings_offset: entry.postings_offset,
                    postings_len: entry.postings_len,
                    bq_key: Some(bq_key),
                    bq_offset: entry.bq_offset,
                    bq_len: entry.bq_len,
                }),
            });
        }

        // Apply a localized update touching ONLY 1 cluster (insert 2 docs identical to cluster 0's doc 0).
        let target_vec = prior[0].docs[0].vector.clone();
        let deltas = vec![
            WalDeltaOp::Upsert(IndexDocument {
                doc_id: "inc-doc-1".to_string(),
                wal_seq: 999,
                vector: target_vec.clone(),
                attributes: BTreeMap::new(),
            }),
            WalDeltaOp::Upsert(IndexDocument {
                doc_id: "inc-doc-2".to_string(),
                wal_seq: 1000,
                vector: target_vec.clone(),
                attributes: BTreeMap::new(),
            }),
        ];

        let updated = apply_spfresh_update_sharded(
            "sharded_ns",
            prior,
            deltas,
            dim,
            DistanceMetric::Cosine,
            SpfreshConfig {
                s_max: 256,
                s_min: 1,
                tombstone_ratio_threshold: 0.30,
                seed: 42,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        assert_eq!(
            updated.clusters_reused, 15,
            "15 untouched clusters must be reused"
        );
        assert_eq!(
            updated.clusters_rewritten, 1,
            "only 1 touched cluster rewritten"
        );
        assert_eq!(
            updated.index.objects_to_upload.len(),
            2,
            "only 1 .pst + 1 .bq uploaded for the 1 dirty cluster"
        );

        let prefix2 = "namespaces/sharded_ns/indexes/idx2";
        store
            .put_if_not_exists(
                &index_file_key(prefix2, "centroids.bin"),
                updated.index.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        for obj in &updated.index.objects_to_upload {
            store
                .put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .unwrap();
        }

        // Verify Range-Read BQ works across BOTH reused and newly written sharded clusters with 0 full BQ/PST GETs.
        let ptr2 = IndexPointer {
            index_id: "idx2".to_string(),
            prefix: prefix2.to_string(),
            indexed_wal_seq: 1000,
            doc_count: updated.index.doc_count,
            cluster_count: updated.index.cluster_count,
        };
        let reader = IvfIndexReader::new(Arc::clone(&store)).with_bq_oversample(12);
        store.reset_metrics();
        let res = reader
            .search_vector_with_stats(&ptr2, &target_vec, 10, 4, None)
            .await
            .unwrap();
        let snap = store.snapshot();
        assert_eq!(snap.get_count, 1, "only centroids.bin full GET");
        assert_eq!(res.obj_store_rtts, 3);
        assert!(res.hits.iter().any(|h| h.doc_id == "inc-doc-1"));
        assert!(res.hits.iter().any(|h| h.doc_id == "inc-doc-2"));
        assert_eq!(store.immutability_violations(), 0);
    }

    #[test]
    fn rabitq_rotator_no_rotation_performs_identity_zero_pad() {
        let dim = 10usize;
        let rot = RabitqRotator::new_with_rotation(dim, DEFAULT_ROTATION_SEED, false).unwrap();
        assert!(!rot.rotation_enabled());
        assert_eq!(rot.padded_bits(), 64);

        let input: Vec<f32> = (0..dim).map(|i| (i as f32) - 4.5).collect();
        let mut out = vec![99.0f32; 64];
        rot.rotate_into(&input, &mut out);
        assert_eq!(&out[..dim], &input[..]);
        assert!(out[dim..].iter().all(|&v| v == 0.0));

        let (q_code, q_norm, q_corr) = rot.quantize_query_1bit(&input);
        assert_eq!(q_code.len(), 1);
        assert!(q_norm > 0.0);
        assert!(q_corr > 0.0 && q_corr <= 1.0);
        // Negative inputs (0..=4) have bit 0; positive inputs (5..=9) have bit 1.
        for j in 0..5 {
            assert_eq!((q_code[0] >> j) & 1, 0);
        }
        for j in 5..10 {
            assert_eq!((q_code[0] >> j) & 1, 1);
        }
    }

    #[tokio::test]
    async fn bq_scoring_modes_all_three_work_and_default_unchanged() {
        let dim = 64usize;
        let n = 600usize;
        let docs = sample_docs(n, dim, 16, 20261207);

        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let cfg = IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 15,
                seed: 42,
            };
            let built_rot = build_sharded_ivf_index_with_options(
                "bq_modes",
                &docs,
                dim,
                metric,
                cfg,
                true,
                DEFAULT_ROTATION_SEED,
                true,
            )
            .unwrap();
            let built_norot = build_sharded_ivf_index_with_options(
                "bq_modes_norot",
                &docs,
                dim,
                metric,
                cfg,
                true,
                DEFAULT_ROTATION_SEED,
                false,
            )
            .unwrap();

            let store = Arc::new(InMemoryObjectStore::new());
            let prefix_rot = "namespaces/bq_modes/indexes/idx1";
            store
                .put_if_not_exists(
                    &index_file_key(prefix_rot, "centroids.bin"),
                    built_rot.centroids_bytes.clone(),
                )
                .await
                .unwrap();
            for obj in &built_rot.objects_to_upload {
                store
                    .put_if_not_exists(&obj.key, obj.bytes.clone())
                    .await
                    .unwrap();
            }
            let ptr_rot = IndexPointer {
                index_id: "idx1".to_string(),
                prefix: prefix_rot.to_string(),
                indexed_wal_seq: 1,
                doc_count: built_rot.doc_count,
                cluster_count: built_rot.cluster_count,
            };

            let prefix_norot = "namespaces/bq_modes_norot/indexes/idx1";
            store
                .put_if_not_exists(
                    &index_file_key(prefix_norot, "centroids.bin"),
                    built_norot.centroids_bytes.clone(),
                )
                .await
                .unwrap();
            for obj in &built_norot.objects_to_upload {
                store
                    .put_if_not_exists(&obj.key, obj.bytes.clone())
                    .await
                    .unwrap();
            }
            let ptr_norot = IndexPointer {
                index_id: "idx1".to_string(),
                prefix: prefix_norot.to_string(),
                indexed_wal_seq: 1,
                doc_count: built_norot.doc_count,
                cluster_count: built_norot.cluster_count,
            };

            let reader_default = IvfIndexReader::new(Arc::clone(&store)).with_bq_oversample(12);
            assert_eq!(
                reader_default.bq_scoring_mode(),
                BqScoringMode::FwhtAsymmetric4Bit
            );
            let reader_asym = IvfIndexReader::new(Arc::clone(&store))
                .with_bq_oversample(12)
                .with_bq_scoring_mode(BqScoringMode::FwhtAsymmetric4Bit);
            let reader_sym = IvfIndexReader::new(Arc::clone(&store))
                .with_bq_oversample(12)
                .with_bq_scoring_mode(BqScoringMode::FwhtSymmetric1Bit);
            let reader_norot = IvfIndexReader::new(Arc::clone(&store))
                .with_bq_oversample(12)
                .with_bq_scoring_mode(BqScoringMode::NoRotationSymmetric1Bit);

            let query = &docs[0].vector;
            let res_def = reader_default
                .search_vector_with_stats(&ptr_rot, query, 10, 6, None)
                .await
                .unwrap();
            let res_asym = reader_asym
                .search_vector_with_stats(&ptr_rot, query, 10, 6, None)
                .await
                .unwrap();
            let res_sym = reader_sym
                .search_vector_with_stats(&ptr_rot, query, 10, 6, None)
                .await
                .unwrap();
            let res_norot = reader_norot
                .search_vector_with_stats(&ptr_norot, query, 10, 6, None)
                .await
                .unwrap();

            assert_eq!(res_def.hits, res_asym.hits);
            assert_eq!(res_asym.hits.len(), 10);
            assert_eq!(res_sym.hits.len(), 10);
            assert_eq!(res_norot.hits.len(), 10);
            if matches!(metric, DistanceMetric::Cosine | DistanceMetric::L2) {
                assert_eq!(res_asym.hits[0].doc_id, docs[0].doc_id);
            } else {
                let mut truth: Vec<(String, f32)> = docs
                    .iter()
                    .map(|d| (d.doc_id.clone(), score_vector(metric, query, &d.vector)))
                    .collect();
                truth.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                assert_eq!(res_asym.hits[0].doc_id, truth[0].0);
            }
        }
    }
}
