//! Floe BM25 full-text inverted index and Block-Max WAND reader.

pub mod builder;
pub mod format;
pub mod reader;
pub mod scoring;
pub mod tokenizer;

pub use builder::{build_bm25_index, BuiltBm25Index, FtsDocRecord};
pub use format::{
    decode_bm25_block, decode_doc_lens_slice, encode_bm25_block, scan_term_block_headers,
    verify_bm25_postings_file, Bm25BlockMeta, Bm25Dict, Bm25DictEntry, Bm25FieldMeta,
    DecodedBm25Block, DocLocatorEntry, BM25_BLOCK_HEADER_LEN, BM25_BLOCK_SIZE,
    DOC_LOCATOR_ENTRY_LEN,
};
pub use reader::{Bm25IndexReader, FtsIndexReader, FtsSearchResult};
pub use scoring::{
    bm25_idf, bm25_term_score, bm25_tf_norm, query_term_counts, score_bm25_document, Bm25Config,
    Bm25CorpusStats,
};
pub use tokenizer::{extract_field_tokens, select_fts_fields, tokenize};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;

    use bytes::Bytes;
    use floe_core::{
        index_file_key, AttrValue, AttributeSchema, AttributeType, DistanceMetric, FloeError,
        IndexPointer, NamespaceSchema,
    };
    use floe_index_vec::{build_ivf_index, IndexDocument, IvfBuildConfig};
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, ObjectStore};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::*;

    fn test_schema_with_fts() -> NamespaceSchema {
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "title".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        attributes.insert(
            "body".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        attributes.insert(
            "tags".to_string(),
            AttributeSchema {
                attr_type: AttributeType::StringList,
                filterable: true,
                fts: true,
            },
        );
        attributes.insert(
            "category".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes,
        }
    }

    async fn build_and_upload_test_corpus(
        docs: &[IndexDocument],
        schema: &NamespaceSchema,
        config: Bm25Config,
        cluster_count: u32,
    ) -> (
        Arc<InstrumentedObjectStore<InMemoryObjectStore>>,
        IndexPointer,
    ) {
        let ivf = build_ivf_index(
            docs,
            schema.vector_dim,
            schema.metric,
            IvfBuildConfig {
                cluster_count: Some(cluster_count),
                max_iters: 10,
                seed: 42,
            },
        )
        .unwrap();

        let blocks = floe_index_vec::PostingsFile::decode(
            "postings.bin",
            &ivf.postings_bytes,
            Some(&ivf.centroids.directory),
        )
        .unwrap();

        let mut fts_records = Vec::with_capacity(docs.len());
        for block in &blocks {
            for (slot, &internal_id) in block.internal_ids.iter().enumerate() {
                fts_records.push(FtsDocRecord {
                    internal_id,
                    cluster_id: block.cluster_id,
                    local_slot: slot as u32,
                    wal_seq: block.wal_seqs[slot],
                    attributes: &block.attributes[slot],
                });
            }
        }

        let built_bm25 = build_bm25_index(&fts_records, schema, config).unwrap();
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/test/indexes/01TESTINDEX000000000000000";

        store
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                ivf.centroids_bytes,
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(&index_file_key(prefix, "postings.bin"), ivf.postings_bytes)
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(prefix, "bm25_dict.bin"),
                built_bm25.dict_bytes,
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(prefix, "bm25_postings.bin"),
                built_bm25.postings_bytes,
            )
            .await
            .unwrap();

        let ptr = IndexPointer {
            index_id: "01TESTINDEX000000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: docs.len() as u64,
            doc_count: ivf.doc_count,
            cluster_count: ivf.cluster_count,
        };
        (store, ptr)
    }

    fn naive_bm25_oracle(
        docs: &[IndexDocument],
        field: &str,
        query_text: &str,
        config: Bm25Config,
        top_k: usize,
    ) -> Vec<(String, f32)> {
        let qterms = query_term_counts(query_text);
        if qterms.is_empty() || docs.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let total_docs = docs.len() as u64;
        let mut total_tokens = 0u64;
        let mut dfs: HashMap<String, u32> = HashMap::new();
        let mut doc_tokens: Vec<Vec<String>> = Vec::with_capacity(docs.len());

        for doc in docs {
            let toks = extract_field_tokens(&doc.attributes, field);
            total_tokens += toks.len() as u64;
            let mut seen = std::collections::HashSet::new();
            for t in &toks {
                if seen.insert(t.clone()) {
                    *dfs.entry(t.clone()).or_insert(0) += 1;
                }
            }
            doc_tokens.push(toks);
        }
        let avg_dl = (total_tokens as f64 / docs.len() as f64) as f32;

        let mut scored = Vec::new();
        for (idx, doc) in docs.iter().enumerate() {
            let toks = &doc_tokens[idx];
            let dl = toks.len() as u32;
            let mut tf_map: HashMap<&str, u32> = HashMap::new();
            for t in toks {
                *tf_map.entry(t.as_str()).or_insert(0) += 1;
            }
            let mut score = 0.0f64;
            for (qt, &qtf) in &qterms {
                if let Some(&tf) = tf_map.get(qt.as_str()) {
                    let df = dfs.get(qt).copied().unwrap_or(0);
                    let idf = bm25_idf(total_docs, df);
                    score += bm25_term_score(idf, tf, config.k1, config.b, dl, avg_dl, qtf as f64);
                }
            }
            if score > 0.0 {
                scored.push((doc.doc_id.clone(), score as f32));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k);
        scored
    }

    #[test]
    fn tokenizer_deterministic_ascii_and_unicode() {
        assert_eq!(
            tokenize("Hello, Rust-2026! Foo_bar?"),
            vec!["hello", "rust", "2026", "foo", "bar"]
        );
        assert_eq!(tokenize("   ---   "), Vec::<String>::new());
        assert_eq!(
            tokenize("Café-au-lait Über"),
            vec!["café", "au", "lait", "über"]
        );

        let mut attrs = BTreeMap::new();
        attrs.insert(
            "tags".to_string(),
            AttrValue::StringList(vec!["Rust-Lang".to_string(), "SIMD_NEON".to_string()]),
        );
        assert_eq!(
            extract_field_tokens(&attrs, "tags"),
            vec!["rust", "lang", "simd", "neon"]
        );
    }

    #[tokio::test]
    async fn bm25_exact_parity_against_naive_oracle_and_repeated_terms() {
        let vocab = [
            "rust", "storage", "vector", "cache", "wal", "index", "bm25", "wand", "block", "floe",
            "query", "filter", "roaring", "simd", "neon", "object",
        ];
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let mut docs = Vec::with_capacity(600);
        for i in 0..600 {
            let len = rng.random_range(5..30);
            let mut words = Vec::with_capacity(len);
            for _ in 0..len {
                words.push(vocab[rng.random_range(0..vocab.len())]);
            }
            let mut attrs = BTreeMap::new();
            attrs.insert("body".to_string(), AttrValue::String(words.join(" ")));
            attrs.insert(
                "title".to_string(),
                AttrValue::String(format!("Doc {} {}", i, vocab[i % vocab.len()])),
            );
            attrs.insert(
                "tags".to_string(),
                AttrValue::StringList(vec![
                    vocab[i % vocab.len()].to_string(),
                    vocab[(i * 3) % vocab.len()].to_string(),
                ]),
            );
            attrs.insert(
                "category".to_string(),
                AttrValue::String("ignored_non_fts".to_string()),
            );
            docs.push(IndexDocument {
                doc_id: format!("doc-{i:04}"),
                wal_seq: (i as u64) + 1,
                vector: vec![
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                ],
                attributes: attrs,
            });
        }

        let schema = test_schema_with_fts();
        let config = Bm25Config::default();
        let (store, ptr) = build_and_upload_test_corpus(&docs, &schema, config, 16).await;
        let reader = Bm25IndexReader::new(Arc::clone(&store));

        // Non-FTS field must yield empty results.
        let non_fts = reader
            .search_bm25(&ptr, "category", "ignored_non_fts", 10)
            .await
            .unwrap();
        assert!(non_fts.is_empty());

        let queries = [
            "rust",
            "rust wal cache",
            "bm25 wand block",
            "rust rust vector",
            "nonexistent_term_xyz",
        ];

        for q in queries {
            for field in ["body", "title", "tags"] {
                let got = reader.search_bm25(&ptr, field, q, 15).await.unwrap();
                let expected = naive_bm25_oracle(&docs, field, q, config, 15);
                assert_eq!(
                    got.len(),
                    expected.len(),
                    "hit count mismatch for field={field} query={q}"
                );
                for (g, (exp_id, exp_score)) in got.iter().zip(expected.iter()) {
                    assert_eq!(&g.doc_id, exp_id);
                    assert!(
                        (g.score - exp_score).abs() <= 1e-5,
                        "score mismatch for {} ({}): got {}, expected {}",
                        g.doc_id,
                        q,
                        g.score,
                        exp_score
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn block_max_wand_prunes_blocks_and_never_downloads_full_postings_bin() {
        // Create 2000 docs across 64 clusters:
        // Docs 0..10 and 1990..2000 have rare term "needle" + "common" (very high score -> sets top-5 threshold).
        // Docs 10..1990 only have low-IDF "common" + long padding, so Block-Max WAND prunes
        // almost all 16 blocks of "common" without decoding them!
        let mut rng = ChaCha8Rng::seed_from_u64(9001);
        let mut docs = Vec::with_capacity(2000);
        for i in 0..2000 {
            let body = if !(10..1990).contains(&i) {
                "needle needle needle needle common".to_string()
            } else {
                let filler = "pad ".repeat(60);
                format!("{filler} common")
            };
            let mut attrs = BTreeMap::new();
            attrs.insert("body".to_string(), AttrValue::String(body));
            docs.push(IndexDocument {
                doc_id: format!("doc-{i:05}"),
                wal_seq: (i as u64) + 1,
                vector: vec![
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                ],
                attributes: attrs,
            });
        }

        let schema = NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes: BTreeMap::new(), // Test auto-init schema inference!
        };
        let config = Bm25Config::default();
        let (store, ptr) = build_and_upload_test_corpus(&docs, &schema, config, 64).await;
        let postings_size = store
            .get(&index_file_key(&ptr.prefix, "postings.bin"))
            .await
            .unwrap()
            .bytes
            .len() as u64;

        store.reset_metrics();
        let reader = Bm25IndexReader::new(Arc::clone(&store));
        let res = reader
            .search_bm25_with_options(&ptr, "body", "needle common", 1.0, 5, true, false)
            .await
            .unwrap();

        let expected = naive_bm25_oracle(&docs, "body", "needle common", config, 5);
        assert_eq!(res.hits.len(), 5);
        for (h, (exp_id, exp_score)) in res.hits.iter().zip(expected.iter()) {
            assert_eq!(&h.doc_id, exp_id);
            assert!((h.score - exp_score).abs() <= 1e-5);
            assert!(h.attributes.is_some());
            assert!(h.vector.is_none());
        }

        assert!(
            res.blocks_pruned > 0,
            "expected Block-Max WAND to prune trailing low-score blocks, decoded={}, pruned={}",
            res.blocks_decoded,
            res.blocks_pruned
        );

        let snap = store.snapshot();
        assert_eq!(
            snap.get_count, 2,
            "expected only bm25_dict.bin + centroids.bin full gets, got {}",
            snap.get_count
        );
        // Only <= 5 clusters in postings.bin (out of 64) should be range-read.
        assert!(
            res.bytes_read < postings_size / 2,
            "expected selective range reads, bytes_read={}, postings_size={}",
            res.bytes_read,
            postings_size
        );
    }

    #[tokio::test]
    async fn bit_flip_and_truncation_corruption_returns_corrupt_data() {
        let mut docs = Vec::new();
        for i in 0..20 {
            let mut attrs = BTreeMap::new();
            attrs.insert(
                "body".to_string(),
                AttrValue::String(format!("alpha beta gamma doc {i}")),
            );
            docs.push(IndexDocument {
                doc_id: format!("d-{i:03}"),
                wal_seq: (i as u64) + 1,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                attributes: attrs,
            });
        }
        let schema = test_schema_with_fts();
        let (store, ptr) =
            build_and_upload_test_corpus(&docs, &schema, Bm25Config::default(), 4).await;

        let dict_raw = store
            .get(&index_file_key(&ptr.prefix, "bm25_dict.bin"))
            .await
            .unwrap()
            .bytes
            .to_vec();
        for i in [0, 10, dict_raw.len() / 2, dict_raw.len() - 1] {
            let mut bad = dict_raw.clone();
            bad[i] ^= 0x01;
            let err = Bm25Dict::decode("bm25_dict.bin", &bad).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }
        for len in 0..dict_raw.len() {
            let err = Bm25Dict::decode("bm25_dict.bin", &dict_raw[..len]).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }

        let dict = Bm25Dict::decode("bm25_dict.bin", &dict_raw).unwrap();
        let postings_raw = store
            .get(&index_file_key(&ptr.prefix, "bm25_postings.bin"))
            .await
            .unwrap()
            .bytes
            .to_vec();
        verify_bm25_postings_file("bm25_postings.bin", &postings_raw, Some(&dict)).unwrap();

        // Corrupt a single term's block_crc / block body and verify decode_bm25_block fails.
        let alpha = dict.lookup_term("body", "alpha").unwrap();
        let term_slice = &postings_raw[alpha.postings_offset as usize
            ..(alpha.postings_offset as usize + alpha.postings_len as usize)];
        for i in 0..term_slice.len() {
            let mut bad_block = term_slice.to_vec();
            bad_block[i] ^= 0x40;
            let err = decode_bm25_block("bm25_postings.bin", &bad_block).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "bit flip at {i} did not return CorruptData: {err:?}"
            );
        }

        // Corrupt file-level footer CRC on bm25_postings.bin
        let mut bad_postings = postings_raw.clone();
        let last = bad_postings.len() - 1;
        bad_postings[last] ^= 0x01;
        let err =
            verify_bm25_postings_file("bm25_postings.bin", &bad_postings, Some(&dict)).unwrap_err();
        assert!(matches!(err, FloeError::CorruptData { .. }));

        // Corrupt the live store's term posting block and verify Bm25IndexReader returns CorruptData.
        let corrupt_store = Arc::new(InMemoryObjectStore::new());
        corrupt_store
            .put(
                &index_file_key(&ptr.prefix, "bm25_dict.bin"),
                Bytes::from(dict_raw),
            )
            .await
            .unwrap();
        let mut bad_file = postings_raw;
        bad_file[alpha.postings_offset as usize + 19] ^= 0xFF;
        corrupt_store
            .put(
                &index_file_key(&ptr.prefix, "bm25_postings.bin"),
                Bytes::from(bad_file),
            )
            .await
            .unwrap();
        let corrupt_reader = Bm25IndexReader::new(corrupt_store);
        let err = corrupt_reader
            .search_bm25(&ptr, "body", "alpha", 5)
            .await
            .unwrap_err();
        assert!(matches!(err, FloeError::CorruptData { .. }));
    }

    #[tokio::test]
    async fn empty_index_and_score_bm25_document_with_cache() {
        let schema = test_schema_with_fts();
        let empty = build_bm25_index(&[], &schema, Bm25Config::default()).unwrap();
        assert_eq!(empty.total_docs, 0);
        assert_eq!(empty.term_count, 0);
        let decoded_empty = Bm25Dict::decode("bm25_dict.bin", &empty.dict_bytes).unwrap();
        assert_eq!(decoded_empty.total_docs, 0);

        let mut docs = Vec::new();
        for i in 0..30 {
            let mut attrs = BTreeMap::new();
            attrs.insert(
                "body".to_string(),
                AttrValue::String(format!("rust floe vector storage doc {i}")),
            );
            docs.push(IndexDocument {
                doc_id: format!("doc-{i:02}"),
                wal_seq: (i as u64) + 1,
                vector: vec![1.0, 0.0, 0.0, 0.0],
                attributes: attrs,
            });
        }
        let (store, ptr) =
            build_and_upload_test_corpus(&docs, &schema, Bm25Config::default(), 4).await;
        let cache = Arc::new(floe_cache::TieredCacheObjectStore::with_ram_only(
            Arc::clone(&store),
            4 * 1024 * 1024,
        ));
        let reader = Bm25IndexReader::with_cache(Arc::clone(&store), cache);
        let (dict, _, _, _) = reader.load_dict(&ptr).await.unwrap();
        let stats = dict.corpus_stats();

        let qterms = query_term_counts("rust storage");
        let mut dfs = BTreeMap::new();
        for qt in qterms.keys() {
            if let Some(entry) = dict.lookup_term("body", qt) {
                dfs.insert(qt.clone(), entry.df);
            }
        }
        let res = reader
            .search_bm25_with_options(&ptr, "body", "rust storage", 1.5, 5, true, true)
            .await
            .unwrap();
        assert_eq!(res.hits.len(), 5);
        for hit in &res.hits {
            let attrs = hit.attributes.as_ref().unwrap();
            let direct = score_bm25_document(attrs, "body", &qterms, 1.5, &stats, &dfs);
            assert!((hit.score - direct).abs() <= 1e-5);
            assert!(hit.vector.is_some());
        }
    }

    #[tokio::test]
    async fn pure_vector_skips_doc_locator_and_v2_sharded_bm25_resolves_cluster_keys() {
        // 1. Pure-vector schema (no FTS fields) must write doc_locator_len == 0.
        let mut pure_vec_attrs = BTreeMap::new();
        pure_vec_attrs.insert(
            "cat".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        let pure_schema = NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes: pure_vec_attrs,
        };
        let mut attr_map = BTreeMap::new();
        attr_map.insert("cat".to_string(), AttrValue::String("a".to_string()));
        let recs: Vec<FtsDocRecord<'_>> = (0..100u32)
            .map(|i| FtsDocRecord {
                internal_id: i,
                cluster_id: 0,
                local_slot: i,
                wal_seq: i as u64 + 1,
                attributes: &attr_map,
            })
            .collect();
        let built_pure = build_bm25_index(&recs, &pure_schema, Bm25Config::default()).unwrap();
        let dict_pure = Bm25Dict::decode("bm25_dict.bin", &built_pure.dict_bytes).unwrap();
        assert!(dict_pure.fields.is_empty());
        assert_eq!(dict_pure.doc_locator_len, 0);
        assert_eq!(built_pure.postings_bytes.len(), 20); // 16B header + 4B CRC32C only!

        // 2. v2 cluster-sharded postings resolution via distinct .pst keys with non-matching internal_ids.
        let mut docs = Vec::new();
        for i in 0..24 {
            let mut attrs = BTreeMap::new();
            attrs.insert(
                "body".to_string(),
                AttrValue::String(if i == 17 {
                    "sharded needle cluster".to_string()
                } else {
                    format!("background text doc {i}")
                }),
            );
            docs.push(IndexDocument {
                doc_id: format!("sh-{i:02}"),
                wal_seq: (i as u64) + 10,
                vector: vec![
                    (i % 4 == 0) as u8 as f32,
                    (i % 4 == 1) as u8 as f32,
                    (i % 4 == 2) as u8 as f32,
                    (i % 4 == 3) as u8 as f32,
                ],
                attributes: attrs,
            });
        }
        let schema = test_schema_with_fts();
        let sharded = floe_index_vec::build_sharded_ivf_index(
            "fts_sharded",
            &docs,
            4,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 10,
                seed: 7,
            },
            true,
            floe_index_vec::DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        // Assign dense 0..doc_count bm25 internal_ids (intentionally different from block.internal_ids order!)
        let mut fts_records = Vec::with_capacity(docs.len());
        let mut next_bm25_id = 0u32;
        for block in sharded.blocks.iter().rev() {
            for slot in 0..block.doc_count() {
                fts_records.push(FtsDocRecord {
                    internal_id: next_bm25_id,
                    cluster_id: block.cluster_id,
                    local_slot: slot as u32,
                    wal_seq: block.wal_seqs[slot],
                    attributes: &block.attributes[slot],
                });
                next_bm25_id += 1;
            }
        }
        let built_bm25 = build_bm25_index(&fts_records, &schema, Bm25Config::default()).unwrap();

        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/fts_sharded/indexes/01SHARDED00000000000000000";
        store
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                sharded.centroids_bytes,
            )
            .await
            .unwrap();
        for obj in sharded.objects_to_upload {
            store.put_if_not_exists(&obj.key, obj.bytes).await.unwrap();
        }
        store
            .put_if_not_exists(
                &index_file_key(prefix, "bm25_dict.bin"),
                built_bm25.dict_bytes,
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(prefix, "bm25_postings.bin"),
                built_bm25.postings_bytes,
            )
            .await
            .unwrap();

        let ptr = IndexPointer {
            index_id: "01SHARDED00000000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 34,
            doc_count: sharded.doc_count,
            cluster_count: sharded.cluster_count,
        };
        let reader = Bm25IndexReader::new(Arc::clone(&store));
        let hits = reader
            .search_bm25(&ptr, "body", "sharded needle", 5)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, "sh-17");
    }
}
