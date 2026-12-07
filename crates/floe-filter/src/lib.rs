//! Floe cluster-aware Roaring Bitmap attribute index and filter evaluator.

pub mod builder;
pub mod eval;
pub mod format;
pub mod reader;

pub use builder::{build_attrs_index, select_filterable_fields, AttrClusterInput, BuiltAttrsIndex};
pub use eval::{collect_referenced_fields, eval_filter};
pub use format::{
    verify_attrs_file, AttrClusterBlockSlice, AttrClusterDirEntry, AttrFieldSchema,
    ClusterFieldSummary, DecodedClusterField, LoadedAttrSummary, StringBloom256,
    ATTRS_CLUSTER_BLOCK_HEADER_LEN, BLOOM_BYTES, CLUSTER_DIR_ENTRY_LEN,
};
pub use reader::{dynamic_n_probe, FilterEvalResult, FilterIndexReader, SummaryLoadResult};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use floe_core::{
        index_file_key, AttrValue, AttributeSchema, AttributeType, DistanceMetric, FilterExpr,
        FloeError, IndexPointer, NamespaceSchema,
    };
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, ObjectStore};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::*;

    fn test_schema() -> NamespaceSchema {
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "tenant".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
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
            "age".to_string(),
            AttributeSchema {
                attr_type: AttributeType::I64,
                filterable: true,
                fts: false,
            },
        );
        attributes.insert(
            "score".to_string(),
            AttributeSchema {
                attr_type: AttributeType::F64,
                filterable: true,
                fts: false,
            },
        );
        attributes.insert(
            "active".to_string(),
            AttributeSchema {
                attr_type: AttributeType::Bool,
                filterable: true,
                fts: false,
            },
        );
        attributes.insert(
            "raw_note".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes,
        }
    }

    fn build_sample_clusters() -> Vec<(u32, Vec<BTreeMap<String, AttrValue>>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let mut clusters = Vec::new();
        for cid in 0..8u32 {
            let mut docs = Vec::new();
            for slot in 0..25usize {
                let mut m = BTreeMap::new();
                // Cluster 0..3 have tenant-a / tenant-b; cluster 4..7 have tenant-c / tenant-d
                let tenant = if cid < 4 {
                    if slot % 2 == 0 {
                        "tenant-a"
                    } else {
                        "tenant-b"
                    }
                } else if slot % 2 == 0 {
                    "tenant-c"
                } else {
                    "tenant-d"
                };
                m.insert("tenant".to_string(), AttrValue::String(tenant.to_string()));
                m.insert(
                    "tags".to_string(),
                    AttrValue::StringList(vec![
                        format!("c{cid}"),
                        if slot % 5 == 0 {
                            "vip".to_string()
                        } else {
                            "std".to_string()
                        },
                    ]),
                );
                // Cluster 0..3 have age in 10..40; cluster 4..7 have age in 100..150 (with some nulls)
                if slot != 24 {
                    let age = if cid < 4 {
                        rng.random_range(10..=40)
                    } else {
                        rng.random_range(100..=150)
                    };
                    m.insert("age".to_string(), AttrValue::Int(age));
                }
                let score = (cid as f64) * 10.0 + (slot as f64) * 0.25;
                m.insert("score".to_string(), AttrValue::Float(score));
                m.insert("active".to_string(), AttrValue::Bool(cid % 2 == 0));
                m.insert(
                    "raw_note".to_string(),
                    AttrValue::String(format!("note-{cid}-{slot}")),
                );
                docs.push(m);
            }
            clusters.push((cid, docs));
        }
        clusters
    }

    #[tokio::test]
    async fn attrs_two_wave_pruning_and_exact_eval_parity() {
        let clusters = build_sample_clusters();
        let inputs: Vec<AttrClusterInput<'_>> = clusters
            .iter()
            .map(|(cid, docs)| AttrClusterInput {
                cluster_id: *cid,
                attributes: docs,
            })
            .collect();

        let schema = test_schema();
        let built = build_attrs_index(&inputs, &schema).unwrap();
        assert_eq!(built.cluster_count, 8);
        assert_eq!(built.field_count, 5); // raw_note has filterable: false

        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/test/indexes/01ATTRS0000000000000000000";
        store
            .put_if_not_exists(&index_file_key(prefix, "attrs.bin"), built.bytes.clone())
            .await
            .unwrap();

        let ptr = IndexPointer {
            index_id: "01ATTRS0000000000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: 200,
            cluster_count: 8,
        };

        let reader = FilterIndexReader::new(Arc::clone(&store));
        let sum_res = reader.load_summary(&ptr).await.unwrap();
        assert_eq!(sum_res.obj_store_rtts, 1);

        let exprs = vec![
            FilterExpr::Eq("tenant".into(), AttrValue::String("tenant-a".into())),
            FilterExpr::Ne("tenant".into(), AttrValue::String("tenant-a".into())),
            FilterExpr::In(
                "tags".into(),
                vec![
                    AttrValue::String("vip".into()),
                    AttrValue::String("c7".into()),
                ],
            ),
            FilterExpr::Lt("age".into(), AttrValue::Int(25)),
            FilterExpr::Lte("age".into(), AttrValue::Int(40)),
            FilterExpr::Gt("age".into(), AttrValue::Int(120)),
            FilterExpr::Gte("score".into(), AttrValue::Float(60.5)),
            FilterExpr::Eq("score".into(), AttrValue::Int(60)), // Int/Float cross-type
            FilterExpr::Eq("age".into(), AttrValue::Float(25.0)), // Float/Int cross-type
            FilterExpr::Eq("age".into(), AttrValue::Null),
            FilterExpr::And(vec![
                FilterExpr::Eq("active".into(), AttrValue::Bool(true)),
                FilterExpr::Gt("age".into(), AttrValue::Int(100)),
            ]),
            FilterExpr::Or(vec![
                FilterExpr::Eq("tenant".into(), AttrValue::String("tenant-a".into())),
                FilterExpr::Gte("score".into(), AttrValue::Float(75.0)),
            ]),
            FilterExpr::Not(Box::new(FilterExpr::Gt("age".into(), AttrValue::Int(50)))),
            FilterExpr::Not(Box::new(FilterExpr::Eq(
                "tenant".into(),
                AttrValue::String("tenant-c".into()),
            ))),
        ];

        // Verify Wave-1 pruning on selective expressions
        let p_tenant_a = reader.prune_clusters(&sum_res.summary, &exprs[0]);
        for cid in 4..8u32 {
            assert!(
                !p_tenant_a.contains(cid),
                "cluster {cid} should be pruned by Wave-1 Bloom for tenant-a"
            );
        }
        let p_age_gt_120 = reader.prune_clusters(&sum_res.summary, &exprs[5]);
        for cid in 0..4u32 {
            assert!(
                !p_age_gt_120.contains(cid),
                "cluster {cid} should be pruned by Wave-1 min/max for age > 120"
            );
        }
        let p_not_gt_50 = reader.prune_clusters(&sum_res.summary, &exprs[12]);
        for cid in 0..4u32 {
            assert!(p_not_gt_50.contains(cid));
        }

        // Verify Wave-2 evaluation matches naive eval_filter 100% across every cluster and slot!
        for expr in &exprs {
            let candidates: Vec<u32> = reader
                .prune_clusters(&sum_res.summary, expr)
                .iter()
                .collect();
            let eval_res = reader
                .eval_clusters(&ptr, &sum_res.summary, &candidates, expr)
                .await
                .unwrap();

            for (cid, docs) in &clusters {
                let cluster_allowed = eval_res.mask.allowed_clusters.contains(*cid);
                let slots_opt = eval_res.mask.per_cluster_slots.get(cid);
                for (slot, attrs) in docs.iter().enumerate() {
                    let expected = eval_filter(expr, attrs);
                    let got = cluster_allowed
                        && slots_opt.map(|bm| bm.contains(slot as u32)).unwrap_or(true);
                    assert_eq!(
                        got, expected,
                        "mismatch for expr={expr:?} cluster={cid} slot={slot}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn non_filterable_field_and_large_summary_multi_range_read() {
        // Test large summary (> 64KB) triggering 2nd range read in load_summary, plus
        // non-filterable field fallback in Wave 1/Wave 2.
        let mut clusters_data = Vec::new();
        for cid in 0..1600u32 {
            let mut m = BTreeMap::new();
            m.insert(
                "tenant".to_string(),
                AttrValue::String(format!("t-{}", cid % 100)),
            );
            m.insert("age".to_string(), AttrValue::Int(cid as i64));
            m.insert(
                "raw_note".to_string(),
                AttrValue::String(if cid == 5 { "special" } else { "normal" }.to_string()),
            );
            clusters_data.push((cid, vec![m]));
        }
        let inputs: Vec<AttrClusterInput<'_>> = clusters_data
            .iter()
            .map(|(cid, docs)| AttrClusterInput {
                cluster_id: *cid,
                attributes: docs,
            })
            .collect();
        let built = build_attrs_index(&inputs, &test_schema()).unwrap();
        assert!(built.summary_len > 65_536);

        let store = Arc::new(InMemoryObjectStore::new());
        let prefix = "namespaces/test/indexes/01LARGEATTRS00000000000000";
        store
            .put_if_not_exists(&index_file_key(prefix, "attrs.bin"), built.bytes)
            .await
            .unwrap();
        let ptr = IndexPointer {
            index_id: "01LARGEATTRS00000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1600,
            doc_count: 1600,
            cluster_count: 1600,
        };

        let reader = FilterIndexReader::new(Arc::clone(&store));
        let sum_res = reader.load_summary(&ptr).await.unwrap();
        assert_eq!(sum_res.summary.cluster_count, 1600);
        assert_eq!(sum_res.obj_store_rtts, 2);

        // Mixed filterable + non-filterable field: Wave 1 still prunes using `age < 10`,
        // and Wave 2 leaves post-fetch evaluation to handle `raw_note == "special"`.
        let expr = FilterExpr::And(vec![
            FilterExpr::Lt("age".into(), AttrValue::Int(10)),
            FilterExpr::Eq("raw_note".into(), AttrValue::String("special".into())),
        ]);
        let candidates: Vec<u32> = reader
            .prune_clusters(&sum_res.summary, &expr)
            .iter()
            .collect();
        assert_eq!(candidates.len(), 10);
        let eval_res = reader
            .eval_clusters(&ptr, &sum_res.summary, &candidates, &expr)
            .await
            .unwrap();
        assert_eq!(eval_res.mask.allowed_clusters.len(), 10);
    }

    #[test]
    fn dynamic_n_probe_expands_under_high_selectivity() {
        assert_eq!(dynamic_n_probe(16, 256, 0, 0, 0, 10), 0);
        assert_eq!(dynamic_n_probe(16, 256, 256, 0, 0, 10), 16);
        // When Wave 1 pruned 256 -> 32 clusters, ratio = 8x => scales 16 up to 32 (capped by candidates)
        assert_eq!(dynamic_n_probe(16, 256, 32, 0, 0, 10), 32);
        // When Wave 2 finds only 2 matching docs across 16 probed clusters, expands n_probe
        let expanded = dynamic_n_probe(16, 256, 256, 2, 16, 10);
        assert!((64..=256).contains(&expanded));
    }

    #[tokio::test]
    async fn bit_flip_and_truncation_corruption_returns_corrupt_data() {
        let clusters = build_sample_clusters();
        let inputs: Vec<AttrClusterInput<'_>> = clusters
            .iter()
            .map(|(cid, docs)| AttrClusterInput {
                cluster_id: *cid,
                attributes: docs,
            })
            .collect();
        let built = build_attrs_index(&inputs, &test_schema()).unwrap();
        let raw = built.bytes.to_vec();

        let summary = verify_attrs_file("attrs.bin", &raw).unwrap();

        // Corrupt Wave-1 summary bytes and file footer
        for idx in [
            0,
            15,
            25,
            (summary.summary_total_len as usize) - 1,
            raw.len() - 1,
        ] {
            let mut bad = raw.clone();
            bad[idx] ^= 0x01;
            let err = verify_attrs_file("attrs.bin", &bad).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "bit flip at {idx} did not return CorruptData: {err:?}"
            );
        }

        // Corrupt Wave-2 cluster block CRC
        let dir0 = summary.directory[0];
        let mut bad_block_file = raw.clone();
        bad_block_file[dir0.cluster_block_offset as usize + 14] ^= 0x80;
        let err = verify_attrs_file("attrs.bin", &bad_block_file).unwrap_err();
        assert!(matches!(err, FloeError::CorruptData { .. }));

        // Truncated summary
        for len in [0, 10, 27, (summary.summary_total_len as usize) - 1] {
            let err = LoadedAttrSummary::decode("attrs.bin", &raw[..len]).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }
    }

    #[tokio::test]
    async fn empty_clusters_and_schemaless_inference_with_cache() {
        let empty_schema = NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes: BTreeMap::new(),
        };
        let empty_built = build_attrs_index(&[], &empty_schema).unwrap();
        assert_eq!(empty_built.cluster_count, 0);
        verify_attrs_file("attrs.bin", &empty_built.bytes).unwrap();

        let mut d0 = BTreeMap::new();
        d0.insert("kind".to_string(), AttrValue::String("a".into()));
        d0.insert("num".to_string(), AttrValue::Int(10));
        let mut d1 = BTreeMap::new();
        d1.insert("kind".to_string(), AttrValue::String("b".into()));
        d1.insert("num".to_string(), AttrValue::Float(12.5));
        let docs = vec![d0, d1];
        let inputs = vec![AttrClusterInput {
            cluster_id: 0,
            attributes: &docs,
        }];
        let built = build_attrs_index(&inputs, &empty_schema).unwrap();
        assert_eq!(built.field_count, 2);

        let store = Arc::new(InMemoryObjectStore::new());
        let prefix = "namespaces/test/indexes/01SCHEMALESS00000000000000";
        store
            .put_if_not_exists(&index_file_key(prefix, "attrs.bin"), built.bytes)
            .await
            .unwrap();
        let ptr = IndexPointer {
            index_id: "01SCHEMALESS00000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 2,
            doc_count: 2,
            cluster_count: 1,
        };

        let cache = Arc::new(floe_cache::TieredCacheObjectStore::with_ram_only(
            Arc::clone(&store),
            1024 * 1024,
        ));
        let reader = FilterIndexReader::with_cache(store, cache);
        let sum = reader.load_summary(&ptr).await.unwrap();
        let expr = FilterExpr::Gt("num".into(), AttrValue::Int(11));
        let cands: Vec<u32> = reader.prune_clusters(&sum.summary, &expr).iter().collect();
        assert_eq!(cands, vec![0]);
        let eval = reader
            .eval_clusters(&ptr, &sum.summary, &cands, &expr)
            .await
            .unwrap();
        assert_eq!(
            eval.mask
                .per_cluster_slots
                .get(&0)
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![1]
        );
    }

    #[tokio::test]
    async fn not_and_mixed_filterable_unknown_has_zero_false_negatives() {
        let clusters = build_sample_clusters();
        let inputs: Vec<AttrClusterInput<'_>> = clusters
            .iter()
            .map(|(cid, docs)| AttrClusterInput {
                cluster_id: *cid,
                attributes: docs,
            })
            .collect();
        let built = build_attrs_index(&inputs, &test_schema()).unwrap();

        let store = Arc::new(InMemoryObjectStore::new());
        let prefix = "namespaces/test/indexes/01NOTAND000000000000000000";
        store
            .put_if_not_exists(&index_file_key(prefix, "attrs.bin"), built.bytes)
            .await
            .unwrap();
        let ptr = IndexPointer {
            index_id: "01NOTAND000000000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: 200,
            cluster_count: 8,
        };
        let reader = FilterIndexReader::new(store);
        let sum = reader.load_summary(&ptr).await.unwrap();

        let expr = FilterExpr::Not(Box::new(FilterExpr::And(vec![
            FilterExpr::Eq("tenant".into(), AttrValue::String("tenant-a".into())),
            FilterExpr::Eq("raw_note".into(), AttrValue::String("note-0-0".into())),
        ])));
        let cands: Vec<u32> = reader.prune_clusters(&sum.summary, &expr).iter().collect();
        let eval = reader
            .eval_clusters(&ptr, &sum.summary, &cands, &expr)
            .await
            .unwrap();

        for (cid, docs) in &clusters {
            let cluster_allowed = eval.mask.allowed_clusters.contains(*cid);
            let slots_opt = eval.mask.per_cluster_slots.get(cid);
            for (slot, attrs) in docs.iter().enumerate() {
                if eval_filter(&expr, attrs) {
                    let allowed = cluster_allowed
                        && slots_opt.map(|bm| bm.contains(slot as u32)).unwrap_or(true);
                    assert!(
                        allowed,
                        "false negative for Not(And([filterable, unknown])) at cluster={cid} slot={slot}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn schemaless_mixed_type_field_omitted_and_roaring_oob_rejected() {
        let empty_schema = NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes: BTreeMap::new(),
        };
        let mut d0 = BTreeMap::new();
        d0.insert("mixed".to_string(), AttrValue::Int(42));
        d0.insert("clean".to_string(), AttrValue::String("ok".into()));
        let mut d1 = BTreeMap::new();
        d1.insert("mixed".to_string(), AttrValue::String("hello".into()));
        d1.insert("clean".to_string(), AttrValue::String("ok".into()));

        let docs = vec![d0, d1];
        let inputs = vec![AttrClusterInput {
            cluster_id: 0,
            attributes: &docs,
        }];
        let built = build_attrs_index(&inputs, &empty_schema).unwrap();
        assert_eq!(built.field_count, 1);

        let store = Arc::new(InMemoryObjectStore::new());
        let prefix = "namespaces/test/indexes/01MIXED0000000000000000000";
        store
            .put_if_not_exists(&index_file_key(prefix, "attrs.bin"), built.bytes)
            .await
            .unwrap();
        let ptr = IndexPointer {
            index_id: "01MIXED0000000000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 2,
            doc_count: 2,
            cluster_count: 1,
        };
        let reader = FilterIndexReader::new(store);
        let sum = reader.load_summary(&ptr).await.unwrap();
        let expr = FilterExpr::Eq("mixed".into(), AttrValue::Int(42));
        let cands: Vec<u32> = reader.prune_clusters(&sum.summary, &expr).iter().collect();
        assert_eq!(cands, vec![0]);
        let eval = reader
            .eval_clusters(&ptr, &sum.summary, &cands, &expr)
            .await
            .unwrap();
        assert!(eval.mask.allowed_clusters.contains(0));

        // Out-of-bounds RoaringBitmap slot (>= doc_count) with valid block_crc -> CorruptData.
        let mut bm = roaring::RoaringBitmap::new();
        bm.insert(5);
        let mut bm_bytes = Vec::new();
        bm.serialize_into(&mut bm_bytes).unwrap();
        let mut block = Vec::new();
        block.extend_from_slice(&0u32.to_le_bytes());
        block.extend_from_slice(&2u32.to_le_bytes());
        block.extend_from_slice(&0u32.to_le_bytes());
        block.extend_from_slice(&16u32.to_le_bytes());
        block.extend_from_slice(&(bm_bytes.len() as u32).to_le_bytes());
        block.extend_from_slice(&bm_bytes);
        block.extend_from_slice(&0u32.to_le_bytes());
        let mut h = floe_core::Crc32cHasher::new();
        h.update(&block);
        let crc = h.finalize();
        block[8..12].copy_from_slice(&crc.to_le_bytes());

        let view = AttrClusterBlockSlice::decode(
            "attrs.bin",
            &block,
            &sum.summary.fields,
            Some(0),
            Some(2),
        )
        .unwrap();
        let err = view.decode_field(0).unwrap_err();
        assert!(matches!(err, FloeError::CorruptData { .. }));
    }
}
