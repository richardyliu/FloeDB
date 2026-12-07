use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use floe_bench::step1::{compute_recall_at_k, generate_unit_vector};
use floe_bench::step5::{
    generate_hybrid_corpus, hybrid_schema, independent_naive_bm25_oracle,
    measure_index_storage_sizes, KeyTrackingObjectStore,
};
use floe_core::{
    index_file_key, score_vector, AttrValue, AttributeSchema, AttributeType, ConsistencyLevel,
    DistanceMetric, DocId, Document, FilterExpr, FloeError, FusionStrategy, NamespaceSchema,
    QueryRequest, TextQuery,
};
use floe_filter::{eval_filter, verify_attrs_file, LoadedAttrSummary};
use floe_index_fts::{decode_bm25_block, verify_bm25_postings_file, Bm25Dict, Bm25IndexReader};
use floe_index_vec::IvfBuildConfig;
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use tempfile::tempdir;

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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate5_bm25_matches_naive_exact_oracle_within_1e5() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::new(tracked));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "gate5_bm25_oracle";
    let dim = 8usize;
    let mut attrs_schema = BTreeMap::new();
    attrs_schema.insert(
        "title".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    attrs_schema.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    attrs_schema.insert(
        "tags".to_string(),
        AttributeSchema {
            attr_type: AttributeType::StringList,
            filterable: true,
            fts: true,
        },
    );

    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: attrs_schema,
            },
        )
        .await
        .expect("create ns");

    // 2,500 docs across 256 clusters with varying field lengths, multiple FTS fields,
    // and rare needle terms so Block-Max WAND pruning activates on indexed queries.
    let vocab = [
        "rust",
        "storage",
        "vector",
        "cache",
        "wal",
        "index",
        "bm25",
        "wand",
        "roaring",
        "simd",
        "spfresh",
        "pufferfish",
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(2026120651);
    let n_docs = 2_500usize;
    let mut docs = Vec::with_capacity(n_docs);
    for i in 0..n_docs {
        let mut body_words = Vec::new();
        if !(12..2488).contains(&i) {
            body_words.push("needle");
            body_words.push("needle");
            body_words.push("needle");
            body_words.push("common");
            body_words.push("rust");
        } else {
            let len = rng.random_range(4..48);
            for _ in 0..len {
                body_words.push(vocab[rng.random_range(0..vocab.len())]);
            }
            if i % 3 != 0 {
                body_words.push("common");
            }
        }
        let title = format!(
            "Entry {} {} {}",
            i,
            vocab[i % vocab.len()],
            if i % 11 == 0 { "rust" } else { "floe" }
        );
        let tags = vec![
            vocab[i % vocab.len()].to_string(),
            vocab[(i * 5 + 1) % vocab.len()].to_string(),
        ];

        docs.push(make_doc(
            &format!("doc-{i:04}"),
            generate_unit_vector(&mut rng, dim),
            vec![
                ("title", AttrValue::String(title)),
                ("body", AttrValue::String(body_words.join(" "))),
                ("tags", AttrValue::StringList(tags)),
            ],
        ));
    }

    for chunk in docs.chunks(500) {
        engine.upsert(ns, chunk.to_vec()).await.expect("upsert");
    }

    let query_cases: [(&str, &str, f32); 8] = [
        ("body", "rust", 1.0),
        ("body", "rust storage cache", 1.0),
        ("body", "rust rust vector", 1.0),
        ("body", "needle common", 2.5),
        ("title", "rust floe", 1.75),
        ("tags", "spfresh", 1.0),
        ("tags", "rust simd", 3.0),
        ("body", "missing_term_xyz", 1.0),
    ];

    // Part A: WAL-only (before BackgroundIndexer runs) MUST match naive BM25 oracle <= 1e-5.
    for &(field, qtext, boost) in &query_cases {
        let expected = independent_naive_bm25_oracle(&docs, field, qtext, boost, 15, None);
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: None,
                text_query: Some(TextQuery {
                    field: field.to_string(),
                    query: qtext.to_string(),
                    boost: Some(boost),
                }),
                filter: None,
                top_k: 15,
                n_probe: None,
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("wal-only bm25 query");
        assert_eq!(
            resp.hits.len(),
            expected.len(),
            "WAL-only hit count mismatch field={field} q={qtext}"
        );
        for (hit, (exp_id, exp_score)) in resp.hits.iter().zip(expected.iter()) {
            assert_eq!(&hit.id, exp_id);
            assert!(
                (hit.score - exp_score).abs() <= 1e-5,
                "WAL-only BM25 score delta > 1e-5 for {}: got={} expected={}",
                hit.id,
                hit.score,
                exp_score
            );
        }
    }

    // Part B: Indexed (256 clusters) MUST match naive BM25 oracle <= 1e-5 AND read < 5% postings.bin.
    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(256),
                max_iters: 5,
                seed: 2026120651,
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
    assert_eq!(ptr.cluster_count, 256);

    let postings_total_bytes = measure_index_storage_sizes(store.inner().inner(), &ptr)
        .await
        .expect("postings len")
        .postings_total_bytes;

    for &(field, qtext, boost) in &query_cases {
        let expected_all =
            independent_naive_bm25_oracle(&docs, field, qtext, boost, docs.len(), None);
        let expected = &expected_all[..expected_all.len().min(15)];
        let oracle_score_by_id: HashMap<&str, f32> = expected_all
            .iter()
            .map(|(id, score)| (id.as_str(), *score))
            .collect();
        store.reset_metrics();
        store.inner().reset_key_stats();

        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: None,
                text_query: Some(TextQuery {
                    field: field.to_string(),
                    query: qtext.to_string(),
                    boost: Some(boost),
                }),
                filter: None,
                top_k: 15,
                n_probe: None,
                consistency: ConsistencyLevel::Strong,
                include_attributes: true,
                include_vectors: false,
            })
            .await
            .expect("indexed bm25 query");

        assert_eq!(
            resp.hits.len(),
            expected.len(),
            "Indexed hit count mismatch field={field} q={qtext}"
        );
        // Every rank must match the exact oracle score within 1e-5, and each returned doc_id
        // must itself have that exact oracle score (correctly handling tie groups when v2
        // cluster-sharded BM25 doc_ids are ordered by cluster rather than lexicographic doc_id).
        for (rank, (hit, (_exp_id, exp_score))) in resp.hits.iter().zip(expected.iter()).enumerate()
        {
            assert!(
                (hit.score - exp_score).abs() <= 1e-5,
                "Indexed BM25 rank-{rank} score delta > 1e-5 for {} (field={field}, q={qtext}): got={} expected={}",
                hit.id,
                hit.score,
                exp_score
            );
            let true_doc_score = oracle_score_by_id
                .get(hit.id.as_str())
                .copied()
                .unwrap_or_else(|| {
                    panic!(
                        "Indexed BM25 returned non-matching doc {} (field={field}, q={qtext})",
                        hit.id
                    )
                });
            assert!(
                (true_doc_score - hit.score).abs() <= 1e-5,
                "Indexed BM25 hydrated doc {} has true score {true_doc_score} != returned {} (field={field}, q={qtext})",
                hit.id,
                hit.score
            );
        }
        // Every strictly-above-cutoff oracle doc (not tied at the top-15 boundary) MUST appear.
        if let Some(&(_, cutoff_score)) = expected.last() {
            let returned_ids: HashSet<&str> = resp.hits.iter().map(|h| h.id.as_str()).collect();
            for (exp_id, exp_score) in expected {
                if *exp_score > cutoff_score + 1e-5 {
                    assert!(
                        returned_ids.contains(exp_id.as_str()),
                        "Indexed BM25 missed strictly-above-cutoff doc {exp_id} (score={exp_score} > cutoff={cutoff_score}, field={field}, q={qtext})"
                    );
                }
            }
        }

        let pst_io = store.inner().stats_for_postings();
        assert_eq!(
            pst_io.get_count, 0,
            "BM25 query must NEVER download full postings.bin"
        );
        let bm25_pst_io = store.inner().stats_for_suffix("/bm25_postings.bin");
        assert_eq!(
            bm25_pst_io.get_count, 0,
            "BM25 query must NEVER download full bm25_postings.bin"
        );
        let pct = (pst_io.total_bytes() as f64 / postings_total_bytes as f64) * 100.0;
        if qtext == "needle common" {
            // Top-15 across 256 clusters reads only a small fraction of postings.bin
            assert!(
                pct < 5.0 || pst_io.get_range_count <= 15,
                "expected bounded postings.bin read on needle+common, got {pct:.2}% ({} ranges)",
                pst_io.get_range_count
            );
        }
    }

    // Verify Block-Max WAND prunes trailing blocks on `needle common` top-5.
    let fts_reader = Bm25IndexReader::new(Arc::clone(&store));
    store.inner().reset_key_stats();
    let wand_res = fts_reader
        .search_bm25_with_options(&ptr, "body", "needle common", 1.0, 5, false, false)
        .await
        .expect("wand search");
    assert!(
        wand_res.blocks_pruned > 0,
        "expected Block-Max WAND blocks_pruned > 0, decoded={}, pruned={}",
        wand_res.blocks_decoded,
        wand_res.blocks_pruned
    );
    let pst_io = store.inner().stats_for_postings();
    let pct = (pst_io.total_bytes() as f64 / postings_total_bytes as f64) * 100.0;
    assert_eq!(pst_io.get_count, 0);
    assert!(
        pct < 5.0,
        "expected < 5% postings.bin downloaded on 256-cluster BM25 top-5, got {pct:.2}%"
    );
    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate5_filtered_vector_1pct_selectivity_recall_and_bounded_reads() {
    let dir = tempdir().expect("tempdir");
    let ns = "gate5_100k_1pct";
    let doc_count = 100_000usize;
    let dim = 128usize;
    let cluster_count = 512u32;
    let num_modes = 64usize;
    let seed = 2026120652u64;

    let (docs, modes) = generate_hybrid_corpus(doc_count, dim, num_modes, seed);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x1111_2222);
    let num_queries = 10usize;
    let mut queries = Vec::with_capacity(num_queries);
    for q_idx in 0..num_queries {
        let m = (q_idx * 107 + 3) % num_modes;
        let base = &modes[m];
        let mut qv = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for &b in base {
            let x = b + rng.random_range(-0.08f32..0.08f32);
            norm_sq += x * x;
            qv.push(x);
        }
        let inv = if norm_sq > 0.0 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        for x in &mut qv {
            *x *= inv;
        }
        queries.push(qv);
    }

    // 1% uniform categorical selectivity (`tenant_1 == "b007"`, 1,000 / 100,000 docs)
    let filter_uniform_1pct = FilterExpr::Eq("tenant_1".into(), AttrValue::String("b007".into()));
    // 1% mode-clustered numeric + float selectivity (`score_i64 >= 6300` & `weight_f64 < 64.0`, ~1,000 / 100,000 docs)
    let filter_clustered_1pct = FilterExpr::And(vec![
        FilterExpr::Gte("score_i64".into(), AttrValue::Int(6_300)),
        FilterExpr::Lt("weight_f64".into(), AttrValue::Float(64.0)),
    ]);

    let gt_uniform: Vec<Vec<DocId>> = queries
        .iter()
        .map(|qv| {
            let mut scored: Vec<(usize, f32)> = docs
                .par_iter()
                .enumerate()
                .filter(|(_, d)| eval_filter(&filter_uniform_1pct, &d.attributes))
                .map(|(i, d)| (i, score_vector(DistanceMetric::Cosine, qv, &d.vector)))
                .collect();
            scored.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
            });
            scored
                .into_iter()
                .take(10)
                .map(|(i, _)| docs[i].id.clone())
                .collect()
        })
        .collect();

    let mut clustered_queries = Vec::with_capacity(5);
    for _ in 0..5 {
        let base = &modes[63];
        let mut qv = Vec::with_capacity(dim);
        let mut norm_sq = 0.0f32;
        for &b in base {
            let x = b + rng.random_range(-0.12f32..0.12f32);
            norm_sq += x * x;
            qv.push(x);
        }
        let inv = if norm_sq > 0.0 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        for x in &mut qv {
            *x *= inv;
        }
        clustered_queries.push(qv);
    }

    let gt_clustered: Vec<Vec<DocId>> = clustered_queries
        .iter()
        .map(|qv| {
            let mut scored: Vec<(usize, f32)> = docs
                .par_iter()
                .enumerate()
                .filter(|(_, d)| eval_filter(&filter_clustered_1pct, &d.attributes))
                .map(|(i, d)| (i, score_vector(DistanceMetric::Cosine, qv, &d.vector)))
                .collect();
            scored.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
            });
            scored
                .into_iter()
                .take(10)
                .map(|(i, _)| docs[i].id.clone())
                .collect()
        })
        .collect();

    let postings_total_bytes = {
        let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(ns, hybrid_schema(dim))
            .await
            .expect("create ns");

        for chunk in docs.chunks(5_000) {
            engine.upsert(ns, chunk.to_vec()).await.expect("upsert");
        }

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(cluster_count),
                    max_iters: 2,
                    seed,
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
        assert!(ptr.cluster_count >= 256);

        measure_index_storage_sizes(store.inner(), &ptr)
            .await
            .expect("postings")
            .postings_total_bytes
    };
    drop(docs);

    let fs_store = LocalFsObjectStore::new(dir.path()).expect("reopen");
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        tracked,
        LatencyProfile::new(Duration::from_millis(40), Duration::ZERO),
    ));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    // 1) Uniform 1% categorical selectivity
    let mut uniform_recall_sum = 0.0f64;
    for (q_idx, qv) in queries.iter().enumerate() {
        store.reset_metrics();
        store.inner().reset_key_stats();

        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: Some(filter_uniform_1pct.clone()),
                top_k: 10,
                n_probe: None,
                consistency: ConsistencyLevel::Strong,
                include_attributes: true,
                include_vectors: false,
            })
            .await
            .expect("1pct uniform filtered query");

        assert_eq!(resp.hits.len(), 10);
        for hit in &resp.hits {
            assert_eq!(
                hit.attributes.as_ref().and_then(|a| a.get("tenant_1")),
                Some(&AttrValue::String("b007".into()))
            );
        }

        let pst_io = store.inner().stats_for_postings();
        assert_eq!(
            pst_io.get_count, 0,
            "full postings.bin must NEVER be downloaded"
        );
        let pct = (pst_io.total_bytes() as f64 / postings_total_bytes as f64) * 100.0;
        assert!(
            pct < 5.0,
            "expected < 5% postings.bin read at 1% selectivity, got {pct:.3}% ({} / {})",
            pst_io.total_bytes(),
            postings_total_bytes
        );

        let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
        uniform_recall_sum += compute_recall_at_k(&gt_uniform[q_idx], &actual_ids, 10);
    }
    let uniform_recall = uniform_recall_sum / queries.len() as f64;
    assert!(
        uniform_recall >= 0.90,
        "expected uniform 1% selectivity Recall@10 >= 0.90, got {uniform_recall:.4}"
    );

    // 2) Clustered 1% numeric range selectivity (verifies Wave-1 min/max pruning + bounded reads)
    let mut clustered_recall_sum = 0.0f64;
    for (q_idx, qv) in clustered_queries.iter().enumerate() {
        store.reset_metrics();
        store.inner().reset_key_stats();

        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: Some(qv.clone()),
                text_query: None,
                filter: Some(filter_clustered_1pct.clone()),
                top_k: 10,
                n_probe: None,
                consistency: ConsistencyLevel::Strong,
                include_attributes: true,
                include_vectors: false,
            })
            .await
            .expect("1pct clustered filtered query");

        assert_eq!(resp.hits.len(), 10);
        for hit in &resp.hits {
            let attrs = hit.attributes.as_ref().expect("attrs");
            assert!(eval_filter(&filter_clustered_1pct, attrs));
        }

        let pst_io = store.inner().stats_for_postings();
        assert_eq!(pst_io.get_count, 0);
        let pct = (pst_io.total_bytes() as f64 / postings_total_bytes as f64) * 100.0;
        assert!(
            pct < 5.0,
            "expected < 5% postings.bin read on clustered 1% filter, got {pct:.3}%"
        );

        let actual_ids: Vec<DocId> = resp.hits.iter().map(|h| h.id.clone()).collect();
        clustered_recall_sum += compute_recall_at_k(&gt_clustered[q_idx], &actual_ids, 10);
    }
    let clustered_recall = clustered_recall_sum / 5.0;
    assert!(
        clustered_recall >= 0.90,
        "expected clustered 1% selectivity Recall@10 >= 0.90, got {clustered_recall:.4}"
    );
    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gate5_e2e_semantic_bm25_filter_hybrid_with_unindexed_wal() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "gate5_e2e_hybrid";
    let mut attrs_schema = BTreeMap::new();
    attrs_schema.insert(
        "tenant".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attrs_schema.insert(
        "score_i64".to_string(),
        AttributeSchema {
            attr_type: AttributeType::I64,
            filterable: true,
            fts: false,
        },
    );
    attrs_schema.insert(
        "weight_f64".to_string(),
        AttributeSchema {
            attr_type: AttributeType::F64,
            filterable: true,
            fts: false,
        },
    );
    attrs_schema.insert(
        "active".to_string(),
        AttributeSchema {
            attr_type: AttributeType::Bool,
            filterable: true,
            fts: false,
        },
    );
    attrs_schema.insert(
        "tags".to_string(),
        AttributeSchema {
            attr_type: AttributeType::StringList,
            filterable: true,
            fts: true,
        },
    );
    attrs_schema.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );

    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: attrs_schema,
            },
        )
        .await
        .expect("create ns");

    let mut initial_docs = vec![
        make_doc(
            "idx-top-del",
            vec![1.0, 0.0, 0.0, 0.0],
            vec![
                ("tenant", AttrValue::String("acme".into())),
                ("score_i64", AttrValue::Int(100)),
                ("weight_f64", AttrValue::Float(9.5)),
                ("active", AttrValue::Bool(true)),
                (
                    "tags",
                    AttrValue::StringList(vec!["rust".into(), "core".into()]),
                ),
                (
                    "body",
                    AttrValue::String("rust storage hybrid bm25 rust".into()),
                ),
            ],
        ),
        make_doc(
            "idx-overwritten",
            vec![0.98, 0.02, 0.0, 0.0],
            vec![
                ("tenant", AttrValue::String("acme".into())),
                ("score_i64", AttrValue::Int(50)),
                ("weight_f64", AttrValue::Float(5.0)),
                ("active", AttrValue::Bool(true)),
                ("tags", AttrValue::StringList(vec!["rust".into()])),
                ("body", AttrValue::String("rust hybrid vector".into())),
            ],
        ),
        make_doc(
            "idx-semantic",
            vec![0.95, 0.05, 0.0, 0.0],
            vec![
                ("tenant", AttrValue::String("beta".into())),
                ("score_i64", AttrValue::Int(20)),
                ("weight_f64", AttrValue::Float(2.0)),
                ("active", AttrValue::Bool(false)),
                ("tags", AttrValue::StringList(vec!["go".into()])),
                ("body", AttrValue::String("golang microservice".into())),
            ],
        ),
        make_doc(
            "idx-hybrid-ok",
            vec![0.75, 0.25, 0.0, 0.0],
            vec![
                ("tenant", AttrValue::String("acme".into())),
                ("score_i64", AttrValue::Int(40)),
                ("weight_f64", AttrValue::Float(4.2)),
                ("active", AttrValue::Bool(true)),
                (
                    "tags",
                    AttrValue::StringList(vec!["rust".into(), "cache".into()]),
                ),
                (
                    "body",
                    AttrValue::String("rust pufferfish cache storage".into()),
                ),
            ],
        ),
    ];

    for i in 0..40 {
        initial_docs.push(make_doc(
            &format!("bg-{i:02}"),
            vec![0.1, 0.9, (i as f32) * 0.01, 0.0],
            vec![
                (
                    "tenant",
                    AttrValue::String(if i % 2 == 0 { "gamma" } else { "delta" }.into()),
                ),
                ("score_i64", AttrValue::Int(i as i64)),
                ("weight_f64", AttrValue::Float(i as f64 * 0.25)),
                ("active", AttrValue::Bool(i % 3 == 0)),
                ("tags", AttrValue::StringList(vec!["bg".into()])),
                ("body", AttrValue::String(format!("background item {i}"))),
            ],
        ));
    }

    let mut oracle: HashMap<DocId, Document> = initial_docs
        .iter()
        .map(|d| (d.id.clone(), d.clone()))
        .collect();

    engine.upsert(ns, initial_docs).await.expect("upsert init");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 10,
                seed: 2026120653,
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

    // Unindexed WAL mutations after snapshot:
    // 1) Delete `idx-top-del`
    oracle.remove("idx-top-del");
    engine
        .delete(ns, vec!["idx-top-del".into()])
        .await
        .expect("delete top");

    // 2) Overwrite `idx-overwritten` changing vector, attributes, and text!
    let overwritten = make_doc(
        "idx-overwritten",
        vec![0.0, 0.0, 0.0, 1.0],
        vec![
            ("tenant", AttrValue::String("zeta".into())),
            ("score_i64", AttrValue::Int(15)),
            ("weight_f64", AttrValue::Float(1.5)),
            ("active", AttrValue::Bool(false)),
            ("tags", AttrValue::StringList(vec!["archived".into()])),
            (
                "body",
                AttrValue::String("deprecated legacy archive".into()),
            ),
        ],
    );
    oracle.insert(overwritten.id.clone(), overwritten.clone());
    engine
        .upsert(ns, vec![overwritten])
        .await
        .expect("overwrite doc");

    // 3) Upsert brand-new WAL doc `wal-winner` matching vector + BM25 + filter!
    let wal_winner = make_doc(
        "wal-winner",
        vec![0.99, 0.01, 0.0, 0.0],
        vec![
            ("tenant", AttrValue::String("acme".into())),
            ("score_i64", AttrValue::Int(75)),
            ("weight_f64", AttrValue::Float(7.5)),
            ("active", AttrValue::Bool(true)),
            (
                "tags",
                AttrValue::StringList(vec!["rust".into(), "wal".into()]),
            ),
            (
                "body",
                AttrValue::String("rust hybrid bm25 cache cache rust".into()),
            ),
        ],
    );
    oracle.insert(wal_winner.id.clone(), wal_winner.clone());
    engine
        .upsert(ns, vec![wal_winner])
        .await
        .expect("upsert wal-winner");

    let qvec = vec![1.0, 0.0, 0.0, 0.0];

    // Mode 1: Pure Semantic (`vector: Some, text_query: None, filter: None`)
    let sem_resp = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(qvec.clone()),
            text_query: None,
            filter: None,
            top_k: 5,
            n_probe: Some(8),
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
        })
        .await
        .expect("pure semantic");
    let sem_ids: Vec<&str> = sem_resp.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(sem_ids[0], "wal-winner");
    assert!(!sem_ids.contains(&"idx-top-del"));
    assert!(!sem_ids.contains(&"idx-overwritten"));
    assert!(sem_ids.contains(&"idx-semantic"));

    // Mode 2: Pure BM25 (`vector: None, text_query: Some, filter: None`)
    let bm25_resp = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: None,
            text_query: Some(TextQuery {
                field: "body".into(),
                query: "rust cache".into(),
                boost: Some(1.0),
            }),
            filter: None,
            top_k: 10,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
        })
        .await
        .expect("pure bm25");
    let bm25_ids: Vec<&str> = bm25_resp.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(
        bm25_ids,
        vec!["wal-winner", "idx-hybrid-ok"],
        "deleted/overwritten docs must not appear in BM25 hits"
    );

    // Mode 3: Pure Filtered (`vector: None, text_query: None, filter: Some`)
    // Exercise =, !=, IN, <, <=, >, >=, AND, OR, NOT, StringList against oracle!
    let filter_cases = vec![
        FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
        FilterExpr::Ne("tenant".into(), AttrValue::String("gamma".into())),
        FilterExpr::In(
            "tenant".into(),
            vec![
                AttrValue::String("acme".into()),
                AttrValue::String("zeta".into()),
            ],
        ),
        FilterExpr::Lt("score_i64".into(), AttrValue::Int(20)),
        FilterExpr::Lte("score_i64".into(), AttrValue::Int(15)),
        FilterExpr::Gt("weight_f64".into(), AttrValue::Float(5.0)),
        FilterExpr::Gte("weight_f64".into(), AttrValue::Float(7.5)),
        FilterExpr::Eq("tags".into(), AttrValue::String("rust".into())),
        FilterExpr::And(vec![
            FilterExpr::Eq("active".into(), AttrValue::Bool(true)),
            FilterExpr::Gte("score_i64".into(), AttrValue::Int(40)),
            FilterExpr::Not(Box::new(FilterExpr::Eq(
                "tenant".into(),
                AttrValue::String("gamma".into()),
            ))),
        ]),
        FilterExpr::Or(vec![
            FilterExpr::Eq("tags".into(), AttrValue::String("wal".into())),
            FilterExpr::Eq("tags".into(), AttrValue::String("archived".into())),
        ]),
    ];

    for expr in &filter_cases {
        let resp = engine
            .query(QueryRequest {
                namespace: ns.to_string(),
                vector: None,
                text_query: None,
                filter: Some(expr.clone()),
                top_k: 100,
                n_probe: None,
                consistency: ConsistencyLevel::Strong,
                include_attributes: true,
                include_vectors: false,
            })
            .await
            .expect("pure filtered");
        let got_set: HashSet<String> = resp.hits.iter().map(|h| h.id.clone()).collect();
        let expected_set: HashSet<String> = oracle
            .values()
            .filter(|d| eval_filter(expr, &d.attributes))
            .map(|d| d.id.clone())
            .collect();
        assert_eq!(
            got_set, expected_set,
            "pure filtered mismatch for expr={expr:?}"
        );
        assert!(!got_set.contains("idx-top-del"));
    }

    // Check overwritten doc reflects new WAL attributes via pure filter
    let over_resp = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: None,
            text_query: None,
            filter: Some(FilterExpr::Eq(
                "tenant".into(),
                AttrValue::String("zeta".into()),
            )),
            top_k: 10,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
        })
        .await
        .expect("overwritten filter");
    assert_eq!(over_resp.hits.len(), 1);
    assert_eq!(over_resp.hits[0].id, "idx-overwritten");
    assert_eq!(
        over_resp.hits[0]
            .attributes
            .as_ref()
            .and_then(|a| a.get("score_i64")),
        Some(&AttrValue::Int(15))
    );

    // Mode 4: Combined Hybrid + Filtered (`vector: Some, text_query: Some, filter: Some`)
    // under RRF (k=60) and Weighted fusion.
    let hyb_filter = FilterExpr::And(vec![
        FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
        FilterExpr::Gte("score_i64".into(), AttrValue::Int(30)),
        FilterExpr::Eq("tags".into(), AttrValue::String("rust".into())),
    ]);
    let hyb_req = QueryRequest {
        namespace: ns.to_string(),
        vector: Some(qvec),
        text_query: Some(TextQuery {
            field: "body".into(),
            query: "rust cache".into(),
            boost: Some(1.0),
        }),
        filter: Some(hyb_filter),
        top_k: 5,
        n_probe: Some(ptr.cluster_count as usize),
        consistency: ConsistencyLevel::Strong,
        include_attributes: true,
        include_vectors: false,
    };

    let rrf_engine = engine
        .clone()
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 });
    let rrf_resp = rrf_engine.query(hyb_req.clone()).await.expect("hybrid rrf");
    let rrf_ids: Vec<&str> = rrf_resp.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(rrf_ids, vec!["wal-winner", "idx-hybrid-ok"]);
    // Both rank #1 in vec+text for wal-winner => 2 * (1/61), rank #2 for idx-hybrid-ok => 2 * (1/62)
    assert!((rrf_resp.hits[0].score - (2.0 / 61.0)).abs() < 1e-6);
    assert!((rrf_resp.hits[1].score - (2.0 / 62.0)).abs() < 1e-6);

    let weighted_engine = engine
        .clone()
        .with_fusion_strategy(FusionStrategy::Weighted {
            vector_weight: 0.4,
            text_weight: 0.6,
        });
    let w_resp = weighted_engine
        .query(hyb_req)
        .await
        .expect("hybrid weighted");
    let w_ids: Vec<&str> = w_resp.hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(w_ids, vec!["wal-winner", "idx-hybrid-ok"]);
    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test]
async fn gate5_bm25_and_attrs_corruption_returns_corrupt_data() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "gate5_corrupt";
    let mut attrs_schema = BTreeMap::new();
    attrs_schema.insert(
        "tenant".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attrs_schema.insert(
        "score".to_string(),
        AttributeSchema {
            attr_type: AttributeType::I64,
            filterable: true,
            fts: false,
        },
    );
    attrs_schema.insert(
        "body".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: false,
            fts: true,
        },
    );
    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: attrs_schema,
            },
        )
        .await
        .expect("create ns");

    let docs: Vec<Document> = (0..64)
        .map(|i| {
            make_doc(
                &format!("d-{i:03}"),
                vec![1.0, (i as f32) * 0.02, 0.0, 0.0],
                vec![
                    ("tenant", AttrValue::String(format!("t-{}", i % 4))),
                    ("score", AttrValue::Int(i as i64)),
                    (
                        "body",
                        AttrValue::String(format!("rust storage cache item {i}")),
                    ),
                ],
            )
        })
        .collect();
    engine.upsert(ns, docs).await.expect("upsert");

    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 8,
                seed: 2026120654,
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

    let data_root = dir.path().join("data");
    let bm25_dict_key = index_file_key(&ptr.prefix, "bm25_dict.bin");
    let bm25_pst_key = index_file_key(&ptr.prefix, "bm25_postings.bin");
    let attrs_key = index_file_key(&ptr.prefix, "attrs.bin");

    let bm25_dict_path = data_root.join(&bm25_dict_key);
    let bm25_pst_path = data_root.join(&bm25_pst_key);
    let attrs_path = data_root.join(&attrs_key);

    let orig_dict = fs::read(&bm25_dict_path).expect("read bm25_dict");
    let orig_bm25_pst = fs::read(&bm25_pst_path).expect("read bm25_postings");
    let orig_attrs = fs::read(&attrs_path).expect("read attrs");

    let dict = Bm25Dict::decode(&bm25_dict_key, &orig_dict).expect("decode dict");
    let term_entry = dict.lookup_term("body", "rust").expect("rust term");
    let summary = verify_attrs_file(&attrs_key, &orig_attrs).expect("verify attrs");

    // 1. Corrupt bm25_dict.bin (bit-flip & truncation) -> live QueryEngine returns CorruptData
    let mut bad_dict = orig_dict.clone();
    let mid_dict = bad_dict.len() / 2;
    bad_dict[mid_dict] ^= 0x80;
    fs::write(&bm25_dict_path, &bad_dict).expect("write bad dict");
    let err = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: None,
            text_query: Some(TextQuery {
                field: "body".into(),
                query: "rust".into(),
                boost: None,
            }),
            filter: None,
            top_k: 5,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("bit-flipped bm25_dict.bin must fail");
    assert!(matches!(err, FloeError::CorruptData { .. }));

    fs::write(&bm25_dict_path, &orig_dict[..orig_dict.len() - 6]).expect("truncate dict");
    let err = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: None,
            text_query: Some(TextQuery {
                field: "body".into(),
                query: "rust".into(),
                boost: None,
            }),
            filter: None,
            top_k: 5,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("truncated bm25_dict.bin must fail");
    assert!(matches!(err, FloeError::CorruptData { .. }));
    fs::write(&bm25_dict_path, &orig_dict).expect("restore dict");

    // 2. Corrupt bm25_postings.bin (block_crc / block payload via live query, plus file footer & block truncation)
    let mut bad_block_pst = orig_bm25_pst.clone();
    bad_block_pst[term_entry.postings_offset as usize + 18] ^= 0x40;
    fs::write(&bm25_pst_path, &bad_block_pst).expect("write corrupt bm25 block");
    let err = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: None,
            text_query: Some(TextQuery {
                field: "body".into(),
                query: "rust".into(),
                boost: None,
            }),
            filter: None,
            top_k: 5,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("bit-flipped bm25_postings.bin block must fail");
    assert!(matches!(err, FloeError::CorruptData { .. }));

    // Truncated bm25_postings.bin block -> CorruptData
    let term_slice = &orig_bm25_pst[term_entry.postings_offset as usize
        ..(term_entry.postings_offset as usize + term_entry.postings_len as usize)];
    let trunc_block_err = decode_bm25_block(&bm25_pst_key, &term_slice[..term_slice.len() - 4])
        .expect_err("truncated bm25 block must fail");
    assert!(matches!(trunc_block_err, FloeError::CorruptData { .. }));

    // File footer bit-flip and truncation on bm25_postings.bin -> CorruptData
    let mut bad_footer_pst = orig_bm25_pst.clone();
    let last_idx = bad_footer_pst.len() - 1;
    bad_footer_pst[last_idx] ^= 0x01;
    assert!(matches!(
        verify_bm25_postings_file(&bm25_pst_key, &bad_footer_pst, Some(&dict)),
        Err(FloeError::CorruptData { .. })
    ));
    assert!(matches!(
        verify_bm25_postings_file(
            &bm25_pst_key,
            &orig_bm25_pst[..orig_bm25_pst.len() - 5],
            Some(&dict)
        ),
        Err(FloeError::CorruptData { .. })
    ));

    // 3. Corrupt attrs.bin (Wave-1 summary CRC, Wave-2 block_crc, file footer & truncation)
    // 3a. Wave-1 summary flip -> live QueryEngine filtered query returns CorruptData
    let mut bad_attrs_w1 = orig_attrs.clone();
    bad_attrs_w1[(summary.summary_total_len as usize) - 2] ^= 0x04;
    fs::write(&attrs_path, &bad_attrs_w1).expect("write corrupt attrs Wave-1");
    let err = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            filter: Some(FilterExpr::Eq(
                "tenant".into(),
                AttrValue::String("t-0".into()),
            )),
            top_k: 5,
            n_probe: Some(4),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("corrupt attrs.bin Wave-1 summary must fail");
    assert!(matches!(err, FloeError::CorruptData { .. }));

    // 3b. Wave-2 block_crc flip -> live QueryEngine filtered query returns CorruptData
    let mut bad_attrs_w2 = orig_attrs.clone();
    let dir0 = summary.directory[0];
    bad_attrs_w2[dir0.cluster_block_offset as usize + 12] ^= 0x20;
    fs::write(&attrs_path, &bad_attrs_w2).expect("write corrupt attrs Wave-2");
    let err = engine
        .query(QueryRequest {
            namespace: ns.to_string(),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            filter: Some(FilterExpr::Eq(
                "tenant".into(),
                AttrValue::String("t-0".into()),
            )),
            top_k: 5,
            n_probe: Some(4),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await
        .expect_err("corrupt attrs.bin Wave-2 block must fail");
    assert!(matches!(err, FloeError::CorruptData { .. }));

    // 3c. attrs.bin file footer flip & Wave-1/file truncation -> CorruptData
    let mut bad_attrs_footer = orig_attrs.clone();
    let last_atr = bad_attrs_footer.len() - 1;
    bad_attrs_footer[last_atr] ^= 0x01;
    assert!(matches!(
        verify_attrs_file(&attrs_key, &bad_attrs_footer),
        Err(FloeError::CorruptData { .. })
    ));
    assert!(matches!(
        verify_attrs_file(&attrs_key, &orig_attrs[..orig_attrs.len() - 6]),
        Err(FloeError::CorruptData { .. })
    ));
    assert!(matches!(
        LoadedAttrSummary::decode(
            &attrs_key,
            &orig_attrs[..(summary.summary_total_len as usize) - 1]
        ),
        Err(FloeError::CorruptData { .. })
    ));
}
