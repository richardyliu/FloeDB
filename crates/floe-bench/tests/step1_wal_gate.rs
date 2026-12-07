use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use floe_bench::step1::{compute_recall_at_k, exact_top_k, generate_unit_vector};
use floe_core::{
    manifest_key, wal_key, AttrValue, ConsistencyLevel, DistanceMetric, DocId, Document,
    FilterExpr, FloeError, NamespaceSchema, QueryRequest, WalOp, WalSeq,
};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, LocalFsObjectStore, ObjectStore};
use floe_wal::{GroupCommitWalConfig, GroupCommitWalWriter, ManifestStore, WalReader};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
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

fn scan_all_req(ns: &str, top_k: usize) -> QueryRequest {
    QueryRequest {
        namespace: ns.to_string(),
        vector: None,
        text_query: None,
        filter: None,
        top_k,
        n_probe: None,
        consistency: ConsistencyLevel::Strong,
        include_attributes: true,
        include_vectors: true,
    }
}

#[derive(Debug, Clone)]
enum RecordedOpKind {
    Upsert(Document),
    Delete(DocId),
}

#[derive(Debug, Clone)]
struct CallerRecord {
    seq: WalSeq,
    writer_id: usize,
    op_idx: usize,
    op: RecordedOpKind,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate1_64_writers_10000_ops_cas_chaos() {
    let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));

    // 8 independent engine nodes sharing the same ObjectStore -> real multi-node CAS contention
    // combined with per-node group commit across 64 concurrent writers (10,000 mixed ops).
    let node_count = 8usize;
    let wal_cfg = GroupCommitWalConfig {
        coalesce_window: Duration::from_millis(1),
        max_cas_retries: 256,
        base_backoff: Duration::from_millis(1),
        max_backoff: Duration::from_millis(20),
        ..Default::default()
    };
    let mut engines = Vec::with_capacity(node_count);
    for _ in 0..node_count {
        let writer = GroupCommitWalWriter::new(Arc::clone(&store), wal_cfg.clone());
        engines.push(FloeQueryEngine::with_wal_writer(Arc::clone(&store), writer));
    }

    let ns = "chaos_64w_10k";
    let dim = 16usize;
    engines[0]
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

    let writers = 64usize;
    let total_ops = 10_000usize;
    let base_ops = total_ops / writers;
    let rem_ops = total_ops % writers;

    // Concurrent readers checking for dirty reads / panics / inconsistent docs during chaos writes.
    let stop_readers = Arc::new(AtomicBool::new(false));
    let mut reader_handles = Vec::new();
    for reader_id in 0..4usize {
        let eng = engines[reader_id % node_count].clone();
        let stop = Arc::clone(&stop_readers);
        reader_handles.push(tokio::spawn(async move {
            let mut reads = 0usize;
            while !stop.load(Ordering::Relaxed) {
                let resp = eng
                    .query(QueryRequest {
                        namespace: ns.to_string(),
                        vector: Some(vec![1.0; dim]),
                        text_query: None,
                        filter: None,
                        top_k: 50,
                        n_probe: None,
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: true,
                        include_vectors: true,
                    })
                    .await
                    .expect("concurrent reader query must not fail");
                for hit in &resp.hits {
                    let vec = hit.vector.as_ref().expect("vector requested");
                    assert_eq!(vec.len(), dim, "dirty read: wrong vector dim");
                    let attrs = hit.attributes.as_ref().expect("attrs requested");
                    assert!(
                        attrs.contains_key("writer_id") && attrs.contains_key("op_idx"),
                        "dirty read: missing writer tag on {}",
                        hit.id
                    );
                    assert!(hit.score.is_finite(), "dirty read: non-finite score");
                }
                reads += 1;
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            reads
        }));
    }

    let mut writer_handles = Vec::with_capacity(writers);
    for writer_id in 0..writers {
        let engine = engines[writer_id % node_count].clone();
        let n_ops = base_ops + usize::from(writer_id < rem_ops);
        let seed = 0xCA05_0001_0000_0000u64 ^ (writer_id as u64 + 1);

        writer_handles.push(tokio::spawn(async move {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut records = Vec::with_capacity(n_ops);
            let mut disjoint_oracle: HashMap<DocId, Document> = HashMap::new();
            let mut live_disjoint: Vec<DocId> = Vec::new();
            let mut next_disjoint = 0usize;

            for op_idx in 0..n_ops {
                let is_shared = rng.random_range(0..100) < 20;
                let op_roll: u8 = rng.random_range(0..100);

                if !is_shared {
                    // 80%: writer-disjoint keys (exact per-writer sequential ground truth)
                    if op_roll < 60 || live_disjoint.is_empty() {
                        let id = format!("w{writer_id:02}-d{next_disjoint:04}");
                        next_disjoint += 1;
                        let vec = generate_unit_vector(&mut rng, dim);
                        let doc = make_doc(
                            &id,
                            vec,
                            vec![
                                ("writer_id", AttrValue::Int(writer_id as i64)),
                                ("op_idx", AttrValue::Int(op_idx as i64)),
                                ("kind", AttrValue::String("disjoint".into())),
                            ],
                        );
                        let seq = engine
                            .upsert(ns, vec![doc.clone()])
                            .await
                            .expect("disjoint upsert");
                        assert!(seq >= 1);
                        disjoint_oracle.insert(id.clone(), doc.clone());
                        live_disjoint.push(id);
                        records.push(CallerRecord {
                            seq,
                            writer_id,
                            op_idx,
                            op: RecordedOpKind::Upsert(doc),
                        });
                    } else if op_roll < 85 {
                        let idx = rng.random_range(0..live_disjoint.len());
                        let id = live_disjoint[idx].clone();
                        let vec = generate_unit_vector(&mut rng, dim);
                        let doc = make_doc(
                            &id,
                            vec,
                            vec![
                                ("writer_id", AttrValue::Int(writer_id as i64)),
                                ("op_idx", AttrValue::Int(op_idx as i64)),
                                ("kind", AttrValue::String("disjoint".into())),
                            ],
                        );
                        let seq = engine
                            .upsert(ns, vec![doc.clone()])
                            .await
                            .expect("disjoint overwrite");
                        disjoint_oracle.insert(id, doc.clone());
                        records.push(CallerRecord {
                            seq,
                            writer_id,
                            op_idx,
                            op: RecordedOpKind::Upsert(doc),
                        });
                    } else {
                        let idx = rng.random_range(0..live_disjoint.len());
                        let id = live_disjoint.swap_remove(idx);
                        let seq = engine
                            .delete(ns, vec![id.clone()])
                            .await
                            .expect("disjoint delete");
                        disjoint_oracle.remove(&id);
                        records.push(CallerRecord {
                            seq,
                            writer_id,
                            op_idx,
                            op: RecordedOpKind::Delete(id),
                        });
                    }
                } else {
                    // 20%: shared contested keyspace across all 64 writers
                    let shared_id = format!("shared-{:02}", rng.random_range(0..32));
                    if op_roll < 75 {
                        let vec = generate_unit_vector(&mut rng, dim);
                        let doc = make_doc(
                            &shared_id,
                            vec,
                            vec![
                                ("writer_id", AttrValue::Int(writer_id as i64)),
                                ("op_idx", AttrValue::Int(op_idx as i64)),
                                ("kind", AttrValue::String("shared".into())),
                            ],
                        );
                        let seq = engine
                            .upsert(ns, vec![doc.clone()])
                            .await
                            .expect("shared upsert");
                        records.push(CallerRecord {
                            seq,
                            writer_id,
                            op_idx,
                            op: RecordedOpKind::Upsert(doc),
                        });
                    } else {
                        let seq = engine
                            .delete(ns, vec![shared_id.clone()])
                            .await
                            .expect("shared delete");
                        records.push(CallerRecord {
                            seq,
                            writer_id,
                            op_idx,
                            op: RecordedOpKind::Delete(shared_id),
                        });
                    }
                }
            }

            (records, disjoint_oracle)
        }));
    }

    let mut all_records = Vec::with_capacity(total_ops);
    let mut combined_disjoint_oracle: HashMap<DocId, Document> = HashMap::new();
    for h in writer_handles {
        let (recs, disjoint) = h.await.expect("writer join");
        all_records.extend(recs);
        combined_disjoint_oracle.extend(disjoint);
    }
    assert_eq!(all_records.len(), total_ops);

    stop_readers.store(true, Ordering::Relaxed);
    let mut total_reads = 0usize;
    for rh in reader_handles {
        total_reads += rh.await.expect("reader join");
    }
    assert!(total_reads > 0, "concurrent readers should execute queries");

    // Verify Invariant 1 & 2 via InstrumentedObjectStore and Manifest.
    let snap = store.snapshot();
    assert_eq!(
        store.immutability_violations(),
        0,
        "Invariant 1 violated during 64-writer chaos"
    );
    assert!(
        snap.cas_conflict_count > 0,
        "expected genuine CAS conflicts across 8 engine nodes, got 0"
    );

    let (manifest, _) = engines[0]
        .manifest_store()
        .load(ns)
        .await
        .expect("manifest");
    assert_eq!(
        manifest.generation,
        1 + manifest.wal_files.len() as u64,
        "generation must strictly advance by 1 per committed WAL segment"
    );
    assert_eq!(
        manifest.latest_wal_seq,
        manifest.wal_files.last().expect("wal files").seq
    );

    // Read every committed WAL segment and verify zero lost/duplicated ops + exact caller seq match.
    let reader = WalReader::new(Arc::clone(&store));
    let segments = reader
        .read_unindexed_wals(&manifest)
        .await
        .expect("read wals");
    assert_eq!(segments.len(), manifest.wal_files.len());

    let mut prev_seq = 0u64;
    let mut wal_total_ops = 0usize;
    let mut wal_oracle: HashMap<DocId, Document> = HashMap::new();
    let mut seg_by_seq: HashMap<WalSeq, &floe_core::WalSegment> = HashMap::new();
    for seg in &segments {
        assert!(seg.seq > prev_seq, "WAL seq must be strictly increasing");
        prev_seq = seg.seq;
        seg_by_seq.insert(seg.seq, seg);
        wal_total_ops += seg.ops.len();
        for op in &seg.ops {
            match op {
                WalOp::Upsert {
                    id,
                    vector,
                    attributes,
                } => {
                    wal_oracle.insert(
                        id.clone(),
                        Document {
                            id: id.clone(),
                            vector: vector.clone(),
                            attributes: attributes.clone(),
                        },
                    );
                }
                WalOp::DeleteTombstone { id } => {
                    wal_oracle.remove(id);
                }
            }
        }
    }
    assert_eq!(
        wal_total_ops, total_ops,
        "WAL op count mismatch: expected {total_ops}, got {wal_total_ops}"
    );

    // Every caller op must appear in the exact WAL segment returned to that caller.
    let mut upsert_tags_in_wal: HashSet<(WalSeq, DocId, i64, i64)> = HashSet::new();
    let mut delete_counts_in_wal: HashMap<(WalSeq, DocId), usize> = HashMap::new();
    for seg in &segments {
        for op in &seg.ops {
            match op {
                WalOp::Upsert { id, attributes, .. } => {
                    let wid = match attributes.get("writer_id") {
                        Some(AttrValue::Int(v)) => *v,
                        other => panic!("unexpected writer_id attr: {other:?}"),
                    };
                    let oidx = match attributes.get("op_idx") {
                        Some(AttrValue::Int(v)) => *v,
                        other => panic!("unexpected op_idx attr: {other:?}"),
                    };
                    assert!(
                        upsert_tags_in_wal.insert((seg.seq, id.clone(), wid, oidx)),
                        "duplicate upsert tag in WAL"
                    );
                }
                WalOp::DeleteTombstone { id } => {
                    *delete_counts_in_wal
                        .entry((seg.seq, id.clone()))
                        .or_insert(0) += 1;
                }
            }
        }
    }

    let mut caller_delete_counts: HashMap<(WalSeq, DocId), usize> = HashMap::new();
    for rec in &all_records {
        match &rec.op {
            RecordedOpKind::Upsert(doc) => {
                assert!(
                    upsert_tags_in_wal.contains(&(
                        rec.seq,
                        doc.id.clone(),
                        rec.writer_id as i64,
                        rec.op_idx as i64
                    )),
                    "lost upsert in WAL: seq={} id={} writer={} op={}",
                    rec.seq,
                    doc.id,
                    rec.writer_id,
                    rec.op_idx
                );
            }
            RecordedOpKind::Delete(id) => {
                *caller_delete_counts
                    .entry((rec.seq, id.clone()))
                    .or_insert(0) += 1;
            }
        }
    }
    assert_eq!(caller_delete_counts, delete_counts_in_wal);

    // Disjoint keys in WAL oracle must match each writer's sequential oracle 100%.
    for (id, expected_doc) in &combined_disjoint_oracle {
        let actual_doc = wal_oracle
            .get(id)
            .unwrap_or_else(|| panic!("disjoint doc {id} missing from WAL oracle"));
        assert_eq!(actual_doc, expected_doc);
    }
    for (id, doc) in &wal_oracle {
        if !id.starts_with("shared-") {
            assert!(
                combined_disjoint_oracle.contains_key(id),
                "deleted disjoint doc {id} still live: {doc:?}"
            );
        }
    }

    // Final QueryEngine strong scan must match the full WAL oracle 100% (exact docs, vectors, attrs).
    let final_resp = engines[0]
        .query(scan_all_req(ns, total_ops + 100))
        .await
        .expect("final strong scan");
    assert_eq!(final_resp.hits.len(), wal_oracle.len());
    for hit in &final_resp.hits {
        let expected = wal_oracle
            .get(&hit.id)
            .unwrap_or_else(|| panic!("unexpected live doc {} in final scan", hit.id));
        assert_eq!(hit.vector.as_ref(), Some(&expected.vector));
        assert_eq!(hit.attributes.as_ref(), Some(&expected.attributes));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate1_64_writers_10000_ops_localfs_group_commit() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::with_wal_writer(
        Arc::clone(&store),
        GroupCommitWalWriter::new(
            Arc::clone(&store),
            GroupCommitWalConfig {
                coalesce_window: Duration::from_millis(2),
                ..Default::default()
            },
        ),
    );

    let ns = "localfs_64w_10k";
    let dim = 16usize;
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

    let writers = 64usize;
    let total_ops = 10_000usize;
    let base_ops = total_ops / writers;
    let rem_ops = total_ops % writers;

    let mut handles = Vec::with_capacity(writers);
    for writer_id in 0..writers {
        let eng = engine.clone();
        let n_ops = base_ops + usize::from(writer_id < rem_ops);
        let seed = 0x51A1_0000_0000_0000u64 ^ (writer_id as u64 + 1);

        handles.push(tokio::spawn(async move {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut oracle: HashMap<DocId, Document> = HashMap::new();
            let mut live_ids: Vec<DocId> = Vec::new();
            let mut next_id = 0usize;

            for op_idx in 0..n_ops {
                let roll: u8 = rng.random_range(0..100);
                if roll < 65 || live_ids.is_empty() {
                    let id = format!("w{writer_id:02}-d{next_id:04}");
                    next_id += 1;
                    let doc = make_doc(
                        &id,
                        generate_unit_vector(&mut rng, dim),
                        vec![
                            ("writer_id", AttrValue::Int(writer_id as i64)),
                            ("op_idx", AttrValue::Int(op_idx as i64)),
                        ],
                    );
                    eng.upsert(ns, vec![doc.clone()]).await.expect("upsert");
                    oracle.insert(id.clone(), doc);
                    live_ids.push(id);
                } else if roll < 88 {
                    let pick = rng.random_range(0..live_ids.len());
                    let id = live_ids[pick].clone();
                    let doc = make_doc(
                        &id,
                        generate_unit_vector(&mut rng, dim),
                        vec![
                            ("writer_id", AttrValue::Int(writer_id as i64)),
                            ("op_idx", AttrValue::Int(op_idx as i64)),
                        ],
                    );
                    eng.upsert(ns, vec![doc.clone()]).await.expect("overwrite");
                    oracle.insert(id, doc);
                } else {
                    let pick = rng.random_range(0..live_ids.len());
                    let id = live_ids.swap_remove(pick);
                    eng.delete(ns, vec![id.clone()]).await.expect("delete");
                    oracle.remove(&id);
                }
            }
            oracle
        }));
    }

    let mut full_oracle: HashMap<DocId, Document> = HashMap::new();
    for h in handles {
        full_oracle.extend(h.await.expect("join"));
    }

    let (manifest, _) = engine.manifest_store().load(ns).await.expect("manifest");
    assert_eq!(manifest.generation, 1 + manifest.wal_files.len() as u64);
    let total_wal_ops: u32 = manifest.wal_files.iter().map(|w| w.op_count).sum();
    assert_eq!(total_wal_ops as usize, total_ops);
    assert_eq!(store.immutability_violations(), 0);

    let resp = engine
        .query(scan_all_req(ns, total_ops + 100))
        .await
        .expect("final scan");
    assert_eq!(resp.hits.len(), full_oracle.len());
    for hit in &resp.hits {
        let expected = full_oracle.get(&hit.id).expect("doc in oracle");
        assert_eq!(hit.vector.as_ref(), Some(&expected.vector));
        assert_eq!(hit.attributes.as_ref(), Some(&expected.attributes));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn gate1_64_independent_writers_shared_keys_strict_wal_seq_oracle() {
    // 64 completely independent WalWriters (coalesce_window=0) racing on a small shared keyspace
    // so every single operation gets a unique WalSeq and total-orders strictly by returned WalSeq.
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));

    let ns = "cas_64_indep";
    let dim = 8usize;
    let setup = FloeQueryEngine::new(Arc::clone(&store));
    setup
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::L2,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .expect("create ns");

    let writers = 64usize;
    let ops_per_writer = 2usize; // 128 independent CAS commits on LocalFsObjectStore
    let mut handles = Vec::with_capacity(writers);
    for writer_id in 0..writers {
        let s = Arc::clone(&store);
        handles.push(tokio::spawn(async move {
            let writer = GroupCommitWalWriter::new(
                Arc::clone(&s),
                GroupCommitWalConfig {
                    coalesce_window: Duration::ZERO,
                    max_cas_retries: 256,
                    base_backoff: Duration::from_millis(1),
                    max_backoff: Duration::from_millis(16),
                    ..Default::default()
                },
            );
            let engine = FloeQueryEngine::with_wal_writer(s, writer);
            let mut rng = ChaCha8Rng::seed_from_u64(9001 + writer_id as u64);
            let mut out = Vec::with_capacity(ops_per_writer);

            for op_idx in 0..ops_per_writer {
                let id = format!("hot-{:02}", rng.random_range(0..12));
                if rng.random_range(0..100) < 70 {
                    let doc = make_doc(
                        &id,
                        generate_unit_vector(&mut rng, dim),
                        vec![
                            ("w", AttrValue::Int(writer_id as i64)),
                            ("i", AttrValue::Int(op_idx as i64)),
                        ],
                    );
                    let seq = engine.upsert(ns, vec![doc.clone()]).await.expect("upsert");
                    out.push((seq, RecordedOpKind::Upsert(doc)));
                } else {
                    let seq = engine.delete(ns, vec![id.clone()]).await.expect("delete");
                    out.push((seq, RecordedOpKind::Delete(id)));
                }
            }
            out
        }));
    }

    let mut caller_ops = Vec::with_capacity(writers * ops_per_writer);
    for h in handles {
        caller_ops.extend(h.await.expect("join"));
    }
    caller_ops.sort_by_key(|(seq, _)| *seq);

    // Every single independent write must have a distinct, contiguous or strictly increasing WalSeq.
    for w in caller_ops.windows(2) {
        assert!(
            w[0].0 < w[1].0,
            "duplicate WalSeq {} across independent writers!",
            w[0].0
        );
    }

    let mut seq_oracle: HashMap<DocId, Document> = HashMap::new();
    for (_, op) in &caller_ops {
        match op {
            RecordedOpKind::Upsert(doc) => {
                seq_oracle.insert(doc.id.clone(), doc.clone());
            }
            RecordedOpKind::Delete(id) => {
                seq_oracle.remove(id);
            }
        }
    }

    let (manifest, _) = setup.manifest_store().load(ns).await.expect("manifest");
    assert_eq!(manifest.wal_files.len(), writers * ops_per_writer);
    assert_eq!(manifest.generation, 1 + (writers * ops_per_writer) as u64);
    assert!(store.snapshot().cas_conflict_count > 0);
    assert_eq!(store.immutability_violations(), 0);

    let resp = setup
        .query(scan_all_req(ns, 1000))
        .await
        .expect("final query");
    assert_eq!(resp.hits.len(), seq_oracle.len());
    for hit in &resp.hits {
        let expected = seq_oracle.get(&hit.id).expect("doc in oracle");
        assert_eq!(hit.vector.as_ref(), Some(&expected.vector));
        assert_eq!(hit.attributes.as_ref(), Some(&expected.attributes));
    }
}

#[tokio::test]
async fn gate1_immediate_read_after_write_oracle() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "raw_oracle";
    let dim = 16usize;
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

    let mut rng = ChaCha8Rng::seed_from_u64(0x1234_5678_9ABC_DEF0);
    let mut oracle: HashMap<DocId, Document> = HashMap::new();
    let mut prev_seq = 0u64;

    for step in 0..250usize {
        let key_pool_id = format!("doc-{:02}", rng.random_range(0..40));
        let action = rng.random_range(0..100);

        let seq = if action < 65 {
            // Upsert / Overwrite / Resurrect
            let bucket = rng.random_range(0..4i64);
            let doc = make_doc(
                &key_pool_id,
                generate_unit_vector(&mut rng, dim),
                vec![
                    ("step", AttrValue::Int(step as i64)),
                    ("bucket", AttrValue::Int(bucket)),
                    ("active", AttrValue::Bool(bucket % 2 == 0)),
                ],
            );
            oracle.insert(key_pool_id.clone(), doc.clone());
            engine.upsert(ns, vec![doc]).await.expect("upsert")
        } else {
            // Delete (including deleting already-absent IDs and deleting live IDs for later resurrection)
            oracle.remove(&key_pool_id);
            engine.delete(ns, vec![key_pool_id]).await.expect("delete")
        };

        assert!(seq > prev_seq, "WalSeq must strictly advance");
        prev_seq = seq;

        // Immediate Read-After-Write: full strong scan
        let scan_resp = engine
            .query(scan_all_req(ns, 100))
            .await
            .expect("immediate scan");
        assert_eq!(scan_resp.hits.len(), oracle.len());
        for hit in &scan_resp.hits {
            let expected = oracle.get(&hit.id).expect("hit must exist in oracle");
            assert_eq!(hit.vector.as_ref(), Some(&expected.vector));
            assert_eq!(hit.attributes.as_ref(), Some(&expected.attributes));
        }

        // Every 5 steps, also verify exact top-10 vector ranking and filtered query against oracle
        if step % 5 == 0 {
            let qvec = generate_unit_vector(&mut rng, dim);
            let expected_top10 = exact_top_k(&oracle, DistanceMetric::Cosine, &qvec, 10);
            let vec_resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qvec.clone()),
                    text_query: None,
                    filter: None,
                    top_k: 10,
                    n_probe: None,
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: false,
                    include_vectors: false,
                })
                .await
                .expect("top10 query");
            let actual_top10: Vec<DocId> = vec_resp.hits.iter().map(|h| h.id.clone()).collect();
            assert_eq!(actual_top10, expected_top10);
            assert!((compute_recall_at_k(&expected_top10, &actual_top10, 10) - 1.0).abs() < 1e-9);

            let filtered_resp = engine
                .query(QueryRequest {
                    namespace: ns.to_string(),
                    vector: Some(qvec.clone()),
                    text_query: None,
                    filter: Some(FilterExpr::Eq("active".into(), AttrValue::Bool(true))),
                    top_k: 10,
                    n_probe: None,
                    consistency: ConsistencyLevel::Strong,
                    include_attributes: true,
                    include_vectors: false,
                })
                .await
                .expect("filtered query");
            let expected_filtered: HashMap<DocId, Document> = oracle
                .iter()
                .filter(|(_, d)| d.attributes.get("active") == Some(&AttrValue::Bool(true)))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let expected_filtered_top10 =
                exact_top_k(&expected_filtered, DistanceMetric::Cosine, &qvec, 10);
            let actual_filtered_top10: Vec<DocId> =
                filtered_resp.hits.iter().map(|h| h.id.clone()).collect();
            assert_eq!(actual_filtered_top10, expected_filtered_top10);
            for hit in &filtered_resp.hits {
                assert_eq!(
                    hit.attributes.as_ref().and_then(|a| a.get("active")),
                    Some(&AttrValue::Bool(true))
                );
            }
        }
    }

    assert_eq!(store.immutability_violations(), 0);
}

#[tokio::test]
async fn gate1_crash_and_full_restart_recovery() {
    let dir = tempdir().expect("tempdir");
    let ns = "crash_recovery_ns";
    let dim = 8usize;

    let mut oracle: HashMap<DocId, Document> = HashMap::new();
    let mut rng = ChaCha8Rng::seed_from_u64(0xFEED_FACE_1234);

    let (expected_gen, expected_seq) = {
        let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));

        engine
            .create_namespace(
                ns,
                NamespaceSchema {
                    vector_dim: dim,
                    metric: DistanceMetric::DotProduct,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .expect("create ns");

        // Batch 1: initial inserts
        let mut batch1 = Vec::new();
        for i in 0..50usize {
            let d = make_doc(
                &format!("doc-{i:03}"),
                generate_unit_vector(&mut rng, dim),
                vec![("gen", AttrValue::Int(1))],
            );
            oracle.insert(d.id.clone(), d.clone());
            batch1.push(d);
        }
        engine.upsert(ns, batch1).await.expect("batch1");

        // Batch 2: deletes (tombstones)
        let to_delete: Vec<DocId> = (0..20).map(|i| format!("doc-{i:03}")).collect();
        for id in &to_delete {
            oracle.remove(id);
        }
        engine.delete(ns, to_delete).await.expect("delete batch");

        // Batch 3: overwrites (20..30) + resurrections (0..5)
        let mut batch3 = Vec::new();
        for i in 20..30usize {
            let d = make_doc(
                &format!("doc-{i:03}"),
                generate_unit_vector(&mut rng, dim),
                vec![("gen", AttrValue::Int(2))],
            );
            oracle.insert(d.id.clone(), d.clone());
            batch3.push(d);
        }
        for i in 0..5usize {
            let d = make_doc(
                &format!("doc-{i:03}"),
                generate_unit_vector(&mut rng, dim),
                vec![
                    ("gen", AttrValue::Int(3)),
                    ("resurrected", AttrValue::Bool(true)),
                ],
            );
            oracle.insert(d.id.clone(), d.clone());
            batch3.push(d);
        }
        engine.upsert(ns, batch3).await.expect("batch3");

        let (manifest, _) = engine.manifest_store().load(ns).await.expect("manifest");
        assert_eq!(store.immutability_violations(), 0);
        (manifest.generation, manifest.latest_wal_seq)
    }; // All in-memory engine/writer/store instances dropped here (simulated crash)

    // Full restart from the same LocalFsObjectStore directory
    let fs_restarted = LocalFsObjectStore::new(dir.path()).expect("reopen local fs");
    let store_restarted = Arc::new(InstrumentedObjectStore::new(fs_restarted));
    let engine_restarted = FloeQueryEngine::new(Arc::clone(&store_restarted));

    let (recovered_manifest, _) = engine_restarted
        .manifest_store()
        .load(ns)
        .await
        .expect("load manifest after restart");
    assert_eq!(recovered_manifest.generation, expected_gen);
    assert_eq!(recovered_manifest.latest_wal_seq, expected_seq);

    let resp = engine_restarted
        .query(scan_all_req(ns, 1000))
        .await
        .expect("query after restart");
    assert_eq!(resp.hits.len(), oracle.len());
    for hit in &resp.hits {
        let expected = oracle.get(&hit.id).expect("recovered doc in oracle");
        assert_eq!(hit.vector.as_ref(), Some(&expected.vector));
        assert_eq!(hit.attributes.as_ref(), Some(&expected.attributes));
    }

    // Verify new writes after restart continue cleanly from recovered generation/seq
    let post_doc = make_doc(
        "doc-post-restart",
        generate_unit_vector(&mut rng, dim),
        vec![("after_restart", AttrValue::Bool(true))],
    );
    let post_seq = engine_restarted
        .upsert(ns, vec![post_doc.clone()])
        .await
        .expect("post-restart upsert");
    assert_eq!(post_seq, expected_seq + 1);
    let (post_manifest, _) = engine_restarted
        .manifest_store()
        .load(ns)
        .await
        .expect("post manifest");
    assert_eq!(post_manifest.generation, expected_gen + 1);
    assert_eq!(store_restarted.immutability_violations(), 0);
}

#[tokio::test]
async fn gate1_bit_flip_corruption_returns_corrupt_data() {
    let dir = tempdir().expect("tempdir");
    let fs_store = LocalFsObjectStore::new(dir.path()).expect("local fs");
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let ns = "corrupt_wal_ns";
    let seq = engine
        .upsert(
            ns,
            vec![make_doc(
                "doc-1",
                vec![0.25, 0.5, 0.75, 1.0],
                vec![("k", AttrValue::String("important".into()))],
            )],
        )
        .await
        .expect("upsert");

    let wkey = wal_key(ns, seq);
    let disk_path = dir.path().join("data").join(&wkey);
    let original_bytes = fs::read(&disk_path).expect("read wal file on disk");
    assert!(original_bytes.len() > 44);

    // 1) Flip a byte in the WAL payload body on LocalFsObjectStore
    let mut flipped_body = original_bytes.clone();
    let mid = flipped_body.len() / 2;
    flipped_body[mid] ^= 0x01;
    fs::write(&disk_path, &flipped_body).expect("corrupt wal body on disk");

    let err_query = engine
        .query(scan_all_req(ns, 10))
        .await
        .expect_err("query must fail on bit-flipped WAL body");
    assert!(
        matches!(err_query, FloeError::CorruptData { .. }),
        "expected CorruptData on WAL body flip, got {err_query:?}"
    );

    let wal_reader = WalReader::new(Arc::clone(&store));
    let err_reader = wal_reader
        .read_segment(ns, seq)
        .await
        .expect_err("WalReader must reject corrupted WAL");
    assert!(matches!(err_reader, FloeError::CorruptData { .. }));

    // 2) Flip a byte in the trailing 4-byte CRC32C footer
    let mut flipped_crc = original_bytes.clone();
    let last = flipped_crc.len() - 1;
    flipped_crc[last] ^= 0x80;
    fs::write(&disk_path, &flipped_crc).expect("corrupt wal footer on disk");

    let err_crc = engine
        .query(scan_all_req(ns, 10))
        .await
        .expect_err("query must fail on bit-flipped WAL CRC");
    assert!(matches!(err_crc, FloeError::CorruptData { .. }));

    // 3) Truncate WAL file
    fs::write(&disk_path, &original_bytes[..original_bytes.len() - 5])
        .expect("truncate wal on disk");
    let err_trunc = engine
        .query(scan_all_req(ns, 10))
        .await
        .expect_err("query must fail on truncated WAL");
    assert!(matches!(err_trunc, FloeError::CorruptData { .. }));

    // 4) Corrupt manifest.json
    let mkey = manifest_key(ns);
    let mpath = dir.path().join("data").join(&mkey);
    fs::write(&mpath, b"{corrupt_json").expect("corrupt manifest on disk");
    let err_manifest = engine
        .query(scan_all_req(ns, 10))
        .await
        .expect_err("query must fail on corrupt manifest");
    assert!(matches!(err_manifest, FloeError::CorruptData { .. }));
}

#[tokio::test]
async fn gate1_invariant1_immutability_guard() {
    let store = InstrumentedObjectStore::new(InMemoryObjectStore::new());
    let wkey = "namespaces/inv1/wal/0000000000000001.wal";
    let ikey = "namespaces/inv1/indexes/01JEX000000000000000000000/centroids.bin";

    store
        .put_if_not_exists(wkey, Bytes::from_static(b"wal-v1"))
        .await
        .expect("initial wal");
    store
        .put_if_not_exists(ikey, Bytes::from_static(b"idx-v1"))
        .await
        .expect("initial idx");
    assert_eq!(store.immutability_violations(), 0);

    // Attempt overwrite on WAL via put -> blocked + counted
    assert!(store
        .put(wkey, Bytes::from_static(b"wal-v2"))
        .await
        .is_err());
    assert_eq!(store.immutability_violations(), 1);

    // Attempt overwrite on index via put_if_match -> blocked + counted
    assert!(store
        .put_if_match(ikey, Bytes::from_static(b"idx-v2"), "etag")
        .await
        .is_err());
    assert_eq!(store.immutability_violations(), 2);
}
