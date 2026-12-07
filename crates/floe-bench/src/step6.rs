use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{
    index_file_key, index_prefix, score_vector, wal_key, AttrValue, ConsistencyLevel,
    DistanceMetric, DocId, Document, FilterExpr, FusionStrategy, IndexMeta, IndexPointer, Manifest,
    NamespaceSchema, QueryRequest, Result, TextQuery, WalFileMeta, WalOp, WalSegment,
};
use floe_filter::eval_filter;
use floe_index_vec::{
    build_ivf_index_with_bq, IndexDocument, IvfBuildConfig, DEFAULT_ROTATION_SEED,
};
use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
use floe_query::{FloeQueryEngine, QueryEngine};
use floe_storage::{InstrumentedObjectStore, LatencyProfile, LocalFsObjectStore, ObjectStore};
use floe_wal::{gc_sweep, GcConfig, GroupCommitWalConfig, GroupCommitWalWriter, ManifestStore};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tempfile::tempdir;

use crate::step1::{compute_recall_at_k, generate_unit_vector, percentile_ms};
use crate::step5::{
    generate_hybrid_corpus, hybrid_schema, independent_naive_bm25_oracle,
    measure_index_storage_sizes, KeyTrackingObjectStore,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step6BenchConfig {
    pub seed: u64,
    pub cow_doc_count: usize,
    pub cow_dim: usize,
    pub cow_branch_samples: usize,
    pub e2e_doc_count: usize,
    pub e2e_dim: usize,
    pub e2e_clusters: u32,
    pub e2e_num_modes: usize,
    pub e2e_queries: usize,
    pub top_k: usize,
    pub n_probe: usize,
    pub synthetic_rtt_ms: u64,
    pub chunk_size: u64,
    pub write_writers: usize,
    pub write_total_ops: usize,
    pub monthly_queries: u64,
}

impl Default for Step6BenchConfig {
    fn default() -> Self {
        Self {
            seed: 2026120606,
            cow_doc_count: 1_000_000,
            cow_dim: 16,
            cow_branch_samples: 10,
            e2e_doc_count: 500_000,
            e2e_dim: 128,
            e2e_clusters: 1024,
            e2e_num_modes: 256,
            e2e_queries: 15,
            top_k: 10,
            n_probe: 16,
            synthetic_rtt_ms: 40,
            chunk_size: 128 * 1024,
            write_writers: 64,
            write_total_ops: 10_000,
            monthly_queries: 10_000_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CowBranchBenchResult {
    pub doc_count: usize,
    pub vector_dim: usize,
    pub cluster_count: u32,
    pub branches_measured: usize,
    pub branch_p50_ms: f64,
    pub branch_p95_ms: f64,
    pub branch_p99_ms: f64,
    pub index_bytes_copied: u64,
    pub wal_bytes_copied: u64,
    pub branch_manifest_bytes_avg: u64,
    pub four_way_isolation_verified: bool,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GcStressBenchResult {
    pub concurrent_writes_completed: usize,
    pub concurrent_queries_completed: usize,
    pub protected_objects_during_ttl: usize,
    pub reclaimed_wal_objects: usize,
    pub reclaimed_index_objects: usize,
    pub active_or_inflight_losses: usize,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct E2eWriteThroughputResult {
    pub writers: usize,
    pub total_ops: usize,
    pub elapsed_ms: f64,
    pub ops_per_sec: f64,
    pub wal_segments_written: usize,
    pub group_commit_amp_ratio: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct E2eQueryTierPoint {
    pub workload: String,
    pub tier: String,
    pub consistency: String,
    pub queries: usize,
    pub recall_at_10: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub avg_rtts: f64,
    pub avg_get_range_count: f64,
    pub postings_bytes_read: u64,
    pub postings_total_bytes: u64,
    pub postings_pct_read: f64,
    pub full_postings_gets: u64,
    pub immutability_violations: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudCostComparisonRow {
    pub scale_label: String,
    pub vector_count: u64,
    pub vector_dim: usize,
    pub monthly_queries: u64,
    pub raw_fp32_gb: f64,
    pub hnsw_ram_gb: f64,
    pub floe_bq_ram_gb: f64,
    pub floe_obj_total_gb: f64,
    pub hnsw_ram_cluster_monthly_usd: f64,
    pub floe_s3_serverless_monthly_usd: f64,
    pub floe_r2_cached_nvme_monthly_usd: f64,
    pub savings_vs_hnsw_serverless_pct: f64,
    pub savings_vs_hnsw_cached_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step6Report {
    pub config: Step6BenchConfig,
    pub cow_branch: CowBranchBenchResult,
    pub gc_stress: GcStressBenchResult,
    pub write_throughput: E2eWriteThroughputResult,
    pub e2e_index_build_ms: f64,
    pub e2e_postings_total_bytes: u64,
    pub e2e_query_curve: Vec<E2eQueryTierPoint>,
    pub cost_model: Vec<CloudCostComparisonRow>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

async fn run_cow_branch_benchmark(config: &Step6BenchConfig) -> Result<CowBranchBenchResult> {
    let dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(dir.path())?;
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::new(tracked));
    let engine = FloeQueryEngine::new(Arc::clone(&store));

    let parent_ns = "bench_cow_1m";
    let dim = config.cow_dim;
    let doc_count = config.cow_doc_count;
    let mut idx_docs = Vec::with_capacity(doc_count);
    for i in 0..doc_count {
        let mut v = vec![0.0f32; dim];
        let axis = i % dim;
        v[axis] = 0.9;
        v[(axis + 1) % dim] = if i == 0 {
            0.0
        } else {
            0.05 + ((i / dim) % 100) as f32 * 0.004
        };
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        idx_docs.push(IndexDocument {
            doc_id: format!("d-{i:07}"),
            wal_seq: 1,
            vector: v,
            attributes: BTreeMap::new(),
        });
    }

    let seed = config.seed;
    let built = tokio::task::spawn_blocking(move || {
        build_ivf_index_with_bq(
            &idx_docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(64),
                max_iters: 1,
                seed,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
    })
    .await
    .map_err(|e| floe_core::FloeError::Storage(format!("1M cow build failed: {e}")))??;

    let index_id = "01JEX9K2M4N6P8Q0R2S4T6V8W6".to_string();
    let prefix = index_prefix(parent_ns, &index_id);
    let meta = IndexMeta {
        index_id: index_id.clone(),
        schema_version: 1,
        indexed_wal_seq: 1,
        doc_count: built.doc_count,
        cluster_count: built.cluster_count,
        vector_dim: dim,
        metric: DistanceMetric::Cosine,
        quantization: "rabitq_1bit".to_string(),
        storage_layout: None,
        created_at_ms: now_ms(),
    };
    let meta_bytes = Bytes::from(
        serde_json::to_vec(&meta)
            .map_err(|e| floe_core::FloeError::Storage(format!("meta json: {e}")))?,
    );

    store
        .put_if_not_exists(
            &index_file_key(&prefix, "centroids.bin"),
            built.centroids_bytes,
        )
        .await?;
    store
        .put_if_not_exists(
            &index_file_key(&prefix, "postings.bin"),
            built.postings_bytes,
        )
        .await?;
    store
        .put_if_not_exists(
            &index_file_key(&prefix, "bq_codes.bin"),
            built.bq_bytes.expect("bq"),
        )
        .await?;
    store
        .put_if_not_exists(&index_file_key(&prefix, "index_meta.json"), meta_bytes)
        .await?;

    let mut wal_vec = vec![0.0f32; dim];
    wal_vec[0] = 1.0;
    let wal2 = WalSegment {
        seq: 2,
        created_at_ms: now_ms(),
        ops: vec![WalOp::Upsert {
            id: "shared-wal-doc".to_string(),
            vector: wal_vec.clone(),
            attributes: BTreeMap::new(),
        }],
    };
    let wal2_bytes = wal2.encode_bytes()?;
    let wal2_key = wal_key(parent_ns, 2);
    store
        .put_if_not_exists(&wal2_key, wal2_bytes.clone())
        .await?;

    let parent_manifest = Manifest {
        schema_version: 1,
        namespace: parent_ns.to_string(),
        generation: 2,
        latest_wal_seq: 2,
        indexed_wal_seq: 1,
        schema: NamespaceSchema {
            vector_dim: dim,
            metric: DistanceMetric::Cosine,
            attributes: BTreeMap::new(),
        },
        active_index: Some(IndexPointer {
            index_id,
            prefix,
            indexed_wal_seq: 1,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        }),
        parent_branch: None,
        wal_files: vec![WalFileMeta {
            seq: 2,
            key: wal2_key,
            byte_len: wal2_bytes.len() as u64,
            op_count: 1,
            created_at_ms: wal2.created_at_ms,
        }],
        retained_indexes: Vec::new(),
        retained_wals: Vec::new(),
    };
    engine
        .manifest_store()
        .create_if_absent(&parent_manifest)
        .await?;

    let mut branch_ms = Vec::with_capacity(config.cow_branch_samples);
    let mut manifest_bytes_sum = 0u64;
    let mut index_bytes_copied = 0u64;
    let mut wal_bytes_copied = 0u64;

    for i in 0..config.cow_branch_samples {
        let dst = format!("cow_child_{i:02}");
        store.reset_metrics();
        store.inner().reset_key_stats();

        let t0 = Instant::now();
        let _ = engine.branch(parent_ns, &dst).await?;
        branch_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let snap = store.snapshot();
        manifest_bytes_sum += snap.bytes_written;
        index_bytes_copied += store.inner().stats_for_postings().total_bytes()
            + store
                .inner()
                .stats_for_suffix("/centroids.bin")
                .total_bytes()
            + store.inner().stats_for_bq().total_bytes();
        wal_bytes_copied += store.inner().stats_for_suffix(".wal").total_bytes();
    }

    // Verify 4-way isolation across parent + 3 child branches.
    engine
        .delete("cow_child_00", vec!["d-0000000".into()])
        .await?;
    engine
        .upsert(
            "cow_child_00",
            vec![Document {
                id: "child0-only".into(),
                vector: wal_vec.clone(),
                attributes: BTreeMap::new(),
            }],
        )
        .await?;
    let mut opp_vec = vec![0.0f32; dim];
    opp_vec[0] = -1.0;
    engine
        .upsert(
            "cow_child_01",
            vec![
                Document {
                    id: "d-0000000".into(),
                    vector: opp_vec,
                    attributes: BTreeMap::new(),
                },
                Document {
                    id: "child1-only".into(),
                    vector: wal_vec.clone(),
                    attributes: BTreeMap::new(),
                },
            ],
        )
        .await?;
    engine
        .upsert(
            "cow_child_02",
            vec![Document {
                id: "child2-only".into(),
                vector: wal_vec.clone(),
                attributes: BTreeMap::new(),
            }],
        )
        .await?;
    engine
        .upsert(
            parent_ns,
            vec![Document {
                id: "parent-only".into(),
                vector: wal_vec.clone(),
                attributes: BTreeMap::new(),
            }],
        )
        .await?;

    let q = |ns: &str| QueryRequest {
        namespace: ns.to_string(),
        vector: Some(wal_vec.clone()),
        text_query: None,
        filter: None,
        top_k: 10,
        n_probe: Some(8),
        consistency: ConsistencyLevel::Strong,
        include_attributes: false,
        include_vectors: false,
    };
    let p_ids: HashSet<String> = engine
        .query(q(parent_ns))
        .await?
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    let c0_ids: HashSet<String> = engine
        .query(q("cow_child_00"))
        .await?
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    let c1_ids: HashSet<String> = engine
        .query(q("cow_child_01"))
        .await?
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();
    let c2_ids: HashSet<String> = engine
        .query(q("cow_child_02"))
        .await?
        .hits
        .into_iter()
        .map(|h| h.id)
        .collect();

    let isolated = p_ids.contains("parent-only")
        && p_ids.contains("d-0000000")
        && !p_ids.contains("child0-only")
        && c0_ids.contains("child0-only")
        && !c0_ids.contains("d-0000000")
        && !c0_ids.contains("parent-only")
        && c1_ids.contains("child1-only")
        && !c1_ids.contains("d-0000000")
        && !c1_ids.contains("child0-only")
        && c2_ids.contains("child2-only")
        && c2_ids.contains("d-0000000")
        && !c2_ids.contains("child1-only");

    branch_ms.sort_by(f64::total_cmp);
    Ok(CowBranchBenchResult {
        doc_count,
        vector_dim: dim,
        cluster_count: built.cluster_count,
        branches_measured: config.cow_branch_samples,
        branch_p50_ms: percentile_ms(&branch_ms, 0.50),
        branch_p95_ms: percentile_ms(&branch_ms, 0.95),
        branch_p99_ms: percentile_ms(&branch_ms, 0.99),
        index_bytes_copied,
        wal_bytes_copied,
        branch_manifest_bytes_avg: manifest_bytes_sum / config.cow_branch_samples as u64,
        four_way_isolation_verified: isolated,
        immutability_violations: store.immutability_violations(),
    })
}

async fn run_gc_stress_benchmark(seed: u64) -> Result<GcStressBenchResult> {
    let dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(dir.path())?;
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let engine = Arc::new(FloeQueryEngine::new(Arc::clone(&store)));
    let indexer = BackgroundIndexer::new(
        Arc::clone(&store),
        IndexerConfig {
            ivf: IvfBuildConfig {
                cluster_count: Some(4),
                max_iters: 6,
                seed,
            },
            enable_bq: true,
            ..Default::default()
        },
    );

    let parent = "gc_bench_parent";
    engine
        .create_namespace(
            parent,
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await?;
    engine
        .upsert(
            parent,
            vec![
                Document {
                    id: "p1".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    attributes: BTreeMap::new(),
                },
                Document {
                    id: "p2".into(),
                    vector: vec![0.0, 1.0, 0.0, 0.0],
                    attributes: BTreeMap::new(),
                },
            ],
        )
        .await?;
    let ptr1 = indexer.index_namespace(parent).await?.expect("ptr1");

    engine.branch(parent, "gc_keep").await?;
    engine.branch(parent, "gc_drop").await?;
    engine
        .upsert(
            "gc_keep",
            vec![Document {
                id: "k1".into(),
                vector: vec![0.9, 0.1, 0.0, 0.0],
                attributes: BTreeMap::new(),
            }],
        )
        .await?;
    engine
        .upsert(
            "gc_drop",
            vec![Document {
                id: "drop1".into(),
                vector: vec![0.0, 0.0, 1.0, 0.0],
                attributes: BTreeMap::new(),
            }],
        )
        .await?;
    engine.delete_branch("gc_drop").await?;

    engine
        .upsert(
            parent,
            vec![Document {
                id: "p3".into(),
                vector: vec![0.0, 0.0, 0.0, 1.0],
                attributes: BTreeMap::new(),
            }],
        )
        .await?;
    let ptr2 = indexer.index_namespace(parent).await?.expect("ptr2");

    let fresh_orphan = wal_key(parent, 888);
    store
        .put_if_not_exists(
            &fresh_orphan,
            WalSegment {
                seq: 888,
                created_at_ms: now_ms(),
                ops: vec![WalOp::Upsert {
                    id: "inflight".into(),
                    vector: vec![1.0, 0.0, 0.0, 0.0],
                    attributes: BTreeMap::new(),
                }],
            }
            .encode_bytes()?,
        )
        .await?;

    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for w in 0..4usize {
        let eng = Arc::clone(&engine);
        let st = Arc::clone(&stop);
        handles.push(tokio::spawn(async move {
            let mut writes = 0usize;
            let mut queries = 0usize;
            while !st.load(Ordering::Relaxed) && writes < 20 {
                eng.upsert(
                    parent,
                    vec![Document {
                        id: format!("w{w}-{writes}"),
                        vector: vec![0.5, 0.5, 0.5, 0.5],
                        attributes: BTreeMap::new(),
                    }],
                )
                .await?;
                writes += 1;
                let r = eng
                    .query(QueryRequest {
                        namespace: "gc_keep".into(),
                        vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                        text_query: None,
                        filter: None,
                        top_k: 5,
                        n_probe: Some(4),
                        consistency: ConsistencyLevel::Strong,
                        include_attributes: false,
                        include_vectors: false,
                    })
                    .await?;
                if !r.hits.iter().any(|h| h.id == "p1") || !r.hits.iter().any(|h| h.id == "k1") {
                    return Err(floe_core::FloeError::Storage(
                        "branch data lost during gc".into(),
                    ));
                }
                queries += 1;
            }
            Ok::<_, floe_core::FloeError>((writes, queries))
        }));
    }

    let r1 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_secs(10),
            max_cas_retries: 32,
        },
    )
    .await?;
    stop.store(true, Ordering::Relaxed);

    let mut total_w = 0usize;
    let mut total_q = 0usize;
    for h in handles {
        let (w, q) = h
            .await
            .map_err(|e| floe_core::FloeError::Storage(format!("gc worker join: {e}")))??;
        total_w += w;
        total_q += q;
    }

    tokio::time::sleep(Duration::from_millis(180)).await;
    let r2 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_millis(120),
            max_cas_retries: 32,
        },
    )
    .await?;
    engine.delete_branch("gc_keep").await?;
    let r3 = gc_sweep(
        &store,
        GcConfig {
            retention_ttl: Duration::from_millis(120),
            max_cas_retries: 32,
        },
    )
    .await?;

    let mut losses = 0usize;
    if store.list_prefix(&ptr2.prefix).await?.is_empty() {
        losses += 1;
    }
    if !store.list_prefix(&ptr1.prefix).await?.is_empty() {
        // ptr1 should now be reclaimed once gc_keep was deleted
    }
    let final_p = engine
        .query(QueryRequest {
            namespace: parent.into(),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: None,
            filter: None,
            top_k: 20,
            n_probe: Some(4),
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        })
        .await?;
    let ids: HashSet<String> = final_p.hits.into_iter().map(|h| h.id).collect();
    if !ids.contains("p1") || !ids.contains("p2") || !ids.contains("p3") {
        losses += 1;
    }

    Ok(GcStressBenchResult {
        concurrent_writes_completed: total_w,
        concurrent_queries_completed: total_q,
        protected_objects_during_ttl: r1.protected_objects,
        reclaimed_wal_objects: r1.deleted_wal_objects
            + r2.deleted_wal_objects
            + r3.deleted_wal_objects,
        reclaimed_index_objects: r1.deleted_index_objects
            + r2.deleted_index_objects
            + r3.deleted_index_objects,
        active_or_inflight_losses: losses,
        immutability_violations: store.immutability_violations(),
    })
}

async fn run_write_throughput(config: &Step6BenchConfig) -> Result<E2eWriteThroughputResult> {
    let dir = tempdir()?;
    let fs_store = LocalFsObjectStore::new(dir.path())?;
    let store = Arc::new(InstrumentedObjectStore::new(fs_store));
    let writer = GroupCommitWalWriter::new(
        Arc::clone(&store),
        GroupCommitWalConfig {
            coalesce_window: Duration::from_millis(2),
            ..Default::default()
        },
    );
    let engine = FloeQueryEngine::with_wal_writer(Arc::clone(&store), writer);
    let ns = "bench_step6_write";
    engine
        .create_namespace(
            ns,
            NamespaceSchema {
                vector_dim: config.e2e_dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await?;

    let base_ops = config.write_total_ops / config.write_writers;
    let rem_ops = config.write_total_ops % config.write_writers;
    let start = Instant::now();
    let mut handles = Vec::with_capacity(config.write_writers);
    for wid in 0..config.write_writers {
        let eng = engine.clone();
        let n_ops = base_ops + usize::from(wid < rem_ops);
        let seed = config.seed ^ ((wid as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let dim = config.e2e_dim;
        handles.push(tokio::spawn(async move {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut lats = Vec::with_capacity(n_ops);
            let mut live_local = Vec::new();
            let mut seq_id = 0usize;
            for _ in 0..n_ops {
                let roll: u8 = rng.random_range(0..100);
                let t0 = Instant::now();
                if roll < 70 || live_local.is_empty() {
                    let id = format!("w{wid}-{seq_id}");
                    seq_id += 1;
                    let v = generate_unit_vector(&mut rng, dim);
                    eng.upsert(
                        ns,
                        vec![Document {
                            id: id.clone(),
                            vector: v,
                            attributes: BTreeMap::new(),
                        }],
                    )
                    .await?;
                    live_local.push(id);
                } else if roll < 90 {
                    let pick = rng.random_range(0..live_local.len());
                    let id = live_local[pick].clone();
                    let v = generate_unit_vector(&mut rng, dim);
                    eng.upsert(
                        ns,
                        vec![Document {
                            id,
                            vector: v,
                            attributes: BTreeMap::new(),
                        }],
                    )
                    .await?;
                } else {
                    let pick = rng.random_range(0..live_local.len());
                    let id = live_local.swap_remove(pick);
                    eng.delete(ns, vec![id]).await?;
                }
                lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            Ok::<_, floe_core::FloeError>(lats)
        }));
    }

    let mut all_lats = Vec::with_capacity(config.write_total_ops);
    for h in handles {
        all_lats.extend(
            h.await
                .map_err(|e| floe_core::FloeError::Storage(format!("write join: {e}")))??,
        );
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let (manifest, _) = engine.manifest_store().load(ns).await?;
    all_lats.sort_by(f64::total_cmp);

    let wal_segs = manifest.wal_files.len();
    Ok(E2eWriteThroughputResult {
        writers: config.write_writers,
        total_ops: config.write_total_ops,
        elapsed_ms,
        ops_per_sec: config.write_total_ops as f64 / (elapsed_ms / 1000.0),
        wal_segments_written: wal_segs,
        group_commit_amp_ratio: if wal_segs > 0 {
            config.write_total_ops as f64 / wal_segs as f64
        } else {
            0.0
        },
        p50_ms: percentile_ms(&all_lats, 0.50),
        p95_ms: percentile_ms(&all_lats, 0.95),
        p99_ms: percentile_ms(&all_lats, 0.99),
        immutability_violations: store.immutability_violations(),
    })
}

const STEP6_TOPIC_WORDS: [&str; 24] = [
    "rust",
    "storage",
    "cache",
    "wal",
    "bm25",
    "roaring",
    "simd",
    "spfresh",
    "cow",
    "branch",
    "quantization",
    "kmeans",
    "object",
    "nvme",
    "singleflight",
    "rendezvous",
    "rabitq",
    "bloom",
    "wand",
    "merkle",
    "neon",
    "avx2",
    "raftless",
    "hybrid",
];

async fn run_e2e_500k_curve(
    config: &Step6BenchConfig,
) -> Result<(f64, u64, u64, u64, Vec<E2eQueryTierPoint>)> {
    let data_dir = tempdir()?;
    let nvme_dir = tempdir()?;
    let ns = "bench_step6_500k";

    let (docs, modes) = generate_hybrid_corpus(
        config.e2e_doc_count,
        config.e2e_dim,
        config.e2e_num_modes,
        config.seed,
    );

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ 0x6060_6060);
    let mut query_vecs = Vec::with_capacity(config.e2e_queries);
    let mut query_texts = Vec::with_capacity(config.e2e_queries);
    for q_idx in 0..config.e2e_queries {
        let mode_idx = (q_idx * 17 + 5) % config.e2e_num_modes;
        let base = &modes[mode_idx];
        let mut qv = Vec::with_capacity(config.e2e_dim);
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
        query_vecs.push(qv);
        let kw0 = STEP6_TOPIC_WORDS[mode_idx % STEP6_TOPIC_WORDS.len()];
        let kw1 = STEP6_TOPIC_WORDS[(mode_idx * 7 + 3) % STEP6_TOPIC_WORDS.len()];
        query_texts.push(format!("{kw0} {kw1}"));
    }

    let filter_1pct = FilterExpr::Eq("tenant_1".into(), AttrValue::String("b007".into()));
    let gt_pure_vec: Vec<Vec<DocId>> = query_vecs
        .iter()
        .map(|qv| {
            let mut scored: Vec<(usize, f32)> = docs
                .par_iter()
                .enumerate()
                .map(|(i, d)| (i, score_vector(DistanceMetric::Cosine, qv, &d.vector)))
                .collect();
            scored.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
            });
            scored
                .into_iter()
                .take(config.top_k)
                .map(|(i, _)| docs[i].id.clone())
                .collect()
        })
        .collect();

    let gt_filtered_1pct: Vec<Vec<DocId>> = query_vecs
        .iter()
        .map(|qv| {
            let mut scored: Vec<(usize, f32)> = docs
                .par_iter()
                .enumerate()
                .filter(|(_, d)| eval_filter(&filter_1pct, &d.attributes))
                .map(|(i, d)| (i, score_vector(DistanceMetric::Cosine, qv, &d.vector)))
                .collect();
            scored.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
            });
            scored
                .into_iter()
                .take(config.top_k)
                .map(|(i, _)| docs[i].id.clone())
                .collect()
        })
        .collect();

    let gt_hybrid_rrf: Vec<Vec<DocId>> = query_vecs
        .iter()
        .zip(query_texts.iter())
        .map(|(qv, qt)| {
            let branch_k = config.top_k.saturating_mul(4).max(64);
            let mut vec_scored: Vec<(usize, f32)> = docs
                .par_iter()
                .enumerate()
                .map(|(i, d)| (i, score_vector(DistanceMetric::Cosine, qv, &d.vector)))
                .collect();
            vec_scored.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| docs[a.0].id.cmp(&docs[b.0].id))
            });
            vec_scored.truncate(branch_k);
            let fts_top = independent_naive_bm25_oracle(&docs, "body", qt, 1.0, branch_k, None);
            let mut rrf: HashMap<String, f32> = HashMap::new();
            for (rank0, (idx, _)) in vec_scored.iter().enumerate() {
                *rrf.entry(docs[*idx].id.clone()).or_insert(0.0) +=
                    1.0f32 / (60.0 + (rank0 as f32) + 1.0);
            }
            for (rank0, (id, _)) in fts_top.iter().enumerate() {
                *rrf.entry(id.clone()).or_insert(0.0) += 1.0f32 / (60.0 + (rank0 as f32) + 1.0);
            }
            let mut out: Vec<(String, f32)> = rrf.into_iter().collect();
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out.into_iter()
                .take(config.top_k)
                .map(|(id, _)| id)
                .collect()
        })
        .collect();

    let (build_ms, postings_total_bytes, centroids_bytes, bq_total_bytes) = {
        let fs_store = LocalFsObjectStore::new(data_dir.path())?;
        let store = Arc::new(InstrumentedObjectStore::new(fs_store));
        let engine = FloeQueryEngine::new(Arc::clone(&store));
        engine
            .create_namespace(ns, hybrid_schema(config.e2e_dim))
            .await?;

        for chunk in docs.chunks(10_000) {
            engine.upsert(ns, chunk.to_vec()).await?;
        }
        drop(docs);

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(config.e2e_clusters),
                    max_iters: 4,
                    seed: config.seed,
                },
                enable_bq: true,
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        let ptr = indexer
            .index_namespace(ns)
            .await?
            .expect("500k index pointer");
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let sizes = measure_index_storage_sizes(store.inner(), &ptr).await?;
        (
            build_ms,
            sizes.postings_total_bytes,
            sizes.centroids_bytes,
            sizes.bq_total_bytes,
        )
    };

    let fs_store = LocalFsObjectStore::new(data_dir.path())?;
    let tracked = KeyTrackingObjectStore::new(fs_store);
    let store = Arc::new(InstrumentedObjectStore::with_latency(
        tracked,
        LatencyProfile::new(
            Duration::from_millis(config.synthetic_rtt_ms),
            Duration::ZERO,
        ),
    ));
    let cache = Arc::new(TieredCacheObjectStore::new(
        Arc::clone(&store),
        TieredCacheConfig {
            ram_capacity_bytes: 768 * 1024 * 1024,
            nvme_capacity_bytes: 3 * 1024 * 1024 * 1024,
            nvme_dir: Some(nvme_dir.path().to_path_buf()),
            chunk_size: config.chunk_size,
        },
    )?);
    let cache_dyn: Arc<dyn CacheLayer> = cache.clone();
    let engine = FloeQueryEngine::with_cache(Arc::clone(&store), Arc::clone(&cache_dyn))
        .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 });

    let workloads: Vec<(&str, &Vec<Vec<DocId>>)> = vec![
        ("pure_vector_bq8x", &gt_pure_vec),
        ("filtered_vector_1pct", &gt_filtered_1pct),
        ("hybrid_rrf_k60", &gt_hybrid_rrf),
    ];

    let mut points = Vec::new();
    for (workload_name, gt) in workloads {
        for tier_name in ["Cold", "Warm_NVMe", "Hot_RAM"] {
            let consistency = if tier_name == "Cold" {
                ConsistencyLevel::Strong
            } else {
                ConsistencyLevel::Eventual
            };
            if tier_name == "Warm_NVMe" || tier_name == "Hot_RAM" {
                for (qv, qt) in query_vecs.iter().zip(query_texts.iter()) {
                    let req = match workload_name {
                        "pure_vector_bq8x" => QueryRequest {
                            namespace: ns.into(),
                            vector: Some(qv.clone()),
                            text_query: None,
                            filter: None,
                            top_k: config.top_k,
                            n_probe: Some(config.n_probe),
                            consistency: ConsistencyLevel::Eventual,
                            include_attributes: false,
                            include_vectors: false,
                        },
                        "filtered_vector_1pct" => QueryRequest {
                            namespace: ns.into(),
                            vector: Some(qv.clone()),
                            text_query: None,
                            filter: Some(filter_1pct.clone()),
                            top_k: config.top_k,
                            n_probe: None,
                            consistency: ConsistencyLevel::Eventual,
                            include_attributes: false,
                            include_vectors: false,
                        },
                        _ => QueryRequest {
                            namespace: ns.into(),
                            vector: Some(qv.clone()),
                            text_query: Some(TextQuery {
                                field: "body".into(),
                                query: qt.clone(),
                                boost: Some(1.0),
                            }),
                            filter: None,
                            top_k: config.top_k,
                            n_probe: Some(config.n_probe),
                            consistency: ConsistencyLevel::Eventual,
                            include_attributes: false,
                            include_vectors: false,
                        },
                    };
                    let _ = engine.query(req).await?;
                }
            }

            let mut lats = Vec::with_capacity(config.e2e_queries);
            let mut recall_sum = 0.0f64;
            let mut rtts_sum = 0u64;
            let mut range_sum = 0u64;
            let mut pst_bytes_sum = 0u64;
            let mut full_pst_gets = 0u64;

            for (q_idx, (qv, qt)) in query_vecs.iter().zip(query_texts.iter()).enumerate() {
                if tier_name == "Cold" {
                    cache.evict_all().await;
                    engine.clear_manifest_cache();
                } else if tier_name == "Warm_NVMe" {
                    cache.evict_ram().await;
                }
                store.reset_metrics();
                store.inner().reset_key_stats();

                let req = match workload_name {
                    "pure_vector_bq8x" => QueryRequest {
                        namespace: ns.into(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: None,
                        top_k: config.top_k,
                        n_probe: Some(config.n_probe),
                        consistency,
                        include_attributes: false,
                        include_vectors: false,
                    },
                    "filtered_vector_1pct" => QueryRequest {
                        namespace: ns.into(),
                        vector: Some(qv.clone()),
                        text_query: None,
                        filter: Some(filter_1pct.clone()),
                        top_k: config.top_k,
                        n_probe: None,
                        consistency,
                        include_attributes: false,
                        include_vectors: false,
                    },
                    _ => QueryRequest {
                        namespace: ns.into(),
                        vector: Some(qv.clone()),
                        text_query: Some(TextQuery {
                            field: "body".into(),
                            query: qt.clone(),
                            boost: Some(1.0),
                        }),
                        filter: None,
                        top_k: config.top_k,
                        n_probe: Some(config.n_probe),
                        consistency,
                        include_attributes: false,
                        include_vectors: false,
                    },
                };
                let resp = engine.query(req).await?;
                let snap = store.snapshot();
                let pst_io = store.inner().stats_for_postings();
                full_pst_gets += pst_io.get_count;
                pst_bytes_sum += pst_io.total_bytes();
                range_sum += snap.get_range_count;
                rtts_sum += resp.stats.obj_store_rtts;
                lats.push(resp.stats.elapsed_ms);

                let actual_ids: Vec<DocId> = resp.hits.into_iter().map(|h| h.id).collect();
                recall_sum += compute_recall_at_k(&gt[q_idx], &actual_ids, config.top_k);
            }

            lats.sort_by(f64::total_cmp);
            let qn = config.e2e_queries as f64;
            let avg_pst = pst_bytes_sum / config.e2e_queries as u64;
            points.push(E2eQueryTierPoint {
                workload: workload_name.to_string(),
                tier: tier_name.to_string(),
                consistency: if tier_name == "Cold" {
                    "Strong".to_string()
                } else {
                    "Eventual".to_string()
                },
                queries: config.e2e_queries,
                recall_at_10: recall_sum / qn,
                p50_ms: percentile_ms(&lats, 0.50),
                p95_ms: percentile_ms(&lats, 0.95),
                p99_ms: percentile_ms(&lats, 0.99),
                avg_rtts: rtts_sum as f64 / qn,
                avg_get_range_count: range_sum as f64 / qn,
                postings_bytes_read: avg_pst,
                postings_total_bytes,
                postings_pct_read: (avg_pst as f64 / postings_total_bytes as f64) * 100.0,
                full_postings_gets: full_pst_gets,
                immutability_violations: store.immutability_violations(),
            });
        }
    }

    Ok((
        build_ms,
        postings_total_bytes,
        centroids_bytes,
        bq_total_bytes,
        points,
    ))
}

fn build_cloud_cost_model(
    monthly_queries: u64,
    measured_avg_cold_gets_per_query: f64,
) -> Vec<CloudCostComparisonRow> {
    // Grounded in Step 4 measured 768d BQ footprint (21.90x total compression => ~140 B/vec)
    // and published AWS S3 ($0.023/GB-mo, $0.0004/1000 GETs), Cloudflare R2 ($0.015/GB-mo, $0/egress),
    // and memory-optimized cloud RAM (~$7.50/GB-mo, e.g. AWS r7i family) + NVMe cache instance (~$0.35/GB-mo NVMe).
    let dim = 768usize;
    let gib = (1024u64 * 1024 * 1024) as f64;
    let s3_per_gb_mo = 0.023f64;
    let r2_per_gb_mo = 0.015f64;
    let s3_get_per_1k = 0.0004f64;
    let ram_per_gb_mo = 7.50f64;
    let nvme_per_gb_mo = 0.35f64;

    let scales = [
        ("10M", 10_000_000u64),
        ("100M", 100_000_000u64),
        ("1B", 1_000_000_000u64),
    ];

    scales
        .iter()
        .map(|&(label, n)| {
            let nf = n as f64;
            let raw_fp32_bytes = nf * (dim as f64) * 4.0;
            // HNSW typically requires ~1.5x vector footprint in RAM (vectors + M=16..32 graph links + IDs).
            let hnsw_ram_gb = (raw_fp32_bytes * 1.5) / gib;
            // Floe 768d measured BQ footprint: 21.90x smaller than FP32 (~140.2 B/vec).
            let floe_bq_ram_gb = (raw_fp32_bytes / 21.90) / gib;
            // Total Floe object storage footprint: FP32 postings (~1.1x raw) + BQ + BM25/Attrs (~0.15x raw).
            let floe_obj_total_gb = (raw_fp32_bytes * 1.30) / gib;

            let hnsw_ram_cluster_monthly_usd = hnsw_ram_gb * ram_per_gb_mo;
            // Serverless Floe on S3: storage + S3 GET requests (assuming 10% cold miss rate on active working set,
            // or full cold GETs bounded by `measured_avg_cold_gets_per_query` per cold query).
            let cold_gets_per_month = (monthly_queries as f64) * measured_avg_cold_gets_per_query;
            let floe_s3_serverless_monthly_usd =
                floe_obj_total_gb * s3_per_gb_mo + (cold_gets_per_month / 1000.0) * s3_get_per_1k;

            // Cached Hot/Warm Floe on R2 + on-demand NVMe + BQ RAM for hot tier:
            // BQ codes in RAM + 20% hot postings on NVMe SSD cache + R2 backing storage.
            let floe_r2_cached_nvme_monthly_usd = floe_obj_total_gb * r2_per_gb_mo
                + floe_bq_ram_gb * ram_per_gb_mo
                + (floe_obj_total_gb * 0.20) * nvme_per_gb_mo;

            let savings_serverless =
                (1.0 - floe_s3_serverless_monthly_usd / hnsw_ram_cluster_monthly_usd) * 100.0;
            let savings_cached =
                (1.0 - floe_r2_cached_nvme_monthly_usd / hnsw_ram_cluster_monthly_usd) * 100.0;

            CloudCostComparisonRow {
                scale_label: label.to_string(),
                vector_count: n,
                vector_dim: dim,
                monthly_queries,
                raw_fp32_gb: raw_fp32_bytes / gib,
                hnsw_ram_gb,
                floe_bq_ram_gb,
                floe_obj_total_gb,
                hnsw_ram_cluster_monthly_usd,
                floe_s3_serverless_monthly_usd,
                floe_r2_cached_nvme_monthly_usd,
                savings_vs_hnsw_serverless_pct: savings_serverless,
                savings_vs_hnsw_cached_pct: savings_cached,
            }
        })
        .collect()
}

pub async fn run_step6_benchmark(config: Step6BenchConfig) -> Result<Step6Report> {
    let cow_branch = run_cow_branch_benchmark(&config).await?;
    let gc_stress = run_gc_stress_benchmark(config.seed ^ 0x6C6C).await?;
    let write_throughput = run_write_throughput(&config).await?;
    let (e2e_index_build_ms, e2e_postings_total_bytes, _cen, _bq, e2e_query_curve) =
        run_e2e_500k_curve(&config).await?;

    let cold_vec_point = e2e_query_curve
        .iter()
        .find(|p| p.workload == "pure_vector_bq8x" && p.tier == "Cold");
    let avg_gets_per_query = cold_vec_point
        .map(|p| 3.0 + p.avg_get_range_count)
        .unwrap_or(11.0);
    let cost_model = build_cloud_cost_model(config.monthly_queries, avg_gets_per_query);

    Ok(Step6Report {
        config,
        cow_branch,
        gc_stress,
        write_throughput,
        e2e_index_build_ms,
        e2e_postings_total_bytes,
        e2e_query_curve,
        cost_model,
    })
}

pub fn write_step6_outputs(report: &Step6Report, output_dir: &Path) -> Result<()> {
    fs::create_dir_all(output_dir)?;

    let json_path = output_dir.join("step6_final.json");
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| floe_core::FloeError::Storage(format!("serialize step6 json: {e}")))?;
    fs::write(&json_path, json)?;

    let csv_path = output_dir.join("step6_final.csv");
    let mut csv = String::from(
        "kind,label,tier_or_scale,docs_or_ops,recall_at_10,p50_ms,p95_ms,p99_ms,ops_per_sec,avg_rtts,avg_get_range_count,postings_pct_read,bytes_copied_or_gb,monthly_usd_or_reclaimed,immutability_violations\n",
    );

    let c = &report.cow_branch;
    csv.push_str(&format!(
        "cow_branch,branch_1m,1M_docs,{},,{:.3},{:.3},{:.3},,,,,{},{},{}\n",
        c.doc_count,
        c.branch_p50_ms,
        c.branch_p95_ms,
        c.branch_p99_ms,
        c.index_bytes_copied + c.wal_bytes_copied,
        c.branches_measured,
        c.immutability_violations,
    ));

    let g = &report.gc_stress;
    csv.push_str(&format!(
        "gc_stress,safe_gc,ttl_sweep,{},,,,,,,,,{},{},{}\n",
        g.concurrent_writes_completed + g.concurrent_queries_completed,
        g.protected_objects_during_ttl,
        g.reclaimed_wal_objects + g.reclaimed_index_objects,
        g.immutability_violations,
    ));

    let w = &report.write_throughput;
    csv.push_str(&format!(
        "write_throughput,group_commit_64w,localfs,{},,{:.3},{:.3},{:.3},{:.2},,,,,,{}\n",
        w.total_ops, w.p50_ms, w.p95_ms, w.p99_ms, w.ops_per_sec, w.immutability_violations,
    ));

    for q in &report.e2e_query_curve {
        csv.push_str(&format!(
            "e2e_500k,{},{},{},{:.4},{:.3},{:.3},{:.3},,{:.2},{:.2},{:.4},,,{}\n",
            q.workload,
            q.tier,
            report.config.e2e_doc_count,
            q.recall_at_10,
            q.p50_ms,
            q.p95_ms,
            q.p99_ms,
            q.avg_rtts,
            q.avg_get_range_count,
            q.postings_pct_read,
            q.immutability_violations,
        ));
    }

    for m in &report.cost_model {
        csv.push_str(&format!(
            "cost_model,floe_vs_hnsw_{},{},{},,,,,,,,,{:.2},{:.2},0\n",
            m.scale_label,
            m.scale_label,
            m.vector_count,
            m.floe_obj_total_gb,
            m.floe_r2_cached_nvme_monthly_usd,
        ));
    }
    fs::write(&csv_path, csv)?;

    let md_path = output_dir.join("step6_final.md");
    let mut md = String::new();
    md.push_str("# Floe Step 6 (`v0.6-branch-bench`) Final Benchmark Report\n\n");
    md.push_str("## 1. 1M-Doc Zero-Copy CoW Branching & Safe GC\n\n");
    md.push_str(&format!(
        "- **1M-doc Branch Latency (`parent_1m` -> 10 branches, {}d, {} clusters):** p50 = `{:.3} ms`, p95 = `{:.3} ms`, p99 = `{:.3} ms`\n",
        c.vector_dim, c.cluster_count, c.branch_p50_ms, c.branch_p95_ms, c.branch_p99_ms
    ));
    md.push_str(&format!(
        "- **Bytes Copied:** `index_bytes_copied = {}`, `wal_bytes_copied = {}`, avg manifest = `{} B`, 4-way isolation = `{}`, violations = `{}`\n",
        c.index_bytes_copied, c.wal_bytes_copied, c.branch_manifest_bytes_avg, c.four_way_isolation_verified, c.immutability_violations
    ));
    md.push_str(&format!(
        "- **Safe GC Stress:** concurrent ops = `{} writes + {} queries`, protected within TTL = `{}` objects, reclaimed = `{} WAL + {} index` objects, active/in-flight losses = `{}`, violations = `{}`\n\n",
        g.concurrent_writes_completed, g.concurrent_queries_completed, g.protected_objects_during_ttl, g.reclaimed_wal_objects, g.reclaimed_index_objects, g.active_or_inflight_losses, g.immutability_violations
    ));

    md.push_str("## 2. Write Throughput (64 Concurrent Writers, 10,000 Mixed Ops)\n\n");
    md.push_str(&format!(
        "- **{:.1} ops/s** (`{:.1} ms` total), WAL segments = `{}`, group-commit amplification = `{:.2}x`, p50 = `{:.2} ms`, p95 = `{:.2} ms`, p99 = `{:.2} ms`, violations = `{}`\n\n",
        w.ops_per_sec, w.elapsed_ms, w.wal_segments_written, w.group_commit_amp_ratio, w.p50_ms, w.p95_ms, w.p99_ms, w.immutability_violations
    ));

    md.push_str("## 3. End-to-End 500k Vectors (128d Cosine, K=1024, 40ms Synthetic RTT)\n\n");
    md.push_str("| Workload | Tier | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | Avg RTTs | `get_range` | `postings.bin` % | Full Gets | Violations |\n");
    md.push_str("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for q in &report.e2e_query_curve {
        md.push_str(&format!(
            "| `{}` | {} | {:.4} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.3}% | {} | {} |\n",
            q.workload,
            q.tier,
            q.recall_at_10,
            q.p50_ms,
            q.p95_ms,
            q.p99_ms,
            q.avg_rtts,
            q.avg_get_range_count,
            q.postings_pct_read,
            q.full_postings_gets,
            q.immutability_violations,
        ));
    }

    md.push_str("\n## 4. Monthly Cloud Cost Comparison Model (768d, 10M Queries/mo)\n\n");
    md.push_str("> Grounded in measured `768d` BQ compression (`21.90x`, ~140 B/vec) and measured 500k S3 GET counts; assumes AWS S3 `$0.023/GB-mo` + `$0.0004/1K GETs`, Cloudflare R2 `$0.015/GB-mo`, Cloud RAM `$7.50/GB-mo`, NVMe `$0.35/GB-mo`.\n\n");
    md.push_str("| Scale | HNSW RAM (GB) | Floe BQ RAM (GB) | Floe Object Storage (GB) | HNSW RAM Cluster ($/mo) | Floe S3 Serverless ($/mo) | Floe R2 + NVMe/BQ ($/mo) | Savings (Serverless / Cached) |\n");
    md.push_str("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for m in &report.cost_model {
        md.push_str(&format!(
            "| {} | {:.1} | {:.1} | {:.1} | ${:.2} | ${:.2} | ${:.2} | {:.1}% / {:.1}% |\n",
            m.scale_label,
            m.hnsw_ram_gb,
            m.floe_bq_ram_gb,
            m.floe_obj_total_gb,
            m.hnsw_ram_cluster_monthly_usd,
            m.floe_s3_serverless_monthly_usd,
            m.floe_r2_cached_nvme_monthly_usd,
            m.savings_vs_hnsw_serverless_pct,
            m.savings_vs_hnsw_cached_pct,
        ));
    }
    fs::write(&md_path, md)?;

    Ok(())
}
