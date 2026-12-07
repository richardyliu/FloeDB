//! SPFresh-style incremental cluster maintenance (assign, localized Split & Merge/Reassignment)
//! with zero global K-Means rebuilds (`global_kmeans_runs == 0`).

use std::collections::HashMap;

use bytes::Bytes;
use floe_core::codec::framing::FORMAT_VERSION_V2;
use floe_core::{
    cluster_bq_key, cluster_postings_key, DistanceMetric, DocId, FloeError, Result, WalSeq,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use ulid::Ulid;

use crate::bq::{padded_bits_for_dim, BqCodesFile, RabitqRotator};
use crate::builder::{BuiltIvfIndex, BuiltShardedIvfIndex, IndexDocument, ShardedObjectUpload};
use crate::format::{
    CentroidsFile, ClusterBlock, ClusterDirectoryEntry, PostingsFile, QuantType, StorageLayout,
};
use crate::simd::l2_squared_simd;

/// Configuration for SPFresh localized split and merge maintenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpfreshConfig {
    /// Split any cluster whose live document count exceeds `s_max`.
    pub s_max: usize,
    /// Merge/reassign any cluster whose live document count drops below `s_min`
    /// (when multiple clusters exist and dataset size >= `2 * s_min`).
    pub s_min: usize,
    /// Merge/reassign any cluster whose tombstone/deletion ratio exceeds this threshold (default `0.30`).
    pub tombstone_ratio_threshold: f32,
    /// Deterministic seed for localized 2-means splits.
    pub seed: u64,
}

impl Default for SpfreshConfig {
    fn default() -> Self {
        Self {
            s_max: 512,
            s_min: 16,
            tombstone_ratio_threshold: 0.30,
            seed: 0x5350_4652_4553_4801,
        }
    }
}

/// Telemetry counters verifying SPFresh incremental maintenance invariants (Invariant 7).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpfreshTelemetry {
    pub global_kmeans_runs: u64,
    pub incremental_updates: u64,
    pub splits_triggered: u64,
    pub merges_triggered: u64,
    pub clusters_reused: u64,
    pub clusters_rewritten: u64,
}

/// WAL mutation applied incrementally onto an existing SPFresh index.
#[derive(Debug, Clone)]
pub enum WalDeltaOp {
    Upsert(IndexDocument),
    Delete { doc_id: DocId, wal_seq: WalSeq },
}

/// Immutable v2 cluster object reference that clean SPFresh clusters reuse with 0 bytes rewritten.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReusableClusterRef {
    pub postings_key: String,
    pub postings_offset: u64,
    pub postings_len: u64,
    pub bq_key: Option<String>,
    pub bq_offset: u64,
    pub bq_len: u32,
}

/// Existing cluster state loaded from `active_index` prior to applying WAL deltas.
#[derive(Debug, Clone)]
pub struct PriorClusterState {
    pub cluster_id: u32,
    pub centroid: Vec<f32>,
    pub docs: Vec<IndexDocument>,
    pub prior_internal_ids: Vec<u32>,
    pub prior_ref: Option<ReusableClusterRef>,
}

/// Output of [`apply_spfresh_update`], including split/merge counts.
#[derive(Debug, Clone)]
pub struct SpfreshUpdateOutput {
    pub index: BuiltIvfIndex,
    pub splits_triggered: u64,
    pub merges_triggered: u64,
}

/// Output of [`apply_spfresh_update_sharded`], including split/merge and cluster-reuse counts.
#[derive(Debug, Clone)]
pub struct SpfreshShardedUpdateOutput {
    pub index: BuiltShardedIvfIndex,
    pub splits_triggered: u64,
    pub merges_triggered: u64,
    pub clusters_reused: u64,
    pub clusters_rewritten: u64,
}

struct WorkCluster {
    cluster_id: u32,
    centroid: Vec<f32>,
    slots: Vec<Option<(IndexDocument, Option<u32>)>>,
    docs: Vec<IndexDocument>,
    prior_internal_ids: Vec<u32>,
    prior_ref: Option<ReusableClusterRef>,
    initial_doc_count: usize,
    deleted_count: usize,
    /// True if any doc was inserted, updated, deleted, merged into, or split from this cluster.
    dirty: bool,
    /// True if `centroid` needs recomputation from `docs` (false for freshly split clusters).
    needs_centroid_recompute: bool,
}

/// Incrementally applies `deltas` (in ascending `wal_seq` order) to `prior_clusters` without
/// running global K-Means, performing localized Split (`> s_max`) and localized Merge/Reassignment
/// (`< s_min` or `tombstone_ratio > threshold`), and encoding monolithic v2 `centroids.bin`,
/// `postings.bin`, and optionally `bq_codes.bin`.
pub fn apply_spfresh_update(
    prior_clusters: Vec<PriorClusterState>,
    deltas: Vec<WalDeltaOp>,
    vector_dim: usize,
    metric: DistanceMetric,
    config: SpfreshConfig,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<SpfreshUpdateOutput> {
    let (clusters, splits_triggered, merges_triggered) =
        run_spfresh_maintenance(prior_clusters, deltas, vector_dim, metric, config)?;

    if clusters.is_empty() {
        return encode_empty_spfresh(
            vector_dim,
            metric,
            enable_bq,
            rotation_seed,
            splits_triggered,
            merges_triggered,
        );
    }

    let index = encode_clusters(clusters, vector_dim, metric, enable_bq, rotation_seed)?;

    Ok(SpfreshUpdateOutput {
        index,
        splits_triggered,
        merges_triggered,
    })
}

/// Incrementally applies `deltas` to `prior_clusters` in v2 cluster-sharded storage layout.
///
/// Clean (untouched) clusters with a valid `prior_ref` keep their exact `cluster_id`, `centroid`,
/// `prior_internal_ids`, and immutable `.pst`/`.bq` object keys with **0 bytes rewritten**.
/// Dirty, newly split, or merge-target clusters encode fresh single-cluster v2 `.pst`/`.bq`
/// objects under `namespaces/{ns}/clusters/{ulid}.{pst,bq}`.
#[allow(clippy::too_many_arguments)]
pub fn apply_spfresh_update_sharded(
    ns: &str,
    prior_clusters: Vec<PriorClusterState>,
    deltas: Vec<WalDeltaOp>,
    vector_dim: usize,
    metric: DistanceMetric,
    config: SpfreshConfig,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<SpfreshShardedUpdateOutput> {
    let (clusters, splits_triggered, merges_triggered) =
        run_spfresh_maintenance(prior_clusters, deltas, vector_dim, metric, config)?;

    if clusters.is_empty() {
        return encode_empty_spfresh_sharded(
            vector_dim,
            metric,
            enable_bq,
            rotation_seed,
            splits_triggered,
            merges_triggered,
        );
    }

    let index =
        encode_clusters_sharded(ns, clusters, vector_dim, metric, enable_bq, rotation_seed)?;
    let clusters_reused = index.clusters_reused;
    let clusters_rewritten = index.clusters_rewritten;

    Ok(SpfreshShardedUpdateOutput {
        index,
        splits_triggered,
        merges_triggered,
        clusters_reused,
        clusters_rewritten,
    })
}

fn run_spfresh_maintenance(
    prior_clusters: Vec<PriorClusterState>,
    deltas: Vec<WalDeltaOp>,
    vector_dim: usize,
    metric: DistanceMetric,
    config: SpfreshConfig,
) -> Result<(Vec<WorkCluster>, u64, u64)> {
    if vector_dim == 0 {
        return Err(FloeError::InvalidQuery(
            "vector_dim must be greater than 0".to_string(),
        ));
    }

    let mut next_cluster_id: u32 = prior_clusters
        .iter()
        .map(|pc| pc.cluster_id)
        .max()
        .map_or(0, |m| m.saturating_add(1));

    let mut clusters: Vec<WorkCluster> = prior_clusters
        .into_iter()
        .map(|pc| {
            let initial_doc_count = pc.docs.len();
            let has_matching_ids = pc.prior_internal_ids.len() == initial_doc_count;
            let slots = if has_matching_ids {
                pc.docs
                    .into_iter()
                    .zip(pc.prior_internal_ids)
                    .map(|(doc, iid)| Some((doc, Some(iid))))
                    .collect()
            } else {
                pc.docs.into_iter().map(|doc| Some((doc, None))).collect()
            };
            WorkCluster {
                cluster_id: pc.cluster_id,
                centroid: pc.centroid,
                slots,
                docs: Vec::new(),
                prior_internal_ids: Vec::new(),
                prior_ref: if has_matching_ids { pc.prior_ref } else { None },
                initial_doc_count,
                deleted_count: 0,
                dirty: !has_matching_ids,
                needs_centroid_recompute: false,
            }
        })
        .collect();

    // If prior index was 0-cluster (e.g. after deleting all docs), seed 1 cluster from first
    // live upsert so we never need global K-Means.
    if clusters.is_empty() {
        let mut live_map: HashMap<DocId, IndexDocument> = HashMap::new();
        for op in deltas {
            match op {
                WalDeltaOp::Upsert(doc) => {
                    if doc.vector.len() != vector_dim {
                        return Err(FloeError::InvalidQuery(format!(
                            "document '{}' vector_dim {} != expected {vector_dim}",
                            doc.doc_id,
                            doc.vector.len()
                        )));
                    }
                    let replace = live_map
                        .get(&doc.doc_id)
                        .is_none_or(|e| e.wal_seq <= doc.wal_seq);
                    if replace {
                        live_map.insert(doc.doc_id.clone(), doc);
                    }
                }
                WalDeltaOp::Delete { doc_id, wal_seq } => {
                    if live_map.get(&doc_id).is_some_and(|e| e.wal_seq <= wal_seq) {
                        live_map.remove(&doc_id);
                    }
                }
            }
        }
        if live_map.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        let docs: Vec<IndexDocument> = live_map.into_values().collect();
        let centroid = compute_centroid(&docs, vector_dim, metric);
        let cid = next_cluster_id;
        next_cluster_id = next_cluster_id.saturating_add(1);
        clusters.push(WorkCluster {
            cluster_id: cid,
            centroid,
            slots: Vec::new(),
            docs,
            prior_internal_ids: Vec::new(),
            prior_ref: None,
            initial_doc_count: 0,
            deleted_count: 0,
            dirty: true,
            needs_centroid_recompute: false,
        });
    } else {
        let mut doc_loc: HashMap<DocId, (usize, usize, WalSeq)> = HashMap::new();
        for (cid, cluster) in clusters.iter().enumerate() {
            if cluster.centroid.len() != vector_dim {
                return Err(FloeError::CorruptData {
                    key: "centroids.bin".to_string(),
                    reason: format!(
                        "cluster {cid} centroid dim {} != {vector_dim}",
                        cluster.centroid.len()
                    ),
                });
            }
            for (slot_idx, doc_opt) in cluster.slots.iter().enumerate() {
                if let Some((doc, _)) = doc_opt {
                    doc_loc.insert(doc.doc_id.clone(), (cid, slot_idx, doc.wal_seq));
                }
            }
        }

        let mut work_buf = vec![0.0f32; vector_dim];
        for op in deltas {
            match op {
                WalDeltaOp::Delete { doc_id, wal_seq } => {
                    if let Some(&(cid, slot_idx, old_seq)) = doc_loc.get(&doc_id) {
                        if old_seq <= wal_seq {
                            doc_loc.remove(&doc_id);
                            clusters[cid].slots[slot_idx] = None;
                            clusters[cid].deleted_count += 1;
                            clusters[cid].dirty = true;
                            clusters[cid].needs_centroid_recompute = true;
                            clusters[cid].prior_ref = None;
                        }
                    }
                }
                WalDeltaOp::Upsert(doc) => {
                    if doc.vector.len() != vector_dim {
                        return Err(FloeError::InvalidQuery(format!(
                            "document '{}' vector_dim {} != expected {vector_dim}",
                            doc.doc_id,
                            doc.vector.len()
                        )));
                    }
                    let existing = doc_loc.get(&doc.doc_id).copied();
                    if let Some((_, _, old_seq)) = existing {
                        if old_seq > doc.wal_seq {
                            continue;
                        }
                    }

                    prepare_work_vec(&doc.vector, metric, &mut work_buf);
                    let best_c = nearest_cluster(&work_buf, &clusters);

                    match existing {
                        Some((old_c, old_slot, _)) if old_c == best_c => {
                            let new_seq = doc.wal_seq;
                            clusters[old_c].slots[old_slot] = Some((doc.clone(), None));
                            clusters[old_c].dirty = true;
                            clusters[old_c].needs_centroid_recompute = true;
                            clusters[old_c].prior_ref = None;
                            doc_loc.insert(doc.doc_id, (old_c, old_slot, new_seq));
                        }
                        Some((old_c, old_slot, _)) => {
                            clusters[old_c].slots[old_slot] = None;
                            clusters[old_c].deleted_count += 1;
                            clusters[old_c].dirty = true;
                            clusters[old_c].needs_centroid_recompute = true;
                            clusters[old_c].prior_ref = None;

                            let new_slot = clusters[best_c].slots.len();
                            let new_seq = doc.wal_seq;
                            let doc_id = doc.doc_id.clone();
                            clusters[best_c].slots.push(Some((doc, None)));
                            clusters[best_c].dirty = true;
                            clusters[best_c].needs_centroid_recompute = true;
                            clusters[best_c].prior_ref = None;
                            doc_loc.insert(doc_id, (best_c, new_slot, new_seq));
                        }
                        None => {
                            let new_slot = clusters[best_c].slots.len();
                            let new_seq = doc.wal_seq;
                            let doc_id = doc.doc_id.clone();
                            clusters[best_c].slots.push(Some((doc, None)));
                            clusters[best_c].dirty = true;
                            clusters[best_c].needs_centroid_recompute = true;
                            clusters[best_c].prior_ref = None;
                            doc_loc.insert(doc_id, (best_c, new_slot, new_seq));
                        }
                    }
                }
            }
        }

        for cluster in &mut clusters {
            if !cluster.dirty {
                let mut docs = Vec::with_capacity(cluster.slots.len());
                let mut iids = Vec::with_capacity(cluster.slots.len());
                let mut all_have_ids = true;
                for item in cluster.slots.drain(..).flatten() {
                    docs.push(item.0);
                    if let Some(iid) = item.1 {
                        iids.push(iid);
                    } else {
                        all_have_ids = false;
                    }
                }
                cluster.docs = docs;
                if all_have_ids {
                    cluster.prior_internal_ids = iids;
                } else {
                    cluster.dirty = true;
                    cluster.prior_ref = None;
                }
            } else {
                cluster.docs = cluster.slots.drain(..).flatten().map(|(d, _)| d).collect();
                cluster.prior_internal_ids.clear();
            }
        }
    }

    let total_live_docs: usize = clusters.iter().map(|c| c.docs.len()).sum();
    if total_live_docs == 0 {
        let merges_triggered = clusters.iter().filter(|c| c.deleted_count > 0).count() as u64;
        return Ok((Vec::new(), 0, merges_triggered));
    }

    // Localized Merge / Reassignment pass.
    let mut merges_triggered = 0u64;
    let mut work_buf = vec![0.0f32; vector_dim];

    while clusters.len() > 1 {
        let candidate_idx = clusters.iter().position(|c| {
            if c.docs.is_empty() {
                return true;
            }
            if c.docs.len() < config.s_min && total_live_docs >= config.s_min.saturating_mul(2) {
                return true;
            }
            c.initial_doc_count > 0
                && (c.deleted_count as f32 / c.initial_doc_count as f32)
                    > config.tombstone_ratio_threshold
        });

        let Some(c_idx) = candidate_idx else {
            break;
        };

        let removed = clusters.swap_remove(c_idx);
        if !removed.docs.is_empty() || removed.deleted_count > 0 {
            merges_triggered += 1;
        }
        for doc in removed.docs {
            prepare_work_vec(&doc.vector, metric, &mut work_buf);
            let target_c = nearest_cluster(&work_buf, &clusters);
            clusters[target_c].docs.push(doc);
            clusters[target_c].dirty = true;
            clusters[target_c].needs_centroid_recompute = true;
            clusters[target_c].prior_ref = None;
            clusters[target_c].prior_internal_ids.clear();
        }
    }

    // Localized Split pass for clusters exceeding s_max.
    let effective_s_max = config.s_max.max(2);
    let mut splits_triggered = 0u64;

    while let Some(oversized_idx) = clusters.iter().position(|c| c.docs.len() > effective_s_max) {
        let left_cid = clusters[oversized_idx].cluster_id;
        let right_cid = next_cluster_id;
        next_cluster_id = next_cluster_id
            .checked_add(1)
            .ok_or_else(|| FloeError::InvalidQuery("cluster_id exceeds u32".to_string()))?;

        let docs = std::mem::take(&mut clusters[oversized_idx].docs);
        let seed = config.seed ^ splits_triggered.wrapping_add(1);
        let (left_docs, right_docs, left_centroid, right_centroid) =
            local_two_means_split(docs, vector_dim, metric, seed);

        clusters[oversized_idx] = WorkCluster {
            cluster_id: left_cid,
            centroid: left_centroid,
            slots: Vec::new(),
            docs: left_docs,
            prior_internal_ids: Vec::new(),
            prior_ref: None,
            initial_doc_count: 0,
            deleted_count: 0,
            dirty: true,
            needs_centroid_recompute: false,
        };
        clusters.push(WorkCluster {
            cluster_id: right_cid,
            centroid: right_centroid,
            slots: Vec::new(),
            docs: right_docs,
            prior_internal_ids: Vec::new(),
            prior_ref: None,
            initial_doc_count: 0,
            deleted_count: 0,
            dirty: true,
            needs_centroid_recompute: false,
        });
        splits_triggered += 1;
    }

    // Recompute centroids ONLY for touched clusters (untouched clusters stay unchanged).
    for cluster in &mut clusters {
        if cluster.needs_centroid_recompute && !cluster.docs.is_empty() {
            cluster.centroid = compute_centroid(&cluster.docs, vector_dim, metric);
        }
    }

    clusters.sort_by_key(|c| c.cluster_id);
    Ok((clusters, splits_triggered, merges_triggered))
}

fn encode_empty_spfresh(
    vector_dim: usize,
    metric: DistanceMetric,
    enable_bq: bool,
    rotation_seed: u64,
    splits_triggered: u64,
    merges_triggered: u64,
) -> Result<SpfreshUpdateOutput> {
    let dim_u32 = u32::try_from(vector_dim)
        .map_err(|_| FloeError::InvalidQuery("vector_dim exceeds u32".to_string()))?;
    let quant_type = if enable_bq {
        QuantType::Rabitq1Bit
    } else {
        QuantType::None
    };
    let bq_padded_bits = if enable_bq {
        padded_bits_for_dim(vector_dim)?
    } else {
        0
    };

    let centroids = CentroidsFile {
        format_version: FORMAT_VERSION_V2,
        cluster_count: 0,
        vector_dim: dim_u32,
        metric,
        quant_type,
        storage_layout: StorageLayout::Monolithic,
        bq_padded_bits,
        bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
        directory: Vec::new(),
        centroids: Vec::new(),
        key_table: Vec::new(),
    };
    let centroids_bytes = Bytes::from(centroids.encode()?);
    let encoded_postings = PostingsFile::encode_blocks(&[])?;

    let bq_bytes = if enable_bq {
        let encoded_bq = BqCodesFile::encode_blocks(dim_u32, bq_padded_bits, rotation_seed, &[])?;
        Some(Bytes::from(encoded_bq.bytes))
    } else {
        None
    };

    Ok(SpfreshUpdateOutput {
        index: BuiltIvfIndex {
            cluster_count: 0,
            doc_count: 0,
            centroids_bytes,
            postings_bytes: Bytes::from(encoded_postings.bytes),
            bq_bytes,
            centroids,
            blocks: Vec::new(),
        },
        splits_triggered,
        merges_triggered,
    })
}

fn encode_empty_spfresh_sharded(
    vector_dim: usize,
    metric: DistanceMetric,
    enable_bq: bool,
    rotation_seed: u64,
    splits_triggered: u64,
    merges_triggered: u64,
) -> Result<SpfreshShardedUpdateOutput> {
    let dim_u32 = u32::try_from(vector_dim)
        .map_err(|_| FloeError::InvalidQuery("vector_dim exceeds u32".to_string()))?;
    let quant_type = if enable_bq {
        QuantType::Rabitq1Bit
    } else {
        QuantType::None
    };
    let bq_padded_bits = if enable_bq {
        padded_bits_for_dim(vector_dim)?
    } else {
        0
    };

    let centroids = CentroidsFile {
        format_version: FORMAT_VERSION_V2,
        cluster_count: 0,
        vector_dim: dim_u32,
        metric,
        quant_type,
        storage_layout: StorageLayout::ClusterSharded,
        bq_padded_bits,
        bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
        directory: Vec::new(),
        centroids: Vec::new(),
        key_table: Vec::new(),
    };
    let centroids_bytes = Bytes::from(centroids.encode()?);

    Ok(SpfreshShardedUpdateOutput {
        index: BuiltShardedIvfIndex {
            cluster_count: 0,
            doc_count: 0,
            centroids_bytes,
            centroids,
            blocks: Vec::new(),
            objects_to_upload: Vec::new(),
            clusters_reused: 0,
            clusters_rewritten: 0,
        },
        splits_triggered,
        merges_triggered,
        clusters_reused: 0,
        clusters_rewritten: 0,
    })
}

fn encode_clusters(
    mut clusters: Vec<WorkCluster>,
    vector_dim: usize,
    metric: DistanceMetric,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<BuiltIvfIndex> {
    let dim_u32 = u32::try_from(vector_dim)
        .map_err(|_| FloeError::InvalidQuery("vector_dim exceeds u32".to_string()))?;
    let cluster_count = u32::try_from(clusters.len())
        .map_err(|_| FloeError::InvalidQuery("cluster_count exceeds u32".to_string()))?;

    let rotator = if enable_bq {
        Some(RabitqRotator::new(vector_dim, rotation_seed)?)
    } else {
        None
    };
    let bq_padded_bits = rotator.as_ref().map_or(0, |r| r.padded_bits());

    let mut next_internal_id: u32 = 0;
    let mut blocks = Vec::with_capacity(clusters.len());
    let mut bq_blocks = Vec::with_capacity(if enable_bq { clusters.len() } else { 0 });
    let mut flat_centroids = Vec::with_capacity(clusters.len() * vector_dim);

    for (cid, cluster) in clusters.iter_mut().enumerate() {
        cluster.docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        let cap = cluster.docs.len();
        let mut internal_ids = Vec::with_capacity(cap);
        let mut wal_seqs = Vec::with_capacity(cap);
        let mut vectors = Vec::with_capacity(cap * vector_dim);
        let mut doc_ids = Vec::with_capacity(cap);
        let mut attributes = Vec::with_capacity(cap);

        for doc in &cluster.docs {
            internal_ids.push(next_internal_id);
            next_internal_id = next_internal_id
                .checked_add(1)
                .ok_or_else(|| FloeError::InvalidQuery("internal_id exceeds u32".to_string()))?;
            wal_seqs.push(doc.wal_seq);
            vectors.extend_from_slice(&doc.vector);
            doc_ids.push(doc.doc_id.clone());
            attributes.push(doc.attributes.clone());
        }

        if let Some(ref rot) = rotator {
            bq_blocks.push(rot.quantize_cluster(
                metric,
                &cluster.centroid,
                &internal_ids,
                &vectors,
            ));
        }

        flat_centroids.extend_from_slice(&cluster.centroid);
        blocks.push(ClusterBlock {
            cluster_id: cid as u32,
            vector_dim: dim_u32,
            flags: 0,
            internal_ids,
            wal_seqs,
            vectors,
            doc_ids,
            attributes,
        });
    }

    let encoded_postings = PostingsFile::encode_blocks(&blocks)?;
    let (bq_bytes, bq_ranges) = if let Some(ref rot) = rotator {
        let encoded_bq =
            BqCodesFile::encode_blocks(dim_u32, rot.padded_bits(), rotation_seed, &bq_blocks)?;
        (Some(Bytes::from(encoded_bq.bytes)), Some(encoded_bq.ranges))
    } else {
        (None, None)
    };

    let directory: Vec<ClusterDirectoryEntry> = blocks
        .iter()
        .enumerate()
        .map(|(cid, block)| {
            let pr = encoded_postings.ranges[cid];
            let (bq_offset, bq_len) = match bq_ranges.as_ref() {
                Some(r) => (r[cid].offset, r[cid].len as u32),
                None => (0, 0),
            };
            ClusterDirectoryEntry {
                cluster_id: block.cluster_id,
                doc_count: block.doc_count() as u32,
                postings_offset: pr.offset,
                postings_len: pr.len,
                bq_offset,
                bq_len,
                attr_offset_idx: cid as u32,
                postings_key_off: 0,
                postings_key_len: 0,
                bq_key_len: 0,
                bq_key_off: 0,
            }
        })
        .collect();

    let centroids = CentroidsFile {
        format_version: FORMAT_VERSION_V2,
        cluster_count,
        vector_dim: dim_u32,
        metric,
        quant_type: if enable_bq {
            QuantType::Rabitq1Bit
        } else {
            QuantType::None
        },
        storage_layout: StorageLayout::Monolithic,
        bq_padded_bits,
        bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
        directory,
        centroids: flat_centroids,
        key_table: Vec::new(),
    };
    let centroids_bytes = Bytes::from(centroids.encode()?);

    Ok(BuiltIvfIndex {
        cluster_count,
        doc_count: next_internal_id as u64,
        centroids_bytes,
        postings_bytes: Bytes::from(encoded_postings.bytes),
        bq_bytes,
        centroids,
        blocks,
    })
}

fn encode_clusters_sharded(
    ns: &str,
    mut clusters: Vec<WorkCluster>,
    vector_dim: usize,
    metric: DistanceMetric,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<BuiltShardedIvfIndex> {
    let dim_u32 = u32::try_from(vector_dim)
        .map_err(|_| FloeError::InvalidQuery("vector_dim exceeds u32".to_string()))?;
    let cluster_count = u32::try_from(clusters.len())
        .map_err(|_| FloeError::InvalidQuery("cluster_count exceeds u32".to_string()))?;

    let rotator = if enable_bq {
        Some(RabitqRotator::new(vector_dim, rotation_seed)?)
    } else {
        None
    };
    let bq_padded_bits = rotator.as_ref().map_or(0, |r| r.padded_bits());

    // Determine which clusters are genuinely clean and reusable by reference.
    let is_reusable: Vec<bool> = clusters
        .iter()
        .map(|c| {
            !c.dirty
                && c.prior_internal_ids.len() == c.docs.len()
                && c.prior_ref
                    .as_ref()
                    .is_some_and(|r| !enable_bq || (r.bq_key.is_some() && r.bq_len > 0))
        })
        .collect();

    let mut next_internal_id: u32 = clusters
        .iter()
        .zip(is_reusable.iter())
        .filter(|(_, &reusable)| reusable)
        .flat_map(|(c, _)| c.prior_internal_ids.iter().copied())
        .max()
        .map_or(0, |m| m.saturating_add(1));

    let mut total_docs: u64 = 0;
    let mut blocks = Vec::with_capacity(clusters.len());
    let mut flat_centroids = Vec::with_capacity(clusters.len() * vector_dim);
    let mut directory = Vec::with_capacity(clusters.len());
    let mut postings_keys = Vec::with_capacity(clusters.len());
    let mut bq_keys = Vec::with_capacity(clusters.len());
    let mut objects_to_upload = Vec::new();
    let mut clusters_reused: u64 = 0;
    let mut clusters_rewritten: u64 = 0;

    for (dir_idx, (cluster, reusable)) in clusters.iter_mut().zip(is_reusable).enumerate() {
        let cap = cluster.docs.len();
        total_docs += cap as u64;
        flat_centroids.extend_from_slice(&cluster.centroid);

        if reusable {
            if let Some(ref prior_ref) = cluster.prior_ref {
                // Clean cluster: keep exact cluster_id, slot order, internal_ids, and object keys.
                // 0 bytes encoded and 0 bytes uploaded!
                let mut wal_seqs = Vec::with_capacity(cap);
                let mut vectors = Vec::with_capacity(cap * vector_dim);
                let mut doc_ids = Vec::with_capacity(cap);
                let mut attributes = Vec::with_capacity(cap);

                for doc in &cluster.docs {
                    wal_seqs.push(doc.wal_seq);
                    vectors.extend_from_slice(&doc.vector);
                    doc_ids.push(doc.doc_id.clone());
                    attributes.push(doc.attributes.clone());
                }

                let block = ClusterBlock {
                    cluster_id: cluster.cluster_id,
                    vector_dim: dim_u32,
                    flags: 0,
                    internal_ids: std::mem::take(&mut cluster.prior_internal_ids),
                    wal_seqs,
                    vectors,
                    doc_ids,
                    attributes,
                };

                let (bq_key_opt, bq_offset, bq_len) = if enable_bq {
                    (
                        prior_ref.bq_key.clone(),
                        prior_ref.bq_offset,
                        prior_ref.bq_len,
                    )
                } else {
                    (None, 0, 0)
                };

                postings_keys.push(Some(prior_ref.postings_key.clone()));
                bq_keys.push(bq_key_opt);
                directory.push(ClusterDirectoryEntry {
                    cluster_id: block.cluster_id,
                    doc_count: block.doc_count() as u32,
                    postings_offset: prior_ref.postings_offset,
                    postings_len: prior_ref.postings_len,
                    bq_offset,
                    bq_len,
                    attr_offset_idx: dir_idx as u32,
                    postings_key_off: 0,
                    postings_key_len: 0,
                    bq_key_len: 0,
                    bq_key_off: 0,
                });
                blocks.push(block);
                clusters_reused += 1;
                continue;
            }
        }

        // Dirty / split / merge-target cluster: encode fresh single-cluster v2 .pst and .bq objects.
        cluster.docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        let mut internal_ids = Vec::with_capacity(cap);
        let mut wal_seqs = Vec::with_capacity(cap);
        let mut vectors = Vec::with_capacity(cap * vector_dim);
        let mut doc_ids = Vec::with_capacity(cap);
        let mut attributes = Vec::with_capacity(cap);

        for doc in &cluster.docs {
            internal_ids.push(next_internal_id);
            next_internal_id = next_internal_id
                .checked_add(1)
                .ok_or_else(|| FloeError::InvalidQuery("internal_id exceeds u32".to_string()))?;
            wal_seqs.push(doc.wal_seq);
            vectors.extend_from_slice(&doc.vector);
            doc_ids.push(doc.doc_id.clone());
            attributes.push(doc.attributes.clone());
        }

        let block = ClusterBlock {
            cluster_id: cluster.cluster_id,
            vector_dim: dim_u32,
            flags: 0,
            internal_ids,
            wal_seqs,
            vectors,
            doc_ids,
            attributes,
        };

        let cluster_ulid = Ulid::generate().to_string();
        let pst_key = cluster_postings_key(ns, &cluster_ulid);
        let (pst_bytes, pst_range) = PostingsFile::encode_single_cluster_v2(&block)?;
        objects_to_upload.push(ShardedObjectUpload {
            key: pst_key.clone(),
            bytes: Bytes::from(pst_bytes),
        });

        let (bq_key_opt, bq_offset, bq_len) = if let Some(ref rot) = rotator {
            let bq_block = rot.quantize_cluster(
                metric,
                &cluster.centroid,
                &block.internal_ids,
                &block.vectors,
            );
            let (bq_bytes, bq_range) = BqCodesFile::encode_single_cluster_v2(
                dim_u32,
                bq_padded_bits,
                rotation_seed,
                &bq_block,
            )?;
            let bk = cluster_bq_key(ns, &cluster_ulid);
            objects_to_upload.push(ShardedObjectUpload {
                key: bk.clone(),
                bytes: Bytes::from(bq_bytes),
            });
            let bq_len_u32 = u32::try_from(bq_range.len).map_err(|_| {
                FloeError::InvalidQuery("BQ cluster block length exceeds u32".to_string())
            })?;
            (Some(bk), bq_range.offset, bq_len_u32)
        } else {
            (None, 0, 0)
        };

        postings_keys.push(Some(pst_key));
        bq_keys.push(bq_key_opt);
        directory.push(ClusterDirectoryEntry {
            cluster_id: block.cluster_id,
            doc_count: block.doc_count() as u32,
            postings_offset: pst_range.offset,
            postings_len: pst_range.len,
            bq_offset,
            bq_len,
            attr_offset_idx: dir_idx as u32,
            postings_key_off: 0,
            postings_key_len: 0,
            bq_key_len: 0,
            bq_key_off: 0,
        });
        blocks.push(block);
        clusters_rewritten += 1;
    }

    let key_table = CentroidsFile::build_key_table(&mut directory, &postings_keys, &bq_keys)?;
    let centroids = CentroidsFile {
        format_version: FORMAT_VERSION_V2,
        cluster_count,
        vector_dim: dim_u32,
        metric,
        quant_type: if enable_bq {
            QuantType::Rabitq1Bit
        } else {
            QuantType::None
        },
        storage_layout: StorageLayout::ClusterSharded,
        bq_padded_bits,
        bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
        directory,
        centroids: flat_centroids,
        key_table,
    };
    let centroids_bytes = Bytes::from(centroids.encode()?);

    Ok(BuiltShardedIvfIndex {
        cluster_count,
        doc_count: total_docs,
        centroids_bytes,
        centroids,
        blocks,
        objects_to_upload,
        clusters_reused,
        clusters_rewritten,
    })
}

fn prepare_work_vec(v: &[f32], metric: DistanceMetric, out: &mut [f32]) {
    out.copy_from_slice(v);
    if matches!(metric, DistanceMetric::Cosine) {
        normalize_in_place(out);
    }
}

fn nearest_cluster(work_vec: &[f32], clusters: &[WorkCluster]) -> usize {
    let mut best_c = 0usize;
    let mut best_dist = f32::INFINITY;
    for (cid, cluster) in clusters.iter().enumerate() {
        let d = l2_squared_simd(work_vec, &cluster.centroid);
        if d < best_dist {
            best_dist = d;
            best_c = cid;
        }
    }
    best_c
}

fn compute_centroid(docs: &[IndexDocument], dim: usize, metric: DistanceMetric) -> Vec<f32> {
    if docs.is_empty() {
        return vec![0.0f32; dim];
    }
    let mut acc = vec![0.0f64; dim];
    let mut tmp = vec![0.0f32; dim];
    for doc in docs {
        prepare_work_vec(&doc.vector, metric, &mut tmp);
        for (a, &x) in acc.iter_mut().zip(tmp.iter()) {
            *a += x as f64;
        }
    }
    let inv = 1.0 / (docs.len() as f64);
    let mut centroid: Vec<f32> = acc.into_iter().map(|a| (a * inv) as f32).collect();
    if matches!(metric, DistanceMetric::Cosine) {
        normalize_in_place(&mut centroid);
    }
    centroid
}

fn local_two_means_split(
    mut docs: Vec<IndexDocument>,
    dim: usize,
    metric: DistanceMetric,
    seed: u64,
) -> (Vec<IndexDocument>, Vec<IndexDocument>, Vec<f32>, Vec<f32>) {
    let n = docs.len();
    let mut work_vecs = vec![0.0f32; n * dim];
    for (i, doc) in docs.iter().enumerate() {
        prepare_work_vec(&doc.vector, metric, &mut work_vecs[i * dim..(i + 1) * dim]);
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let c0_idx = rng.random_range(0..n);
    let mut c0 = work_vecs[c0_idx * dim..(c0_idx + 1) * dim].to_vec();

    // Pick c1 as the farthest vector from c0 for fast deterministic separation.
    let mut c1_idx = 0usize;
    let mut max_d = -1.0f32;
    for i in 0..n {
        let d = l2_squared_simd(&work_vecs[i * dim..(i + 1) * dim], &c0);
        if d > max_d {
            max_d = d;
            c1_idx = i;
        }
    }
    let mut c1 = work_vecs[c1_idx * dim..(c1_idx + 1) * dim].to_vec();

    let mut assignments = vec![0u8; n];
    for _ in 0..12 {
        let mut changed = false;
        let mut count0 = 0usize;
        let mut count1 = 0usize;
        let mut acc0 = vec![0.0f64; dim];
        let mut acc1 = vec![0.0f64; dim];

        for i in 0..n {
            let v = &work_vecs[i * dim..(i + 1) * dim];
            let d0 = l2_squared_simd(v, &c0);
            let d1 = l2_squared_simd(v, &c1);
            let assign = if d1 < d0 { 1u8 } else { 0u8 };
            if assignments[i] != assign {
                assignments[i] = assign;
                changed = true;
            }
            if assign == 0 {
                count0 += 1;
                for (a, &x) in acc0.iter_mut().zip(v.iter()) {
                    *a += x as f64;
                }
            } else {
                count1 += 1;
                for (a, &x) in acc1.iter_mut().zip(v.iter()) {
                    *a += x as f64;
                }
            }
        }

        if count0 == 0 || count1 == 0 {
            break;
        }

        let inv0 = 1.0 / (count0 as f64);
        for (dst, a) in c0.iter_mut().zip(acc0.iter()) {
            *dst = (*a * inv0) as f32;
        }
        let inv1 = 1.0 / (count1 as f64);
        for (dst, a) in c1.iter_mut().zip(acc1.iter()) {
            *dst = (*a * inv1) as f32;
        }
        if matches!(metric, DistanceMetric::Cosine) {
            normalize_in_place(&mut c0);
            normalize_in_place(&mut c1);
        }
        if !changed {
            break;
        }
    }

    let count0 = assignments.iter().filter(|&&a| a == 0).count();
    if count0 == 0 || count0 == n {
        // Degenerate identical-vector cluster: split evenly in half.
        let mid = n / 2;
        let right_docs = docs.split_off(mid);
        let left_centroid = compute_centroid(&docs, dim, metric);
        let right_centroid = compute_centroid(&right_docs, dim, metric);
        return (docs, right_docs, left_centroid, right_centroid);
    }

    let mut left_docs = Vec::with_capacity(count0);
    let mut right_docs = Vec::with_capacity(n - count0);
    for (doc, assign) in docs.into_iter().zip(assignments) {
        if assign == 0 {
            left_docs.push(doc);
        } else {
            right_docs.push(doc);
        }
    }

    let left_centroid = compute_centroid(&left_docs, dim, metric);
    let right_centroid = compute_centroid(&right_docs, dim, metric);
    (left_docs, right_docs, left_centroid, right_centroid)
}

#[inline]
fn normalize_in_place(v: &mut [f32]) {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = (1.0 / norm) as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}
