//! SPFresh-style incremental cluster maintenance (assign, localized Split & Merge/Reassignment)
//! with zero global K-Means rebuilds (`global_kmeans_runs == 0`).

use std::collections::{HashMap, HashSet};

use bytes::Bytes;
use floe_core::codec::framing::{
    append_crc32c_footer, read_slice, read_u32_le, read_u64_le, verify_crc32c_footer, CommonHeader,
    FORMAT_VERSION_V2,
};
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
    pub prior_pst_bytes_read: u64,
    pub total_pst_bytes: u64,
}

impl SpfreshTelemetry {
    pub fn prior_pst_read_ratio(&self) -> f64 {
        if self.total_pst_bytes == 0 {
            0.0
        } else {
            (self.prior_pst_bytes_read as f64) / (self.total_pst_bytes as f64)
        }
    }
}

pub const MAGIC_DOC_LOCATOR_MAP: [u8; 8] = *b"FLOELOC1";
pub const DOC_LOCATOR_MAP_HEADER_LEN: u32 = 28;
const DOC_LOCATOR_MAP_FORMAT_VERSION_V1: u32 = 1;
const DOC_LOCATOR_MAP_FORMAT_VERSION_V2: u32 = 2;
const MIN_DOC_LOCATOR_ENTRY_BYTES_V1: usize = 20; // 4 (len) + 4 (cluster_id) + 4 (local_slot) + 8 (wal_seq)
const MIN_DOC_LOCATOR_ENTRY_BYTES_V2: usize = 3; // 1 (tag) + 1 (cluster_id varint) + 1 (local_slot varint)
const V2_TAG_SAME_WAL_SEQ: u8 = 0x80;
const V2_PREFIX_VARINT: usize = 15;
const V2_SUFFIX_VARINT: usize = 7;

/// Entry in `doc_locator_map.bin` mapping a `doc_id` to its cluster, local slot, and WAL seq.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocLocatorMapEntry {
    pub doc_id: DocId,
    pub cluster_id: u32,
    pub local_slot: u32,
    pub wal_seq: WalSeq,
}

/// Compact `doc_locator_map.bin` stored alongside `centroids.bin` in `indexes/<index_id>/`
/// enabling selective two-stage `.pst` loading during incremental SPFresh compactions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocLocatorMap {
    pub next_internal_id: u32,
    pub entries: Vec<DocLocatorMapEntry>,
}

impl DocLocatorMap {
    pub fn from_blocks(blocks: &[ClusterBlock]) -> Self {
        let total_entries: usize = blocks.iter().map(|b| b.doc_count()).sum();
        let mut entries = Vec::with_capacity(total_entries);
        let mut max_internal_id: Option<u32> = None;

        for block in blocks {
            for &iid in &block.internal_ids {
                max_internal_id = Some(max_internal_id.map_or(iid, |m| m.max(iid)));
            }
            for slot in 0..block.doc_count() {
                entries.push(DocLocatorMapEntry {
                    doc_id: block.doc_ids[slot].clone(),
                    cluster_id: block.cluster_id,
                    local_slot: slot as u32,
                    wal_seq: block.wal_seqs[slot],
                });
            }
        }

        let next_internal_id = max_internal_id.map_or(0, |m| m.saturating_add(1));
        Self {
            next_internal_id,
            entries,
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_v2()
    }

    pub fn encode_v1(&self) -> Result<Vec<u8>> {
        let entry_count = self.entries.len() as u64;
        let payload_est: usize = self
            .entries
            .iter()
            .map(|e| MIN_DOC_LOCATOR_ENTRY_BYTES_V1 + e.doc_id.len())
            .sum();
        let mut buf = Vec::with_capacity((DOC_LOCATOR_MAP_HEADER_LEN as usize) + payload_est + 4);
        CommonHeader::new_versioned(
            MAGIC_DOC_LOCATOR_MAP,
            DOC_LOCATOR_MAP_FORMAT_VERSION_V1,
            DOC_LOCATOR_MAP_HEADER_LEN,
        )
        .write_to(&mut buf);
        buf.extend_from_slice(&entry_count.to_le_bytes());
        buf.extend_from_slice(&self.next_internal_id.to_le_bytes());

        for entry in &self.entries {
            let doc_id_bytes = entry.doc_id.as_bytes();
            let doc_id_len = u32::try_from(doc_id_bytes.len()).map_err(|_| {
                FloeError::InvalidQuery("doc_locator_map doc_id exceeds u32 length".to_string())
            })?;
            buf.extend_from_slice(&doc_id_len.to_le_bytes());
            buf.extend_from_slice(doc_id_bytes);
            buf.extend_from_slice(&entry.cluster_id.to_le_bytes());
            buf.extend_from_slice(&entry.local_slot.to_le_bytes());
            buf.extend_from_slice(&entry.wal_seq.to_le_bytes());
        }

        append_crc32c_footer(&mut buf);
        Ok(buf)
    }

    pub fn encode_v2(&self) -> Result<Vec<u8>> {
        let entry_count = self.entries.len() as u64;
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        order.sort_by(|&a, &b| self.entries[a].doc_id.cmp(&self.entries[b].doc_id));

        let mut buf =
            Vec::with_capacity((DOC_LOCATOR_MAP_HEADER_LEN as usize) + self.entries.len() * 8 + 4);
        CommonHeader::new_versioned(
            MAGIC_DOC_LOCATOR_MAP,
            DOC_LOCATOR_MAP_FORMAT_VERSION_V2,
            DOC_LOCATOR_MAP_HEADER_LEN,
        )
        .write_to(&mut buf);
        buf.extend_from_slice(&entry_count.to_le_bytes());
        buf.extend_from_slice(&self.next_internal_id.to_le_bytes());

        let mut prev_doc_bytes: &[u8] = &[];
        let mut prev_wal_seq: u64 = 0;

        for idx in order {
            let entry = &self.entries[idx];
            let cur_bytes = entry.doc_id.as_bytes();
            if cur_bytes.len() > u32::MAX as usize {
                return Err(FloeError::InvalidQuery(
                    "doc_locator_map doc_id exceeds u32 length".to_string(),
                ));
            }

            let max_common = prev_doc_bytes.len().min(cur_bytes.len());
            let mut prefix_len = 0usize;
            while prefix_len < max_common && prev_doc_bytes[prefix_len] == cur_bytes[prefix_len] {
                prefix_len += 1;
            }
            let suffix = &cur_bytes[prefix_len..];
            let suffix_len = suffix.len();

            let same_wal = entry.wal_seq == prev_wal_seq;
            let prefix_tag = prefix_len.min(V2_PREFIX_VARINT) as u8;
            let suffix_tag = suffix_len.min(V2_SUFFIX_VARINT) as u8;
            let tag =
                (if same_wal { V2_TAG_SAME_WAL_SEQ } else { 0 }) | (prefix_tag << 3) | suffix_tag;
            buf.push(tag);

            if prefix_len >= V2_PREFIX_VARINT {
                write_leb128_u64(prefix_len as u64, &mut buf);
            }
            if suffix_len >= V2_SUFFIX_VARINT {
                write_leb128_u64(suffix_len as u64, &mut buf);
            }
            buf.extend_from_slice(suffix);
            write_leb128_u64(entry.cluster_id as u64, &mut buf);
            write_leb128_u64(entry.local_slot as u64, &mut buf);
            if !same_wal {
                write_leb128_u64(entry.wal_seq, &mut buf);
            }

            prev_doc_bytes = cur_bytes;
            prev_wal_seq = entry.wal_seq;
        }

        append_crc32c_footer(&mut buf);
        Ok(buf)
    }

    pub fn decode(key: &str, data: &[u8]) -> Result<Self> {
        let payload = verify_crc32c_footer(key, data)?;
        let hdr = CommonHeader::decode_versioned(
            key,
            payload,
            MAGIC_DOC_LOCATOR_MAP,
            &[
                (
                    DOC_LOCATOR_MAP_FORMAT_VERSION_V1,
                    DOC_LOCATOR_MAP_HEADER_LEN,
                ),
                (
                    DOC_LOCATOR_MAP_FORMAT_VERSION_V2,
                    DOC_LOCATOR_MAP_HEADER_LEN,
                ),
            ],
        )?;

        let entry_count = read_u64_le(key, payload, 16)?;
        let next_internal_id = read_u32_le(key, payload, 24)?;

        let remaining = payload
            .len()
            .saturating_sub(DOC_LOCATOR_MAP_HEADER_LEN as usize);
        let min_entry_bytes = if hdr.format_version == DOC_LOCATOR_MAP_FORMAT_VERSION_V1 {
            MIN_DOC_LOCATOR_ENTRY_BYTES_V1
        } else {
            MIN_DOC_LOCATOR_ENTRY_BYTES_V2
        };
        if entry_count > (remaining / min_entry_bytes) as u64 {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "doc_locator_map entry_count {entry_count} exceeds remaining bytes {remaining}"
                ),
            });
        }

        let count = entry_count as usize;
        let mut entries = Vec::with_capacity(count);
        let mut cursor = DOC_LOCATOR_MAP_HEADER_LEN as usize;

        if hdr.format_version == DOC_LOCATOR_MAP_FORMAT_VERSION_V1 {
            for idx in 0..count {
                let doc_id_len = read_u32_le(key, payload, cursor)? as usize;
                cursor += 4;
                let doc_id_bytes = read_slice(key, payload, cursor, doc_id_len)?;
                cursor += doc_id_len;
                let doc_id = std::str::from_utf8(doc_id_bytes)
                    .map_err(|e| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("invalid UTF-8 doc_id at entry {idx}: {e}"),
                    })?
                    .to_string();
                let cluster_id = read_u32_le(key, payload, cursor)?;
                cursor += 4;
                let local_slot = read_u32_le(key, payload, cursor)?;
                cursor += 4;
                let wal_seq = read_u64_le(key, payload, cursor)?;
                cursor += 8;

                entries.push(DocLocatorMapEntry {
                    doc_id,
                    cluster_id,
                    local_slot,
                    wal_seq,
                });
            }
        } else {
            let mut prev_doc_bytes: Vec<u8> = Vec::with_capacity(64);
            let mut prev_wal_seq: u64 = 0;

            for idx in 0..count {
                let tag = *payload.get(cursor).ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!("unexpected EOF reading entry {idx} tag"),
                })?;
                cursor += 1;

                let same_wal = (tag & V2_TAG_SAME_WAL_SEQ) != 0;
                let prefix_tag = ((tag >> 3) & 0x0F) as usize;
                let suffix_tag = (tag & 0x07) as usize;

                let prefix_len = if prefix_tag == V2_PREFIX_VARINT {
                    let v = read_leb128_u64(key, payload, &mut cursor)?;
                    usize::try_from(v).map_err(|_| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("doc_locator_map prefix_len overflow at entry {idx}"),
                    })?
                } else {
                    prefix_tag
                };

                if prefix_len > prev_doc_bytes.len() {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!(
                            "doc_locator_map prefix_len {prefix_len} > prev len {} at entry {idx}",
                            prev_doc_bytes.len()
                        ),
                    });
                }

                let suffix_len = if suffix_tag == V2_SUFFIX_VARINT {
                    let v = read_leb128_u64(key, payload, &mut cursor)?;
                    usize::try_from(v).map_err(|_| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("doc_locator_map suffix_len overflow at entry {idx}"),
                    })?
                } else {
                    suffix_tag
                };

                let suffix = read_slice(key, payload, cursor, suffix_len)?;
                cursor += suffix_len;

                prev_doc_bytes.truncate(prefix_len);
                prev_doc_bytes.extend_from_slice(suffix);

                let doc_id = std::str::from_utf8(&prev_doc_bytes)
                    .map_err(|e| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("invalid UTF-8 doc_id at entry {idx}: {e}"),
                    })?
                    .to_string();

                let cluster_id_u64 = read_leb128_u64(key, payload, &mut cursor)?;
                let cluster_id =
                    u32::try_from(cluster_id_u64).map_err(|_| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("cluster_id overflow at entry {idx}"),
                    })?;

                let local_slot_u64 = read_leb128_u64(key, payload, &mut cursor)?;
                let local_slot =
                    u32::try_from(local_slot_u64).map_err(|_| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("local_slot overflow at entry {idx}"),
                    })?;

                let wal_seq = if same_wal {
                    prev_wal_seq
                } else {
                    read_leb128_u64(key, payload, &mut cursor)?
                };
                prev_wal_seq = wal_seq;

                entries.push(DocLocatorMapEntry {
                    doc_id,
                    cluster_id,
                    local_slot,
                    wal_seq,
                });
            }
        }

        if cursor != payload.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "doc_locator_map trailing bytes: parsed {cursor}, payload {}",
                    payload.len()
                ),
            });
        }

        Ok(Self {
            next_internal_id,
            entries,
        })
    }
}

#[inline]
fn write_leb128_u64(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

#[inline]
fn read_leb128_u64(key: &str, data: &[u8], cursor: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let byte = *data.get(*cursor).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unexpected EOF reading LEB128 varint at offset {}", *cursor),
        })?;
        *cursor += 1;
        if shift == 63 && byte > 1 {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: "LEB128 u64 varint overflow".to_string(),
            });
        }
        val |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
    Err(FloeError::CorruptData {
        key: key.to_string(),
        reason: "LEB128 varint exceeded 10 bytes".to_string(),
    })
}

/// Output of [`plan_spfresh_dirty_clusters`] using only `centroids.bin` + `doc_locator_map.bin`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpfreshPlan {
    pub dirty_cluster_ids: Vec<u32>,
    pub merge_source_cluster_ids: Vec<u32>,
    pub clean_cluster_ids: Vec<u32>,
    pub stage_a_load_cluster_ids: Vec<u32>,
    pub surviving_cluster_ids: Vec<u32>,
    pub total_live_docs: usize,
}

/// Lightweight clean-cluster metadata passed to [`apply_spfresh_update_sharded_selective`]
/// without reading its `.pst` object.
#[derive(Debug, Clone)]
pub struct CleanClusterRef {
    pub cluster_id: u32,
    pub centroid: Vec<f32>,
    pub doc_count: u32,
    pub attr_offset_idx: u32,
    pub prior_ref: ReusableClusterRef,
}

/// Output of [`apply_spfresh_update_sharded_selective`], including updated `DocLocatorMap`.
#[derive(Debug, Clone)]
pub struct SpfreshShardedSelectiveOutput {
    pub index: BuiltShardedIvfIndex,
    pub doc_locator_map: DocLocatorMap,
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
    live_count: usize,
    deleted_count: usize,
    /// True if this is an unloaded clean cluster stub (selective SPFresh fast path).
    is_clean_stub: bool,
    /// True if any doc was inserted, updated, deleted, merged into, or split from this cluster.
    dirty: bool,
    /// True if `centroid` needs recomputation from `docs` (false for freshly split clusters).
    needs_centroid_recompute: bool,
}

/// Plans which clusters must be loaded in Stage A (`dirty` + `merge_source`) using ONLY
/// `centroids.bin` and `doc_locator_map.bin` (**0 `.pst` bytes read!**).
pub fn plan_spfresh_dirty_clusters(
    dir: &[ClusterDirectoryEntry],
    centroids: &[f32],
    dim: usize,
    metric: DistanceMetric,
    locator_map: &DocLocatorMap,
    deltas: &[WalDeltaOp],
    config: SpfreshConfig,
) -> Result<SpfreshPlan> {
    if dim == 0 {
        return Err(FloeError::InvalidQuery(
            "vector_dim must be greater than 0".to_string(),
        ));
    }
    let expected_floats = dir
        .len()
        .checked_mul(dim)
        .ok_or_else(|| FloeError::InvalidQuery("centroid matrix size overflow".to_string()))?;
    if centroids.len() != expected_floats {
        return Err(FloeError::CorruptData {
            key: "centroids.bin".to_string(),
            reason: format!(
                "centroids len {} != dir.len() * dim ({expected_floats})",
                centroids.len()
            ),
        });
    }

    if dir.is_empty() {
        return Ok(SpfreshPlan {
            dirty_cluster_ids: Vec::new(),
            merge_source_cluster_ids: Vec::new(),
            clean_cluster_ids: Vec::new(),
            stage_a_load_cluster_ids: Vec::new(),
            surviving_cluster_ids: Vec::new(),
            total_live_docs: 0,
        });
    }

    struct PlanClusterState {
        cluster_id: u32,
        initial_doc_count: usize,
        live_count: usize,
        deleted_count: usize,
        dirty: bool,
        next_virtual_slot: u32,
    }

    let mut cid_to_idx: HashMap<u32, usize> = HashMap::with_capacity(dir.len());
    let mut states: Vec<PlanClusterState> = Vec::with_capacity(dir.len());
    let mut expected_total_docs: usize = 0;

    for (idx, entry) in dir.iter().enumerate() {
        cid_to_idx.insert(entry.cluster_id, idx);
        let dc = entry.doc_count as usize;
        expected_total_docs = expected_total_docs.saturating_add(dc);
        states.push(PlanClusterState {
            cluster_id: entry.cluster_id,
            initial_doc_count: dc,
            live_count: dc,
            deleted_count: 0,
            dirty: false,
            next_virtual_slot: entry.doc_count,
        });
    }

    if locator_map.entries.len() != expected_total_docs {
        return Err(FloeError::CorruptData {
            key: "doc_locator_map.bin".to_string(),
            reason: format!(
                "entry count {} != directory total doc_count {expected_total_docs}",
                locator_map.entries.len()
            ),
        });
    }

    let mut doc_loc: HashMap<DocId, (usize, u32, WalSeq)> =
        HashMap::with_capacity(locator_map.entries.len());
    for e in &locator_map.entries {
        let &cid = cid_to_idx
            .get(&e.cluster_id)
            .ok_or_else(|| FloeError::CorruptData {
                key: "doc_locator_map.bin".to_string(),
                reason: format!(
                    "doc '{}' references unknown cluster_id {}",
                    e.doc_id, e.cluster_id
                ),
            })?;
        doc_loc.insert(e.doc_id.clone(), (cid, e.local_slot, e.wal_seq));
    }

    let mut work_buf = vec![0.0f32; dim];
    for op in deltas {
        match op {
            WalDeltaOp::Delete { doc_id, wal_seq } => {
                if let Some(&(cid, _slot, old_seq)) = doc_loc.get(doc_id) {
                    if old_seq <= *wal_seq {
                        doc_loc.remove(doc_id);
                        states[cid].live_count = states[cid].live_count.saturating_sub(1);
                        states[cid].deleted_count += 1;
                        states[cid].dirty = true;
                    }
                }
            }
            WalDeltaOp::Upsert(doc) => {
                if doc.vector.len() != dim {
                    return Err(FloeError::InvalidQuery(format!(
                        "document '{}' vector_dim {} != expected {dim}",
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
                let best_c = nearest_cluster_flat(&work_buf, centroids, dim, dir.len());

                match existing {
                    Some((old_c, old_slot, _)) if old_c == best_c => {
                        states[old_c].dirty = true;
                        doc_loc.insert(doc.doc_id.clone(), (old_c, old_slot, doc.wal_seq));
                    }
                    Some((old_c, _old_slot, _)) => {
                        states[old_c].live_count = states[old_c].live_count.saturating_sub(1);
                        states[old_c].deleted_count += 1;
                        states[old_c].dirty = true;

                        let new_slot = states[best_c].next_virtual_slot;
                        states[best_c].next_virtual_slot =
                            states[best_c].next_virtual_slot.saturating_add(1);
                        states[best_c].live_count += 1;
                        states[best_c].dirty = true;
                        doc_loc.insert(doc.doc_id.clone(), (best_c, new_slot, doc.wal_seq));
                    }
                    None => {
                        let new_slot = states[best_c].next_virtual_slot;
                        states[best_c].next_virtual_slot =
                            states[best_c].next_virtual_slot.saturating_add(1);
                        states[best_c].live_count += 1;
                        states[best_c].dirty = true;
                        doc_loc.insert(doc.doc_id.clone(), (best_c, new_slot, doc.wal_seq));
                    }
                }
            }
        }
    }

    let total_live_docs: usize = states.iter().map(|s| s.live_count).sum();
    if total_live_docs == 0 {
        let dirty_cluster_ids: Vec<u32> = states
            .iter()
            .filter(|s| s.dirty)
            .map(|s| s.cluster_id)
            .collect();
        return Ok(SpfreshPlan {
            dirty_cluster_ids,
            merge_source_cluster_ids: Vec::new(),
            clean_cluster_ids: Vec::new(),
            stage_a_load_cluster_ids: Vec::new(),
            surviving_cluster_ids: Vec::new(),
            total_live_docs: 0,
        });
    }

    let mut remaining: Vec<usize> = (0..states.len()).collect();
    let mut is_merge_source = vec![false; states.len()];
    while remaining.len() > 1 {
        let pos = remaining.iter().position(|&idx| {
            let s = &states[idx];
            s.live_count == 0
                || (s.live_count < config.s_min
                    && total_live_docs >= config.s_min.saturating_mul(2))
                || (s.initial_doc_count > 0
                    && (s.deleted_count as f32 / s.initial_doc_count as f32)
                        > config.tombstone_ratio_threshold)
        });
        let Some(p) = pos else {
            break;
        };
        let removed_idx = remaining.swap_remove(p);
        is_merge_source[removed_idx] = true;
    }

    let effective_s_max = config.s_max.max(2);
    for (idx, s) in states.iter_mut().enumerate() {
        if !is_merge_source[idx] && s.live_count > effective_s_max {
            s.dirty = true;
        }
    }

    let mut dirty_cluster_ids = Vec::new();
    let mut merge_source_cluster_ids = Vec::new();
    let mut clean_cluster_ids = Vec::new();
    let mut stage_a_load_cluster_ids = Vec::new();
    let mut surviving_cluster_ids = Vec::new();

    for (idx, s) in states.iter().enumerate() {
        if s.dirty {
            dirty_cluster_ids.push(s.cluster_id);
        }
        if is_merge_source[idx] {
            merge_source_cluster_ids.push(s.cluster_id);
        } else {
            surviving_cluster_ids.push(s.cluster_id);
        }
        if s.dirty || is_merge_source[idx] {
            stage_a_load_cluster_ids.push(s.cluster_id);
        } else {
            clean_cluster_ids.push(s.cluster_id);
        }
    }

    Ok(SpfreshPlan {
        dirty_cluster_ids,
        merge_source_cluster_ids,
        clean_cluster_ids,
        stage_a_load_cluster_ids,
        surviving_cluster_ids,
        total_live_docs,
    })
}

/// Stage B planner: given Stage A loaded `PriorClusterState`s (dirty + merge sources), determines
/// which previously-clean clusters in `plan.clean_cluster_ids` will receive reassigned vectors
/// from `plan.merge_source_cluster_ids`.
pub fn find_merge_target_cluster_ids(
    dir: &[ClusterDirectoryEntry],
    centroids: &[f32],
    dim: usize,
    metric: DistanceMetric,
    stage_a_loaded: &[PriorClusterState],
    plan: &SpfreshPlan,
    deltas: &[WalDeltaOp],
) -> Result<Vec<u32>> {
    if plan.merge_source_cluster_ids.is_empty()
        || plan.surviving_cluster_ids.is_empty()
        || plan.total_live_docs == 0
    {
        return Ok(Vec::new());
    }

    let cid_to_dir_idx: HashMap<u32, usize> = dir
        .iter()
        .enumerate()
        .map(|(i, e)| (e.cluster_id, i))
        .collect();
    let clean_set: HashSet<u32> = plan.clean_cluster_ids.iter().copied().collect();
    let merge_set: HashSet<u32> = plan.merge_source_cluster_ids.iter().copied().collect();

    let mut stage_a_slots: HashMap<u32, Vec<Option<IndexDocument>>> =
        HashMap::with_capacity(stage_a_loaded.len());
    let mut doc_loc: HashMap<DocId, (u32, usize, WalSeq)> = HashMap::new();
    for pc in stage_a_loaded {
        let mut slots = Vec::with_capacity(pc.docs.len());
        for (slot_idx, doc) in pc.docs.iter().enumerate() {
            doc_loc.insert(doc.doc_id.clone(), (pc.cluster_id, slot_idx, doc.wal_seq));
            slots.push(Some(doc.clone()));
        }
        stage_a_slots.insert(pc.cluster_id, slots);
    }

    let mut work_buf = vec![0.0f32; dim];
    for op in deltas {
        match op {
            WalDeltaOp::Delete { doc_id, wal_seq } => {
                if let Some(&(cid, slot_idx, old_seq)) = doc_loc.get(doc_id) {
                    if old_seq <= *wal_seq {
                        doc_loc.remove(doc_id);
                        if let Some(slots) = stage_a_slots.get_mut(&cid) {
                            if let Some(slot) = slots.get_mut(slot_idx) {
                                *slot = None;
                            }
                        }
                    }
                }
            }
            WalDeltaOp::Upsert(doc) => {
                let existing = doc_loc.get(&doc.doc_id).copied();
                if let Some((_, _, old_seq)) = existing {
                    if old_seq > doc.wal_seq {
                        continue;
                    }
                }

                prepare_work_vec(&doc.vector, metric, &mut work_buf);
                let best_dir_idx = nearest_cluster_flat(&work_buf, centroids, dim, dir.len());
                let best_cid = dir[best_dir_idx].cluster_id;

                match existing {
                    Some((old_c, old_slot, _)) if old_c == best_cid => {
                        if let Some(slots) = stage_a_slots.get_mut(&old_c) {
                            if let Some(slot) = slots.get_mut(old_slot) {
                                *slot = Some(doc.clone());
                            }
                        }
                        doc_loc.insert(doc.doc_id.clone(), (old_c, old_slot, doc.wal_seq));
                    }
                    Some((old_c, old_slot, _)) => {
                        if let Some(slots) = stage_a_slots.get_mut(&old_c) {
                            if let Some(slot) = slots.get_mut(old_slot) {
                                *slot = None;
                            }
                        }
                        let slots = stage_a_slots.entry(best_cid).or_default();
                        let new_slot = slots.len();
                        slots.push(Some(doc.clone()));
                        doc_loc.insert(doc.doc_id.clone(), (best_cid, new_slot, doc.wal_seq));
                    }
                    None => {
                        let slots = stage_a_slots.entry(best_cid).or_default();
                        let new_slot = slots.len();
                        slots.push(Some(doc.clone()));
                        doc_loc.insert(doc.doc_id.clone(), (best_cid, new_slot, doc.wal_seq));
                    }
                }
            }
        }
    }

    // Surviving centroids for merge reassignment targets.
    let mut surviving_indices = Vec::with_capacity(plan.surviving_cluster_ids.len());
    for &cid in &plan.surviving_cluster_ids {
        let &idx = cid_to_dir_idx
            .get(&cid)
            .ok_or_else(|| FloeError::CorruptData {
                key: "centroids.bin".to_string(),
                reason: format!("surviving cluster_id {cid} missing from directory"),
            })?;
        surviving_indices.push((cid, idx));
    }

    let mut target_clean_cids: HashSet<u32> = HashSet::new();
    for &ms_cid in &plan.merge_source_cluster_ids {
        if !merge_set.contains(&ms_cid) {
            continue;
        }
        let Some(slots) = stage_a_slots.get(&ms_cid) else {
            continue;
        };
        for doc in slots.iter().flatten() {
            prepare_work_vec(&doc.vector, metric, &mut work_buf);
            let mut best_cid = surviving_indices[0].0;
            let mut best_dist = f32::INFINITY;
            for &(cand_cid, dir_idx) in &surviving_indices {
                let d = l2_squared_simd(&work_buf, &centroids[dir_idx * dim..(dir_idx + 1) * dim]);
                if d < best_dist {
                    best_dist = d;
                    best_cid = cand_cid;
                }
            }
            if clean_set.contains(&best_cid) {
                target_clean_cids.insert(best_cid);
            }
        }
    }

    let mut out: Vec<u32> = target_clean_cids.into_iter().collect();
    out.sort_unstable();
    Ok(out)
}

/// Selectively applies `deltas` in v2 cluster-sharded layout using loaded dirty/merge clusters
/// plus lightweight [`CleanClusterRef`] stubs for untouched clean clusters (**0 `.pst` bytes read**
/// and **0 `.pst`/`.bq` bytes written** for clean clusters).
#[allow(clippy::too_many_arguments)]
pub fn apply_spfresh_update_sharded_selective(
    ns: &str,
    loaded_clusters: Vec<PriorClusterState>,
    clean_clusters: Vec<CleanClusterRef>,
    prior_locator_map: Option<&DocLocatorMap>,
    deltas: Vec<WalDeltaOp>,
    vector_dim: usize,
    metric: DistanceMetric,
    config: SpfreshConfig,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<SpfreshShardedSelectiveOutput> {
    if !clean_clusters.is_empty() && prior_locator_map.is_none() {
        return Err(FloeError::InvalidQuery(
            "prior_locator_map is required when clean_clusters are supplied".to_string(),
        ));
    }

    let prior_next_internal_id = prior_locator_map.map_or(0, |m| m.next_internal_id);
    let (clusters, splits_triggered, merges_triggered) = run_spfresh_maintenance_selective(
        loaded_clusters,
        clean_clusters,
        deltas,
        vector_dim,
        metric,
        config,
    )?;

    if clusters.is_empty() {
        let empty = encode_empty_spfresh_sharded(
            vector_dim,
            metric,
            enable_bq,
            rotation_seed,
            splits_triggered,
            merges_triggered,
        )?;
        return Ok(SpfreshShardedSelectiveOutput {
            index: empty.index,
            doc_locator_map: DocLocatorMap {
                next_internal_id: prior_next_internal_id,
                entries: Vec::new(),
            },
            splits_triggered: empty.splits_triggered,
            merges_triggered: empty.merges_triggered,
            clusters_reused: 0,
            clusters_rewritten: 0,
        });
    }

    let (index, doc_locator_map) = encode_clusters_sharded_selective(
        ns,
        clusters,
        prior_locator_map,
        vector_dim,
        metric,
        enable_bq,
        rotation_seed,
    )?;
    let clusters_reused = index.clusters_reused;
    let clusters_rewritten = index.clusters_rewritten;

    Ok(SpfreshShardedSelectiveOutput {
        index,
        doc_locator_map,
        splits_triggered,
        merges_triggered,
        clusters_reused,
        clusters_rewritten,
    })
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
    run_spfresh_maintenance_selective(
        prior_clusters,
        Vec::new(),
        deltas,
        vector_dim,
        metric,
        config,
    )
}

fn run_spfresh_maintenance_selective(
    prior_clusters: Vec<PriorClusterState>,
    clean_clusters: Vec<CleanClusterRef>,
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

    let has_clean_stubs = !clean_clusters.is_empty();
    let mut next_cluster_id: u32 = prior_clusters
        .iter()
        .map(|pc| pc.cluster_id)
        .chain(clean_clusters.iter().map(|cc| cc.cluster_id))
        .max()
        .map_or(0, |m| m.saturating_add(1));

    let mut clusters: Vec<WorkCluster> =
        Vec::with_capacity(prior_clusters.len() + clean_clusters.len());

    for pc in prior_clusters {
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
        clusters.push(WorkCluster {
            cluster_id: pc.cluster_id,
            centroid: pc.centroid,
            slots,
            docs: Vec::new(),
            prior_internal_ids: Vec::new(),
            prior_ref: if has_matching_ids { pc.prior_ref } else { None },
            initial_doc_count,
            live_count: initial_doc_count,
            deleted_count: 0,
            is_clean_stub: false,
            dirty: !has_matching_ids,
            needs_centroid_recompute: false,
        });
    }

    for cc in clean_clusters {
        clusters.push(WorkCluster {
            cluster_id: cc.cluster_id,
            centroid: cc.centroid,
            slots: Vec::new(),
            docs: Vec::new(),
            prior_internal_ids: Vec::new(),
            prior_ref: Some(cc.prior_ref),
            initial_doc_count: cc.doc_count as usize,
            live_count: cc.doc_count as usize,
            deleted_count: 0,
            is_clean_stub: true,
            dirty: false,
            needs_centroid_recompute: false,
        });
    }

    if has_clean_stubs {
        clusters.sort_by_key(|c| c.cluster_id);
    }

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
        let live_count = docs.len();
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
            live_count,
            deleted_count: 0,
            is_clean_stub: false,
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
                            clusters[cid].live_count = clusters[cid].live_count.saturating_sub(1);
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
                    if clusters[best_c].is_clean_stub {
                        return Err(FloeError::InvalidQuery(format!(
                            "upsert routed to unloaded clean cluster {}",
                            clusters[best_c].cluster_id
                        )));
                    }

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
                            clusters[old_c].live_count =
                                clusters[old_c].live_count.saturating_sub(1);
                            clusters[old_c].deleted_count += 1;
                            clusters[old_c].dirty = true;
                            clusters[old_c].needs_centroid_recompute = true;
                            clusters[old_c].prior_ref = None;

                            let new_slot = clusters[best_c].slots.len();
                            let new_seq = doc.wal_seq;
                            let doc_id = doc.doc_id.clone();
                            clusters[best_c].slots.push(Some((doc, None)));
                            clusters[best_c].live_count += 1;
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
                            clusters[best_c].live_count += 1;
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
            if cluster.is_clean_stub {
                continue;
            }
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
                cluster.live_count = docs.len();
                cluster.docs = docs;
                if all_have_ids {
                    cluster.prior_internal_ids = iids;
                } else {
                    cluster.dirty = true;
                    cluster.prior_ref = None;
                }
            } else {
                cluster.docs = cluster.slots.drain(..).flatten().map(|(d, _)| d).collect();
                cluster.live_count = cluster.docs.len();
                cluster.prior_internal_ids.clear();
            }
        }
    }

    let total_live_docs: usize = clusters.iter().map(|c| c.live_count).sum();
    if total_live_docs == 0 {
        let merges_triggered = clusters.iter().filter(|c| c.deleted_count > 0).count() as u64;
        return Ok((Vec::new(), 0, merges_triggered));
    }

    // Localized Merge / Reassignment pass.
    let mut merges_triggered = 0u64;
    let mut work_buf = vec![0.0f32; vector_dim];

    while clusters.len() > 1 {
        let candidate_idx = clusters.iter().position(|c| {
            if c.live_count == 0 {
                return true;
            }
            if c.live_count < config.s_min && total_live_docs >= config.s_min.saturating_mul(2) {
                return true;
            }
            c.initial_doc_count > 0
                && (c.deleted_count as f32 / c.initial_doc_count as f32)
                    > config.tombstone_ratio_threshold
        });

        let Some(c_idx) = candidate_idx else {
            break;
        };

        if clusters[c_idx].is_clean_stub {
            return Err(FloeError::InvalidQuery(format!(
                "clean cluster stub {} triggered merge without Stage A load",
                clusters[c_idx].cluster_id
            )));
        }

        let removed = clusters.swap_remove(c_idx);
        if !removed.docs.is_empty() || removed.deleted_count > 0 {
            merges_triggered += 1;
        }
        for doc in removed.docs {
            prepare_work_vec(&doc.vector, metric, &mut work_buf);
            let target_c = nearest_cluster(&work_buf, &clusters);
            if clusters[target_c].is_clean_stub {
                return Err(FloeError::InvalidQuery(format!(
                    "merge reassigned doc to unloaded clean cluster {}",
                    clusters[target_c].cluster_id
                )));
            }
            clusters[target_c].docs.push(doc);
            clusters[target_c].live_count += 1;
            clusters[target_c].dirty = true;
            clusters[target_c].needs_centroid_recompute = true;
            clusters[target_c].prior_ref = None;
            clusters[target_c].prior_internal_ids.clear();
        }
    }

    // Localized Split pass for clusters exceeding s_max.
    let effective_s_max = config.s_max.max(2);
    let mut splits_triggered = 0u64;

    if let Some(bad_stub) = clusters
        .iter()
        .find(|c| c.is_clean_stub && c.live_count > effective_s_max)
    {
        return Err(FloeError::InvalidQuery(format!(
            "clean cluster stub {} exceeded s_max without Stage A load",
            bad_stub.cluster_id
        )));
    }

    while let Some(oversized_idx) = clusters
        .iter()
        .position(|c| !c.is_clean_stub && c.docs.len() > effective_s_max)
    {
        let left_cid = clusters[oversized_idx].cluster_id;
        let right_cid = next_cluster_id;
        next_cluster_id = next_cluster_id
            .checked_add(1)
            .ok_or_else(|| FloeError::InvalidQuery("cluster_id exceeds u32".to_string()))?;

        let docs = std::mem::take(&mut clusters[oversized_idx].docs);
        let seed = config.seed ^ splits_triggered.wrapping_add(1);
        let (left_docs, right_docs, left_centroid, right_centroid) =
            local_two_means_split(docs, vector_dim, metric, seed);

        let left_len = left_docs.len();
        let right_len = right_docs.len();
        clusters[oversized_idx] = WorkCluster {
            cluster_id: left_cid,
            centroid: left_centroid,
            slots: Vec::new(),
            docs: left_docs,
            prior_internal_ids: Vec::new(),
            prior_ref: None,
            initial_doc_count: 0,
            live_count: left_len,
            deleted_count: 0,
            is_clean_stub: false,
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
            live_count: right_len,
            deleted_count: 0,
            is_clean_stub: false,
            dirty: true,
            needs_centroid_recompute: false,
        });
        splits_triggered += 1;
    }

    // Recompute centroids ONLY for touched clusters (untouched clusters stay unchanged).
    for cluster in &mut clusters {
        if !cluster.is_clean_stub && cluster.needs_centroid_recompute && !cluster.docs.is_empty() {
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

fn encode_clusters_sharded_selective(
    ns: &str,
    mut clusters: Vec<WorkCluster>,
    prior_locator_map: Option<&DocLocatorMap>,
    vector_dim: usize,
    metric: DistanceMetric,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<(BuiltShardedIvfIndex, DocLocatorMap)> {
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

    let is_reusable: Vec<bool> = clusters
        .iter()
        .map(|c| {
            let valid_ref = c
                .prior_ref
                .as_ref()
                .is_some_and(|r| !enable_bq || (r.bq_key.is_some() && r.bq_len > 0));
            if c.is_clean_stub {
                !c.dirty && valid_ref
            } else {
                !c.dirty && c.prior_internal_ids.len() == c.docs.len() && valid_ref
            }
        })
        .collect();

    let max_loaded_reused_iid = clusters
        .iter()
        .zip(is_reusable.iter())
        .filter(|(c, &reusable)| reusable && !c.is_clean_stub)
        .flat_map(|(c, _)| c.prior_internal_ids.iter().copied())
        .max()
        .map_or(0, |m| m.saturating_add(1));

    let mut next_internal_id: u32 = prior_locator_map
        .map_or(0, |m| m.next_internal_id)
        .max(max_loaded_reused_iid);

    let mut total_docs: u64 = 0;
    let mut blocks = Vec::new();
    let mut flat_centroids = Vec::with_capacity(clusters.len() * vector_dim);
    let mut directory = Vec::with_capacity(clusters.len());
    let mut postings_keys = Vec::with_capacity(clusters.len());
    let mut bq_keys = Vec::with_capacity(clusters.len());
    let mut objects_to_upload = Vec::new();
    let mut clusters_reused: u64 = 0;
    let mut clusters_rewritten: u64 = 0;
    let mut reused_stub_ids: HashSet<u32> = HashSet::new();
    let mut new_locator_entries: Vec<DocLocatorMapEntry> = Vec::new();

    for (dir_idx, (cluster, reusable)) in clusters.iter_mut().zip(is_reusable).enumerate() {
        flat_centroids.extend_from_slice(&cluster.centroid);

        if cluster.is_clean_stub {
            let Some(ref prior_ref) = cluster.prior_ref else {
                return Err(FloeError::InvalidQuery(format!(
                    "clean stub cluster {} missing prior_ref",
                    cluster.cluster_id
                )));
            };
            if !reusable {
                return Err(FloeError::InvalidQuery(format!(
                    "clean stub cluster {} is not reusable under current BQ config",
                    cluster.cluster_id
                )));
            }
            let dc = u32::try_from(cluster.live_count).map_err(|_| {
                FloeError::InvalidQuery("cluster doc_count exceeds u32".to_string())
            })?;
            total_docs += dc as u64;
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
                cluster_id: cluster.cluster_id,
                doc_count: dc,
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
            reused_stub_ids.insert(cluster.cluster_id);
            clusters_reused += 1;
            continue;
        }

        let cap = cluster.docs.len();
        total_docs += cap as u64;

        if reusable {
            if let Some(ref prior_ref) = cluster.prior_ref {
                let mut wal_seqs = Vec::with_capacity(cap);
                let mut vectors = Vec::with_capacity(cap * vector_dim);
                let mut doc_ids = Vec::with_capacity(cap);
                let mut attributes = Vec::with_capacity(cap);

                for (slot, doc) in cluster.docs.iter().enumerate() {
                    wal_seqs.push(doc.wal_seq);
                    vectors.extend_from_slice(&doc.vector);
                    doc_ids.push(doc.doc_id.clone());
                    attributes.push(doc.attributes.clone());
                    new_locator_entries.push(DocLocatorMapEntry {
                        doc_id: doc.doc_id.clone(),
                        cluster_id: cluster.cluster_id,
                        local_slot: slot as u32,
                        wal_seq: doc.wal_seq,
                    });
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

        cluster.docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        let mut internal_ids = Vec::with_capacity(cap);
        let mut wal_seqs = Vec::with_capacity(cap);
        let mut vectors = Vec::with_capacity(cap * vector_dim);
        let mut doc_ids = Vec::with_capacity(cap);
        let mut attributes = Vec::with_capacity(cap);

        for (slot, doc) in cluster.docs.iter().enumerate() {
            internal_ids.push(next_internal_id);
            next_internal_id = next_internal_id
                .checked_add(1)
                .ok_or_else(|| FloeError::InvalidQuery("internal_id exceeds u32".to_string()))?;
            wal_seqs.push(doc.wal_seq);
            vectors.extend_from_slice(&doc.vector);
            doc_ids.push(doc.doc_id.clone());
            attributes.push(doc.attributes.clone());
            new_locator_entries.push(DocLocatorMapEntry {
                doc_id: doc.doc_id.clone(),
                cluster_id: cluster.cluster_id,
                local_slot: slot as u32,
                wal_seq: doc.wal_seq,
            });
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

    let mut all_locator_entries = Vec::with_capacity(total_docs as usize);
    if let Some(prior_map) = prior_locator_map {
        for entry in &prior_map.entries {
            if reused_stub_ids.contains(&entry.cluster_id) {
                all_locator_entries.push(entry.clone());
            }
        }
    }
    all_locator_entries.extend(new_locator_entries);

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

    let built = BuiltShardedIvfIndex {
        cluster_count,
        doc_count: total_docs,
        centroids_bytes,
        centroids,
        blocks,
        objects_to_upload,
        clusters_reused,
        clusters_rewritten,
    };
    let doc_locator_map = DocLocatorMap {
        next_internal_id,
        entries: all_locator_entries,
    };

    Ok((built, doc_locator_map))
}

fn prepare_work_vec(v: &[f32], metric: DistanceMetric, out: &mut [f32]) {
    out.copy_from_slice(v);
    if matches!(metric, DistanceMetric::Cosine) {
        normalize_in_place(out);
    }
}

fn nearest_cluster_flat(work_vec: &[f32], centroids: &[f32], dim: usize, k: usize) -> usize {
    let mut best_c = 0usize;
    let mut best_dist = f32::INFINITY;
    for c in 0..k {
        let d = l2_squared_simd(work_vec, &centroids[c * dim..(c + 1) * dim]);
        if d < best_dist {
            best_dist = d;
            best_c = c;
        }
    }
    best_c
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::bq::DEFAULT_ROTATION_SEED;
    use crate::builder::build_sharded_ivf_index;
    use crate::kmeans::IvfBuildConfig;

    #[test]
    fn doc_locator_map_roundtrip_and_corruption() {
        let map = DocLocatorMap {
            next_internal_id: 42,
            entries: vec![
                DocLocatorMapEntry {
                    doc_id: "doc-alpha".to_string(),
                    cluster_id: 3,
                    local_slot: 0,
                    wal_seq: 10,
                },
                DocLocatorMapEntry {
                    doc_id: "doc-beta-unicode-α".to_string(),
                    cluster_id: 7,
                    local_slot: 5,
                    wal_seq: 99,
                },
            ],
        };

        let bytes = map.encode().unwrap();
        let decoded = DocLocatorMap::decode("doc_locator_map.bin", &bytes).unwrap();
        assert_eq!(decoded, map);

        // Bit flips across entire file return CorruptData.
        for pos in 0..bytes.len() {
            let mut bad = bytes.clone();
            bad[pos] ^= 0x01;
            let err = DocLocatorMap::decode("doc_locator_map.bin", &bad).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }
        // Truncations return CorruptData.
        for len in 0..bytes.len() {
            let err = DocLocatorMap::decode("doc_locator_map.bin", &bytes[..len]).unwrap_err();
            assert!(matches!(err, FloeError::CorruptData { .. }));
        }
    }

    #[test]
    fn doc_locator_map_v2_compact_unsorted_varints_and_v1_backward_compat() {
        let entries = vec![
            DocLocatorMapEntry {
                doc_id: "zeta-0000000000000002-long-suffix".to_string(),
                cluster_id: 1023,
                local_slot: 500,
                wal_seq: 42,
            },
            DocLocatorMapEntry {
                doc_id: "alpha-0".to_string(),
                cluster_id: 0,
                local_slot: 0,
                wal_seq: 0,
            },
            DocLocatorMapEntry {
                doc_id: "zeta-0000000000000001-long-prefix-and-suffix".to_string(),
                cluster_id: 200_000,
                local_slot: 123_456,
                wal_seq: 9_876_543_210,
            },
            DocLocatorMapEntry {
                doc_id: "doc-unicode-αβγ-1".to_string(),
                cluster_id: 7,
                local_slot: 1,
                wal_seq: 0,
            },
            DocLocatorMapEntry {
                doc_id: "doc-unicode-αβδ-2".to_string(),
                cluster_id: 7,
                local_slot: 2,
                wal_seq: 42,
            },
            DocLocatorMapEntry {
                doc_id: "alpha-1".to_string(),
                cluster_id: 0,
                local_slot: 1,
                wal_seq: 0,
            },
        ];

        let map = DocLocatorMap {
            next_internal_id: 777,
            entries: entries.clone(),
        };

        // Default encode() emits format_version = 2 and sorts entries by doc_id.
        let v2_bytes = map.encode().unwrap();
        assert_eq!(u32::from_le_bytes(v2_bytes[8..12].try_into().unwrap()), 2);
        let decoded_v2 = DocLocatorMap::decode("doc_locator_map.bin", &v2_bytes).unwrap();
        assert_eq!(decoded_v2.next_internal_id, 777);

        let mut expected_sorted = entries;
        expected_sorted.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        assert_eq!(decoded_v2.entries, expected_sorted);

        // Corrupt CRC rejection on v2.
        let mut bad_crc = v2_bytes.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0x80;
        assert!(matches!(
            DocLocatorMap::decode("doc_locator_map.bin", &bad_crc),
            Err(FloeError::CorruptData { .. })
        ));

        // Legacy format_version = 1 remains 100% readable.
        let v1_bytes = map.encode_v1().unwrap();
        assert_eq!(u32::from_le_bytes(v1_bytes[8..12].try_into().unwrap()), 1);
        let decoded_v1 = DocLocatorMap::decode("doc_locator_map.bin", &v1_bytes).unwrap();
        assert_eq!(decoded_v1, map);

        // Verify 200k vec-0000000 footprint shrinks to ~1.06 MB (<= 1.25 MB).
        let big_entries: Vec<DocLocatorMapEntry> = (0..200_000usize)
            .map(|i| DocLocatorMapEntry {
                doc_id: format!("vec-{i:07}"),
                cluster_id: (i % 1024) as u32,
                local_slot: (i / 1024) as u32,
                wal_seq: 1,
            })
            .collect();
        let big_map = DocLocatorMap {
            next_internal_id: 200_000,
            entries: big_entries,
        };
        let big_v2 = big_map.encode().unwrap();
        assert!(
            big_v2.len() <= 1_250_000,
            "expected compact 200k doc_locator_map.bin <= 1.25 MB, got {} bytes",
            big_v2.len()
        );
        let big_dec = DocLocatorMap::decode("doc_locator_map.bin", &big_v2).unwrap();
        assert_eq!(big_dec.entries.len(), 200_000);
    }

    #[test]
    fn selective_spfresh_two_stage_matches_full_spfresh_with_split_and_merge() {
        let dim = 16usize;
        let num_centers = 8usize;
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let mut centers = Vec::with_capacity(num_centers * dim);
        for _ in 0..num_centers * dim {
            centers.push(rng.random_range(-1.0f32..1.0f32));
        }

        let mut docs = Vec::with_capacity(160);
        for i in 0..160usize {
            let c = i % num_centers;
            let v: Vec<f32> = (0..dim)
                .map(|d| centers[c * dim + d] + rng.random_range(-0.05f32..0.05f32))
                .collect();
            docs.push(IndexDocument {
                doc_id: format!("doc-{i:04}"),
                wal_seq: 1,
                vector: v,
                attributes: BTreeMap::new(),
            });
        }

        let initial = build_sharded_ivf_index(
            "ns_sel",
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 15,
                seed: 1337,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        let locator_map = DocLocatorMap::from_blocks(&initial.blocks);
        assert_eq!(locator_map.entries.len(), 160);
        assert_eq!(locator_map.next_internal_id, 160);

        let mut full_prior = Vec::with_capacity(initial.blocks.len());
        for (idx, blk) in initial.blocks.iter().enumerate() {
            let entry = initial.centroids.directory[idx];
            let pst_key = initial.centroids.postings_key(&entry, "ns_sel").unwrap();
            let bq_key = initial.centroids.bq_key(&entry, "ns_sel").unwrap();
            let mut cdocs = Vec::with_capacity(blk.doc_count());
            for slot in 0..blk.doc_count() {
                cdocs.push(IndexDocument {
                    doc_id: blk.doc_ids[slot].clone(),
                    wal_seq: blk.wal_seqs[slot],
                    vector: blk.vectors[slot * dim..(slot + 1) * dim].to_vec(),
                    attributes: BTreeMap::new(),
                });
            }
            full_prior.push(PriorClusterState {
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

        // Delete > 50% of cluster 0 (merge source -> surviving docs move into nearest clean/dirty cluster)
        // and insert 40 docs into cluster 1 (split). Leave clusters 2..7 clean!
        let mut deltas = Vec::new();
        let del_count = (full_prior[0].docs.len() / 2).max(1);
        for d in full_prior[0].docs.iter().take(del_count) {
            deltas.push(WalDeltaOp::Delete {
                doc_id: d.doc_id.clone(),
                wal_seq: 2,
            });
        }
        let target_v = full_prior[1].docs[0].vector.clone();
        for i in 0..40usize {
            let mut v = target_v.clone();
            v[i % dim] += 0.01 * ((i % 5) as f32);
            deltas.push(WalDeltaOp::Upsert(IndexDocument {
                doc_id: format!("new-{i:04}"),
                wal_seq: 3,
                vector: v,
                attributes: BTreeMap::new(),
            }));
        }

        let spfresh_cfg = SpfreshConfig {
            s_max: 32,
            s_min: 6,
            tombstone_ratio_threshold: 0.30,
            seed: 99,
        };

        // Reference full update.
        let full_out = apply_spfresh_update_sharded(
            "ns_sel",
            full_prior.clone(),
            deltas.clone(),
            dim,
            DistanceMetric::Cosine,
            spfresh_cfg,
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        // Two-stage selective update.
        let plan = plan_spfresh_dirty_clusters(
            &initial.centroids.directory,
            &initial.centroids.centroids,
            dim,
            DistanceMetric::Cosine,
            &locator_map,
            &deltas,
            spfresh_cfg,
        )
        .unwrap();
        assert!(plan.stage_a_load_cluster_ids.len() < 8);

        let prior_by_cid: HashMap<u32, PriorClusterState> = full_prior
            .into_iter()
            .map(|pc| (pc.cluster_id, pc))
            .collect();
        let stage_a_loaded: Vec<PriorClusterState> = plan
            .stage_a_load_cluster_ids
            .iter()
            .map(|cid| prior_by_cid[cid].clone())
            .collect();

        let stage_b_targets = find_merge_target_cluster_ids(
            &initial.centroids.directory,
            &initial.centroids.centroids,
            dim,
            DistanceMetric::Cosine,
            &stage_a_loaded,
            &plan,
            &deltas,
        )
        .unwrap();

        let mut loaded = stage_a_loaded;
        let mut loaded_set: HashSet<u32> = plan.stage_a_load_cluster_ids.iter().copied().collect();
        for cid in stage_b_targets {
            if loaded_set.insert(cid) {
                loaded.push(prior_by_cid[&cid].clone());
            }
        }

        let mut clean_refs = Vec::new();
        for (idx, entry) in initial.centroids.directory.iter().enumerate() {
            if !loaded_set.contains(&entry.cluster_id) {
                let pst_key = initial.centroids.postings_key(entry, "ns_sel").unwrap();
                let bq_key = initial.centroids.bq_key(entry, "ns_sel").unwrap();
                clean_refs.push(CleanClusterRef {
                    cluster_id: entry.cluster_id,
                    centroid: initial.centroids.centroid(idx).unwrap().to_vec(),
                    doc_count: entry.doc_count,
                    attr_offset_idx: entry.attr_offset_idx,
                    prior_ref: ReusableClusterRef {
                        postings_key: pst_key,
                        postings_offset: entry.postings_offset,
                        postings_len: entry.postings_len,
                        bq_key: Some(bq_key),
                        bq_offset: entry.bq_offset,
                        bq_len: entry.bq_len,
                    },
                });
            }
        }

        let sel_out = apply_spfresh_update_sharded_selective(
            "ns_sel",
            loaded,
            clean_refs,
            Some(&locator_map),
            deltas,
            dim,
            DistanceMetric::Cosine,
            spfresh_cfg,
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        assert_eq!(sel_out.splits_triggered, full_out.splits_triggered);
        assert_eq!(sel_out.merges_triggered, full_out.merges_triggered);
        assert_eq!(sel_out.clusters_reused, full_out.clusters_reused);
        assert_eq!(sel_out.clusters_rewritten, full_out.clusters_rewritten);
        assert_eq!(sel_out.index.doc_count, full_out.index.doc_count);
        assert_eq!(sel_out.index.cluster_count, full_out.index.cluster_count);
        assert_eq!(
            sel_out.index.centroids.centroids,
            full_out.index.centroids.centroids
        );

        let full_dir: Vec<(u32, u32)> = full_out
            .index
            .centroids
            .directory
            .iter()
            .map(|e| (e.cluster_id, e.doc_count))
            .collect();
        let sel_dir: Vec<(u32, u32)> = sel_out
            .index
            .centroids
            .directory
            .iter()
            .map(|e| (e.cluster_id, e.doc_count))
            .collect();
        assert_eq!(sel_dir, full_dir);

        // Verify DocLocatorMap matches all live docs in full_out.
        let mut expected_loc: HashMap<String, (u32, u32, WalSeq)> = HashMap::new();
        for blk in &full_out.index.blocks {
            for slot in 0..blk.doc_count() {
                expected_loc.insert(
                    blk.doc_ids[slot].clone(),
                    (blk.cluster_id, slot as u32, blk.wal_seqs[slot]),
                );
            }
        }
        assert_eq!(sel_out.doc_locator_map.entries.len(), expected_loc.len());
        for e in &sel_out.doc_locator_map.entries {
            assert_eq!(
                expected_loc.get(&e.doc_id),
                Some(&(e.cluster_id, e.local_slot, e.wal_seq))
            );
        }
    }
}
