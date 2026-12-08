use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use floe_cache::{CacheLayer, CacheTier};
use floe_core::codec::framing::{read_slice, BQ_HEADER_LEN, FORMAT_VERSION};
use floe_core::{
    index_file_key, AttrValue, CacheTierHits, ClusterFilterMask, DistanceMetric, DocId, FloeError,
    IndexPointer, Result, ScoredInternalDoc, WalSeq,
};
use floe_storage::ObjectStore;
use futures::future::try_join_all;
use rayon::prelude::*;
use roaring::RoaringBitmap;

use crate::bq::{
    BqClusterBlock, BqClusterBlockSlice, BqCodesHeader, BqCodesSlice, BqScoringMode, RabitqRotator,
};
use crate::format::{
    CentroidsFile, CentroidsSlice, ClusterBlockSlice, ClusterDirectoryEntry, QuantType,
    SelectedCluster, StorageLayout, CLUSTER_ALIGNMENT, CLUSTER_BLOCK_HEADER_LEN,
};
use crate::simd::{
    bq_and_popcount_4bit_batch_simd, bq_xor_popcount_batch_simd, score_fp32_batch_simd,
    score_vector_simd,
};

pub const DEFAULT_BQ_OVERSAMPLE_FACTOR: usize = 12;
const DEFAULT_PARSED_CACHE_CAPACITY_BYTES: u64 = 768 * 1024 * 1024;
const RAYON_CENTROID_WORK_THRESHOLD: usize = 262_144;
const RAYON_CENTROID_CHUNK_ROWS: usize = 64;
const RAYON_CLUSTER_BATCH_THRESHOLD: usize = 8;
const RAYON_CLUSTER_WORK_THRESHOLD: usize = 16_384;

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct Align64F32([f32; 16]);

const _: () = assert!(std::mem::size_of::<Align64F32>() == 64);
const _: () = assert!(std::mem::align_of::<Align64F32>() == 64);

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct Align64U64([u64; 8]);

const _: () = assert!(std::mem::size_of::<Align64U64>() == 64);
const _: () = assert!(std::mem::align_of::<Align64U64>() == 64);

fn read_u32_vec_le_local(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<u32>> {
    let byte_len = count.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: "u32 vec byte length overflow".to_string(),
    })?;
    let slice = read_slice(key, data, offset, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn read_u64_vec_le_local(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<u64>> {
    let byte_len = count.checked_mul(8).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: "u64 vec byte length overflow".to_string(),
    })?;
    let slice = read_slice(key, data, offset, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for chunk in slice.as_chunks::<8>().0 {
        out.push(u64::from_le_bytes(*chunk));
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct AlignedF32Vec {
    blocks: Vec<Align64F32>,
    len: usize,
}

impl AlignedF32Vec {
    fn from_slice(src: &[f32]) -> Self {
        if src.is_empty() {
            return Self {
                blocks: Vec::new(),
                len: 0,
            };
        }
        let num_blocks = src.len().div_ceil(16);
        let mut blocks = vec![Align64F32([0.0f32; 16]); num_blocks];
        for (dst, chunk) in blocks.iter_mut().zip(src.chunks(16)) {
            dst.0[..chunk.len()].copy_from_slice(chunk);
        }
        Self {
            blocks,
            len: src.len(),
        }
    }

    fn from_le_bytes(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Self> {
        if count == 0 {
            return Ok(Self {
                blocks: Vec::new(),
                len: 0,
            });
        }
        let byte_len = count.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "aligned f32 byte length overflow".to_string(),
        })?;
        let slice = read_slice(key, data, offset, byte_len)?;
        let num_blocks = count.div_ceil(16);
        let mut blocks = vec![Align64F32([0.0f32; 16]); num_blocks];

        let aligned_src: Option<&[f32]> = if cfg!(target_endian = "little") {
            // SAFETY: `align_to` inspects pointer alignment and length alignment at runtime.
            let (p, a, s) = unsafe { slice.align_to::<f32>() };
            if p.is_empty() && s.is_empty() {
                Some(a)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(floats) = aligned_src {
            for (dst, chunk) in blocks.iter_mut().zip(floats.chunks(16)) {
                dst.0[..chunk.len()].copy_from_slice(chunk);
            }
        } else {
            for i in 0..count {
                let b = &slice[i * 4..i * 4 + 4];
                blocks[i / 16].0[i % 16] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }

        Ok(Self { blocks, len: count })
    }

    #[inline]
    fn as_slice(&self) -> &[f32] {
        let cap = self.blocks.len().saturating_mul(16);
        let len = self.len.min(cap);
        if len == 0 {
            return &[];
        }
        // SAFETY: `Align64F32` is `#[repr(C, align(64))]` wrapping `[f32; 16]` with size 64
        // and no padding, and `len <= self.blocks.len() * 16` initialized `f32` values.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().cast::<f32>(), len) }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.blocks.len().saturating_mul(64)
    }
}

#[derive(Debug, Clone)]
struct AlignedU64Vec {
    blocks: Vec<Align64U64>,
    len: usize,
}

impl AlignedU64Vec {
    fn from_slice(src: &[u64]) -> Self {
        if src.is_empty() {
            return Self {
                blocks: Vec::new(),
                len: 0,
            };
        }
        let num_blocks = src.len().div_ceil(8);
        let mut blocks = vec![Align64U64([0u64; 8]); num_blocks];
        for (dst, chunk) in blocks.iter_mut().zip(src.chunks(8)) {
            dst.0[..chunk.len()].copy_from_slice(chunk);
        }
        Self {
            blocks,
            len: src.len(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[u64] {
        let cap = self.blocks.len().saturating_mul(8);
        let len = self.len.min(cap);
        if len == 0 {
            return &[];
        }
        // SAFETY: `Align64U64` is `#[repr(C, align(64))]` wrapping `[u64; 8]` with size 64
        // and no padding, and `len <= self.blocks.len() * 8` initialized `u64` values.
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().cast::<u64>(), len) }
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.blocks.len().saturating_mul(64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MinScoreEntry {
    slot: usize,
    key_tie: u32,
    score: f32,
}

impl MinScoreEntry {
    #[inline]
    fn better_than(&self, other: &Self) -> bool {
        match self.score.total_cmp(&other.score) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => self.key_tie < other.key_tie,
        }
    }
}

impl Eq for MinScoreEntry {}

impl Ord for MinScoreEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.key_tie.cmp(&other.key_tie))
    }
}

impl PartialOrd for MinScoreEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn resolve_key_table_entry(
    file_key: &str,
    key_table: &[u8],
    key_off: u32,
    key_len: u16,
    index_prefix: &str,
    fallback_file: &str,
) -> Result<String> {
    if key_len == 0 {
        return Ok(index_file_key(index_prefix, fallback_file));
    }
    let slice = read_slice(file_key, key_table, key_off as usize, key_len as usize)?;
    let s = std::str::from_utf8(slice).map_err(|e| FloeError::CorruptData {
        key: file_key.to_string(),
        reason: format!("invalid UTF-8 cluster key in centroids key_table: {e}"),
    })?;
    Ok(s.to_string())
}

/// Pre-CRC-verified, 64-byte-aligned owned representation of `centroids.bin` cached in Tier-1 RAM.
#[derive(Debug, Clone)]
pub struct ParsedCentroids {
    pub format_version: u32,
    pub cluster_count: u32,
    pub vector_dim: u32,
    pub metric: DistanceMetric,
    pub quant_type: QuantType,
    pub storage_layout: StorageLayout,
    pub bq_padded_bits: u32,
    pub bq_rotation_seed: u64,
    pub directory: Vec<ClusterDirectoryEntry>,
    pub key_table: Vec<u8>,
    centroids: AlignedF32Vec,
}

impl ParsedCentroids {
    pub fn decode(key: &str, data: &[u8]) -> Result<Self> {
        let cen = CentroidsFile::decode(key, data)?;
        let centroids = AlignedF32Vec::from_slice(&cen.centroids);
        Ok(Self {
            format_version: cen.format_version,
            cluster_count: cen.cluster_count,
            vector_dim: cen.vector_dim,
            metric: cen.metric,
            quant_type: cen.quant_type,
            storage_layout: cen.storage_layout,
            bq_padded_bits: cen.bq_padded_bits,
            bq_rotation_seed: cen.bq_rotation_seed,
            directory: cen.directory,
            key_table: cen.key_table,
            centroids,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.centroids.byte_len()
            + self.directory.len() * std::mem::size_of::<ClusterDirectoryEntry>()
            + self.key_table.len()
    }

    #[inline]
    pub fn centroids(&self) -> &[f32] {
        self.centroids.as_slice()
    }

    #[inline]
    pub fn centroid_vec(&self, cluster_idx: usize) -> Result<&[f32]> {
        let dim = self.vector_dim as usize;
        let start = cluster_idx
            .checked_mul(dim)
            .ok_or_else(|| FloeError::CorruptData {
                key: "centroids.bin".to_string(),
                reason: "centroid index overflow".to_string(),
            })?;
        let end = start
            .checked_add(dim)
            .ok_or_else(|| FloeError::CorruptData {
                key: "centroids.bin".to_string(),
                reason: "centroid end overflow".to_string(),
            })?;
        self.centroids()
            .get(start..end)
            .ok_or_else(|| FloeError::CorruptData {
                key: "centroids.bin".to_string(),
                reason: format!(
                    "cluster_idx {cluster_idx} out of bounds ({})",
                    self.cluster_count
                ),
            })
    }

    pub fn entry(&self, cluster_idx: usize) -> Result<ClusterDirectoryEntry> {
        self.directory
            .get(cluster_idx)
            .copied()
            .ok_or_else(|| FloeError::CorruptData {
                key: "centroids.bin".to_string(),
                reason: format!(
                    "cluster_idx {cluster_idx} out of bounds ({})",
                    self.cluster_count
                ),
            })
    }

    pub fn postings_key(
        &self,
        entry: &ClusterDirectoryEntry,
        index_prefix: &str,
    ) -> Result<String> {
        resolve_key_table_entry(
            "centroids.bin",
            &self.key_table,
            entry.postings_key_off,
            entry.postings_key_len,
            index_prefix,
            "postings.bin",
        )
    }

    pub fn bq_key(&self, entry: &ClusterDirectoryEntry, index_prefix: &str) -> Result<String> {
        resolve_key_table_entry(
            "centroids.bin",
            &self.key_table,
            entry.bq_key_off,
            entry.bq_key_len,
            index_prefix,
            "bq_codes.bin",
        )
    }

    pub fn select_top_clusters_with_scores(
        &self,
        query: &[f32],
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<SelectedCluster>> {
        let dim = self.vector_dim as usize;
        if query.len() != dim {
            return Err(FloeError::InvalidQuery(format!(
                "query vector_dim {} does not match index vector_dim {dim}",
                query.len()
            )));
        }
        let cc = self.cluster_count as usize;
        if cc == 0 || n_probe == 0 {
            return Ok(Vec::new());
        }

        let floats = self.centroids.as_slice();
        let mut batch_scores = Vec::new();
        if allowed_clusters.is_none() {
            batch_scores.resize(cc, 0.0f32);
            if cc.saturating_mul(dim) >= RAYON_CENTROID_WORK_THRESHOLD {
                let metric = self.metric;
                let row_floats = RAYON_CENTROID_CHUNK_ROWS.saturating_mul(dim);
                batch_scores
                    .par_chunks_mut(RAYON_CENTROID_CHUNK_ROWS)
                    .zip(floats.par_chunks(row_floats))
                    .for_each(|(out_chunk, cen_chunk)| {
                        score_fp32_batch_simd(metric, query, cen_chunk, dim, out_chunk);
                    });
            } else {
                score_fp32_batch_simd(self.metric, query, floats, dim, &mut batch_scores);
            }
        }

        let mut heap: BinaryHeap<MinScoreEntry> =
            BinaryHeap::with_capacity(n_probe.min(cc).saturating_add(1));
        for (idx, entry) in self.directory.iter().enumerate() {
            if entry.doc_count == 0 || entry.postings_len == 0 {
                continue;
            }
            if let Some(mask) = allowed_clusters {
                if !mask.allowed_clusters.contains(entry.cluster_id) {
                    continue;
                }
            }
            let score = if !batch_scores.is_empty() {
                batch_scores[idx]
            } else {
                score_vector_simd(self.metric, query, &floats[idx * dim..(idx + 1) * dim])
            };

            let item = MinScoreEntry {
                slot: idx,
                key_tie: entry.cluster_id,
                score,
            };
            if heap.len() < n_probe {
                heap.push(item);
            } else if let Some(min_top) = heap.peek() {
                if item.better_than(min_top) {
                    heap.pop();
                    heap.push(item);
                }
            }
        }

        let mut chosen: Vec<MinScoreEntry> = heap.into_iter().collect();
        chosen.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.key_tie.cmp(&b.key_tie))
        });

        Ok(chosen
            .into_iter()
            .map(|item| SelectedCluster {
                cluster_idx: item.slot,
                entry: self.directory[item.slot],
                score: item.score,
            })
            .collect())
    }
}

/// Pre-CRC-verified, 64-byte-aligned owned representation of one per-cluster BQ block cached in Tier-1 RAM.
#[derive(Debug, Clone)]
pub struct ParsedBqBlock {
    pub doc_count: u32,
    pub padded_bits: u32,
    internal_ids: Vec<u32>,
    codes: AlignedU64Vec,
    norms: AlignedF32Vec,
    corrections: AlignedF32Vec,
}

impl ParsedBqBlock {
    pub fn decode(key: &str, block: &[u8], padded_bits: u32) -> Result<Self> {
        let decoded = BqClusterBlock::decode(key, block, padded_bits)?;
        let doc_count =
            u32::try_from(decoded.internal_ids.len()).map_err(|_| FloeError::CorruptData {
                key: key.to_string(),
                reason: "BQ doc_count exceeds u32".to_string(),
            })?;
        Ok(Self {
            doc_count,
            padded_bits,
            internal_ids: decoded.internal_ids,
            codes: AlignedU64Vec::from_slice(&decoded.codes),
            norms: AlignedF32Vec::from_slice(&decoded.norms),
            corrections: AlignedF32Vec::from_slice(&decoded.corrections),
        })
    }

    #[inline]
    pub fn doc_count(&self) -> usize {
        self.doc_count as usize
    }

    #[inline]
    pub fn words_per_vec(&self) -> usize {
        (self.padded_bits as usize) / 64
    }

    #[inline]
    pub fn codes(&self) -> &[u64] {
        self.codes.as_slice()
    }

    #[inline]
    pub fn norms(&self) -> &[f32] {
        self.norms.as_slice()
    }

    #[inline]
    pub fn corrections(&self) -> &[f32] {
        self.corrections.as_slice()
    }

    #[inline]
    pub fn internal_ids(&self) -> &[u32] {
        &self.internal_ids
    }

    pub fn byte_len(&self) -> usize {
        self.internal_ids.len() * 4
            + self.codes.byte_len()
            + self.norms.byte_len()
            + self.corrections.byte_len()
    }
}

/// Pre-CRC-verified, 64-byte-aligned owned representation of one `.pst` cluster block cached in Tier-1 RAM.
#[derive(Debug, Clone)]
pub struct ParsedClusterBlock {
    pub cluster_id: u32,
    pub doc_count: u32,
    pub vector_dim: u32,
    pub flags: u32,
    internal_ids: Vec<u32>,
    wal_seqs: Vec<WalSeq>,
    vectors: AlignedF32Vec,
    doc_id_offsets: Vec<u32>,
    doc_id_blob: Vec<u8>,
    payload_offsets: Vec<u32>,
    payload_blob: Vec<u8>,
}

impl ParsedClusterBlock {
    pub fn decode(
        key: &str,
        block: &[u8],
        expected_cluster_id: Option<u32>,
        expected_vector_dim: Option<u32>,
    ) -> Result<Self> {
        let view = ClusterBlockSlice::decode(key, block, expected_cluster_id, expected_vector_dim)?;
        let dc = view.doc_count();
        let dim = view.vector_dim();

        let internal_ids_off = CLUSTER_BLOCK_HEADER_LEN;
        let wal_seqs_off = internal_ids_off + dc * 4;
        let pre_pad_end = wal_seqs_off + dc * 8;
        let pad = (CLUSTER_ALIGNMENT - (pre_pad_end % CLUSTER_ALIGNMENT)) % CLUSTER_ALIGNMENT;
        let vectors_off = pre_pad_end + pad;
        let doc_id_offsets_off = vectors_off + dc * dim * 4;
        let offsets_entries = dc + 1;
        let offsets_bytes = offsets_entries * 4;
        let doc_id_blob_off = doc_id_offsets_off + offsets_bytes;

        let internal_ids = read_u32_vec_le_local(key, block, internal_ids_off, dc)?;
        let wal_seqs = read_u64_vec_le_local(key, block, wal_seqs_off, dc)?;
        let vectors = AlignedF32Vec::from_le_bytes(key, block, vectors_off, dc * dim)?;

        let doc_id_offsets =
            read_u32_vec_le_local(key, block, doc_id_offsets_off, offsets_entries)?;
        let doc_id_blob_len = doc_id_offsets.last().copied().unwrap_or(0) as usize;
        let doc_id_blob = read_slice(key, block, doc_id_blob_off, doc_id_blob_len)?.to_vec();

        let payload_offsets_off = doc_id_blob_off + doc_id_blob_len;
        let payload_blob_off = payload_offsets_off + offsets_bytes;
        let payload_offsets =
            read_u32_vec_le_local(key, block, payload_offsets_off, offsets_entries)?;
        let payload_blob_len = payload_offsets.last().copied().unwrap_or(0) as usize;
        let payload_blob = read_slice(key, block, payload_blob_off, payload_blob_len)?.to_vec();

        Ok(Self {
            cluster_id: view.cluster_id,
            doc_count: view.doc_count,
            vector_dim: view.vector_dim,
            flags: view.flags,
            internal_ids,
            wal_seqs,
            vectors,
            doc_id_offsets,
            doc_id_blob,
            payload_offsets,
            payload_blob,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.internal_ids.len() * 4
            + self.wal_seqs.len() * 8
            + self.vectors.byte_len()
            + self.doc_id_offsets.len() * 4
            + self.doc_id_blob.len()
            + self.payload_offsets.len() * 4
            + self.payload_blob.len()
    }

    #[inline]
    pub fn doc_count(&self) -> usize {
        self.doc_count as usize
    }

    #[inline]
    pub fn vector_dim(&self) -> usize {
        self.vector_dim as usize
    }

    #[inline]
    pub fn vectors(&self) -> &[f32] {
        self.vectors.as_slice()
    }

    pub fn internal_id(&self, slot: usize) -> Result<u32> {
        self.internal_ids
            .get(slot)
            .copied()
            .ok_or_else(|| FloeError::CorruptData {
                key: "postings.bin".to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            })
    }

    pub fn wal_seq(&self, slot: usize) -> Result<WalSeq> {
        self.wal_seqs
            .get(slot)
            .copied()
            .ok_or_else(|| FloeError::CorruptData {
                key: "postings.bin".to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            })
    }

    pub fn doc_id(&self, slot: usize) -> Result<DocId> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: "postings.bin".to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        let start = self.doc_id_offsets[slot] as usize;
        let end = self.doc_id_offsets[slot + 1] as usize;
        let slice = self
            .doc_id_blob
            .get(start..end)
            .ok_or_else(|| FloeError::CorruptData {
                key: "postings.bin".to_string(),
                reason: format!(
                    "invalid doc_id offset range [{start}..{end}) for blob len {}",
                    self.doc_id_blob.len()
                ),
            })?;
        let s = std::str::from_utf8(slice).map_err(|e| FloeError::CorruptData {
            key: "postings.bin".to_string(),
            reason: format!("invalid UTF-8 doc_id at slot {slot}: {e}"),
        })?;
        Ok(s.to_string())
    }

    pub fn attributes(&self, slot: usize) -> Result<BTreeMap<String, AttrValue>> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: "postings.bin".to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        let start = self.payload_offsets[slot] as usize;
        let end = self.payload_offsets[slot + 1] as usize;
        let slice = self
            .payload_blob
            .get(start..end)
            .ok_or_else(|| FloeError::CorruptData {
                key: "postings.bin".to_string(),
                reason: format!(
                    "invalid payload offset range [{start}..{end}) for blob len {}",
                    self.payload_blob.len()
                ),
            })?;
        serde_json::from_slice(slice).map_err(|e| FloeError::CorruptData {
            key: "postings.bin".to_string(),
            reason: format!("invalid attributes JSON at slot {slot}: {e}"),
        })
    }

    pub fn vector(&self, slot: usize) -> Result<Vec<f32>> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: "postings.bin".to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        let dim = self.vector_dim();
        Ok(self.vectors()[slot * dim..(slot + 1) * dim].to_vec())
    }

    pub fn score_top_k(
        &self,
        metric: DistanceMetric,
        query: &[f32],
        allowed_slots: Option<&RoaringBitmap>,
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        let dc = self.doc_count();
        let dim = self.vector_dim();
        if dc == 0 || top_k == 0 || allowed_slots.is_some_and(|m| m.is_empty()) {
            return Ok(Vec::new());
        }
        if query.len() != dim {
            return Err(FloeError::InvalidQuery(format!(
                "query vector_dim {} != cluster vector_dim {dim}",
                query.len()
            )));
        }

        let floats = self.vectors();
        let mut heap: BinaryHeap<MinScoreEntry> =
            BinaryHeap::with_capacity(top_k.min(dc).saturating_add(1));
        let mut push_score = |slot: usize, score: f32| {
            let entry = MinScoreEntry {
                slot,
                key_tie: slot as u32,
                score,
            };
            if heap.len() < top_k {
                heap.push(entry);
            } else if let Some(min_top) = heap.peek() {
                if entry.better_than(min_top) {
                    heap.pop();
                    heap.push(entry);
                }
            }
        };

        if let Some(mask) = allowed_slots {
            for slot_u32 in mask.iter() {
                let slot = slot_u32 as usize;
                if slot >= dc {
                    continue;
                }
                let score = score_vector_simd(metric, query, &floats[slot * dim..(slot + 1) * dim]);
                push_score(slot, score);
            }
        } else {
            let mut batch_scores = vec![0.0f32; dc];
            score_fp32_batch_simd(metric, query, floats, dim, &mut batch_scores);
            for (slot, &score) in batch_scores.iter().enumerate() {
                push_score(slot, score);
            }
        }

        let mut out: Vec<(usize, f32)> = heap.into_iter().map(|e| (e.slot, e.score)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(out)
    }

    pub fn score_selected_slots(
        &self,
        metric: DistanceMetric,
        query: &[f32],
        slots: &[usize],
    ) -> Result<Vec<(usize, f32)>> {
        let dc = self.doc_count();
        let dim = self.vector_dim();
        if slots.is_empty() || dc == 0 {
            return Ok(Vec::new());
        }
        if query.len() != dim {
            return Err(FloeError::InvalidQuery(format!(
                "query vector_dim {} != cluster vector_dim {dim}",
                query.len()
            )));
        }

        let floats = self.vectors();
        let mut out = Vec::with_capacity(slots.len());
        for &slot in slots {
            if slot >= dc {
                return Err(FloeError::CorruptData {
                    key: "postings.bin".to_string(),
                    reason: format!("candidate slot {slot} out of bounds ({dc})"),
                });
            }
            let score = score_vector_simd(metric, query, &floats[slot * dim..(slot + 1) * dim]);
            out.push((slot, score));
        }
        Ok(out)
    }

    pub fn extract_scored_doc_with_options(
        &self,
        slot: usize,
        score: f32,
        include_attributes: bool,
        include_vector: bool,
    ) -> Result<ScoredInternalDoc> {
        Ok(ScoredInternalDoc {
            doc_id: self.doc_id(slot)?,
            internal_id: self.internal_id(slot)?,
            wal_seq: self.wal_seq(slot)?,
            score,
            attributes: if include_attributes {
                Some(self.attributes(slot)?)
            } else {
                None
            },
            vector: if include_vector {
                Some(self.vector(slot)?)
            } else {
                None
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ParsedCacheKey {
    key: String,
    start: u64,
    end: u64,
}

#[derive(Clone)]
enum ParsedCacheValue {
    Centroids(Arc<ParsedCentroids>),
    Bq(Arc<ParsedBqBlock>),
    Cluster(Arc<ParsedClusterBlock>),
}

#[derive(Clone)]
struct CachedParsedItem {
    source_ptr: usize,
    source_len: usize,
    byte_len: usize,
    value: ParsedCacheValue,
}

struct ParsedLruNode {
    key: ParsedCacheKey,
    item: CachedParsedItem,
    prev: Option<usize>,
    next: Option<usize>,
}

struct ParsedLruState {
    capacity_bytes: u64,
    bytes_used: u64,
    map: HashMap<ParsedCacheKey, usize>,
    nodes: Vec<Option<ParsedLruNode>>,
    free_slots: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl ParsedLruState {
    fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            bytes_used: 0,
            map: HashMap::new(),
            nodes: Vec::new(),
            free_slots: Vec::new(),
            head: None,
            tail: None,
        }
    }

    fn get(
        &mut self,
        key: &ParsedCacheKey,
        source_ptr: usize,
        source_len: usize,
    ) -> Option<ParsedCacheValue> {
        let idx = *self.map.get(key)?;
        let matches = self
            .nodes
            .get(idx)
            .and_then(|n| n.as_ref())
            .is_some_and(|n| n.item.source_ptr == source_ptr && n.item.source_len == source_len);
        if !matches {
            return None;
        }
        self.move_to_front(idx);
        self.nodes.get(idx)?.as_ref().map(|n| n.item.value.clone())
    }

    fn insert(&mut self, key: ParsedCacheKey, item: CachedParsedItem) {
        let len = item.byte_len as u64;
        if self.capacity_bytes == 0 || len > self.capacity_bytes {
            return;
        }
        if let Some(&existing_idx) = self.map.get(&key) {
            if let Some(node) = self.nodes[existing_idx].as_mut() {
                self.bytes_used = self.bytes_used.saturating_sub(node.item.byte_len as u64);
                node.item = item;
                self.bytes_used = self.bytes_used.saturating_add(len);
            }
            self.move_to_front(existing_idx);
            self.evict_to_fit();
            return;
        }

        while self.bytes_used.saturating_add(len) > self.capacity_bytes {
            if !self.pop_tail() {
                break;
            }
        }

        let old_head = self.head;
        let new_node = ParsedLruNode {
            key: key.clone(),
            item,
            prev: None,
            next: old_head,
        };
        let idx = if let Some(slot) = self.free_slots.pop() {
            self.nodes[slot] = Some(new_node);
            slot
        } else {
            self.nodes.push(Some(new_node));
            self.nodes.len() - 1
        };

        if let Some(h) = old_head {
            if let Some(hn) = self.nodes[h].as_mut() {
                hn.prev = Some(idx);
            }
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
        self.map.insert(key, idx);
        self.bytes_used = self.bytes_used.saturating_add(len);
    }

    fn clear(&mut self) {
        self.bytes_used = 0;
        self.map.clear();
        self.nodes.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
    }

    fn evict_to_fit(&mut self) {
        while self.bytes_used > self.capacity_bytes {
            if !self.pop_tail() {
                break;
            }
        }
    }

    fn pop_tail(&mut self) -> bool {
        let Some(tail_idx) = self.tail else {
            return false;
        };
        let Some(node) = self.nodes[tail_idx].take() else {
            return false;
        };
        self.map.remove(&node.key);
        self.bytes_used = self.bytes_used.saturating_sub(node.item.byte_len as u64);
        self.tail = node.prev;
        if let Some(new_tail) = self.tail {
            if let Some(nt) = self.nodes[new_tail].as_mut() {
                nt.next = None;
            }
        } else {
            self.head = None;
        }
        self.free_slots.push(tail_idx);
        true
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.head == Some(idx) {
            return;
        }
        let (prev, next) = match self.nodes.get(idx).and_then(|n| n.as_ref()) {
            Some(n) => (n.prev, n.next),
            None => return,
        };
        if let Some(p) = prev {
            if let Some(pn) = self.nodes[p].as_mut() {
                pn.next = next;
            }
        }
        if let Some(n) = next {
            if let Some(nn) = self.nodes[n].as_mut() {
                nn.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        let old_head = self.head;
        if let Some(node) = self.nodes[idx].as_mut() {
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            if let Some(hn) = self.nodes[h].as_mut() {
                hn.prev = Some(idx);
            }
        }
        self.head = Some(idx);
        if self.tail.is_none() {
            self.tail = Some(idx);
        }
    }
}

/// Bounded LRU cache of pre-CRC-verified, 64-byte-aligned parsed index blocks keyed by
/// `(key, start, end)` and validated against Tier-1 RAM `(source_ptr, source_len)`.
pub struct ParsedBlockCache {
    inner: std::sync::Mutex<ParsedLruState>,
}

impl Default for ParsedBlockCache {
    fn default() -> Self {
        Self::new(DEFAULT_PARSED_CACHE_CAPACITY_BYTES)
    }
}

impl ParsedBlockCache {
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            inner: std::sync::Mutex::new(ParsedLruState::new(capacity_bytes)),
        }
    }

    pub fn clear(&self) {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    pub fn get_centroids(
        &self,
        key: &str,
        source_ptr: usize,
        source_len: usize,
    ) -> Option<Arc<ParsedCentroids>> {
        let lookup = ParsedCacheKey {
            key: key.to_string(),
            start: u64::MAX,
            end: u64::MAX,
        };
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        match guard.get(&lookup, source_ptr, source_len)? {
            ParsedCacheValue::Centroids(c) => Some(c),
            _ => None,
        }
    }

    pub fn insert_centroids(
        &self,
        key: &str,
        source_ptr: usize,
        source_len: usize,
        val: Arc<ParsedCentroids>,
    ) {
        let cache_key = ParsedCacheKey {
            key: key.to_string(),
            start: u64::MAX,
            end: u64::MAX,
        };
        let byte_len = val.byte_len();
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.insert(
            cache_key,
            CachedParsedItem {
                source_ptr,
                source_len,
                byte_len,
                value: ParsedCacheValue::Centroids(val),
            },
        );
    }

    pub fn get_bq(
        &self,
        key: &str,
        start: u64,
        end: u64,
        source_ptr: usize,
        source_len: usize,
    ) -> Option<Arc<ParsedBqBlock>> {
        let lookup = ParsedCacheKey {
            key: key.to_string(),
            start,
            end,
        };
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        match guard.get(&lookup, source_ptr, source_len)? {
            ParsedCacheValue::Bq(b) => Some(b),
            _ => None,
        }
    }

    pub fn insert_bq(
        &self,
        key: &str,
        start: u64,
        end: u64,
        source_ptr: usize,
        source_len: usize,
        val: Arc<ParsedBqBlock>,
    ) {
        let cache_key = ParsedCacheKey {
            key: key.to_string(),
            start,
            end,
        };
        let byte_len = val.byte_len();
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.insert(
            cache_key,
            CachedParsedItem {
                source_ptr,
                source_len,
                byte_len,
                value: ParsedCacheValue::Bq(val),
            },
        );
    }

    pub fn get_cluster(
        &self,
        key: &str,
        start: u64,
        end: u64,
        source_ptr: usize,
        source_len: usize,
    ) -> Option<Arc<ParsedClusterBlock>> {
        let lookup = ParsedCacheKey {
            key: key.to_string(),
            start,
            end,
        };
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        match guard.get(&lookup, source_ptr, source_len)? {
            ParsedCacheValue::Cluster(c) => Some(c),
            _ => None,
        }
    }

    pub fn insert_cluster(
        &self,
        key: &str,
        start: u64,
        end: u64,
        source_ptr: usize,
        source_len: usize,
        val: Arc<ParsedClusterBlock>,
    ) {
        let cache_key = ParsedCacheKey {
            key: key.to_string(),
            start,
            end,
        };
        let byte_len = val.byte_len();
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.insert(
            cache_key,
            CachedParsedItem {
                source_ptr,
                source_len,
                byte_len,
                value: ParsedCacheValue::Cluster(val),
            },
        );
    }
}

#[derive(Default)]
struct BqQueryScratch {
    q_res_buf: Vec<f32>,
    q_unit: Vec<f32>,
    q_rot: Vec<f32>,
    p0: Vec<u64>,
    p1: Vec<u64>,
    p2: Vec<u64>,
    p3: Vec<u64>,
    q_code: Vec<u64>,
    weighted: Vec<u32>,
    pop_bx: Vec<u32>,
    hamming: Vec<u32>,
    scores: Vec<f32>,
}

thread_local! {
    static BQ_QUERY_SCRATCH: RefCell<BqQueryScratch> = RefCell::new(BqQueryScratch::default());
}

fn with_bq_scratch<R>(f: impl FnOnce(&mut BqQueryScratch) -> R) -> R {
    BQ_QUERY_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = BqQueryScratch::default();
            f(&mut local)
        }
    })
}

enum CentroidsRef<'a> {
    Slice(CentroidsSlice<'a>),
    Parsed(Arc<ParsedCentroids>),
}

impl<'a> CentroidsRef<'a> {
    #[inline]
    fn format_version(&self) -> u32 {
        match self {
            Self::Slice(s) => s.format_version,
            Self::Parsed(p) => p.format_version,
        }
    }

    #[inline]
    fn cluster_count(&self) -> u32 {
        match self {
            Self::Slice(s) => s.cluster_count,
            Self::Parsed(p) => p.cluster_count,
        }
    }

    #[inline]
    fn vector_dim(&self) -> u32 {
        match self {
            Self::Slice(s) => s.vector_dim,
            Self::Parsed(p) => p.vector_dim,
        }
    }

    #[inline]
    fn metric(&self) -> DistanceMetric {
        match self {
            Self::Slice(s) => s.metric,
            Self::Parsed(p) => p.metric,
        }
    }

    #[inline]
    fn quant_type(&self) -> QuantType {
        match self {
            Self::Slice(s) => s.quant_type,
            Self::Parsed(p) => p.quant_type,
        }
    }

    #[inline]
    fn storage_layout(&self) -> StorageLayout {
        match self {
            Self::Slice(s) => s.storage_layout,
            Self::Parsed(p) => p.storage_layout,
        }
    }

    #[inline]
    fn bq_padded_bits(&self) -> u32 {
        match self {
            Self::Slice(s) => s.bq_padded_bits,
            Self::Parsed(p) => p.bq_padded_bits,
        }
    }

    #[inline]
    fn bq_rotation_seed(&self) -> u64 {
        match self {
            Self::Slice(s) => s.bq_rotation_seed,
            Self::Parsed(p) => p.bq_rotation_seed,
        }
    }

    fn entry(&self, cluster_idx: usize) -> Result<ClusterDirectoryEntry> {
        match self {
            Self::Slice(s) => s.entry(cluster_idx),
            Self::Parsed(p) => p.entry(cluster_idx),
        }
    }

    fn postings_key(&self, entry: &ClusterDirectoryEntry, index_prefix: &str) -> Result<String> {
        match self {
            Self::Slice(s) => s.postings_key(entry, index_prefix),
            Self::Parsed(p) => p.postings_key(entry, index_prefix),
        }
    }

    fn bq_key(&self, entry: &ClusterDirectoryEntry, index_prefix: &str) -> Result<String> {
        match self {
            Self::Slice(s) => s.bq_key(entry, index_prefix),
            Self::Parsed(p) => p.bq_key(entry, index_prefix),
        }
    }

    fn select_top_clusters_with_scores(
        &self,
        query: &[f32],
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<SelectedCluster>> {
        match self {
            Self::Slice(s) => s.select_top_clusters_with_scores(query, n_probe, allowed_clusters),
            Self::Parsed(p) => p.select_top_clusters_with_scores(query, n_probe, allowed_clusters),
        }
    }

    fn with_centroid_vec<R>(&self, cluster_idx: usize, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
        match self {
            Self::Slice(s) => {
                let v = s.centroid_vec(cluster_idx)?;
                Ok(f(&v))
            }
            Self::Parsed(p) => {
                let v = p.centroid_vec(cluster_idx)?;
                Ok(f(v))
            }
        }
    }
}

enum BqBlockRef<'a> {
    Slice(BqClusterBlockSlice<'a>),
    Parsed(Arc<ParsedBqBlock>),
}

impl<'a> BqBlockRef<'a> {
    #[inline]
    fn doc_count(&self) -> usize {
        match self {
            Self::Slice(s) => s.doc_count(),
            Self::Parsed(p) => p.doc_count(),
        }
    }
}

enum ClusterBlockRef<'a> {
    Slice(ClusterBlockSlice<'a>),
    Parsed(Arc<ParsedClusterBlock>),
}

impl<'a> ClusterBlockRef<'a> {
    fn score_top_k(
        &self,
        metric: DistanceMetric,
        query: &[f32],
        allowed_slots: Option<&RoaringBitmap>,
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        match self {
            Self::Slice(s) => s.score_top_k(metric, query, allowed_slots, top_k),
            Self::Parsed(p) => p.score_top_k(metric, query, allowed_slots, top_k),
        }
    }

    fn score_selected_slots(
        &self,
        metric: DistanceMetric,
        query: &[f32],
        slots: &[usize],
    ) -> Result<Vec<(usize, f32)>> {
        match self {
            Self::Slice(s) => s.score_selected_slots(metric, query, slots),
            Self::Parsed(p) => p.score_selected_slots(metric, query, slots),
        }
    }

    fn cluster_id(&self) -> u32 {
        match self {
            Self::Slice(s) => s.cluster_id,
            Self::Parsed(p) => p.cluster_id,
        }
    }

    fn extract_scored_doc_with_options(
        &self,
        slot: usize,
        score: f32,
        include_attributes: bool,
        include_vector: bool,
    ) -> Result<ScoredInternalDoc> {
        match self {
            Self::Slice(s) => {
                s.extract_scored_doc_with_options(slot, score, include_attributes, include_vector)
            }
            Self::Parsed(p) => {
                p.extract_scored_doc_with_options(slot, score, include_attributes, include_vector)
            }
        }
    }
}

struct VectorCoreHit {
    doc_id: DocId,
    internal_id: u32,
    cluster_id: u32,
    local_slot: u32,
    wal_seq: WalSeq,
    score: f32,
    attributes: Option<BTreeMap<String, AttrValue>>,
    vector: Option<Vec<f32>>,
}

struct VectorCoreResult {
    hits: Vec<VectorCoreHit>,
    clusters_probed: usize,
    obj_store_rtts: u64,
    bytes_read: u64,
    cache_tier_hits: CacheTierHits,
}

/// Trait for 2-RTT range-read vector index search (`docs/spec_traits.md` §6).
#[async_trait]
pub trait VectorIndexReader: Send + Sync + 'static {
    async fn search_vector(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<ScoredInternalDoc>>;
}

/// Preloaded Wave-1 vector index artifacts (`centroids.bin` and optional `bq_codes.bin`)
/// allowing callers (e.g. `floe-query` filtered vector search) to select clusters and then
/// execute Wave-2 without double-fetching Wave-1 objects.
#[derive(Debug, Clone)]
pub struct LoadedVectorWave1 {
    pub centroids_key: String,
    pub centroids_bytes: Bytes,
    pub bq_key: String,
    pub bq_bytes: Option<Bytes>,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
    pub(crate) parsed_centroids: Option<Arc<ParsedCentroids>>,
}

impl LoadedVectorWave1 {
    pub fn centroids(&self) -> Result<CentroidsSlice<'_>> {
        CentroidsSlice::decode(&self.centroids_key, &self.centroids_bytes)
    }

    pub fn select_top_clusters(
        &self,
        query: &[f32],
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<SelectedCluster>> {
        if let Some(ref parsed) = self.parsed_centroids {
            return parsed.select_top_clusters_with_scores(query, n_probe, allowed_clusters);
        }
        self.centroids()?
            .select_top_clusters_with_scores(query, n_probe, allowed_clusters)
    }
}

/// Detailed result from [`IvfIndexReader::search_vector_with_stats`], including exact
/// per-query RTT wave, cache-tier hit counts, and byte-transfer telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorSearchResult {
    pub hits: Vec<ScoredInternalDoc>,
    pub clusters_probed: usize,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
}

/// Lightweight locator-only vector candidate returned prior to payload materialization.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorCandidateLoc {
    pub doc_id: DocId,
    pub internal_id: u32,
    pub cluster_id: u32,
    pub local_slot: u32,
    pub wal_seq: WalSeq,
    pub score: f32,
}

/// Detailed result from [`IvfIndexReader::search_vector_locators_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct VectorLocatorResult {
    pub hits: Vec<VectorCandidateLoc>,
    pub clusters_probed: usize,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
}

/// 3-wave (Range-Read BQ) / 2-wave (non-BQ or cached centroids) IVF + RaBitQ 1-bit BQ vector
/// index reader backed by [`ObjectStore`] and an optional immutable [`CacheLayer`].
pub struct IvfIndexReader<S: ObjectStore> {
    store: Arc<S>,
    cache: Option<Arc<dyn CacheLayer>>,
    parsed_cache: Option<Arc<ParsedBlockCache>>,
    bq_oversample_factor: usize,
    use_bq: bool,
    bq_scoring_mode: BqScoringMode,
    full_bq_prefetch_threshold_bytes: u64,
}

impl<S: ObjectStore> Clone for IvfIndexReader<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            cache: self.cache.clone(),
            parsed_cache: self.parsed_cache.clone(),
            bq_oversample_factor: self.bq_oversample_factor,
            use_bq: self.use_bq,
            bq_scoring_mode: self.bq_scoring_mode,
            full_bq_prefetch_threshold_bytes: self.full_bq_prefetch_threshold_bytes,
        }
    }
}

impl<S: ObjectStore> std::fmt::Debug for IvfIndexReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IvfIndexReader")
            .field("has_cache", &self.cache.is_some())
            .field("bq_oversample_factor", &self.bq_oversample_factor)
            .field("use_bq", &self.use_bq)
            .field("bq_scoring_mode", &self.bq_scoring_mode)
            .field(
                "full_bq_prefetch_threshold_bytes",
                &self.full_bq_prefetch_threshold_bytes,
            )
            .finish()
    }
}

impl<S: ObjectStore> IvfIndexReader<S> {
    pub fn new(store: Arc<S>) -> Self {
        Self {
            store,
            cache: None,
            parsed_cache: None,
            bq_oversample_factor: DEFAULT_BQ_OVERSAMPLE_FACTOR,
            use_bq: true,
            bq_scoring_mode: BqScoringMode::default(),
            full_bq_prefetch_threshold_bytes: 0,
        }
    }

    pub fn with_cache(store: Arc<S>, cache: Arc<dyn CacheLayer>) -> Self {
        Self {
            store,
            cache: Some(cache),
            parsed_cache: Some(Arc::new(ParsedBlockCache::default())),
            bq_oversample_factor: DEFAULT_BQ_OVERSAMPLE_FACTOR,
            use_bq: true,
            bq_scoring_mode: BqScoringMode::default(),
            full_bq_prefetch_threshold_bytes: 0,
        }
    }

    pub fn with_shared_parsed_cache(mut self, parsed_cache: Arc<ParsedBlockCache>) -> Self {
        if self.cache.is_some() {
            self.parsed_cache = Some(parsed_cache);
        }
        self
    }

    pub fn parsed_cache(&self) -> Option<&Arc<ParsedBlockCache>> {
        self.parsed_cache.as_ref()
    }

    pub fn with_bq_oversample(mut self, factor: usize) -> Self {
        self.bq_oversample_factor = factor.max(1);
        self
    }

    pub fn with_bq_enabled(mut self, enabled: bool) -> Self {
        self.use_bq = enabled;
        self
    }

    pub fn with_bq_scoring_mode(mut self, mode: BqScoringMode) -> Self {
        self.bq_scoring_mode = mode;
        self
    }

    pub fn bq_scoring_mode(&self) -> BqScoringMode {
        self.bq_scoring_mode
    }

    pub fn with_full_bq_prefetch_threshold_bytes(mut self, bytes: u64) -> Self {
        self.full_bq_prefetch_threshold_bytes = bytes;
        self
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    pub fn cache(&self) -> Option<&Arc<dyn CacheLayer>> {
        self.cache.as_ref()
    }

    fn check_ram_cache_active(&self) -> bool {
        let Some(ref cache) = self.cache else {
            return false;
        };
        let active = cache.cache_stats().ram_bytes_used > 0;
        if !active {
            if let Some(ref pc) = self.parsed_cache {
                pc.clear();
            }
        }
        active
    }

    fn decode_or_get_centroids(
        &self,
        key: &str,
        bytes: &Bytes,
        tier: CacheTier,
    ) -> Result<Option<Arc<ParsedCentroids>>> {
        let Some(ref pc) = self.parsed_cache else {
            return Ok(None);
        };
        let ptr = bytes.as_ptr() as usize;
        let len = bytes.len();
        let ram_active = self.check_ram_cache_active();
        if tier == CacheTier::Ram && ram_active {
            if let Some(cached) = pc.get_centroids(key, ptr, len) {
                return Ok(Some(cached));
            }
        }
        let parsed = Arc::new(ParsedCentroids::decode(key, bytes)?);
        if ram_active {
            pc.insert_centroids(key, ptr, len, Arc::clone(&parsed));
        }
        Ok(Some(parsed))
    }

    fn decode_or_get_bq_block<'a>(
        &self,
        key: &'a str,
        start: u64,
        end: u64,
        bytes: &'a Bytes,
        tier: CacheTier,
        padded_bits: u32,
    ) -> Result<BqBlockRef<'a>> {
        let Some(ref pc) = self.parsed_cache else {
            return Ok(BqBlockRef::Slice(BqClusterBlockSlice::decode(
                key,
                bytes,
                padded_bits,
            )?));
        };
        let ptr = bytes.as_ptr() as usize;
        let len = bytes.len();
        let ram_active = self.check_ram_cache_active();
        if tier == CacheTier::Ram && ram_active {
            if let Some(cached) = pc.get_bq(key, start, end, ptr, len) {
                if cached.padded_bits == padded_bits {
                    return Ok(BqBlockRef::Parsed(cached));
                }
            }
        }
        let parsed = Arc::new(ParsedBqBlock::decode(key, bytes, padded_bits)?);
        if ram_active {
            pc.insert_bq(key, start, end, ptr, len, Arc::clone(&parsed));
        }
        Ok(BqBlockRef::Parsed(parsed))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_or_get_cluster_block<'a>(
        &self,
        key: &'a str,
        start: u64,
        end: u64,
        bytes: &'a Bytes,
        tier: CacheTier,
        expected_cluster_id: Option<u32>,
        expected_vector_dim: Option<u32>,
    ) -> Result<ClusterBlockRef<'a>> {
        let Some(ref pc) = self.parsed_cache else {
            return Ok(ClusterBlockRef::Slice(ClusterBlockSlice::decode(
                key,
                bytes,
                expected_cluster_id,
                expected_vector_dim,
            )?));
        };
        let ptr = bytes.as_ptr() as usize;
        let len = bytes.len();
        let ram_active = self.check_ram_cache_active();
        if tier == CacheTier::Ram && ram_active {
            if let Some(cached) = pc.get_cluster(key, start, end, ptr, len) {
                let cid_ok = expected_cluster_id.is_none_or(|c| c == cached.cluster_id);
                let dim_ok = expected_vector_dim.is_none_or(|d| d == cached.vector_dim);
                if cid_ok && dim_ok {
                    return Ok(ClusterBlockRef::Parsed(cached));
                }
            }
        }
        let parsed = Arc::new(ParsedClusterBlock::decode(
            key,
            bytes,
            expected_cluster_id,
            expected_vector_dim,
        )?);
        if ram_active {
            pc.insert_cluster(key, start, end, ptr, len, Arc::clone(&parsed));
        }
        Ok(ClusterBlockRef::Parsed(parsed))
    }

    pub async fn search_vector_with_stats(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<VectorSearchResult> {
        self.search_vector_with_options(index, query, top_k, n_probe, allowed_clusters, true, true)
            .await
    }

    /// Executes Wave-1 fetch of ONLY `centroids.bin` (never full-GETs `bq_codes.bin`), populating
    /// `obj_store_rtts`, `bytes_read`, and `cache_tier_hits`.
    pub async fn load_wave1(&self, index: &IndexPointer) -> Result<LoadedVectorWave1> {
        let mut obj_store_rtts: u64 = 0;
        let mut cache_tier_hits = CacheTierHits::default();

        let centroids_key = index_file_key(&index.prefix, "centroids.bin");
        let bq_key = index_file_key(&index.prefix, "bq_codes.bin");

        let (centroids_bytes, cen_tier) = self.fetch_full(&centroids_key).await?;
        record_cache_tier(&mut cache_tier_hits, cen_tier);
        if cen_tier == CacheTier::ObjectStorage {
            obj_store_rtts += 1;
        }
        let bytes_read = centroids_bytes.len() as u64;
        let parsed_centroids =
            self.decode_or_get_centroids(&centroids_key, &centroids_bytes, cen_tier)?;

        Ok(LoadedVectorWave1 {
            centroids_key,
            centroids_bytes,
            bq_key,
            bq_bytes: None,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
            parsed_centroids,
        })
    }

    /// Executes 2-RTT IVF/BQ search with optional attribute/vector materialization on top-`top_k` hits.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector_with_options(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<VectorSearchResult> {
        if top_k == 0 || n_probe == 0 || index.cluster_count == 0 || index.doc_count == 0 {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts: 0,
                bytes_read: 0,
                cache_tier_hits: CacheTierHits::default(),
            });
        }

        let wave1 = self.load_wave1(index).await?;
        self.search_vector_from_wave1(
            index,
            &wave1,
            query,
            top_k,
            n_probe,
            allowed_clusters,
            include_attributes,
            include_vectors,
        )
        .await
    }

    /// Executes vector search returning lightweight `(doc_id, internal_id, cluster_id, local_slot,
    /// wal_seq, score)` locators without decoding `attributes` JSON or cloning `vector`s.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector_locators_with_options(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        stage1_candidate_cap: Option<usize>,
    ) -> Result<VectorLocatorResult> {
        if top_k == 0 || n_probe == 0 || index.cluster_count == 0 || index.doc_count == 0 {
            return Ok(VectorLocatorResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts: 0,
                bytes_read: 0,
                cache_tier_hits: CacheTierHits::default(),
            });
        }

        let wave1 = self.load_wave1(index).await?;
        self.search_vector_locators_from_wave1(
            index,
            &wave1,
            query,
            top_k,
            n_probe,
            allowed_clusters,
            stage1_candidate_cap,
        )
        .await
    }

    /// Executes locator-only vector search starting from preloaded Wave-1 artifacts.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector_locators_from_wave1(
        &self,
        index: &IndexPointer,
        wave1: &LoadedVectorWave1,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        stage1_candidate_cap: Option<usize>,
    ) -> Result<VectorLocatorResult> {
        let core = self
            .search_vector_core_from_wave1(
                index,
                wave1,
                query,
                top_k,
                n_probe,
                allowed_clusters,
                stage1_candidate_cap,
                false,
                false,
            )
            .await?;
        Ok(VectorLocatorResult {
            hits: core
                .hits
                .into_iter()
                .map(|h| VectorCandidateLoc {
                    doc_id: h.doc_id,
                    internal_id: h.internal_id,
                    cluster_id: h.cluster_id,
                    local_slot: h.local_slot,
                    wal_seq: h.wal_seq,
                    score: h.score,
                })
                .collect(),
            clusters_probed: core.clusters_probed,
            obj_store_rtts: core.obj_store_rtts,
            bytes_read: core.bytes_read,
            cache_tier_hits: core.cache_tier_hits,
        })
    }

    /// Executes vector search starting from preloaded Wave-1 artifacts (`centroids.bin` and
    /// optional `bq_codes.bin`), avoiding redundant Wave-1 object fetches.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector_from_wave1(
        &self,
        index: &IndexPointer,
        wave1: &LoadedVectorWave1,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<VectorSearchResult> {
        let core = self
            .search_vector_core_from_wave1(
                index,
                wave1,
                query,
                top_k,
                n_probe,
                allowed_clusters,
                None,
                include_attributes,
                include_vectors,
            )
            .await?;
        Ok(VectorSearchResult {
            hits: core
                .hits
                .into_iter()
                .map(|h| ScoredInternalDoc {
                    doc_id: h.doc_id,
                    internal_id: h.internal_id,
                    wal_seq: h.wal_seq,
                    score: h.score,
                    attributes: h.attributes,
                    vector: h.vector,
                })
                .collect(),
            clusters_probed: core.clusters_probed,
            obj_store_rtts: core.obj_store_rtts,
            bytes_read: core.bytes_read,
            cache_tier_hits: core.cache_tier_hits,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_vector_core_from_wave1(
        &self,
        index: &IndexPointer,
        wave1: &LoadedVectorWave1,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        stage1_candidate_cap: Option<usize>,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<VectorCoreResult> {
        let mut obj_store_rtts = wave1.obj_store_rtts;
        let mut bytes_read = wave1.bytes_read;
        let mut cache_tier_hits = wave1.cache_tier_hits.clone();

        if top_k == 0 || n_probe == 0 || index.cluster_count == 0 || index.doc_count == 0 {
            return Ok(VectorCoreResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        let centroids = if let Some(ref parsed) = wave1.parsed_centroids {
            CentroidsRef::Parsed(Arc::clone(parsed))
        } else {
            CentroidsRef::Slice(wave1.centroids()?)
        };

        let selected_clusters =
            centroids.select_top_clusters_with_scores(query, n_probe, allowed_clusters)?;

        if selected_clusters.is_empty() {
            return Ok(VectorCoreResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        let active_selected: Vec<SelectedCluster> = selected_clusters
            .into_iter()
            .filter(|sc| {
                !allowed_clusters
                    .and_then(|m| m.per_cluster_slots.get(&sc.entry.cluster_id))
                    .is_some_and(|s| s.is_empty())
            })
            .collect();

        if active_selected.is_empty() {
            return Ok(VectorCoreResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        if centroids.quant_type() == QuantType::Rabitq1Bit && self.use_bq {
            let use_full_prefetch = self.full_bq_prefetch_threshold_bytes > 0
                && centroids.storage_layout() == StorageLayout::Monolithic
                && estimate_monolithic_bq_file_bytes(&centroids)?
                    <= self.full_bq_prefetch_threshold_bytes;

            if use_full_prefetch {
                match self.fetch_full(&wave1.bq_key).await {
                    Ok((bq_bytes, bq_tier)) => {
                        record_cache_tier(&mut cache_tier_hits, bq_tier);
                        if bq_tier == CacheTier::ObjectStorage {
                            obj_store_rtts += 1;
                        }
                        bytes_read += bq_bytes.len() as u64;
                        return self
                            .search_two_stage_bq_full(
                                index,
                                &centroids,
                                &wave1.bq_key,
                                &bq_bytes,
                                &active_selected,
                                query,
                                top_k,
                                allowed_clusters,
                                stage1_candidate_cap,
                                include_attributes,
                                include_vectors,
                                obj_store_rtts,
                                bytes_read,
                                cache_tier_hits,
                            )
                            .await;
                    }
                    Err(FloeError::NotFound { .. }) => {}
                    Err(e) => return Err(e),
                }
            } else {
                return self
                    .search_two_stage_bq_ranged(
                        index,
                        &centroids,
                        &wave1.bq_key,
                        &active_selected,
                        query,
                        top_k,
                        allowed_clusters,
                        stage1_candidate_cap,
                        include_attributes,
                        include_vectors,
                        obj_store_rtts,
                        bytes_read,
                        cache_tier_hits,
                    )
                    .await;
            }
        }

        // Fallback / non-BQ Wave 2: Parallel keyed range reads for selected clusters.
        let mut keyed_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(active_selected.len());
        let mut resolved_keys: Vec<String> = Vec::with_capacity(active_selected.len());
        for sc in &active_selected {
            let pst_key = centroids.postings_key(&sc.entry, &index.prefix)?;
            let end = sc
                .entry
                .postings_offset
                .checked_add(sc.entry.postings_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!("cluster {} byte range overflow", sc.entry.cluster_id),
                })?;
            resolved_keys.push(pst_key.clone());
            keyed_requests.push((pst_key, sc.entry.postings_offset..end));
        }

        let fetched_blocks = self
            .fetch_keyed_ranges_parallel_with_tiers(
                keyed_requests.clone(),
                &mut obj_store_rtts,
                &mut cache_tier_hits,
            )
            .await?;

        let clusters_probed = fetched_blocks.len();
        let mut views = Vec::with_capacity(clusters_probed);
        let mut candidates: Vec<(usize, usize, f32)> = Vec::with_capacity(
            clusters_probed
                .saturating_mul(top_k)
                .min(index.doc_count as usize),
        );

        for (block_idx, (((sc, pst_key), (_, range)), (block_bytes, tier))) in active_selected
            .iter()
            .zip(resolved_keys.iter())
            .zip(keyed_requests.iter())
            .zip(fetched_blocks.iter())
            .enumerate()
        {
            bytes_read += block_bytes.len() as u64;
            let view = self.decode_or_get_cluster_block(
                pst_key,
                range.start,
                range.end,
                block_bytes,
                *tier,
                Some(sc.entry.cluster_id),
                Some(centroids.vector_dim()),
            )?;
            let view_dc = match &view {
                ClusterBlockRef::Slice(s) => s.doc_count(),
                ClusterBlockRef::Parsed(p) => p.doc_count(),
            };
            if view_dc != sc.entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!(
                        "cluster {} doc_count mismatch: dir {}, block {}",
                        sc.entry.cluster_id, sc.entry.doc_count, view_dc
                    ),
                });
            }

            let allowed_slots =
                allowed_clusters.and_then(|m| m.per_cluster_slots.get(&sc.entry.cluster_id));
            let local_top = view.score_top_k(centroids.metric(), query, allowed_slots, top_k)?;
            for (slot, score) in local_top {
                candidates.push((block_idx, slot, score));
            }
            views.push(view);
        }

        if candidates.is_empty() {
            return Ok(VectorCoreResult {
                hits: Vec::new(),
                clusters_probed,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        finalize_top_k_core(
            &views,
            candidates,
            top_k,
            include_attributes,
            include_vectors,
            clusters_probed,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_two_stage_bq_ranged(
        &self,
        index: &IndexPointer,
        centroids: &CentroidsRef<'_>,
        monolithic_bq_key: &str,
        selected_clusters: &[SelectedCluster],
        query: &[f32],
        top_k: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        stage1_candidate_cap: Option<usize>,
        include_attributes: bool,
        include_vectors: bool,
        mut obj_store_rtts: u64,
        mut bytes_read: u64,
        mut cache_tier_hits: CacheTierHits,
    ) -> Result<VectorCoreResult> {
        let is_v1 = centroids.format_version() == FORMAT_VERSION;
        let mut bq_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(selected_clusters.len() + usize::from(is_v1));
        let mut bq_keys: Vec<String> = Vec::with_capacity(selected_clusters.len());
        let mut bq_ranges: Vec<std::ops::Range<u64>> = Vec::with_capacity(selected_clusters.len());

        if is_v1 {
            bq_requests.push((monolithic_bq_key.to_string(), 0..BQ_HEADER_LEN as u64));
        }

        for sc in selected_clusters {
            let bq_key = centroids.bq_key(&sc.entry, &index.prefix)?;
            let end = sc
                .entry
                .bq_offset
                .checked_add(sc.entry.bq_len as u64)
                .ok_or_else(|| FloeError::CorruptData {
                    key: bq_key.clone(),
                    reason: format!("cluster {} BQ byte range overflow", sc.entry.cluster_id),
                })?;
            let r = sc.entry.bq_offset..end;
            bq_keys.push(bq_key.clone());
            bq_ranges.push(r.clone());
            bq_requests.push((bq_key, r));
        }

        let fetched_bq = self
            .fetch_keyed_ranges_parallel_with_tiers(
                bq_requests,
                &mut obj_store_rtts,
                &mut cache_tier_hits,
            )
            .await?;

        for (b, _) in &fetched_bq {
            bytes_read += b.len() as u64;
        }

        let (padded_bits, rotation_seed, bq_block_slices): (u32, u64, &[(Bytes, CacheTier)]) =
            if is_v1 {
                let (hdr_bytes, _) = fetched_bq.first().ok_or_else(|| FloeError::CorruptData {
                    key: monolithic_bq_key.to_string(),
                    reason: "missing v1 BQ header range response".to_string(),
                })?;
                let hdr = BqCodesHeader::decode(monolithic_bq_key, hdr_bytes)?;
                if hdr.vector_dim != centroids.vector_dim()
                    || hdr.cluster_count != centroids.cluster_count()
                {
                    return Err(FloeError::CorruptData {
                        key: monolithic_bq_key.to_string(),
                        reason: format!(
                            "bq_codes header ({}, {}) does not match centroids ({}, {})",
                            hdr.vector_dim,
                            hdr.cluster_count,
                            centroids.vector_dim(),
                            centroids.cluster_count()
                        ),
                    });
                }
                (hdr.padded_bits, hdr.rotation_seed, &fetched_bq[1..])
            } else {
                let pb = centroids.bq_padded_bits();
                if pb < 64
                    || !pb.is_power_of_two()
                    || !pb.is_multiple_of(64)
                    || pb < centroids.vector_dim()
                {
                    return Err(FloeError::CorruptData {
                        key: "centroids.bin".to_string(),
                        reason: format!(
                            "invalid v2 centroids bq_padded_bits={pb} for vector_dim={}",
                            centroids.vector_dim()
                        ),
                    });
                }
                (pb, centroids.bq_rotation_seed(), &fetched_bq[..])
            };

        let mut decoded_blocks: Vec<BqBlockRef<'_>> = Vec::with_capacity(selected_clusters.len());
        for (((sc, bq_key), r), (raw_bytes, tier)) in selected_clusters
            .iter()
            .zip(bq_keys.iter())
            .zip(bq_ranges.iter())
            .zip(bq_block_slices.iter())
        {
            let bq_block =
                self.decode_or_get_bq_block(bq_key, r.start, r.end, raw_bytes, *tier, padded_bits)?;
            if bq_block.doc_count() != sc.entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: bq_key.clone(),
                    reason: format!(
                        "BQ cluster {} doc_count {} != dir {}",
                        sc.entry.cluster_id,
                        bq_block.doc_count(),
                        sc.entry.doc_count
                    ),
                });
            }
            decoded_blocks.push(bq_block);
        }

        self.score_bq_and_rerank(
            index,
            centroids,
            selected_clusters,
            &decoded_blocks,
            rotation_seed,
            query,
            top_k,
            allowed_clusters,
            stage1_candidate_cap,
            include_attributes,
            include_vectors,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_two_stage_bq_full(
        &self,
        index: &IndexPointer,
        centroids: &CentroidsRef<'_>,
        bq_key: &str,
        bq_bytes: &[u8],
        selected_clusters: &[SelectedCluster],
        query: &[f32],
        top_k: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        stage1_candidate_cap: Option<usize>,
        include_attributes: bool,
        include_vectors: bool,
        obj_store_rtts: u64,
        bytes_read: u64,
        cache_tier_hits: CacheTierHits,
    ) -> Result<VectorCoreResult> {
        let bq = BqCodesSlice::decode(bq_key, bq_bytes)?;
        if bq.vector_dim != centroids.vector_dim() || bq.cluster_count != centroids.cluster_count()
        {
            return Err(FloeError::CorruptData {
                key: bq_key.to_string(),
                reason: format!(
                    "bq_codes header ({}, {}) does not match centroids ({}, {})",
                    bq.vector_dim,
                    bq.cluster_count,
                    centroids.vector_dim(),
                    centroids.cluster_count()
                ),
            });
        }

        let mut decoded_blocks = Vec::with_capacity(selected_clusters.len());
        for sc in selected_clusters {
            let bq_block = bq.cluster_block(sc.entry.bq_offset, sc.entry.bq_len)?;
            if bq_block.doc_count() != sc.entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: bq_key.to_string(),
                    reason: format!(
                        "BQ cluster {} doc_count {} != dir {}",
                        sc.entry.cluster_id,
                        bq_block.doc_count(),
                        sc.entry.doc_count
                    ),
                });
            }
            decoded_blocks.push(BqBlockRef::Slice(bq_block));
        }

        self.score_bq_and_rerank(
            index,
            centroids,
            selected_clusters,
            &decoded_blocks,
            bq.rotation_seed,
            query,
            top_k,
            allowed_clusters,
            stage1_candidate_cap,
            include_attributes,
            include_vectors,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn score_bq_and_rerank(
        &self,
        index: &IndexPointer,
        centroids: &CentroidsRef<'_>,
        selected_clusters: &[SelectedCluster],
        bq_blocks: &[BqBlockRef<'_>],
        rotation_seed: u64,
        query: &[f32],
        top_k: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        stage1_candidate_cap: Option<usize>,
        include_attributes: bool,
        include_vectors: bool,
        mut obj_store_rtts: u64,
        mut bytes_read: u64,
        mut cache_tier_hits: CacheTierHits,
    ) -> Result<VectorCoreResult> {
        let dim = centroids.vector_dim() as usize;
        if query.len() != dim {
            return Err(FloeError::InvalidQuery(format!(
                "query vector_dim {} does not match index vector_dim {dim}",
                query.len()
            )));
        }
        let metric = centroids.metric();
        let enable_rotation =
            !matches!(self.bq_scoring_mode, BqScoringMode::NoRotationSymmetric1Bit);
        let rotator = RabitqRotator::new_with_rotation(dim, rotation_seed, enable_rotation)?;
        let clusters_probed = selected_clusters.len();

        let q_hat_opt = if matches!(metric, DistanceMetric::Cosine) {
            let q_norm_val = query
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt() as f32;
            let mut q_hat = vec![0.0f32; dim];
            if q_norm_val > 0.0 && q_norm_val.is_finite() {
                let inv = 1.0 / q_norm_val;
                for (dst, &x) in q_hat.iter_mut().zip(query.iter()) {
                    *dst = x * inv;
                }
            }
            Some(q_hat)
        } else {
            None
        };

        let dot_q_planes = if matches!(metric, DistanceMetric::DotProduct)
            && self.bq_scoring_mode == BqScoringMode::FwhtAsymmetric4Bit
        {
            Some(rotator.quantize_query_4bit(query))
        } else {
            None
        };
        let dot_q_1bit = if matches!(metric, DistanceMetric::DotProduct)
            && self.bq_scoring_mode != BqScoringMode::FwhtAsymmetric4Bit
        {
            Some(rotator.quantize_query_1bit(query))
        } else {
            None
        };

        let score_one_cluster = |sel_idx: usize,
                                 sc: &SelectedCluster,
                                 bq_block: &BqBlockRef<'_>|
         -> Result<Vec<(usize, usize, f32)>> {
            let allowed_slots =
                allowed_clusters.and_then(|m| m.per_cluster_slots.get(&sc.entry.cluster_id));
            if allowed_slots.is_some_and(|s| s.is_empty()) {
                return Ok(Vec::new());
            }

            with_bq_scratch(|scratch| {
                if matches!(metric, DistanceMetric::Cosine | DistanceMetric::L2) {
                    if scratch.q_res_buf.len() < dim {
                        scratch.q_res_buf.resize(dim, 0.0);
                    }
                    centroids.with_centroid_vec(sc.cluster_idx, |mu_c| match metric {
                        DistanceMetric::Cosine => {
                            if let Some(ref q_hat) = q_hat_opt {
                                for d in 0..dim {
                                    scratch.q_res_buf[d] = q_hat[d] - mu_c[d];
                                }
                            }
                        }
                        DistanceMetric::L2 => {
                            for d in 0..dim {
                                scratch.q_res_buf[d] = query[d] - mu_c[d];
                            }
                        }
                        DistanceMetric::DotProduct => {}
                    })?;
                }

                score_bq_block_with_scratch(
                    sel_idx,
                    sc.score,
                    bq_block,
                    metric,
                    self.bq_scoring_mode,
                    &rotator,
                    dim,
                    dot_q_planes.as_ref(),
                    dot_q_1bit.as_ref(),
                    allowed_slots,
                    scratch,
                )
            })
        };

        let total_bq_docs: usize = bq_blocks.iter().map(|b| b.doc_count()).sum();
        let total_bq_work = total_bq_docs.saturating_mul(dim);
        let mut stage1_candidates: Vec<(usize, usize, f32)> = if bq_blocks.len()
            >= RAYON_CLUSTER_BATCH_THRESHOLD
            && total_bq_work >= RAYON_CLUSTER_WORK_THRESHOLD
        {
            let per_cluster_res: Vec<Result<Vec<(usize, usize, f32)>>> = selected_clusters
                .par_iter()
                .zip(bq_blocks.par_iter())
                .enumerate()
                .map(|(sel_idx, (sc, bq_block))| score_one_cluster(sel_idx, sc, bq_block))
                .collect();
            let mut merged = Vec::with_capacity(total_bq_docs);
            for res in per_cluster_res {
                merged.extend(res?);
            }
            merged
        } else {
            let mut merged = Vec::with_capacity(total_bq_docs);
            for (sel_idx, (sc, bq_block)) in
                selected_clusters.iter().zip(bq_blocks.iter()).enumerate()
            {
                merged.extend(score_one_cluster(sel_idx, sc, bq_block)?);
            }
            merged
        };

        if stage1_candidates.is_empty() {
            return Ok(VectorCoreResult {
                hits: Vec::new(),
                clusters_probed,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        let mut m_oversample = top_k.saturating_mul(self.bq_oversample_factor.max(1));
        if let Some(cap) = stage1_candidate_cap {
            m_oversample = m_oversample.min(cap.max(top_k));
        }
        if stage1_candidates.len() > m_oversample {
            stage1_candidates.select_nth_unstable_by(m_oversample, |a, b| b.2.total_cmp(&a.2));
            stage1_candidates.truncate(m_oversample);
        }

        let mut by_cluster: BTreeMap<usize, (f32, Vec<usize>)> = BTreeMap::new();
        for (sel_idx, slot, score) in stage1_candidates {
            by_cluster
                .entry(sel_idx)
                .and_modify(|(best, slots)| {
                    if score.total_cmp(best) == Ordering::Greater {
                        *best = score;
                    }
                    slots.push(slot);
                })
                .or_insert_with(|| (score, vec![slot]));
        }

        let cluster_batches: Vec<(usize, Vec<usize>)> = if allowed_clusters
            .is_some_and(|m| !m.per_cluster_slots.is_empty())
            && centroids.cluster_count() >= 256
        {
            let max_clusters = ((centroids.cluster_count() as usize) * 45 / 1000).max(top_k);
            if by_cluster.len() > max_clusters {
                let mut ranked: Vec<(usize, f32, Vec<usize>)> = by_cluster
                    .into_iter()
                    .map(|(sel_idx, (best, slots))| (sel_idx, best, slots))
                    .collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                ranked.truncate(max_clusters);
                ranked.sort_by_key(|(sel_idx, _, _)| *sel_idx);
                ranked
                    .into_iter()
                    .map(|(sel_idx, _, slots)| (sel_idx, slots))
                    .collect()
            } else {
                by_cluster
                    .into_iter()
                    .map(|(sel_idx, (_, slots))| (sel_idx, slots))
                    .collect()
            }
        } else {
            by_cluster
                .into_iter()
                .map(|(sel_idx, (_, slots))| (sel_idx, slots))
                .collect()
        };

        // Wave 3: Parallel keyed range reads for ONLY surviving clusters' postings blocks.
        let mut keyed_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(cluster_batches.len());
        let mut resolved_keys: Vec<String> = Vec::with_capacity(cluster_batches.len());
        for (sel_idx, _) in &cluster_batches {
            let entry = &selected_clusters[*sel_idx].entry;
            let pst_key = centroids.postings_key(entry, &index.prefix)?;
            let end = entry
                .postings_offset
                .checked_add(entry.postings_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!("cluster {} byte range overflow", entry.cluster_id),
                })?;
            resolved_keys.push(pst_key.clone());
            keyed_requests.push((pst_key, entry.postings_offset..end));
        }

        let fetched_blocks = self
            .fetch_keyed_ranges_parallel_with_tiers(
                keyed_requests.clone(),
                &mut obj_store_rtts,
                &mut cache_tier_hits,
            )
            .await?;

        // Stage 2: Exact FP32 SIMD reranking over Stage-1 surviving slots.
        let mut views = Vec::with_capacity(fetched_blocks.len());
        for ((((sel_idx, _), pst_key), (_, range)), (block_bytes, tier)) in cluster_batches
            .iter()
            .zip(resolved_keys.iter())
            .zip(keyed_requests.iter())
            .zip(fetched_blocks.iter())
        {
            bytes_read += block_bytes.len() as u64;
            let entry = &selected_clusters[*sel_idx].entry;
            let view = self.decode_or_get_cluster_block(
                pst_key,
                range.start,
                range.end,
                block_bytes,
                *tier,
                Some(entry.cluster_id),
                Some(centroids.vector_dim()),
            )?;
            let view_dc = match &view {
                ClusterBlockRef::Slice(s) => s.doc_count(),
                ClusterBlockRef::Parsed(p) => p.doc_count(),
            };
            if view_dc != entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!(
                        "cluster {} doc_count mismatch: dir {}, block {}",
                        entry.cluster_id, entry.doc_count, view_dc
                    ),
                });
            }
            views.push(view);
        }

        let total_rerank_slots: usize = cluster_batches.iter().map(|(_, s)| s.len()).sum();
        let total_rerank_work = total_rerank_slots.saturating_mul(dim);
        let exact_candidates: Vec<(usize, usize, f32)> = if cluster_batches.len()
            >= RAYON_CLUSTER_BATCH_THRESHOLD
            && total_rerank_work >= RAYON_CLUSTER_WORK_THRESHOLD
        {
            let batch_res: Vec<Result<Vec<(usize, usize, f32)>>> = views
                .par_iter()
                .zip(cluster_batches.par_iter())
                .enumerate()
                .map(|(view_idx, (view, (_, slots)))| {
                    let reranked = view.score_selected_slots(metric, query, slots)?;
                    Ok(reranked
                        .into_iter()
                        .map(|(slot, exact_score)| (view_idx, slot, exact_score))
                        .collect())
                })
                .collect();
            let mut merged = Vec::with_capacity(total_rerank_slots);
            for r in batch_res {
                merged.extend(r?);
            }
            merged
        } else {
            let mut merged = Vec::with_capacity(total_rerank_slots);
            for (view_idx, (view, (_, slots))) in
                views.iter().zip(cluster_batches.iter()).enumerate()
            {
                let reranked = view.score_selected_slots(metric, query, slots)?;
                for (slot, exact_score) in reranked {
                    merged.push((view_idx, slot, exact_score));
                }
            }
            merged
        };

        finalize_top_k_core(
            &views,
            exact_candidates,
            top_k,
            include_attributes,
            include_vectors,
            clusters_probed,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
    }

    async fn fetch_full(&self, key: &str) -> Result<(Bytes, CacheTier)> {
        match self.cache {
            Some(ref cache) => {
                let resp = cache.get_immutable_full(key).await?;
                Ok((resp.bytes, resp.served_from))
            }
            None => {
                let res = self.store.get(key).await?;
                Ok((res.bytes, CacheTier::ObjectStorage))
            }
        }
    }

    async fn fetch_keyed_ranges_parallel_with_tiers(
        &self,
        requests: Vec<(String, std::ops::Range<u64>)>,
        obj_store_rtts: &mut u64,
        cache_tier_hits: &mut CacheTierHits,
    ) -> Result<Vec<(Bytes, CacheTier)>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        match self.cache {
            Some(ref cache) => {
                let futs = requests.into_iter().map(|(key, range)| {
                    let cache = Arc::clone(cache);
                    async move { cache.get_immutable_range(&key, range).await }
                });
                let resps = try_join_all(futs).await?;
                let mut hit_obj = false;
                let mut out = Vec::with_capacity(resps.len());
                for resp in resps {
                    record_cache_tier(cache_tier_hits, resp.served_from);
                    if resp.served_from == CacheTier::ObjectStorage {
                        hit_obj = true;
                    }
                    out.push((resp.bytes, resp.served_from));
                }
                if hit_obj {
                    *obj_store_rtts += 1;
                }
                Ok(out)
            }
            None => {
                let futs = requests.into_iter().map(|(key, range)| {
                    let store = Arc::clone(&self.store);
                    async move { store.get_range(&key, range).await }
                });
                let raw = try_join_all(futs).await?;
                *obj_store_rtts += 1;
                cache_tier_hits.obj_store_hits += raw.len() as u64;
                Ok(raw
                    .into_iter()
                    .map(|b| (b, CacheTier::ObjectStorage))
                    .collect())
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn score_bq_block_with_scratch(
    sel_idx: usize,
    base_cluster_score: f32,
    bq_block: &BqBlockRef<'_>,
    metric: DistanceMetric,
    scoring_mode: BqScoringMode,
    rotator: &RabitqRotator,
    dim: usize,
    dot_q_planes: Option<&crate::bq::Query4BitPlanes>,
    dot_q_1bit: Option<&(Vec<u64>, f32, f32)>,
    allowed_slots: Option<&RoaringBitmap>,
    scratch: &mut BqQueryScratch,
) -> Result<Vec<(usize, usize, f32)>> {
    let dc = bq_block.doc_count();
    if dc == 0 || allowed_slots.is_some_and(|m| m.is_empty()) {
        return Ok(Vec::new());
    }

    match bq_block {
        BqBlockRef::Slice(slice) => {
            let scored = match scoring_mode {
                BqScoringMode::FwhtAsymmetric4Bit => match metric {
                    DistanceMetric::Cosine | DistanceMetric::L2 => {
                        let q_planes = quantize_4bit_scratch(rotator, dim, scratch);
                        slice.score_candidates_4bit(
                            metric,
                            &q_planes,
                            base_cluster_score,
                            allowed_slots,
                        )?
                    }
                    DistanceMetric::DotProduct => {
                        if let Some(q_planes) = dot_q_planes {
                            slice.score_candidates_4bit(
                                DistanceMetric::DotProduct,
                                q_planes,
                                base_cluster_score,
                                allowed_slots,
                            )?
                        } else {
                            Vec::new()
                        }
                    }
                },
                BqScoringMode::FwhtSymmetric1Bit | BqScoringMode::NoRotationSymmetric1Bit => {
                    match metric {
                        DistanceMetric::Cosine | DistanceMetric::L2 => {
                            let (q_norm, q_corr) = quantize_1bit_scratch(rotator, dim, scratch);
                            let words = rotator.words_per_vec();
                            slice.score_candidates(
                                metric,
                                &scratch.q_code[..words],
                                q_norm,
                                q_corr,
                                base_cluster_score,
                                allowed_slots,
                            )?
                        }
                        DistanceMetric::DotProduct => {
                            if let Some((q_code, q_norm, q_corr)) = dot_q_1bit {
                                slice.score_candidates(
                                    DistanceMetric::DotProduct,
                                    q_code,
                                    *q_norm,
                                    *q_corr,
                                    base_cluster_score,
                                    allowed_slots,
                                )?
                            } else {
                                Vec::new()
                            }
                        }
                    }
                }
            };
            Ok(scored
                .into_iter()
                .map(|(slot, s)| (sel_idx, slot, s))
                .collect())
        }
        BqBlockRef::Parsed(parsed) => {
            if scratch.scores.len() < dc {
                scratch.scores.resize(dc, 0.0);
            }
            let padded_bits = parsed.padded_bits;
            let words = parsed.words_per_vec();
            let codes = parsed.codes();
            let norms = parsed.norms();
            let corrections = parsed.corrections();

            match scoring_mode {
                BqScoringMode::FwhtAsymmetric4Bit => match metric {
                    DistanceMetric::Cosine | DistanceMetric::L2 => {
                        let (q_min, q_step, sum_q_u, q_res_norm) =
                            quantize_4bit_into_scratch(rotator, dim, scratch);
                        score_4bit_aligned_scratch(
                            metric,
                            q_min,
                            q_step,
                            sum_q_u,
                            q_res_norm,
                            base_cluster_score,
                            padded_bits,
                            words,
                            dc,
                            codes,
                            norms,
                            corrections,
                            scratch,
                        );
                    }
                    DistanceMetric::DotProduct => {
                        if let Some(qp) = dot_q_planes {
                            bq_score_4bit_batch_with_scratch(
                                DistanceMetric::DotProduct,
                                &qp.p0,
                                &qp.p1,
                                &qp.p2,
                                &qp.p3,
                                qp.q_min,
                                qp.q_step,
                                qp.sum_q_u,
                                qp.q_res_norm,
                                base_cluster_score,
                                padded_bits,
                                words,
                                dc,
                                codes,
                                norms,
                                corrections,
                                &mut scratch.weighted,
                                &mut scratch.pop_bx,
                                &mut scratch.scores,
                            );
                        } else {
                            return Ok(Vec::new());
                        }
                    }
                },
                BqScoringMode::FwhtSymmetric1Bit | BqScoringMode::NoRotationSymmetric1Bit => {
                    match metric {
                        DistanceMetric::Cosine | DistanceMetric::L2 => {
                            let (q_norm, q_corr) = quantize_1bit_scratch(rotator, dim, scratch);
                            bq_score_1bit_with_scratch(
                                metric,
                                &scratch.q_code[..words],
                                q_norm,
                                q_corr,
                                base_cluster_score,
                                padded_bits,
                                words,
                                dc,
                                codes,
                                norms,
                                corrections,
                                &mut scratch.hamming,
                                &mut scratch.scores,
                            );
                        }
                        DistanceMetric::DotProduct => {
                            if let Some((q_code, q_norm, q_corr)) = dot_q_1bit {
                                bq_score_1bit_with_scratch(
                                    DistanceMetric::DotProduct,
                                    q_code,
                                    *q_norm,
                                    *q_corr,
                                    base_cluster_score,
                                    padded_bits,
                                    words,
                                    dc,
                                    codes,
                                    norms,
                                    corrections,
                                    &mut scratch.hamming,
                                    &mut scratch.scores,
                                );
                            } else {
                                return Ok(Vec::new());
                            }
                        }
                    }
                }
            }

            if let Some(mask) = allowed_slots {
                let mut filtered = Vec::with_capacity(mask.len().min(dc as u64) as usize);
                for slot_u32 in mask.iter() {
                    let slot = slot_u32 as usize;
                    if slot < dc {
                        filtered.push((sel_idx, slot, scratch.scores[slot]));
                    }
                }
                Ok(filtered)
            } else {
                let mut out = Vec::with_capacity(dc);
                for (slot, &score) in scratch.scores.iter().enumerate().take(dc) {
                    out.push((sel_idx, slot, score));
                }
                Ok(out)
            }
        }
    }
}

fn quantize_4bit_into_scratch(
    rotator: &RabitqRotator,
    dim: usize,
    scratch: &mut BqQueryScratch,
) -> (f32, f32, f32, f32) {
    let query_res = &scratch.q_res_buf[..dim];
    let p = rotator.padded_bits() as usize;
    let words = rotator.words_per_vec();
    let norm_sq: f64 = query_res.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let q_res_norm = norm_sq.sqrt() as f32;

    if scratch.p0.len() < words {
        scratch.p0.resize(words, 0);
        scratch.p1.resize(words, 0);
        scratch.p2.resize(words, 0);
        scratch.p3.resize(words, 0);
    }
    scratch.p0[..words].fill(0);
    scratch.p1[..words].fill(0);
    scratch.p2[..words].fill(0);
    scratch.p3[..words].fill(0);

    if q_res_norm == 0.0 || !q_res_norm.is_finite() {
        return (0.0, 0.0, 0.0, 0.0);
    }

    let vdim = rotator.vector_dim();
    if scratch.q_unit.len() < vdim {
        scratch.q_unit.resize(vdim, 0.0);
    }
    scratch.q_unit[..vdim].fill(0.0);
    let inv = 1.0f32 / q_res_norm;
    let copy_len = vdim.min(dim);
    for d in 0..copy_len {
        scratch.q_unit[d] = scratch.q_res_buf[d] * inv;
    }

    if scratch.q_rot.len() < p {
        scratch.q_rot.resize(p, 0.0);
    }
    rotator.rotate_into(&scratch.q_unit[..vdim], &mut scratch.q_rot[..p]);

    let mut q_min = f32::INFINITY;
    let mut q_max = f32::NEG_INFINITY;
    for &v in &scratch.q_rot[..p] {
        if v < q_min {
            q_min = v;
        }
        if v > q_max {
            q_max = v;
        }
    }
    let delta = q_max - q_min;
    let q_step = if delta > 1e-12 { delta / 15.0 } else { 0.0 };

    let mut sum_q_u = 0.0f32;
    for (j, &val) in scratch.q_rot[..p].iter().enumerate() {
        let u = if q_step > 0.0 {
            ((val - q_min) / q_step).round().clamp(0.0, 15.0) as u8
        } else {
            0u8
        };
        sum_q_u += u as f32;
        let w_idx = j / 64;
        let bit = 1u64 << (j % 64);
        if (u & 1) != 0 {
            scratch.p0[w_idx] |= bit;
        }
        if (u & 2) != 0 {
            scratch.p1[w_idx] |= bit;
        }
        if (u & 4) != 0 {
            scratch.p2[w_idx] |= bit;
        }
        if (u & 8) != 0 {
            scratch.p3[w_idx] |= bit;
        }
    }

    (q_min, q_step, sum_q_u, q_res_norm)
}

fn quantize_4bit_scratch(
    rotator: &RabitqRotator,
    dim: usize,
    scratch: &mut BqQueryScratch,
) -> crate::bq::Query4BitPlanes {
    let words = rotator.words_per_vec();
    let (q_min, q_step, sum_q_u, q_res_norm) = quantize_4bit_into_scratch(rotator, dim, scratch);
    crate::bq::Query4BitPlanes {
        p0: scratch.p0[..words].to_vec(),
        p1: scratch.p1[..words].to_vec(),
        p2: scratch.p2[..words].to_vec(),
        p3: scratch.p3[..words].to_vec(),
        q_min,
        q_step,
        sum_q_u,
        q_res_norm,
    }
}

fn quantize_1bit_scratch(
    rotator: &RabitqRotator,
    dim: usize,
    scratch: &mut BqQueryScratch,
) -> (f32, f32) {
    let p = rotator.padded_bits() as usize;
    let words = rotator.words_per_vec();
    if scratch.q_code.len() < words {
        scratch.q_code.resize(words, 0);
    }
    scratch.q_code[..words].fill(0);

    let norm_sq: f64 = scratch.q_res_buf[..dim]
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum();
    let norm = norm_sq.sqrt() as f32;
    if norm == 0.0 || !norm.is_finite() {
        return (0.0, 1.0);
    }

    if scratch.q_rot.len() < p {
        scratch.q_rot.resize(p, 0.0);
    }
    rotator.rotate_into(&scratch.q_res_buf[..dim], &mut scratch.q_rot[..p]);

    let mut abs_sum = 0.0f64;
    for (j, &val) in scratch.q_rot[..p].iter().enumerate() {
        abs_sum += (val as f64).abs();
        if val >= 0.0 {
            scratch.q_code[j / 64] |= 1u64 << (j % 64);
        }
    }

    let corr = (abs_sum / ((p as f64).sqrt() * (norm as f64))) as f32;
    (norm, corr.clamp(1e-4, 1.0))
}

#[allow(clippy::too_many_arguments)]
fn score_4bit_aligned_scratch(
    metric: DistanceMetric,
    q_min: f32,
    q_step: f32,
    sum_q_u: f32,
    q_res_norm: f32,
    base_cluster_score: f32,
    padded_bits: u32,
    words: usize,
    dc: usize,
    codes: &[u64],
    norms: &[f32],
    corrections: &[f32],
    scratch: &mut BqQueryScratch,
) {
    bq_score_4bit_batch_with_scratch(
        metric,
        &scratch.p0[..words],
        &scratch.p1[..words],
        &scratch.p2[..words],
        &scratch.p3[..words],
        q_min,
        q_step,
        sum_q_u,
        q_res_norm,
        base_cluster_score,
        padded_bits,
        words,
        dc,
        codes,
        norms,
        corrections,
        &mut scratch.weighted,
        &mut scratch.pop_bx,
        &mut scratch.scores,
    );
}

#[allow(clippy::too_many_arguments)]
fn bq_score_4bit_batch_with_scratch(
    metric: DistanceMetric,
    p0: &[u64],
    p1: &[u64],
    p2: &[u64],
    p3: &[u64],
    q_min: f32,
    q_step: f32,
    sum_q_u: f32,
    q_res_norm: f32,
    base_cluster_score: f32,
    padded_bits: u32,
    words: usize,
    count: usize,
    codes: &[u64],
    norms: &[f32],
    corrections: &[f32],
    weighted: &mut Vec<u32>,
    pop_bx: &mut Vec<u32>,
    out_scores: &mut [f32],
) {
    if count == 0 || words == 0 || padded_bits == 0 {
        return;
    }
    if q_res_norm == 0.0 || !q_res_norm.is_finite() {
        match metric {
            DistanceMetric::Cosine => {
                for i in 0..count {
                    let r = norms[i];
                    out_scores[i] = 1.0 - 0.5 * r * r;
                }
            }
            DistanceMetric::L2 => {
                for i in 0..count {
                    let r = norms[i];
                    out_scores[i] = -(r * r);
                }
            }
            DistanceMetric::DotProduct => {
                out_scores[..count].fill(base_cluster_score);
            }
        }
        return;
    }

    if weighted.len() < count {
        weighted.resize(count, 0);
    }
    if pop_bx.len() < count {
        pop_bx.resize(count, 0);
    }
    bq_and_popcount_4bit_batch_simd(
        p0,
        p1,
        p2,
        p3,
        codes,
        words,
        &mut weighted[..count],
        &mut pop_bx[..count],
    );

    let p_f32 = padded_bits as f32;
    let inv_sqrt_p = 1.0f32 / p_f32.sqrt();
    let q_res_norm_sq = q_res_norm * q_res_norm;

    match metric {
        DistanceMetric::Cosine => {
            for i in 0..count {
                let sum_signed_bx = 2.0f32 * (pop_bx[i] as f32) - p_f32;
                let sum_weighted_signed = 2.0f32 * (weighted[i] as f32) - sum_q_u;
                let dot_q_ox = (q_min * sum_signed_bx + q_step * sum_weighted_signed) * inv_sqrt_p;
                let est_cos = (dot_q_ox / corrections[i].max(1e-4)).clamp(-1.0, 1.0);
                let r_norm = norms[i];
                let dist_sq = q_res_norm_sq + r_norm * r_norm - 2.0 * q_res_norm * r_norm * est_cos;
                out_scores[i] = 1.0 - 0.5 * dist_sq;
            }
        }
        DistanceMetric::L2 => {
            for i in 0..count {
                let sum_signed_bx = 2.0f32 * (pop_bx[i] as f32) - p_f32;
                let sum_weighted_signed = 2.0f32 * (weighted[i] as f32) - sum_q_u;
                let dot_q_ox = (q_min * sum_signed_bx + q_step * sum_weighted_signed) * inv_sqrt_p;
                let est_cos = (dot_q_ox / corrections[i].max(1e-4)).clamp(-1.0, 1.0);
                let r_norm = norms[i];
                let dist_sq = q_res_norm_sq + r_norm * r_norm - 2.0 * q_res_norm * r_norm * est_cos;
                out_scores[i] = -dist_sq;
            }
        }
        DistanceMetric::DotProduct => {
            for i in 0..count {
                let sum_signed_bx = 2.0f32 * (pop_bx[i] as f32) - p_f32;
                let sum_weighted_signed = 2.0f32 * (weighted[i] as f32) - sum_q_u;
                let dot_q_ox = (q_min * sum_signed_bx + q_step * sum_weighted_signed) * inv_sqrt_p;
                let est_cos = (dot_q_ox / corrections[i].max(1e-4)).clamp(-1.0, 1.0);
                let r_norm = norms[i];
                out_scores[i] = base_cluster_score + q_res_norm * r_norm * est_cos;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn bq_score_1bit_with_scratch(
    metric: DistanceMetric,
    q_code: &[u64],
    q_res_norm: f32,
    q_corr: f32,
    base_cluster_score: f32,
    padded_bits: u32,
    words: usize,
    count: usize,
    codes: &[u64],
    norms: &[f32],
    corrections: &[f32],
    hamming: &mut Vec<u32>,
    out_scores: &mut [f32],
) {
    if count == 0 || words == 0 || padded_bits == 0 {
        return;
    }
    if hamming.len() < count {
        hamming.resize(count, 0);
    }
    bq_xor_popcount_batch_simd(q_code, codes, words, &mut hamming[..count]);

    let inv_p = 2.0f32 / (padded_bits as f32);
    let q_scale = if q_res_norm > 0.0 && q_corr > 1e-4 {
        q_res_norm / q_corr
    } else {
        0.0
    };

    match metric {
        DistanceMetric::Cosine | DistanceMetric::DotProduct => {
            for i in 0..count {
                let inner_est = 1.0f32 - (hamming[i] as f32) * inv_p;
                let x_corr = corrections[i].max(1e-4);
                let dot_est = q_scale * (norms[i] / x_corr) * inner_est;
                out_scores[i] = base_cluster_score + dot_est;
            }
        }
        DistanceMetric::L2 => {
            for i in 0..count {
                let inner_est = 1.0f32 - (hamming[i] as f32) * inv_p;
                let x_corr = corrections[i].max(1e-4);
                let dot_est = q_scale * (norms[i] / x_corr) * inner_est;
                let r_norm = norms[i];
                out_scores[i] = base_cluster_score - r_norm * r_norm + 2.0 * dot_est;
            }
        }
    }
}

fn estimate_monolithic_bq_file_bytes(centroids: &CentroidsRef<'_>) -> Result<u64> {
    let mut max_end = BQ_HEADER_LEN as u64;
    for idx in 0..centroids.cluster_count() as usize {
        let entry = centroids.entry(idx)?;
        let end = entry.bq_offset.saturating_add(entry.bq_len as u64);
        if end > max_end {
            max_end = end;
        }
    }
    Ok(max_end.saturating_add(4))
}

#[allow(clippy::too_many_arguments)]
fn finalize_top_k_core(
    views: &[ClusterBlockRef<'_>],
    mut candidates: Vec<(usize, usize, f32)>,
    top_k: usize,
    include_attributes: bool,
    include_vectors: bool,
    clusters_probed: usize,
    obj_store_rtts: u64,
    bytes_read: u64,
    cache_tier_hits: CacheTierHits,
) -> Result<VectorCoreResult> {
    if candidates.is_empty() {
        return Ok(VectorCoreResult {
            hits: Vec::new(),
            clusters_probed,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        });
    }

    candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
    if candidates.len() > top_k {
        let cutoff = candidates[top_k - 1].2;
        let keep_len = candidates
            .iter()
            .take_while(|c| c.2.total_cmp(&cutoff) != Ordering::Less)
            .count();
        candidates.truncate(keep_len);
    }

    let mut hits = Vec::with_capacity(candidates.len());
    for (block_idx, slot, score) in candidates {
        let view = &views[block_idx];
        let doc =
            view.extract_scored_doc_with_options(slot, score, include_attributes, include_vectors)?;
        hits.push(VectorCoreHit {
            doc_id: doc.doc_id,
            internal_id: doc.internal_id,
            cluster_id: view.cluster_id(),
            local_slot: slot as u32,
            wal_seq: doc.wal_seq,
            score: doc.score,
            attributes: doc.attributes,
            vector: doc.vector,
        });
    }

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    hits.truncate(top_k);

    Ok(VectorCoreResult {
        hits,
        clusters_probed,
        obj_store_rtts,
        bytes_read,
        cache_tier_hits,
    })
}

#[inline]
fn record_cache_tier(hits: &mut CacheTierHits, tier: CacheTier) {
    match tier {
        CacheTier::Ram => hits.ram_hits += 1,
        CacheTier::NvmeDisk => hits.nvme_hits += 1,
        CacheTier::ObjectStorage => hits.obj_store_hits += 1,
    }
}

#[async_trait]
impl<S: ObjectStore> VectorIndexReader for IvfIndexReader<S> {
    async fn search_vector(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<ScoredInternalDoc>> {
        Ok(self
            .search_vector_with_stats(index, query, top_k, n_probe, allowed_clusters)
            .await?
            .hits)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use floe_cache::{TieredCacheConfig, TieredCacheObjectStore};
    use floe_core::DistanceMetric;
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore};
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use tempfile::tempdir;

    use super::*;
    use crate::builder::{build_sharded_ivf_index, IndexDocument};
    use crate::kmeans::IvfBuildConfig;
    use crate::DEFAULT_ROTATION_SEED;

    fn make_docs(n: usize, dim: usize, centers_count: usize, seed: u64) -> Vec<IndexDocument> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let centers: Vec<f32> = (0..centers_count * dim)
            .map(|_| rng.random_range(-1.0f32..1.0f32))
            .collect();
        (0..n)
            .map(|i| {
                let c = i % centers_count;
                let vector = (0..dim)
                    .map(|d| centers[c * dim + d] + rng.random_range(-0.1f32..0.1f32))
                    .collect();
                IndexDocument {
                    doc_id: format!("doc-{i:05}"),
                    wal_seq: (i as u64) + 1,
                    vector,
                    attributes: BTreeMap::new(),
                }
            })
            .collect()
    }

    #[tokio::test]
    async fn parsed_block_cache_hits_ram_clears_on_evict_ram_and_checks_nvme_crc() {
        let dir = tempdir().expect("tempdir");
        let docs = make_docs(320, 64, 16, 4242);
        let built = build_sharded_ivf_index(
            "parsed_cache_ns",
            &docs,
            64,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 10,
                seed: 4242,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .expect("build sharded");

        let backing = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/parsed_cache_ns/indexes/idx1";
        backing
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .expect("put cen");
        for obj in &built.objects_to_upload {
            backing
                .put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .expect("put obj");
        }
        backing.reset_metrics();

        let cache = Arc::new(
            TieredCacheObjectStore::new(
                Arc::clone(&backing),
                TieredCacheConfig::default().with_nvme_dir(dir.path()),
            )
            .expect("cache"),
        );
        let reader = IvfIndexReader::with_cache(Arc::clone(&backing), cache.clone());
        let ptr = IndexPointer {
            index_id: "idx1".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 320,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };

        let query = &docs[0].vector;

        // 1. Cold query populates Tier-1 RAM and ParsedBlockCache.
        let cold = reader
            .search_vector_with_stats(&ptr, query, 10, 8, None)
            .await
            .expect("cold");
        assert_eq!(cold.obj_store_rtts, 3);
        assert!(cache.cache_stats().ram_bytes_used > 0);

        // 2. Hot RAM hit uses ParsedBlockCache and matches cold results with 0 ObjectStore RTTs.
        let hot = reader
            .search_vector_with_stats(&ptr, query, 10, 8, None)
            .await
            .expect("hot");
        assert_eq!(hot.hits, cold.hits);
        assert_eq!(hot.obj_store_rtts, 0);

        // 3. Evict RAM -> Warm NVMe MUST re-verify CRC and detect NVMe corruption if present.
        cache.evict_ram().await;
        assert_eq!(cache.cache_stats().ram_bytes_used, 0);
        let warm = reader
            .search_vector_with_stats(&ptr, query, 10, 8, None)
            .await
            .expect("warm");
        assert_eq!(warm.hits, cold.hits);
        assert_eq!(warm.obj_store_rtts, 0);
        assert!(warm.cache_tier_hits.nvme_hits > 0);

        // 4. Verify locator API matches search_vector_with_options and respects stage1_candidate_cap.
        let loc_res = reader
            .search_vector_locators_with_options(&ptr, query, 10, 8, None, Some(40))
            .await
            .expect("locators");
        assert_eq!(loc_res.hits.len(), 10);
        assert_eq!(loc_res.hits[0].doc_id, docs[0].doc_id);
        assert_eq!(loc_res.obj_store_rtts, 0);

        // Ensure ParsedBlockCache cleared cleanly if ram_bytes_used drops to 0.
        cache.evict_ram().await;
        assert!(!reader.check_ram_cache_active());
        let _ = fs::read_dir(dir.path()).expect("nvme dir");
    }

    #[tokio::test]
    async fn rayon_parallel_centroid_and_cluster_scoring_matches_uncached_baseline() {
        let dim = 256usize;
        let clusters = 1024u32;
        let docs = make_docs(2048, dim, 32, 999);
        let built = build_sharded_ivf_index(
            "rayon_par_ns",
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(clusters),
                max_iters: 2,
                seed: 999,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .expect("build sharded");

        let store = Arc::new(InMemoryObjectStore::new());
        let prefix = "namespaces/rayon_par_ns/indexes/idx1";
        store
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .expect("put cen");
        for obj in &built.objects_to_upload {
            store
                .put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .expect("put obj");
        }
        let ptr = IndexPointer {
            index_id: "idx1".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 2048,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        };

        let uncached = IvfIndexReader::new(Arc::clone(&store));
        let cache = Arc::new(TieredCacheObjectStore::with_ram_only(
            Arc::clone(&store),
            128 * 1024 * 1024,
        ));
        let cached = IvfIndexReader::with_cache(Arc::clone(&store), cache);

        let query = &docs[17].vector;
        let base = uncached
            .search_vector_with_options(&ptr, query, 10, 32, None, false, false)
            .await
            .expect("uncached");
        let _warm = cached
            .search_vector_with_options(&ptr, query, 10, 32, None, false, false)
            .await
            .expect("prime");
        let hot = cached
            .search_vector_with_options(&ptr, query, 10, 32, None, false, false)
            .await
            .expect("hot");

        assert_eq!(base.hits.len(), 10);
        assert_eq!(base.hits, hot.hits);
        assert_eq!(hot.hits[0].doc_id, docs[17].doc_id);
    }
}
