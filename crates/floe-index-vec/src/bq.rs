//! RaBitQ-inspired 1-bit Binary Quantization (`bq_codes.bin`) using Randomized Fast Walsh-Hadamard
//! Transform (FWHT) over cluster-centered residuals.

use floe_core::codec::crc32c::Crc32cHasher;
use floe_core::codec::framing::{
    append_crc32c_footer, read_f32_vec_le, read_slice, read_u32_le, read_u64_le,
    verify_crc32c_footer, CommonHeader, BQ_HEADER_LEN, FORMAT_VERSION, FORMAT_VERSION_V2, MAGIC_BQ,
};
use floe_core::{DistanceMetric, FloeError, Result};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use roaring::RoaringBitmap;

use crate::format::{ClusterByteRange, ClusterDirectoryEntry};
use crate::simd::{bq_score_4bit_batch, bq_score_batch};

pub const DEFAULT_ROTATION_SEED: u64 = 0x5241_4249_5451_0001;
pub const BQ_BLOCK_HEADER_LEN: usize = 8;

/// Computes `padded_bits = vector_dim.next_power_of_two().max(64)`.
#[inline]
pub fn padded_bits_for_dim(vector_dim: usize) -> Result<u32> {
    if vector_dim == 0 {
        return Err(FloeError::InvalidQuery(
            "vector_dim must be greater than 0".to_string(),
        ));
    }
    let padded = vector_dim
        .checked_next_power_of_two()
        .ok_or_else(|| {
            FloeError::InvalidQuery("vector_dim next_power_of_two overflow".to_string())
        })?
        .max(64);
    u32::try_from(padded)
        .map_err(|_| FloeError::InvalidQuery("padded_bits exceeds u32".to_string()))
}

/// Stage-1 Binary Quantization scoring mode for quantization & rotation ablations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BqScoringMode {
    /// Production default: Randomized FWHT rotation + 4-bit asymmetric query bit-planes
    /// (`AND + popcount`).
    #[default]
    FwhtAsymmetric4Bit,
    /// Randomized FWHT rotation + 1-bit symmetric query quantization (`XOR + popcount`).
    FwhtSymmetric1Bit,
    /// Identity (no FWHT rotation, no random signs) + 1-bit symmetric query quantization
    /// (`XOR + popcount`). Pair with an index built with `bq_rotation_enabled = false`.
    NoRotationSymmetric1Bit,
}

/// Deterministic Randomized Fast Walsh-Hadamard Transform (`H_P / sqrt(P) * D_signs`)
/// for RaBitQ 1-bit residual quantization.
#[derive(Debug, Clone)]
pub struct RabitqRotator {
    vector_dim: usize,
    padded_bits: u32,
    signs: Vec<f32>,
    enable_rotation: bool,
}

impl RabitqRotator {
    pub fn new(vector_dim: usize, rotation_seed: u64) -> Result<Self> {
        Self::new_with_rotation(vector_dim, rotation_seed, true)
    }

    /// Creates a rotator with optional Randomized FWHT enabled.
    ///
    /// When `enable_rotation == false`, [`Self::rotate_into`] performs an identity copy
    /// (zero-padded to `padded_bits`) with no random sign flips and no Walsh-Hadamard transform,
    /// isolating the recall impact of FWHT rotation in ablation studies.
    pub fn new_with_rotation(
        vector_dim: usize,
        rotation_seed: u64,
        enable_rotation: bool,
    ) -> Result<Self> {
        let padded_bits = padded_bits_for_dim(vector_dim)?;
        let p = padded_bits as usize;
        let signs = if enable_rotation {
            let mut rng = ChaCha8Rng::seed_from_u64(rotation_seed);
            let mut s = Vec::with_capacity(p);
            for _ in 0..p {
                let bit: u8 = rng.random_range(0..2);
                s.push(if bit == 0 { 1.0f32 } else { -1.0f32 });
            }
            s
        } else {
            Vec::new()
        };
        Ok(Self {
            vector_dim,
            padded_bits,
            signs,
            enable_rotation,
        })
    }

    pub fn vector_dim(&self) -> usize {
        self.vector_dim
    }

    pub fn padded_bits(&self) -> u32 {
        self.padded_bits
    }

    pub fn words_per_vec(&self) -> usize {
        (self.padded_bits as usize) / 64
    }

    pub fn rotation_enabled(&self) -> bool {
        self.enable_rotation
    }

    /// Applies `H_P / sqrt(P) * D_signs` to `input` (zero-padded to `padded_bits`),
    /// or identity copy + zero-pad when `enable_rotation == false`.
    pub fn rotate_into(&self, input: &[f32], out: &mut [f32]) {
        let p = self.padded_bits as usize;
        let copy_len = input.len().min(self.vector_dim).min(p);
        if !self.enable_rotation {
            out[..copy_len].copy_from_slice(&input[..copy_len]);
            for v in out[copy_len..p].iter_mut() {
                *v = 0.0;
            }
            return;
        }
        for i in 0..copy_len {
            out[i] = input[i] * self.signs[i];
        }
        for v in out[copy_len..p].iter_mut() {
            *v = 0.0;
        }

        // Iterative in-place Walsh-Hadamard transform.
        let mut h = 1usize;
        while h < p {
            let step = h * 2;
            let mut i = 0usize;
            while i < p {
                for j in i..i + h {
                    let x = out[j];
                    let y = out[j + h];
                    out[j] = x + y;
                    out[j + h] = x - y;
                }
                i += step;
            }
            h = step;
        }

        let scale = 1.0f32 / (p as f32).sqrt();
        for v in out[..p].iter_mut() {
            *v *= scale;
        }
    }

    /// Quantizes a query (or centroid-centered query residual) into a 1-bit code
    /// for symmetric 1-bit Stage-1 scoring (`XOR + popcount`), returning
    /// `(q_code, q_res_norm, q_corr)`.
    pub fn quantize_query_1bit(&self, query_res: &[f32]) -> (Vec<u64>, f32, f32) {
        let mut code = vec![0u64; self.words_per_vec()];
        let (norm, corr) = self.quantize_residual(query_res, &mut code);
        (code, norm, corr)
    }

    /// Quantizes `residual` into 1-bit `code_out` (`words_per_vec` u64s), returning
    /// `(l2_norm, rabitq_correction)`.
    pub fn quantize_residual(&self, residual: &[f32], code_out: &mut [u64]) -> (f32, f32) {
        let p = self.padded_bits as usize;
        let norm_sq: f64 = residual.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let norm = norm_sq.sqrt() as f32;
        code_out.fill(0);
        if norm == 0.0 || !norm.is_finite() {
            return (0.0, 1.0);
        }

        let mut rot = vec![0.0f32; p];
        self.rotate_into(residual, &mut rot);

        let mut abs_sum = 0.0f64;
        for (j, &val) in rot.iter().enumerate() {
            abs_sum += (val as f64).abs();
            if val >= 0.0 {
                code_out[j / 64] |= 1u64 << (j % 64);
            }
        }

        let corr = (abs_sum / ((p as f64).sqrt() * (norm as f64))) as f32;
        (norm, corr.clamp(1e-4, 1.0))
    }

    /// Quantizes all vectors in one cluster relative to `centroid`, producing a [`BqClusterBlock`].
    pub fn quantize_cluster(
        &self,
        metric: DistanceMetric,
        centroid: &[f32],
        internal_ids: &[u32],
        flat_vectors: &[f32],
    ) -> BqClusterBlock {
        let doc_count = internal_ids.len();
        let dim = self.vector_dim;
        let words = self.words_per_vec();

        let mut codes = vec![0u64; doc_count * words];
        let mut norms = Vec::with_capacity(doc_count);
        let mut corrections = Vec::with_capacity(doc_count);
        let mut residual = vec![0.0f32; dim];

        for slot in 0..doc_count {
            let v = &flat_vectors[slot * dim..(slot + 1) * dim];
            match metric {
                DistanceMetric::Cosine => {
                    let v_norm = v
                        .iter()
                        .map(|&x| (x as f64) * (x as f64))
                        .sum::<f64>()
                        .sqrt() as f32;
                    let inv = if v_norm > 0.0 && v_norm.is_finite() {
                        1.0 / v_norm
                    } else {
                        0.0
                    };
                    for d in 0..dim {
                        residual[d] = v[d] * inv - centroid[d];
                    }
                }
                DistanceMetric::L2 | DistanceMetric::DotProduct => {
                    for d in 0..dim {
                        residual[d] = v[d] - centroid[d];
                    }
                }
            }
            let (n, c) =
                self.quantize_residual(&residual, &mut codes[slot * words..(slot + 1) * words]);
            norms.push(n);
            corrections.push(c);
        }

        BqClusterBlock {
            internal_ids: internal_ids.to_vec(),
            codes,
            norms,
            corrections,
        }
    }

    /// Rotates and quantizes a query (or centroid-centered query residual) into 4 binary
    /// bit-planes (`P_0..P_3`) for high-SNR asymmetric Stage-1 RaBitQ scoring.
    pub fn quantize_query_4bit(&self, query_res: &[f32]) -> Query4BitPlanes {
        let p = self.padded_bits as usize;
        let words = self.words_per_vec();
        let norm_sq: f64 = query_res.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let q_res_norm = norm_sq.sqrt() as f32;
        if q_res_norm == 0.0 || !q_res_norm.is_finite() {
            return Query4BitPlanes {
                p0: vec![0u64; words],
                p1: vec![0u64; words],
                p2: vec![0u64; words],
                p3: vec![0u64; words],
                q_min: 0.0,
                q_step: 0.0,
                sum_q_u: 0.0,
                q_res_norm: 0.0,
            };
        }

        let inv = 1.0f32 / q_res_norm;
        let dim = self.vector_dim.min(query_res.len());
        let mut q_unit = vec![0.0f32; self.vector_dim];
        for d in 0..dim {
            q_unit[d] = query_res[d] * inv;
        }
        let mut q_rot = vec![0.0f32; p];
        self.rotate_into(&q_unit, &mut q_rot);

        let mut q_min = f32::INFINITY;
        let mut q_max = f32::NEG_INFINITY;
        for &v in &q_rot {
            if v < q_min {
                q_min = v;
            }
            if v > q_max {
                q_max = v;
            }
        }
        let delta = q_max - q_min;
        let q_step = if delta > 1e-12 { delta / 15.0 } else { 0.0 };

        let mut p0 = vec![0u64; words];
        let mut p1 = vec![0u64; words];
        let mut p2 = vec![0u64; words];
        let mut p3 = vec![0u64; words];
        let mut sum_q_u = 0.0f32;

        for (j, &val) in q_rot.iter().enumerate() {
            let u = if q_step > 0.0 {
                ((val - q_min) / q_step).round().clamp(0.0, 15.0) as u8
            } else {
                0u8
            };
            sum_q_u += u as f32;
            let w_idx = j / 64;
            let bit = 1u64 << (j % 64);
            if (u & 1) != 0 {
                p0[w_idx] |= bit;
            }
            if (u & 2) != 0 {
                p1[w_idx] |= bit;
            }
            if (u & 4) != 0 {
                p2[w_idx] |= bit;
            }
            if (u & 8) != 0 {
                p3[w_idx] |= bit;
            }
        }

        Query4BitPlanes {
            p0,
            p1,
            p2,
            p3,
            q_min,
            q_step,
            sum_q_u,
            q_res_norm,
        }
    }
}

/// 4-bit asymmetric bit-plane representation of a rotated query residual.
#[derive(Debug, Clone)]
pub struct Query4BitPlanes {
    pub p0: Vec<u64>,
    pub p1: Vec<u64>,
    pub p2: Vec<u64>,
    pub p3: Vec<u64>,
    pub q_min: f32,
    pub q_step: f32,
    pub sum_q_u: f32,
    pub q_res_norm: f32,
}

/// Owned per-cluster 1-bit BQ block in `bq_codes.bin`.
#[derive(Debug, Clone, PartialEq)]
pub struct BqClusterBlock {
    pub internal_ids: Vec<u32>,
    pub codes: Vec<u64>,
    pub norms: Vec<f32>,
    pub corrections: Vec<f32>,
}

impl BqClusterBlock {
    pub fn doc_count(&self) -> usize {
        self.internal_ids.len()
    }

    pub fn encode_block(&self, padded_bits: u32) -> Result<Vec<u8>> {
        let dc = self.internal_ids.len();
        let words = (padded_bits as usize) / 64;
        if words == 0 || !(padded_bits as usize).is_multiple_of(64) {
            return Err(FloeError::InvalidQuery(format!(
                "invalid padded_bits {padded_bits}"
            )));
        }
        if self.norms.len() != dc || self.corrections.len() != dc {
            return Err(FloeError::InvalidQuery(
                "BqClusterBlock norms/corrections length mismatch".to_string(),
            ));
        }
        let expected_codes = dc
            .checked_mul(words)
            .ok_or_else(|| FloeError::InvalidQuery("BQ codes count overflow".to_string()))?;
        if self.codes.len() != expected_codes {
            return Err(FloeError::InvalidQuery(format!(
                "BqClusterBlock codes len {} != {expected_codes}",
                self.codes.len()
            )));
        }

        let dc_u32 = u32::try_from(dc)
            .map_err(|_| FloeError::InvalidQuery("BQ doc_count exceeds u32".to_string()))?;

        let total_len = BQ_BLOCK_HEADER_LEN + dc * 4 + expected_codes * 8 + dc * 4 + dc * 4;
        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(&dc_u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // placeholder for block_crc

        for &id in &self.internal_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &word in &self.codes {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        for &n in &self.norms {
            buf.extend_from_slice(&n.to_le_bytes());
        }
        for &c in &self.corrections {
            buf.extend_from_slice(&c.to_le_bytes());
        }

        // Spec §3.5: block_crc = crc32c over [doc_count] + internal_ids + codes + norms + corrections
        // (all fields excluding block_crc itself).
        let mut hasher = Crc32cHasher::new();
        hasher.update(&buf[..4]);
        hasher.update(&buf[8..]);
        let crc = hasher.finalize();
        buf[4..8].copy_from_slice(&crc.to_le_bytes());

        Ok(buf)
    }

    pub fn decode(key: &str, block: &[u8], padded_bits: u32) -> Result<Self> {
        let view = BqClusterBlockSlice::decode(key, block, padded_bits)?;
        let dc = view.doc_count();
        let words = view.words_per_vec();

        let internal_ids = read_u32_vec_le(key, block, view.internal_ids_off, dc)?;
        let codes = read_u64_vec_le(key, block, view.codes_off, dc * words)?;
        let norms = read_f32_vec_le(key, block, view.norms_off, dc)?;
        let corrections = read_f32_vec_le(key, block, view.corrections_off, dc)?;

        Ok(Self {
            internal_ids,
            codes,
            norms,
            corrections,
        })
    }
}

/// Zero-copy verified view over one per-cluster BQ block in `bq_codes.bin`.
#[derive(Debug)]
pub struct BqClusterBlockSlice<'a> {
    key: &'a str,
    block: &'a [u8],
    pub doc_count: u32,
    pub padded_bits: u32,
    internal_ids_off: usize,
    codes_off: usize,
    norms_off: usize,
    corrections_off: usize,
}

impl<'a> BqClusterBlockSlice<'a> {
    pub fn decode(key: &'a str, block: &'a [u8], padded_bits: u32) -> Result<Self> {
        if padded_bits < 64 || !padded_bits.is_power_of_two() || !padded_bits.is_multiple_of(64) {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("invalid padded_bits {padded_bits} in BQ block"),
            });
        }
        if block.len() < BQ_BLOCK_HEADER_LEN {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated BQ block header: expected >= {BQ_BLOCK_HEADER_LEN} bytes, got {}",
                    block.len()
                ),
            });
        }

        let doc_count = read_u32_le(key, block, 0)?;
        let expected_crc = read_u32_le(key, block, 4)?;

        let mut hasher = Crc32cHasher::new();
        hasher.update(&block[..4]);
        hasher.update(&block[8..]);
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "BQ cluster block_crc mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
                ),
            });
        }

        let dc = doc_count as usize;
        let words = (padded_bits as usize) / 64;

        let internal_ids_off = BQ_BLOCK_HEADER_LEN;
        let internal_ids_len = dc.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "BQ internal_ids len overflow".to_string(),
        })?;
        let codes_off = internal_ids_off
            .checked_add(internal_ids_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "BQ codes_off overflow".to_string(),
            })?;
        let codes_len = dc
            .checked_mul(words)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "BQ codes byte len overflow".to_string(),
            })?;
        let norms_off = codes_off
            .checked_add(codes_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "BQ norms_off overflow".to_string(),
            })?;
        let floats_len = dc.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "BQ floats byte len overflow".to_string(),
        })?;
        let corrections_off =
            norms_off
                .checked_add(floats_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "BQ corrections_off overflow".to_string(),
                })?;
        let expected_len =
            corrections_off
                .checked_add(floats_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "BQ block total len overflow".to_string(),
                })?;

        if block.len() != expected_len {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "BQ cluster block length mismatch: expected {expected_len}, got {}",
                    block.len()
                ),
            });
        }

        Ok(Self {
            key,
            block,
            doc_count,
            padded_bits,
            internal_ids_off,
            codes_off,
            norms_off,
            corrections_off,
        })
    }

    pub fn doc_count(&self) -> usize {
        self.doc_count as usize
    }

    pub fn words_per_vec(&self) -> usize {
        (self.padded_bits as usize) / 64
    }

    /// Scores all (or `allowed_slots`-filtered) documents in this BQ cluster block using SIMD
    /// `XOR + popcount`, returning `(slot_idx, estimated_score)` pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn score_candidates(
        &self,
        metric: DistanceMetric,
        q_code: &[u64],
        q_res_norm: f32,
        q_corr: f32,
        base_cluster_score: f32,
        allowed_slots: Option<&RoaringBitmap>,
    ) -> Result<Vec<(usize, f32)>> {
        let dc = self.doc_count();
        if dc == 0 || allowed_slots.is_some_and(|m| m.is_empty()) {
            return Ok(Vec::new());
        }
        let words = self.words_per_vec();
        let codes_bytes = read_slice(self.key, self.block, self.codes_off, dc * words * 8)?;
        let norms_bytes = read_slice(self.key, self.block, self.norms_off, dc * 4)?;
        let corrs_bytes = read_slice(self.key, self.block, self.corrections_off, dc * 4)?;

        // Alignment-checked zero-copy fast path with safe LE copy fallback (Invariant 9).
        let aligned_codes: Option<&[u64]> = if cfg!(target_endian = "little") {
            let (p, a, s) = unsafe { codes_bytes.align_to::<u64>() };
            if p.is_empty() && s.is_empty() {
                Some(a)
            } else {
                None
            }
        } else {
            None
        };
        let aligned_norms: Option<&[f32]> = if cfg!(target_endian = "little") {
            let (p, a, s) = unsafe { norms_bytes.align_to::<f32>() };
            if p.is_empty() && s.is_empty() {
                Some(a)
            } else {
                None
            }
        } else {
            None
        };
        let aligned_corrs: Option<&[f32]> = if cfg!(target_endian = "little") {
            let (p, a, s) = unsafe { corrs_bytes.align_to::<f32>() };
            if p.is_empty() && s.is_empty() {
                Some(a)
            } else {
                None
            }
        } else {
            None
        };

        let owned_codes;
        let codes: &[u64] = match aligned_codes {
            Some(c) => c,
            None => {
                owned_codes = read_u64_vec_le(self.key, self.block, self.codes_off, dc * words)?;
                &owned_codes
            }
        };
        let owned_norms;
        let norms: &[f32] = match aligned_norms {
            Some(n) => n,
            None => {
                owned_norms = read_f32_vec_le(self.key, self.block, self.norms_off, dc)?;
                &owned_norms
            }
        };
        let owned_corrs;
        let corrs: &[f32] = match aligned_corrs {
            Some(c) => c,
            None => {
                owned_corrs = read_f32_vec_le(self.key, self.block, self.corrections_off, dc)?;
                &owned_corrs
            }
        };

        let mut scores = vec![0.0f32; dc];
        bq_score_batch(
            metric,
            q_code,
            q_res_norm,
            q_corr,
            base_cluster_score,
            self.padded_bits,
            codes,
            norms,
            corrs,
            &mut scores,
        );

        let out = if let Some(mask) = allowed_slots {
            let mut filtered = Vec::with_capacity(mask.len().min(dc as u64) as usize);
            for slot_u32 in mask.iter() {
                let slot = slot_u32 as usize;
                if slot < dc {
                    filtered.push((slot, scores[slot]));
                }
            }
            filtered
        } else {
            scores.into_iter().enumerate().collect()
        };
        Ok(out)
    }

    /// Scores all (or `allowed_slots`-filtered) documents in this BQ cluster block using
    /// asymmetric 4-bit query bit-planes + SIMD `AND + popcount`, returning `(slot_idx, est_score)`.
    pub fn score_candidates_4bit(
        &self,
        metric: DistanceMetric,
        q_planes: &Query4BitPlanes,
        base_cluster_score: f32,
        allowed_slots: Option<&RoaringBitmap>,
    ) -> Result<Vec<(usize, f32)>> {
        let dc = self.doc_count();
        if dc == 0 || allowed_slots.is_some_and(|m| m.is_empty()) {
            return Ok(Vec::new());
        }
        let words = self.words_per_vec();
        let codes_bytes = read_slice(self.key, self.block, self.codes_off, dc * words * 8)?;
        let norms_bytes = read_slice(self.key, self.block, self.norms_off, dc * 4)?;
        let corrs_bytes = read_slice(self.key, self.block, self.corrections_off, dc * 4)?;

        // Alignment-checked zero-copy fast path with safe LE copy fallback (Invariant 9).
        let aligned_codes: Option<&[u64]> = if cfg!(target_endian = "little") {
            let (p, a, s) = unsafe { codes_bytes.align_to::<u64>() };
            if p.is_empty() && s.is_empty() {
                Some(a)
            } else {
                None
            }
        } else {
            None
        };
        let aligned_norms: Option<&[f32]> = if cfg!(target_endian = "little") {
            let (p, a, s) = unsafe { norms_bytes.align_to::<f32>() };
            if p.is_empty() && s.is_empty() {
                Some(a)
            } else {
                None
            }
        } else {
            None
        };
        let aligned_corrs: Option<&[f32]> = if cfg!(target_endian = "little") {
            let (p, a, s) = unsafe { corrs_bytes.align_to::<f32>() };
            if p.is_empty() && s.is_empty() {
                Some(a)
            } else {
                None
            }
        } else {
            None
        };

        let owned_codes;
        let codes: &[u64] = match aligned_codes {
            Some(c) => c,
            None => {
                owned_codes = read_u64_vec_le(self.key, self.block, self.codes_off, dc * words)?;
                &owned_codes
            }
        };
        let owned_norms;
        let norms: &[f32] = match aligned_norms {
            Some(n) => n,
            None => {
                owned_norms = read_f32_vec_le(self.key, self.block, self.norms_off, dc)?;
                &owned_norms
            }
        };
        let owned_corrs;
        let corrs: &[f32] = match aligned_corrs {
            Some(c) => c,
            None => {
                owned_corrs = read_f32_vec_le(self.key, self.block, self.corrections_off, dc)?;
                &owned_corrs
            }
        };

        let mut scores = vec![0.0f32; dc];
        bq_score_4bit_batch(
            metric,
            &q_planes.p0,
            &q_planes.p1,
            &q_planes.p2,
            &q_planes.p3,
            q_planes.q_min,
            q_planes.q_step,
            q_planes.sum_q_u,
            q_planes.q_res_norm,
            base_cluster_score,
            self.padded_bits,
            codes,
            norms,
            corrs,
            &mut scores,
        );

        let out = if let Some(mask) = allowed_slots {
            let mut filtered = Vec::with_capacity(mask.len().min(dc as u64) as usize);
            for slot_u32 in mask.iter() {
                let slot = slot_u32 as usize;
                if slot < dc {
                    filtered.push((slot, scores[slot]));
                }
            }
            filtered
        } else {
            scores.into_iter().enumerate().collect()
        };
        Ok(out)
    }

    pub fn internal_id(&self, slot: usize) -> Result<u32> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!("BQ slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        read_u32_le(self.key, self.block, self.internal_ids_off + slot * 4)
    }
}

/// Parsed 40-byte header of a `bq_codes.bin` (v1) or `<cluster_ulid>.bq` (v2) file.
///
/// Enables v1 Range-Read BQ to fetch just `[0..40]` alongside selected cluster BQ ranges without
/// downloading the entire `bq_codes.bin` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BqCodesHeader {
    pub format_version: u32,
    pub vector_dim: u32,
    pub padded_bits: u32,
    pub rotation_seed: u64,
    pub cluster_count: u32,
}

impl BqCodesHeader {
    pub fn decode(key: &str, header_40b: &[u8]) -> Result<Self> {
        let hdr = CommonHeader::decode_versioned(
            key,
            header_40b,
            MAGIC_BQ,
            &[
                (FORMAT_VERSION, BQ_HEADER_LEN),
                (FORMAT_VERSION_V2, BQ_HEADER_LEN),
            ],
        )?;

        let vector_dim = read_u32_le(key, header_40b, 16)?;
        let padded_bits = read_u32_le(key, header_40b, 20)?;
        let rotation_seed = read_u64_le(key, header_40b, 24)?;
        let cluster_count = read_u32_le(key, header_40b, 32)?;
        let _reserved = read_u32_le(key, header_40b, 36)?;

        if vector_dim == 0
            || padded_bits < 64
            || !padded_bits.is_power_of_two()
            || !padded_bits.is_multiple_of(64)
            || padded_bits < vector_dim
        {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "invalid BQ header dimensions: vector_dim={vector_dim}, padded_bits={padded_bits}"
                ),
            });
        }

        Ok(Self {
            format_version: hdr.format_version,
            vector_dim,
            padded_bits,
            rotation_seed,
            cluster_count,
        })
    }
}

/// Encoded `bq_codes.bin` buffer along with per-cluster byte ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedBqCodes {
    pub bytes: Vec<u8>,
    pub ranges: Vec<ClusterByteRange>,
    pub padded_bits: u32,
}

/// Owned decoded `bq_codes.bin` file.
#[derive(Debug, Clone, PartialEq)]
pub struct BqCodesFile {
    pub vector_dim: u32,
    pub padded_bits: u32,
    pub rotation_seed: u64,
    pub cluster_count: u32,
    pub blocks: Vec<BqClusterBlock>,
}

impl BqCodesFile {
    pub fn encode_blocks(
        vector_dim: u32,
        padded_bits: u32,
        rotation_seed: u64,
        blocks: &[BqClusterBlock],
    ) -> Result<EncodedBqCodes> {
        let cluster_count = u32::try_from(blocks.len())
            .map_err(|_| FloeError::InvalidQuery("cluster_count exceeds u32".to_string()))?;

        let mut buf = Vec::with_capacity((BQ_HEADER_LEN as usize) + blocks.len() * 64 + 4);
        CommonHeader::new(MAGIC_BQ, BQ_HEADER_LEN).write_to(&mut buf);
        buf.extend_from_slice(&vector_dim.to_le_bytes());
        buf.extend_from_slice(&padded_bits.to_le_bytes());
        buf.extend_from_slice(&rotation_seed.to_le_bytes());
        buf.extend_from_slice(&cluster_count.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved

        let mut ranges = Vec::with_capacity(blocks.len());
        for block in blocks {
            let offset = buf.len() as u64;
            let encoded = block.encode_block(padded_bits)?;
            let len = encoded.len() as u64;
            buf.extend_from_slice(&encoded);
            ranges.push(ClusterByteRange { offset, len });
        }

        append_crc32c_footer(&mut buf);
        Ok(EncodedBqCodes {
            bytes: buf,
            ranges,
            padded_bits,
        })
    }

    /// Encodes a single `BqClusterBlock` into a v2 immutable sharded `<cluster_ulid>.bq` file:
    /// `[CommonHeader v2 (16B)][BQ Header (24B, cluster_count=1)][BqClusterBlock][CRC32C (4B)]`,
    /// returning `(bytes, 40..40+block_len)`.
    pub fn encode_single_cluster_v2(
        vector_dim: u32,
        padded_bits: u32,
        rotation_seed: u64,
        block: &BqClusterBlock,
    ) -> Result<(Vec<u8>, ClusterByteRange)> {
        let encoded = block.encode_block(padded_bits)?;
        let offset = BQ_HEADER_LEN as u64;
        let len = encoded.len() as u64;
        let mut buf = Vec::with_capacity((BQ_HEADER_LEN as usize) + encoded.len() + 4);
        CommonHeader::new_versioned(MAGIC_BQ, FORMAT_VERSION_V2, BQ_HEADER_LEN).write_to(&mut buf);
        buf.extend_from_slice(&vector_dim.to_le_bytes());
        buf.extend_from_slice(&padded_bits.to_le_bytes());
        buf.extend_from_slice(&rotation_seed.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // cluster_count = 1
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        buf.extend_from_slice(&encoded);
        append_crc32c_footer(&mut buf);
        Ok((buf, ClusterByteRange { offset, len }))
    }

    pub fn decode(
        key: &str,
        data: &[u8],
        expected_directory: Option<&[ClusterDirectoryEntry]>,
    ) -> Result<Self> {
        let slice = BqCodesSlice::decode(key, data)?;
        let mut blocks = Vec::with_capacity(slice.cluster_count as usize);
        if let Some(dir) = expected_directory {
            if dir.len() != slice.cluster_count as usize {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!(
                        "BQ cluster_count {} != directory len {}",
                        slice.cluster_count,
                        dir.len()
                    ),
                });
            }
            for entry in dir {
                let block_slice = slice.block_bytes(entry.bq_offset, entry.bq_len)?;
                let blk = BqClusterBlock::decode(key, block_slice, slice.padded_bits)?;
                if blk.doc_count() != entry.doc_count as usize {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!(
                            "BQ cluster {} doc_count {} != dir {}",
                            entry.cluster_id,
                            blk.doc_count(),
                            entry.doc_count
                        ),
                    });
                }
                blocks.push(blk);
            }
        } else {
            let mut cursor = BQ_HEADER_LEN as usize;
            for _ in 0..slice.cluster_count {
                let block_len = slice.block_len_at(cursor)?;
                let blk = BqClusterBlock::decode(
                    key,
                    &slice.payload[cursor..cursor + block_len],
                    slice.padded_bits,
                )?;
                blocks.push(blk);
                cursor += block_len;
            }
            if cursor != slice.payload.len() {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!(
                        "trailing bytes in bq_codes.bin: parsed {cursor}, payload {}",
                        slice.payload.len()
                    ),
                });
            }
        }

        Ok(Self {
            vector_dim: slice.vector_dim,
            padded_bits: slice.padded_bits,
            rotation_seed: slice.rotation_seed,
            cluster_count: slice.cluster_count,
            blocks,
        })
    }
}

/// Zero-copy verified view over an entire `bq_codes.bin` file.
#[derive(Debug)]
pub struct BqCodesSlice<'a> {
    key: &'a str,
    payload: &'a [u8],
    pub vector_dim: u32,
    pub padded_bits: u32,
    pub rotation_seed: u64,
    pub cluster_count: u32,
}

impl<'a> BqCodesSlice<'a> {
    pub fn decode(key: &'a str, data: &'a [u8]) -> Result<Self> {
        let payload = verify_crc32c_footer(key, data)?;
        let hdr = BqCodesHeader::decode(key, payload)?;

        Ok(Self {
            key,
            payload,
            vector_dim: hdr.vector_dim,
            padded_bits: hdr.padded_bits,
            rotation_seed: hdr.rotation_seed,
            cluster_count: hdr.cluster_count,
        })
    }

    pub fn cluster_block(&self, bq_offset: u64, bq_len: u32) -> Result<BqClusterBlockSlice<'a>> {
        let slice = self.block_bytes(bq_offset, bq_len)?;
        BqClusterBlockSlice::decode(self.key, slice, self.padded_bits)
    }

    fn block_bytes(&self, bq_offset: u64, bq_len: u32) -> Result<&'a [u8]> {
        let off = usize::try_from(bq_offset).map_err(|_| FloeError::CorruptData {
            key: self.key.to_string(),
            reason: "bq_offset exceeds usize".to_string(),
        })?;
        let len = bq_len as usize;
        read_slice(self.key, self.payload, off, len)
    }

    fn block_len_at(&self, offset: usize) -> Result<usize> {
        let dc = read_u32_le(self.key, self.payload, offset)? as usize;
        let words = (self.padded_bits as usize) / 64;
        let per_doc_bytes = words
            .checked_mul(8)
            .and_then(|v| v.checked_add(12))
            .ok_or_else(|| FloeError::CorruptData {
                key: self.key.to_string(),
                reason: "BQ block stride overflow".to_string(),
            })?;
        let total = dc
            .checked_mul(per_doc_bytes)
            .and_then(|v| v.checked_add(BQ_BLOCK_HEADER_LEN))
            .ok_or_else(|| FloeError::CorruptData {
                key: self.key.to_string(),
                reason: "BQ block len overflow".to_string(),
            })?;
        if offset
            .checked_add(total)
            .is_none_or(|end| end > self.payload.len())
        {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: "truncated BQ cluster block".to_string(),
            });
        }
        Ok(total)
    }
}

fn read_u32_vec_le(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<u32>> {
    let byte_len = count.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("u32 slice count overflow: {count}"),
    })?;
    let bytes = read_slice(key, data, offset, byte_len)?;
    if cfg!(target_endian = "little") {
        let (prefix, aligned, suffix) = unsafe { bytes.align_to::<u32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return Ok(aligned.to_vec());
        }
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn read_u64_vec_le(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<u64>> {
    let byte_len = count.checked_mul(8).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("u64 slice count overflow: {count}"),
    })?;
    let bytes = read_slice(key, data, offset, byte_len)?;
    if cfg!(target_endian = "little") {
        let (prefix, aligned, suffix) = unsafe { bytes.align_to::<u64>() };
        if prefix.is_empty() && suffix.is_empty() {
            return Ok(aligned.to_vec());
        }
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<8>().0 {
        out.push(u64::from_le_bytes(*chunk));
    }
    Ok(out)
}
