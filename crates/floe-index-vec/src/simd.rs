//! Hardware-accelerated SIMD distance and binary quantization kernels with runtime CPU dispatch
//! (ARM64 NEON, x86_64 AVX2/FMA) and portable scalar baselines.

use floe_core::DistanceMetric;

/// Portable scalar dot product `<a, b>` (non-inlined baseline for Criterion comparison).
#[inline(never)]
pub fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Portable scalar squared L2 distance `||a - b||^2` (non-inlined baseline).
#[inline(never)]
pub fn l2_squared_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

/// Portable scalar cosine similarity in `[-1.0, 1.0]` (non-inlined baseline).
#[inline(never)]
pub fn cosine_similarity_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for i in 0..n {
        let x = a[i];
        let y = b[i];
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom == 0.0 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Portable scalar higher-is-better similarity score (non-inlined baseline).
#[inline(never)]
pub fn score_fp32_scalar(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        DistanceMetric::Cosine => cosine_similarity_scalar(a, b),
        DistanceMetric::DotProduct => dot_product_scalar(a, b),
        DistanceMetric::L2 => -l2_squared_scalar(a, b),
    }
}

const POPCOUNT_LUT: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = (i as u8).count_ones() as u8;
        i += 1;
    }
    table
};

/// Portable scalar bit-packed XOR + popcount Hamming distance (non-inlined, non-SIMD LUT baseline).
#[inline(never)]
pub fn bq_xor_popcount_scalar(a: &[u64], b: &[u64]) -> u32 {
    let n = a.len().min(b.len());
    let mut dist = 0u32;
    for i in 0..n {
        let mut x = a[i] ^ b[i];
        let mut b_idx = 0;
        while b_idx < 8 {
            dist += POPCOUNT_LUT[(x & 0xFF) as usize] as u32;
            x >>= 8;
            b_idx += 1;
        }
    }
    dist
}

/// Portable scalar Hamming agreement count `padded_bits - popcount(a ^ b)` (non-inlined baseline).
#[inline(never)]
pub fn bq_hamming_agree_scalar(a: &[u64], b: &[u64], padded_bits: u32) -> u32 {
    padded_bits.saturating_sub(bq_xor_popcount_scalar(a, b))
}

/// Batch scalar FP32 scoring baseline (non-inlined) for Criterion benchmarking.
#[inline(never)]
pub fn score_fp32_batch_scalar(
    metric: DistanceMetric,
    query: &[f32],
    flat_vectors: &[f32],
    dim: usize,
    out: &mut [f32],
) {
    let count = out
        .len()
        .min(flat_vectors.len().checked_div(dim).unwrap_or(0));
    for i in 0..count {
        let v = &flat_vectors[i * dim..(i + 1) * dim];
        out[i] = score_fp32_scalar(metric, query, v);
    }
}

/// Batch scalar BQ XOR+popcount baseline (non-inlined) for Criterion benchmarking.
#[inline(never)]
pub fn bq_xor_popcount_batch_scalar(
    q_code: &[u64],
    flat_codes: &[u64],
    words_per_vec: usize,
    out: &mut [u32],
) {
    let count = out
        .len()
        .min(flat_codes.len().checked_div(words_per_vec).unwrap_or(0));
    for i in 0..count {
        let c = &flat_codes[i * words_per_vec..(i + 1) * words_per_vec];
        out[i] = bq_xor_popcount_scalar(q_code, c);
    }
}

#[inline(always)]
fn popcount_u64_lut(mut x: u64) -> u32 {
    let mut dist = 0u32;
    let mut b = 0;
    while b < 8 {
        dist += POPCOUNT_LUT[(x & 0xFF) as usize] as u32;
        x >>= 8;
        b += 1;
    }
    dist
}

/// Batch scalar 4-bit asymmetric BQ kernel (non-inlined, non-SIMD LUT baseline).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn bq_and_popcount_4bit_batch_scalar(
    p0: &[u64],
    p1: &[u64],
    p2: &[u64],
    p3: &[u64],
    flat_codes: &[u64],
    words_per_vec: usize,
    out_weighted: &mut [u32],
    out_pop_bx: &mut [u32],
) {
    let count = out_weighted
        .len()
        .min(out_pop_bx.len())
        .min(flat_codes.len().checked_div(words_per_vec).unwrap_or(0));
    for i in 0..count {
        let c = &flat_codes[i * words_per_vec..(i + 1) * words_per_vec];
        let mut s0 = 0u32;
        let mut s1 = 0u32;
        let mut s2 = 0u32;
        let mut s3 = 0u32;
        let mut sb = 0u32;
        for j in 0..words_per_vec {
            let bx = c[j];
            sb += popcount_u64_lut(bx);
            s0 += popcount_u64_lut(p0[j] & bx);
            s1 += popcount_u64_lut(p1[j] & bx);
            s2 += popcount_u64_lut(p2[j] & bx);
            s3 += popcount_u64_lut(p3[j] & bx);
        }
        out_weighted[i] = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
        out_pop_bx[i] = sb;
    }
}

/// Hardware-accelerated dot product `<a, b>` with runtime CPU dispatch.
#[inline]
pub fn dot_product_simd(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check confirmed NEON is available.
            return unsafe { neon::dot_product_neon(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA are available.
            return unsafe { avx2::dot_product_avx2(a, b) };
        }
    }
    dot_product_scalar(a, b)
}

/// Hardware-accelerated squared L2 distance `||a - b||^2` with runtime CPU dispatch.
#[inline]
pub fn l2_squared_simd(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check confirmed NEON is available.
            return unsafe { neon::l2_squared_neon(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA are available.
            return unsafe { avx2::l2_squared_avx2(a, b) };
        }
    }
    l2_squared_scalar(a, b)
}

/// Hardware-accelerated cosine similarity in `[-1.0, 1.0]` with runtime CPU dispatch.
#[inline]
pub fn cosine_similarity_simd(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check confirmed NEON is available.
            return unsafe { neon::cosine_similarity_neon(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA are available.
            return unsafe { avx2::cosine_similarity_avx2(a, b) };
        }
    }
    cosine_similarity_scalar(a, b)
}

/// Hardware-accelerated higher-is-better similarity score according to `metric`.
#[inline]
pub fn score_vector_simd(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        DistanceMetric::Cosine => cosine_similarity_simd(a, b),
        DistanceMetric::DotProduct => dot_product_simd(a, b),
        DistanceMetric::L2 => -l2_squared_simd(a, b),
    }
}

/// Hardware-accelerated bit-packed `XOR + popcount` Hamming distance with runtime CPU dispatch.
#[inline]
pub fn bq_xor_popcount_simd(a: &[u64], b: &[u64]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check confirmed NEON is available.
            return unsafe { neon::bq_xor_popcount_neon(a, b) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 is available.
            return unsafe { avx2::bq_xor_popcount_avx2(a, b) };
        }
    }
    bq_xor_popcount_scalar(a, b)
}

/// Hardware-accelerated Hamming agreement count `padded_bits - popcount(a ^ b)`.
#[inline]
pub fn bq_hamming_agree_simd(a: &[u64], b: &[u64], padded_bits: u32) -> u32 {
    padded_bits.saturating_sub(bq_xor_popcount_simd(a, b))
}

/// Batch SIMD FP32 scoring across a contiguous row-major matrix (`count * dim` floats),
/// hoisting CPU feature detection and Cosine query-norm calculation outside the inner loop.
pub fn score_fp32_batch_simd(
    metric: DistanceMetric,
    query: &[f32],
    flat_vectors: &[f32],
    dim: usize,
    out: &mut [f32],
) {
    let count = out
        .len()
        .min(flat_vectors.len().checked_div(dim).unwrap_or(0));
    if count == 0 || query.len() != dim {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check confirmed NEON is available.
            unsafe {
                neon::score_fp32_batch_neon(metric, query, flat_vectors, dim, &mut out[..count]);
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime feature check confirmed AVX2 + FMA are available.
            unsafe {
                avx2::score_fp32_batch_avx2(metric, query, flat_vectors, dim, &mut out[..count]);
            }
            return;
        }
    }
    score_fp32_batch_scalar(metric, query, flat_vectors, dim, &mut out[..count]);
}

/// Batch SIMD `XOR + popcount` over contiguous bit-packed BQ codes (`count * words_per_vec`).
pub fn bq_xor_popcount_batch_simd(
    q_code: &[u64],
    flat_codes: &[u64],
    words_per_vec: usize,
    out: &mut [u32],
) {
    let count = out
        .len()
        .min(flat_codes.len().checked_div(words_per_vec).unwrap_or(0));
    if count == 0 || q_code.len() != words_per_vec {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check confirmed NEON is available.
            unsafe {
                neon::bq_xor_popcount_batch_neon(
                    q_code,
                    flat_codes,
                    words_per_vec,
                    &mut out[..count],
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 is available.
            unsafe {
                avx2::bq_xor_popcount_batch_avx2(
                    q_code,
                    flat_codes,
                    words_per_vec,
                    &mut out[..count],
                );
            }
            return;
        }
    }
    bq_xor_popcount_batch_scalar(q_code, flat_codes, words_per_vec, &mut out[..count]);
}

/// Batch RaBitQ distance/similarity scoring combining SIMD `XOR + popcount` with per-vector
/// residual `norms` and `corrections`.
#[allow(clippy::too_many_arguments)]
pub fn bq_score_batch(
    metric: DistanceMetric,
    q_code: &[u64],
    q_res_norm: f32,
    q_corr: f32,
    base_cluster_score: f32,
    padded_bits: u32,
    flat_codes: &[u64],
    norms: &[f32],
    corrections: &[f32],
    out_scores: &mut [f32],
) {
    let words_per_vec = (padded_bits as usize) / 64;
    let count = out_scores
        .len()
        .min(norms.len())
        .min(corrections.len())
        .min(flat_codes.len().checked_div(words_per_vec).unwrap_or(0));
    if count == 0 || q_code.len() != words_per_vec || padded_bits == 0 {
        return;
    }

    let mut hamming = vec![0u32; count];
    bq_xor_popcount_batch_simd(q_code, flat_codes, words_per_vec, &mut hamming);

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

/// Batch SIMD 4-bit asymmetric BQ kernel (`AND + popcount` across 4 query bit-planes).
#[allow(clippy::too_many_arguments)]
pub fn bq_and_popcount_4bit_batch_simd(
    p0: &[u64],
    p1: &[u64],
    p2: &[u64],
    p3: &[u64],
    flat_codes: &[u64],
    words_per_vec: usize,
    out_weighted: &mut [u32],
    out_pop_bx: &mut [u32],
) {
    let count = out_weighted
        .len()
        .min(out_pop_bx.len())
        .min(flat_codes.len().checked_div(words_per_vec).unwrap_or(0));
    if count == 0
        || words_per_vec == 0
        || p0.len() != words_per_vec
        || p1.len() != words_per_vec
        || p2.len() != words_per_vec
        || p3.len() != words_per_vec
    {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: Runtime feature check confirmed NEON is available.
            unsafe {
                neon::bq_and_popcount_4bit_batch_neon(
                    p0,
                    p1,
                    p2,
                    p3,
                    flat_codes,
                    words_per_vec,
                    &mut out_weighted[..count],
                    &mut out_pop_bx[..count],
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime feature check confirmed AVX2 is available.
            unsafe {
                avx2::bq_and_popcount_4bit_batch_avx2(
                    p0,
                    p1,
                    p2,
                    p3,
                    flat_codes,
                    words_per_vec,
                    &mut out_weighted[..count],
                    &mut out_pop_bx[..count],
                );
            }
            return;
        }
    }
    bq_and_popcount_4bit_batch_scalar(
        p0,
        p1,
        p2,
        p3,
        flat_codes,
        words_per_vec,
        &mut out_weighted[..count],
        &mut out_pop_bx[..count],
    );
}

/// Batch RaBitQ asymmetric 4-bit-query vs 1-bit-database distance/similarity scoring.
#[allow(clippy::too_many_arguments)]
pub fn bq_score_4bit_batch(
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
    flat_codes: &[u64],
    norms: &[f32],
    corrections: &[f32],
    out_scores: &mut [f32],
) {
    let words_per_vec = (padded_bits as usize) / 64;
    let count = out_scores
        .len()
        .min(norms.len())
        .min(corrections.len())
        .min(flat_codes.len().checked_div(words_per_vec).unwrap_or(0));
    if count == 0
        || words_per_vec == 0
        || padded_bits == 0
        || p0.len() != words_per_vec
        || p1.len() != words_per_vec
        || p2.len() != words_per_vec
        || p3.len() != words_per_vec
    {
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

    let mut weighted = vec![0u32; count];
    let mut pop_bx = vec![0u32; count];
    bq_and_popcount_4bit_batch_simd(
        p0,
        p1,
        p2,
        p3,
        flat_codes,
        words_per_vec,
        &mut weighted,
        &mut pop_bx,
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

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use floe_core::DistanceMetric;

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn dot_product_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);

        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees valid reads within both slices.
            unsafe {
                let a0 = vld1q_f32(pa.add(i));
                let b0 = vld1q_f32(pb.add(i));
                acc0 = vfmaq_f32(acc0, a0, b0);

                let a1 = vld1q_f32(pa.add(i + 4));
                let b1 = vld1q_f32(pb.add(i + 4));
                acc1 = vfmaq_f32(acc1, a1, b1);

                let a2 = vld1q_f32(pa.add(i + 8));
                let b2 = vld1q_f32(pb.add(i + 8));
                acc2 = vfmaq_f32(acc2, a2, b2);

                let a3 = vld1q_f32(pa.add(i + 12));
                let b3 = vld1q_f32(pb.add(i + 12));
                acc3 = vfmaq_f32(acc3, a3, b3);
            }
            i += 16;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees valid reads within both slices.
            unsafe {
                let va = vld1q_f32(pa.add(i));
                let vb = vld1q_f32(pb.add(i));
                acc0 = vfmaq_f32(acc0, va, vb);
            }
            i += 4;
        }

        let sum01 = vaddq_f32(acc0, acc1);
        let sum23 = vaddq_f32(acc2, acc3);
        let mut total = vaddvq_f32(vaddq_f32(sum01, sum23));
        while i < n {
            total += a[i] * b[i];
            i += 1;
        }
        total
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn l2_squared_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);

        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees valid reads within both slices.
            unsafe {
                let d0 = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                acc0 = vfmaq_f32(acc0, d0, d0);

                let d1 = vsubq_f32(vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
                acc1 = vfmaq_f32(acc1, d1, d1);

                let d2 = vsubq_f32(vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
                acc2 = vfmaq_f32(acc2, d2, d2);

                let d3 = vsubq_f32(vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
                acc3 = vfmaq_f32(acc3, d3, d3);
            }
            i += 16;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees valid reads within both slices.
            unsafe {
                let d = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                acc0 = vfmaq_f32(acc0, d, d);
            }
            i += 4;
        }

        let sum01 = vaddq_f32(acc0, acc1);
        let sum23 = vaddq_f32(acc2, acc3);
        let mut total = vaddvq_f32(vaddq_f32(sum01, sum23));
        while i < n {
            let d = a[i] - b[i];
            total += d * d;
            i += 1;
        }
        total
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn cosine_similarity_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        let mut dot0 = vdupq_n_f32(0.0);
        let mut dot1 = vdupq_n_f32(0.0);
        let mut dot2 = vdupq_n_f32(0.0);
        let mut dot3 = vdupq_n_f32(0.0);

        let mut na0 = vdupq_n_f32(0.0);
        let mut na1 = vdupq_n_f32(0.0);
        let mut na2 = vdupq_n_f32(0.0);
        let mut na3 = vdupq_n_f32(0.0);

        let mut nb0 = vdupq_n_f32(0.0);
        let mut nb1 = vdupq_n_f32(0.0);
        let mut nb2 = vdupq_n_f32(0.0);
        let mut nb3 = vdupq_n_f32(0.0);

        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees valid reads within both slices.
            unsafe {
                let a0 = vld1q_f32(pa.add(i));
                let b0 = vld1q_f32(pb.add(i));
                dot0 = vfmaq_f32(dot0, a0, b0);
                na0 = vfmaq_f32(na0, a0, a0);
                nb0 = vfmaq_f32(nb0, b0, b0);

                let a1 = vld1q_f32(pa.add(i + 4));
                let b1 = vld1q_f32(pb.add(i + 4));
                dot1 = vfmaq_f32(dot1, a1, b1);
                na1 = vfmaq_f32(na1, a1, a1);
                nb1 = vfmaq_f32(nb1, b1, b1);

                let a2 = vld1q_f32(pa.add(i + 8));
                let b2 = vld1q_f32(pb.add(i + 8));
                dot2 = vfmaq_f32(dot2, a2, b2);
                na2 = vfmaq_f32(na2, a2, a2);
                nb2 = vfmaq_f32(nb2, b2, b2);

                let a3 = vld1q_f32(pa.add(i + 12));
                let b3 = vld1q_f32(pb.add(i + 12));
                dot3 = vfmaq_f32(dot3, a3, b3);
                na3 = vfmaq_f32(na3, a3, a3);
                nb3 = vfmaq_f32(nb3, b3, b3);
            }
            i += 16;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees valid reads within both slices.
            unsafe {
                let va = vld1q_f32(pa.add(i));
                let vb = vld1q_f32(pb.add(i));
                dot0 = vfmaq_f32(dot0, va, vb);
                na0 = vfmaq_f32(na0, va, va);
                nb0 = vfmaq_f32(nb0, vb, vb);
            }
            i += 4;
        }

        let mut dot = vaddvq_f32(vaddq_f32(vaddq_f32(dot0, dot1), vaddq_f32(dot2, dot3)));
        let mut norm_a = vaddvq_f32(vaddq_f32(vaddq_f32(na0, na1), vaddq_f32(na2, na3)));
        let mut norm_b = vaddvq_f32(vaddq_f32(vaddq_f32(nb0, nb1), vaddq_f32(nb2, nb3)));
        while i < n {
            let x = a[i];
            let y = b[i];
            dot += x * y;
            norm_a += x * x;
            norm_b += y * y;
            i += 1;
        }

        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom == 0.0 || !denom.is_finite() {
            0.0
        } else {
            (dot / denom).clamp(-1.0, 1.0)
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn cosine_precomputed_q_neon(q: &[f32], inv_q_norm: f32, v: &[f32]) -> f32 {
        if inv_q_norm == 0.0 {
            return 0.0;
        }
        let n = q.len().min(v.len());
        let pq = q.as_ptr();
        let pv = v.as_ptr();

        let mut dot0 = vdupq_n_f32(0.0);
        let mut dot1 = vdupq_n_f32(0.0);
        let mut dot2 = vdupq_n_f32(0.0);
        let mut dot3 = vdupq_n_f32(0.0);

        let mut nv0 = vdupq_n_f32(0.0);
        let mut nv1 = vdupq_n_f32(0.0);
        let mut nv2 = vdupq_n_f32(0.0);
        let mut nv3 = vdupq_n_f32(0.0);

        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees valid reads within both slices.
            unsafe {
                let q0 = vld1q_f32(pq.add(i));
                let v0 = vld1q_f32(pv.add(i));
                dot0 = vfmaq_f32(dot0, q0, v0);
                nv0 = vfmaq_f32(nv0, v0, v0);

                let q1 = vld1q_f32(pq.add(i + 4));
                let v1 = vld1q_f32(pv.add(i + 4));
                dot1 = vfmaq_f32(dot1, q1, v1);
                nv1 = vfmaq_f32(nv1, v1, v1);

                let q2 = vld1q_f32(pq.add(i + 8));
                let v2 = vld1q_f32(pv.add(i + 8));
                dot2 = vfmaq_f32(dot2, q2, v2);
                nv2 = vfmaq_f32(nv2, v2, v2);

                let q3 = vld1q_f32(pq.add(i + 12));
                let v3 = vld1q_f32(pv.add(i + 12));
                dot3 = vfmaq_f32(dot3, q3, v3);
                nv3 = vfmaq_f32(nv3, v3, v3);
            }
            i += 16;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees valid reads within both slices.
            unsafe {
                let vq = vld1q_f32(pq.add(i));
                let vv = vld1q_f32(pv.add(i));
                dot0 = vfmaq_f32(dot0, vq, vv);
                nv0 = vfmaq_f32(nv0, vv, vv);
            }
            i += 4;
        }

        let mut dot = vaddvq_f32(vaddq_f32(vaddq_f32(dot0, dot1), vaddq_f32(dot2, dot3)));
        let mut norm_v_sq = vaddvq_f32(vaddq_f32(vaddq_f32(nv0, nv1), vaddq_f32(nv2, nv3)));
        while i < n {
            let x = q[i];
            let y = v[i];
            dot += x * y;
            norm_v_sq += y * y;
            i += 1;
        }

        let norm_v = norm_v_sq.sqrt();
        if norm_v == 0.0 || !norm_v.is_finite() {
            0.0
        } else {
            ((dot * inv_q_norm) / norm_v).clamp(-1.0, 1.0)
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn score_fp32_batch_neon(
        metric: DistanceMetric,
        query: &[f32],
        flat_vectors: &[f32],
        dim: usize,
        out: &mut [f32],
    ) {
        match metric {
            DistanceMetric::DotProduct => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let v = &flat_vectors[i * dim..(i + 1) * dim];
                    // SAFETY: caller verified NEON support.
                    *slot = unsafe { dot_product_neon(query, v) };
                }
            }
            DistanceMetric::L2 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let v = &flat_vectors[i * dim..(i + 1) * dim];
                    // SAFETY: caller verified NEON support.
                    *slot = -unsafe { l2_squared_neon(query, v) };
                }
            }
            DistanceMetric::Cosine => {
                // SAFETY: caller verified NEON support.
                let q_norm = unsafe { dot_product_neon(query, query) }.sqrt();
                let inv_q_norm = if q_norm > 0.0 && q_norm.is_finite() {
                    1.0 / q_norm
                } else {
                    0.0
                };
                for (i, slot) in out.iter_mut().enumerate() {
                    let v = &flat_vectors[i * dim..(i + 1) * dim];
                    // SAFETY: caller verified NEON support.
                    *slot = unsafe { cosine_precomputed_q_neon(query, inv_q_norm, v) };
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub unsafe fn bq_xor_popcount_neon(a: &[u64], b: &[u64]) -> u32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr() as *const u8;
        let pb = b.as_ptr() as *const u8;

        if n == 2 {
            // Fast path for padded_bits = 128 (16 bytes = 1 NEON register).
            // SAFETY: `n == 2` => 16 valid bytes in both slices.
            unsafe {
                let x = veorq_u8(vld1q_u8(pa), vld1q_u8(pb));
                return vaddvq_u8(vcntq_u8(x)) as u32;
            }
        }

        let mut sum32 = vdupq_n_u32(0);
        let mut i = 0usize;

        while i + 8 <= n {
            // 64 bytes = 4 x 16-byte registers. Max sum per u8 lane = 32 (< 255).
            // SAFETY: `i + 8 <= n` => `i * 8 + 64 <= n * 8`.
            unsafe {
                let byte_off = i * 8;
                let c0 = vcntq_u8(veorq_u8(
                    vld1q_u8(pa.add(byte_off)),
                    vld1q_u8(pb.add(byte_off)),
                ));
                let c1 = vcntq_u8(veorq_u8(
                    vld1q_u8(pa.add(byte_off + 16)),
                    vld1q_u8(pb.add(byte_off + 16)),
                ));
                let c2 = vcntq_u8(veorq_u8(
                    vld1q_u8(pa.add(byte_off + 32)),
                    vld1q_u8(pb.add(byte_off + 32)),
                ));
                let c3 = vcntq_u8(veorq_u8(
                    vld1q_u8(pa.add(byte_off + 48)),
                    vld1q_u8(pb.add(byte_off + 48)),
                ));
                let combined = vaddq_u8(vaddq_u8(c0, c1), vaddq_u8(c2, c3));
                sum32 = vpadalq_u16(sum32, vpaddlq_u8(combined));
            }
            i += 8;
        }

        while i + 2 <= n {
            // SAFETY: `i + 2 <= n` => `i * 8 + 16 <= n * 8`.
            unsafe {
                let byte_off = i * 8;
                let c = vcntq_u8(veorq_u8(
                    vld1q_u8(pa.add(byte_off)),
                    vld1q_u8(pb.add(byte_off)),
                ));
                sum32 = vpadalq_u16(sum32, vpaddlq_u8(c));
            }
            i += 2;
        }

        let mut total = vaddvq_u32(sum32);
        while i < n {
            total += (a[i] ^ b[i]).count_ones();
            i += 1;
        }
        total
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn bq_xor_popcount_batch_neon(
        q_code: &[u64],
        flat_codes: &[u64],
        words_per_vec: usize,
        out: &mut [u32],
    ) {
        let count = out.len();
        let pq = q_code.as_ptr() as *const u8;
        let pb = flat_codes.as_ptr() as *const u8;
        let stride_bytes = words_per_vec * 8;
        let mut i = 0usize;

        if words_per_vec == 2 {
            // 128-bit specialized 8-vector parallel NEON kernel (vpaddlq_u8 -> vpaddlq_u16 -> vpaddq_u32).
            // SAFETY: `count` vectors each of 16 bytes are valid in `flat_codes` and `q_code`.
            unsafe {
                let q = vld1q_u8(pq);
                let out_ptr = out.as_mut_ptr();
                while i + 8 <= count {
                    let p0 = pb.add(i * 16);
                    let w0 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0)))));
                    let w1 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(16))))));
                    let w2 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(32))))));
                    let w3 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(48))))));

                    let w4 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(64))))));
                    let w5 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(80))))));
                    let w6 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(96))))));
                    let w7 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(112))))));

                    let r03 = vpaddq_u32(vpaddq_u32(w0, w1), vpaddq_u32(w2, w3));
                    let r47 = vpaddq_u32(vpaddq_u32(w4, w5), vpaddq_u32(w6, w7));
                    vst1q_u32(out_ptr.add(i), r03);
                    vst1q_u32(out_ptr.add(i + 4), r47);
                    i += 8;
                }
                while i + 4 <= count {
                    let p0 = pb.add(i * 16);
                    let w0 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0)))));
                    let w1 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(16))))));
                    let w2 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(32))))));
                    let w3 = vpaddlq_u16(vpaddlq_u8(vcntq_u8(veorq_u8(q, vld1q_u8(p0.add(48))))));
                    let r03 = vpaddq_u32(vpaddq_u32(w0, w1), vpaddq_u32(w2, w3));
                    vst1q_u32(out_ptr.add(i), r03);
                    i += 4;
                }
                while i < count {
                    let c = vcntq_u8(veorq_u8(q, vld1q_u8(pb.add(i * 16))));
                    *out_ptr.add(i) = vaddvq_u8(c) as u32;
                    i += 1;
                }
            }
            return;
        }

        if words_per_vec.is_multiple_of(2) && words_per_vec <= 60 {
            // Up to 30 chunks of 16 bytes -> max byte sum 240 <= 255 (zero u8 overflow).
            let num_chunks = words_per_vec / 2;
            // SAFETY: all pointer offsets stay within `q_code` and `flat_codes`.
            unsafe {
                while i + 4 <= count {
                    let p0 = pb.add(i * stride_bytes);
                    let p1 = pb.add((i + 1) * stride_bytes);
                    let p2 = pb.add((i + 2) * stride_bytes);
                    let p3 = pb.add((i + 3) * stride_bytes);

                    let mut acc0 = vdupq_n_u8(0);
                    let mut acc1 = vdupq_n_u8(0);
                    let mut acc2 = vdupq_n_u8(0);
                    let mut acc3 = vdupq_n_u8(0);

                    for ch in 0..num_chunks {
                        let off = ch * 16;
                        let qv = vld1q_u8(pq.add(off));
                        acc0 = vaddq_u8(acc0, vcntq_u8(veorq_u8(qv, vld1q_u8(p0.add(off)))));
                        acc1 = vaddq_u8(acc1, vcntq_u8(veorq_u8(qv, vld1q_u8(p1.add(off)))));
                        acc2 = vaddq_u8(acc2, vcntq_u8(veorq_u8(qv, vld1q_u8(p2.add(off)))));
                        acc3 = vaddq_u8(acc3, vcntq_u8(veorq_u8(qv, vld1q_u8(p3.add(off)))));
                    }

                    let w0 = vpaddlq_u16(vpaddlq_u8(acc0));
                    let w1 = vpaddlq_u16(vpaddlq_u8(acc1));
                    let w2 = vpaddlq_u16(vpaddlq_u8(acc2));
                    let w3 = vpaddlq_u16(vpaddlq_u8(acc3));
                    let p01 = vpaddq_u32(w0, w1);
                    let p23 = vpaddq_u32(w2, w3);
                    let res4 = vpaddq_u32(p01, p23);
                    vst1q_u32(out.as_mut_ptr().add(i), res4);
                    i += 4;
                }
            }
        }

        while i < count {
            let c = &flat_codes[i * words_per_vec..(i + 1) * words_per_vec];
            // SAFETY: caller verified NEON support.
            out[i] = unsafe { bq_xor_popcount_neon(q_code, c) };
            i += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn bq_and_popcount_4bit_batch_neon(
        p0: &[u64],
        p1: &[u64],
        p2: &[u64],
        p3: &[u64],
        flat_codes: &[u64],
        words_per_vec: usize,
        out_weighted: &mut [u32],
        out_pop_bx: &mut [u32],
    ) {
        let count = out_weighted.len();
        let pp0 = p0.as_ptr() as *const u8;
        let pp1 = p1.as_ptr() as *const u8;
        let pp2 = p2.as_ptr() as *const u8;
        let pp3 = p3.as_ptr() as *const u8;
        let pb = flat_codes.as_ptr() as *const u8;
        let stride_bytes = words_per_vec * 8;

        if words_per_vec == 2 {
            // 128-bit specialized 4-vector parallel NEON kernel keeping live registers <= 13
            // (all caller-saved, zero stack spills).
            // SAFETY: `count` vectors each of 16 bytes are valid in `flat_codes` and `p0..p3`.
            unsafe {
                let q0 = vld1q_u8(pp0);
                let q1 = vld1q_u8(pp1);
                let q2 = vld1q_u8(pp2);
                let q3 = vld1q_u8(pp3);
                let out_w_ptr = out_weighted.as_mut_ptr();
                let out_p_ptr = out_pop_bx.as_mut_ptr();
                let mut i = 0usize;

                macro_rules! reduce4 {
                    ($a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                        let w0 = vpaddlq_u16(vpaddlq_u8($a0));
                        let w1 = vpaddlq_u16(vpaddlq_u8($a1));
                        let w2 = vpaddlq_u16(vpaddlq_u8($a2));
                        let w3 = vpaddlq_u16(vpaddlq_u8($a3));
                        vpaddq_u32(vpaddq_u32(w0, w1), vpaddq_u32(w2, w3))
                    }};
                }

                macro_rules! weighted_u8 {
                    ($bx:expr) => {{
                        let c0 = vcntq_u8(vandq_u8(q0, $bx));
                        let c1 = vcntq_u8(vandq_u8(q1, $bx));
                        let c2 = vcntq_u8(vandq_u8(q2, $bx));
                        let c3 = vcntq_u8(vandq_u8(q3, $bx));
                        let s01 = vaddq_u8(c0, vshlq_n_u8::<1>(c1));
                        let s23 = vaddq_u8(vshlq_n_u8::<2>(c2), vshlq_n_u8::<3>(c3));
                        vaddq_u8(s01, s23)
                    }};
                }

                while i + 4 <= count {
                    let base = pb.add(i * 16);
                    let bx0 = vld1q_u8(base);
                    let bx1 = vld1q_u8(base.add(16));
                    let bx2 = vld1q_u8(base.add(32));
                    let bx3 = vld1q_u8(base.add(48));

                    let rb = reduce4!(vcntq_u8(bx0), vcntq_u8(bx1), vcntq_u8(bx2), vcntq_u8(bx3));
                    let rw = reduce4!(
                        weighted_u8!(bx0),
                        weighted_u8!(bx1),
                        weighted_u8!(bx2),
                        weighted_u8!(bx3)
                    );

                    vst1q_u32(out_p_ptr.add(i), rb);
                    vst1q_u32(out_w_ptr.add(i), rw);
                    i += 4;
                }
                while i < count {
                    let bx = vld1q_u8(pb.add(i * 16));
                    let sb = vaddvq_u8(vcntq_u8(bx)) as u32;
                    let wu8 = weighted_u8!(bx);
                    let sw = vaddvq_u16(vpaddlq_u8(wu8)) as u32;
                    *out_p_ptr.add(i) = sb;
                    *out_w_ptr.add(i) = sw;
                    i += 1;
                }
            }
            return;
        }

        if words_per_vec.is_multiple_of(2) && words_per_vec <= 60 {
            let num_chunks = words_per_vec / 2;
            // SAFETY: `num_chunks * 16 == words_per_vec * 8`, all reads within slice bounds.
            unsafe {
                for i in 0..count {
                    let pc = pb.add(i * stride_bytes);
                    let mut acc_b = vdupq_n_u8(0);
                    let mut acc0 = vdupq_n_u8(0);
                    let mut acc1 = vdupq_n_u8(0);
                    let mut acc2 = vdupq_n_u8(0);
                    let mut acc3 = vdupq_n_u8(0);
                    for ch in 0..num_chunks {
                        let off = ch * 16;
                        let bx = vld1q_u8(pc.add(off));
                        acc_b = vaddq_u8(acc_b, vcntq_u8(bx));
                        acc0 = vaddq_u8(acc0, vcntq_u8(vandq_u8(vld1q_u8(pp0.add(off)), bx)));
                        acc1 = vaddq_u8(acc1, vcntq_u8(vandq_u8(vld1q_u8(pp1.add(off)), bx)));
                        acc2 = vaddq_u8(acc2, vcntq_u8(vandq_u8(vld1q_u8(pp2.add(off)), bx)));
                        acc3 = vaddq_u8(acc3, vcntq_u8(vandq_u8(vld1q_u8(pp3.add(off)), bx)));
                    }
                    let sb = vaddvq_u16(vpaddlq_u8(acc_b)) as u32;
                    let s0 = vaddvq_u16(vpaddlq_u8(acc0)) as u32;
                    let s1 = vaddvq_u16(vpaddlq_u8(acc1)) as u32;
                    let s2 = vaddvq_u16(vpaddlq_u8(acc2)) as u32;
                    let s3 = vaddvq_u16(vpaddlq_u8(acc3)) as u32;
                    *out_pop_bx.get_unchecked_mut(i) = sb;
                    *out_weighted.get_unchecked_mut(i) = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
                }
            }
            return;
        }

        for i in 0..count {
            let c = &flat_codes[i * words_per_vec..(i + 1) * words_per_vec];
            let pc = c.as_ptr() as *const u8;
            let mut sum_b = vdupq_n_u32(0);
            let mut sum0 = vdupq_n_u32(0);
            let mut sum1 = vdupq_n_u32(0);
            let mut sum2 = vdupq_n_u32(0);
            let mut sum3 = vdupq_n_u32(0);
            let mut j = 0usize;
            while j + 2 <= words_per_vec {
                // SAFETY: `j + 2 <= words_per_vec` => `j * 8 + 16 <= words_per_vec * 8`.
                unsafe {
                    let off = j * 8;
                    let bx = vld1q_u8(pc.add(off));
                    sum_b = vpadalq_u16(sum_b, vpaddlq_u8(vcntq_u8(bx)));
                    sum0 = vpadalq_u16(
                        sum0,
                        vpaddlq_u8(vcntq_u8(vandq_u8(vld1q_u8(pp0.add(off)), bx))),
                    );
                    sum1 = vpadalq_u16(
                        sum1,
                        vpaddlq_u8(vcntq_u8(vandq_u8(vld1q_u8(pp1.add(off)), bx))),
                    );
                    sum2 = vpadalq_u16(
                        sum2,
                        vpaddlq_u8(vcntq_u8(vandq_u8(vld1q_u8(pp2.add(off)), bx))),
                    );
                    sum3 = vpadalq_u16(
                        sum3,
                        vpaddlq_u8(vcntq_u8(vandq_u8(vld1q_u8(pp3.add(off)), bx))),
                    );
                }
                j += 2;
            }
            let mut sb = vaddvq_u32(sum_b);
            let mut s0 = vaddvq_u32(sum0);
            let mut s1 = vaddvq_u32(sum1);
            let mut s2 = vaddvq_u32(sum2);
            let mut s3 = vaddvq_u32(sum3);
            while j < words_per_vec {
                let bx = c[j];
                sb += bx.count_ones();
                s0 += (p0[j] & bx).count_ones();
                s1 += (p1[j] & bx).count_ones();
                s2 += (p2[j] & bx).count_ones();
                s3 += (p3[j] & bx).count_ones();
                j += 1;
            }
            out_pop_bx[i] = sb;
            out_weighted[i] = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use floe_core::DistanceMetric;

    #[inline]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let total = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(total)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_product_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut i = 0usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees valid unaligned loads.
            unsafe {
                acc0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                    acc3,
                );
            }
            i += 32;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees valid unaligned loads.
            unsafe {
                acc0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            }
            i += 8;
        }

        let sum01 = _mm256_add_ps(acc0, acc1);
        let sum23 = _mm256_add_ps(acc2, acc3);
        let mut total = unsafe { hsum256_ps(_mm256_add_ps(sum01, sum23)) };
        while i < n {
            total += a[i] * b[i];
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn l2_squared_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut i = 0usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n` guarantees valid unaligned loads.
            unsafe {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
                acc0 = _mm256_fmadd_ps(d0, d0, acc0);

                let d1 = _mm256_sub_ps(
                    _mm256_loadu_ps(pa.add(i + 8)),
                    _mm256_loadu_ps(pb.add(i + 8)),
                );
                acc1 = _mm256_fmadd_ps(d1, d1, acc1);

                let d2 = _mm256_sub_ps(
                    _mm256_loadu_ps(pa.add(i + 16)),
                    _mm256_loadu_ps(pb.add(i + 16)),
                );
                acc2 = _mm256_fmadd_ps(d2, d2, acc2);

                let d3 = _mm256_sub_ps(
                    _mm256_loadu_ps(pa.add(i + 24)),
                    _mm256_loadu_ps(pb.add(i + 24)),
                );
                acc3 = _mm256_fmadd_ps(d3, d3, acc3);
            }
            i += 32;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees valid unaligned loads.
            unsafe {
                let d = _mm256_sub_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)));
                acc0 = _mm256_fmadd_ps(d, d, acc0);
            }
            i += 8;
        }

        let sum01 = _mm256_add_ps(acc0, acc1);
        let sum23 = _mm256_add_ps(acc2, acc3);
        let mut total = unsafe { hsum256_ps(_mm256_add_ps(sum01, sum23)) };
        while i < n {
            let d = a[i] - b[i];
            total += d * d;
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cosine_similarity_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();

        let mut dot0 = _mm256_setzero_ps();
        let mut dot1 = _mm256_setzero_ps();
        let mut na0 = _mm256_setzero_ps();
        let mut na1 = _mm256_setzero_ps();
        let mut nb0 = _mm256_setzero_ps();
        let mut nb1 = _mm256_setzero_ps();

        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` guarantees valid unaligned loads.
            unsafe {
                let a0 = _mm256_loadu_ps(pa.add(i));
                let b0 = _mm256_loadu_ps(pb.add(i));
                dot0 = _mm256_fmadd_ps(a0, b0, dot0);
                na0 = _mm256_fmadd_ps(a0, a0, na0);
                nb0 = _mm256_fmadd_ps(b0, b0, nb0);

                let a1 = _mm256_loadu_ps(pa.add(i + 8));
                let b1 = _mm256_loadu_ps(pb.add(i + 8));
                dot1 = _mm256_fmadd_ps(a1, b1, dot1);
                na1 = _mm256_fmadd_ps(a1, a1, na1);
                nb1 = _mm256_fmadd_ps(b1, b1, nb1);
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` guarantees valid unaligned loads.
            unsafe {
                let va = _mm256_loadu_ps(pa.add(i));
                let vb = _mm256_loadu_ps(pb.add(i));
                dot0 = _mm256_fmadd_ps(va, vb, dot0);
                na0 = _mm256_fmadd_ps(va, va, na0);
                nb0 = _mm256_fmadd_ps(vb, vb, nb0);
            }
            i += 8;
        }

        let mut dot = unsafe { hsum256_ps(_mm256_add_ps(dot0, dot1)) };
        let mut norm_a = unsafe { hsum256_ps(_mm256_add_ps(na0, na1)) };
        let mut norm_b = unsafe { hsum256_ps(_mm256_add_ps(nb0, nb1)) };
        while i < n {
            let x = a[i];
            let y = b[i];
            dot += x * y;
            norm_a += x * x;
            norm_b += y * y;
            i += 1;
        }

        let denom = norm_a.sqrt() * norm_b.sqrt();
        if denom == 0.0 || !denom.is_finite() {
            0.0
        } else {
            (dot / denom).clamp(-1.0, 1.0)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn score_fp32_batch_avx2(
        metric: DistanceMetric,
        query: &[f32],
        flat_vectors: &[f32],
        dim: usize,
        out: &mut [f32],
    ) {
        match metric {
            DistanceMetric::DotProduct => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let v = &flat_vectors[i * dim..(i + 1) * dim];
                    *slot = unsafe { dot_product_avx2(query, v) };
                }
            }
            DistanceMetric::L2 => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let v = &flat_vectors[i * dim..(i + 1) * dim];
                    *slot = -unsafe { l2_squared_avx2(query, v) };
                }
            }
            DistanceMetric::Cosine => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let v = &flat_vectors[i * dim..(i + 1) * dim];
                    *slot = unsafe { cosine_similarity_avx2(query, v) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bq_xor_popcount_avx2(a: &[u64], b: &[u64]) -> u32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr() as *const __m256i;
        let pb = b.as_ptr() as *const __m256i;

        let lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let low_mask = _mm256_set1_epi8(0x0F);
        let mut total_acc = _mm256_setzero_si256();

        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` guarantees 32 bytes valid in both slices.
            unsafe {
                let va = _mm256_loadu_si256(pa.add(i / 4));
                let vb = _mm256_loadu_si256(pb.add(i / 4));
                let x = _mm256_xor_si256(va, vb);
                let lo = _mm256_and_si256(x, low_mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
                let cnt = _mm256_add_epi8(
                    _mm256_shuffle_epi8(lookup, lo),
                    _mm256_shuffle_epi8(lookup, hi),
                );
                total_acc =
                    _mm256_add_epi64(total_acc, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
            }
            i += 4;
        }

        let hi128 = _mm256_extracti128_si256(total_acc, 1);
        let lo128 = _mm256_castsi256_si128(total_acc);
        let sum128 = _mm_add_epi64(lo128, hi128);
        let mut total = (_mm_extract_epi64(sum128, 0) + _mm_extract_epi64(sum128, 1)) as u32;

        while i < n {
            total += (a[i] ^ b[i]).count_ones();
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn bq_xor_popcount_batch_avx2(
        q_code: &[u64],
        flat_codes: &[u64],
        words_per_vec: usize,
        out: &mut [u32],
    ) {
        for (i, slot) in out.iter_mut().enumerate() {
            let c = &flat_codes[i * words_per_vec..(i + 1) * words_per_vec];
            *slot = unsafe { bq_xor_popcount_avx2(q_code, c) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn bq_and_popcount_4bit_batch_avx2(
        p0: &[u64],
        p1: &[u64],
        p2: &[u64],
        p3: &[u64],
        flat_codes: &[u64],
        words_per_vec: usize,
        out_weighted: &mut [u32],
        out_pop_bx: &mut [u32],
    ) {
        let lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2,
            3, 3, 4,
        );
        let low_mask = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_si256();

        let pop256 = |v: __m256i| -> __m256i {
            let lo = _mm256_and_si256(v, low_mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
            let cnt = _mm256_add_epi8(
                _mm256_shuffle_epi8(lookup, lo),
                _mm256_shuffle_epi8(lookup, hi),
            );
            _mm256_sad_epu8(cnt, zero)
        };

        let hsum64 = |acc: __m256i| -> u32 {
            let hi = _mm256_extracti128_si256(acc, 1);
            let lo = _mm256_castsi256_si128(acc);
            let s = _mm_add_epi64(lo, hi);
            (_mm_extract_epi64(s, 0) + _mm_extract_epi64(s, 1)) as u32
        };

        let pp0 = p0.as_ptr() as *const __m256i;
        let pp1 = p1.as_ptr() as *const __m256i;
        let pp2 = p2.as_ptr() as *const __m256i;
        let pp3 = p3.as_ptr() as *const __m256i;

        for i in 0..out_weighted.len() {
            let c = &flat_codes[i * words_per_vec..(i + 1) * words_per_vec];
            let pc = c.as_ptr() as *const __m256i;
            let mut acc_b = zero;
            let mut acc0 = zero;
            let mut acc1 = zero;
            let mut acc2 = zero;
            let mut acc3 = zero;
            let mut j = 0usize;
            while j + 4 <= words_per_vec {
                // SAFETY: `j + 4 <= words_per_vec` => 32 bytes valid.
                unsafe {
                    let k = j / 4;
                    let bx = _mm256_loadu_si256(pc.add(k));
                    acc_b = _mm256_add_epi64(acc_b, pop256(bx));
                    acc0 = _mm256_add_epi64(
                        acc0,
                        pop256(_mm256_and_si256(_mm256_loadu_si256(pp0.add(k)), bx)),
                    );
                    acc1 = _mm256_add_epi64(
                        acc1,
                        pop256(_mm256_and_si256(_mm256_loadu_si256(pp1.add(k)), bx)),
                    );
                    acc2 = _mm256_add_epi64(
                        acc2,
                        pop256(_mm256_and_si256(_mm256_loadu_si256(pp2.add(k)), bx)),
                    );
                    acc3 = _mm256_add_epi64(
                        acc3,
                        pop256(_mm256_and_si256(_mm256_loadu_si256(pp3.add(k)), bx)),
                    );
                }
                j += 4;
            }
            let mut sb = hsum64(acc_b);
            let mut s0 = hsum64(acc0);
            let mut s1 = hsum64(acc1);
            let mut s2 = hsum64(acc2);
            let mut s3 = hsum64(acc3);
            while j < words_per_vec {
                let bx = c[j];
                sb += bx.count_ones();
                s0 += (p0[j] & bx).count_ones();
                s1 += (p1[j] & bx).count_ones();
                s2 += (p2[j] & bx).count_ones();
                s3 += (p3[j] & bx).count_ones();
                j += 1;
            }
            out_pop_bx[i] = sb;
            out_weighted[i] = s0 + (s1 << 1) + (s2 << 2) + (s3 << 3);
        }
    }
}
