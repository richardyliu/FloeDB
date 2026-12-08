use std::borrow::Cow;

use floe_core::DistanceMetric;
use floe_core::{FloeError, Result};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::simd::l2_squared_simd;

/// Default minimum number of vectors sampled for K-Means training when `N > S`.
pub const DEFAULT_KMEANS_SAMPLE_MIN: usize = 65_536;

/// Default number of training samples per cluster (`S = max(min_samples, samples_per_cluster * K)`).
pub const DEFAULT_KMEANS_SAMPLE_PER_CLUSTER: usize = 64;

const KMEANS_SAMPLE_SEED_MIX: u64 = 0x4B4D_534D_504C_0001;
const GEMM_TILE_ROWS: usize = 512;
const INIT_CHUNK_ROWS: usize = 1024;

/// Subsampling configuration for [`fit_kmeans_with_sampling`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KMeansSampleConfig {
    pub min_samples: usize,
    pub samples_per_cluster: usize,
    pub max_samples: Option<usize>,
}

impl Default for KMeansSampleConfig {
    fn default() -> Self {
        Self {
            min_samples: DEFAULT_KMEANS_SAMPLE_MIN,
            samples_per_cluster: DEFAULT_KMEANS_SAMPLE_PER_CLUSTER,
            max_samples: None,
        }
    }
}

/// Configuration for K-Means IVF clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IvfBuildConfig {
    /// Explicit number of clusters. When `None`, [`default_cluster_count`] is used.
    pub cluster_count: Option<u32>,
    /// Maximum Lloyd refinement iterations.
    pub max_iters: usize,
    /// Deterministic PRNG seed for K-Means++ initialization.
    pub seed: u64,
}

impl Default for IvfBuildConfig {
    fn default() -> Self {
        Self {
            cluster_count: None,
            max_iters: 25,
            seed: 0x5EED_F10E_0000_0001,
        }
    }
}

/// Output of K-Means clustering over a vector dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct KMeansResult {
    pub cluster_count: u32,
    pub vector_dim: usize,
    /// Row-major centroids of length `cluster_count * vector_dim`.
    pub centroids: Vec<f32>,
    /// Cluster assignment `0..cluster_count` for each input vector.
    pub assignments: Vec<u32>,
    /// Number of vectors assigned to each cluster.
    pub cluster_sizes: Vec<u32>,
    /// Number of Lloyd iterations executed.
    pub iterations_run: usize,
}

/// Computes a balanced default cluster count for `doc_count` documents:
/// - `0` docs -> `0` clusters
/// - `1..=1024` docs -> `round(sqrt(N))` clamped to `[1, N]`
/// - `> 1024` docs -> `max(round(N / 128), 2 * round(sqrt(N)))` clamped to `[1, min(N, 2048)]`
///
/// At 100k docs this yields `K = 781` (`n_probe = 16` => 2.05%, `n_probe = 32` => 4.10%, < 5%).
/// At 500k–1M docs this yields `K = 2048` (`n_probe = 16` => 0.78%, `n_probe = 32` => 1.56%).
pub fn default_cluster_count(doc_count: usize) -> u32 {
    if doc_count == 0 {
        return 0;
    }
    if doc_count <= 1024 {
        let k = (doc_count as f64).sqrt().round() as usize;
        return k.clamp(1, doc_count) as u32;
    }
    let div128 = (doc_count as f64 / 128.0).round() as usize;
    let sqrt2 = ((doc_count as f64).sqrt().round() as usize).saturating_mul(2);
    div128.max(sqrt2).clamp(1, doc_count.min(2048)) as u32
}

/// Runs deterministic subsampled K-Means++ initialization + GEMM-accelerated parallel Lloyd
/// iterations, followed by a single full parallel GEMM assignment pass over all `vectors`.
///
/// Uses [`KMeansSampleConfig::default()`] (`S = min(N, max(65_536, 64 * K))`), so datasets with
/// `N <= S` execute exact full-dataset K-Means.
pub fn fit_kmeans(
    vectors: &[f32],
    dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
) -> Result<KMeansResult> {
    fit_kmeans_with_sampling(
        vectors,
        dim,
        metric,
        config,
        Some(KMeansSampleConfig::default()),
    )
}

/// Runs deterministic K-Means++ initialization + GEMM-accelerated parallel Lloyd iterations
/// with explicit subsampling control (`None` disables subsampling and trains on all `N` vectors).
pub fn fit_kmeans_with_sampling(
    vectors: &[f32],
    dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
    sampling: Option<KMeansSampleConfig>,
) -> Result<KMeansResult> {
    if dim == 0 {
        return Err(FloeError::InvalidQuery(
            "vector_dim must be greater than 0".to_string(),
        ));
    }
    if !vectors.len().is_multiple_of(dim) {
        return Err(FloeError::InvalidQuery(format!(
            "vectors length {} is not divisible by vector_dim {dim}",
            vectors.len()
        )));
    }
    let n = vectors.len() / dim;
    if n == 0 {
        return Ok(KMeansResult {
            cluster_count: 0,
            vector_dim: dim,
            centroids: Vec::new(),
            assignments: Vec::new(),
            cluster_sizes: Vec::new(),
            iterations_run: 0,
        });
    }

    let k = match config.cluster_count {
        Some(0) => {
            return Err(FloeError::InvalidQuery(
                "cluster_count must be >= 1 for non-empty dataset".to_string(),
            ));
        }
        Some(c) => (c as usize).min(n),
        None => (default_cluster_count(n) as usize).clamp(1, n),
    };

    let s = match sampling {
        Some(sc) => {
            let mut target = sc.min_samples.max(sc.samples_per_cluster.saturating_mul(k));
            if let Some(max_s) = sc.max_samples {
                target = target.min(max_s);
            }
            n.min(target.max(k))
        }
        None => n,
    };

    // For Cosine, normalize working copies to unit length (spherical K-Means).
    // For L2 and DotProduct, cluster in Euclidean space so arithmetic mean centroids
    // minimize quantization error ||v - c|| and bound |<q, v> - <q, c>|.
    let is_cosine = matches!(metric, DistanceMetric::Cosine);
    let train_vecs: Cow<'_, [f32]> = if s == n {
        if is_cosine {
            let mut normalized = vectors.to_vec();
            normalized
                .par_chunks_exact_mut(dim)
                .for_each(normalize_in_place);
            Cow::Owned(normalized)
        } else {
            Cow::Borrowed(vectors)
        }
    } else {
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed ^ KMEANS_SAMPLE_SEED_MIX);
        let mut indices: Vec<usize> = (0..n).collect();
        for i in 0..s {
            let j = rng.random_range(i..n);
            indices.swap(i, j);
        }
        indices.truncate(s);

        let mut sampled = vec![0.0f32; s * dim];
        sampled
            .par_chunks_exact_mut(dim)
            .zip(indices.par_iter())
            .for_each(|(dst, &src_idx)| {
                dst.copy_from_slice(&vectors[src_idx * dim..(src_idx + 1) * dim]);
                if is_cosine {
                    normalize_in_place(dst);
                }
            });
        Cow::Owned(sampled)
    };

    let mut centroids = init_kmeans_pp(&train_vecs, s, dim, k, config.seed);
    let mut train_assignments = vec![0u32; s];
    let mut new_assignments = vec![0u32; s];
    let mut counts = vec![0usize; k];
    let mut offsets = vec![0usize; k + 1];
    let mut cursors = vec![0usize; k];
    let mut flat_members = vec![0usize; s];
    let mut iterations_run = 0usize;

    let max_iters = config.max_iters.max(1);
    for iter in 0..max_iters {
        iterations_run = iter + 1;

        assign_clusters_gemm(&train_vecs, dim, &centroids, k, false, &mut new_assignments);

        let mut changed = 0usize;
        counts.fill(0);
        for i in 0..s {
            let c = new_assignments[i];
            if train_assignments[i] != c || iter == 0 {
                changed += 1;
            }
            train_assignments[i] = c;
            counts[c as usize] += 1;
        }

        let mut split_occurred = false;
        // Gracefully handle empty clusters by splitting the largest cluster at its farthest vector.
        for empty_c in 0..k {
            if counts[empty_c] != 0 {
                continue;
            }
            let Some((largest_c, &largest_count)) = counts
                .iter()
                .enumerate()
                .max_by(|(ia, ca), (ib, cb)| ca.cmp(cb).then_with(|| ib.cmp(ia)))
            else {
                break;
            };
            if largest_count <= 1 {
                break;
            }

            let largest_centroid = &centroids[largest_c * dim..(largest_c + 1) * dim];
            let mut farthest_idx = None;
            let mut farthest_dist = -1.0f32;
            for (i, &c) in train_assignments.iter().enumerate() {
                if c as usize == largest_c {
                    let v = &train_vecs[i * dim..(i + 1) * dim];
                    let d = l2_squared_simd(v, largest_centroid);
                    if d > farthest_dist {
                        farthest_dist = d;
                        farthest_idx = Some(i);
                    }
                }
            }

            if let Some(idx) = farthest_idx {
                train_assignments[idx] = empty_c as u32;
                counts[largest_c] -= 1;
                counts[empty_c] += 1;
                centroids[empty_c * dim..(empty_c + 1) * dim]
                    .copy_from_slice(&train_vecs[idx * dim..(idx + 1) * dim]);
                split_occurred = true;
            }
        }

        // Build deterministic CSR cluster member lists so parallel centroid reduction is bit-exact.
        let mut running = 0usize;
        for c in 0..k {
            offsets[c] = running;
            cursors[c] = running;
            running += counts[c];
        }
        offsets[k] = running;
        for (i, &c) in train_assignments.iter().enumerate() {
            let cu = c as usize;
            flat_members[cursors[cu]] = i;
            cursors[cu] += 1;
        }

        centroids
            .par_chunks_exact_mut(dim)
            .enumerate()
            .for_each_init(
                || vec![0.0f64; dim],
                |acc, (c, centroid_out)| {
                    let start = offsets[c];
                    let end = offsets[c + 1];
                    if start == end {
                        return;
                    }
                    acc.fill(0.0);
                    for &doc_idx in &flat_members[start..end] {
                        let v = &train_vecs[doc_idx * dim..(doc_idx + 1) * dim];
                        for (a, &x) in acc.iter_mut().zip(v.iter()) {
                            *a += x as f64;
                        }
                    }
                    let inv = 1.0 / ((end - start) as f64);
                    for (out, &a) in centroid_out.iter_mut().zip(acc.iter()) {
                        *out = (a * inv) as f32;
                    }
                    if is_cosine {
                        normalize_in_place(centroid_out);
                    }
                },
            );

        if changed == 0 && !split_occurred {
            break;
        }
    }

    let (assignments, cluster_sizes) = if s == n {
        let sizes = counts.into_iter().map(|c| c as u32).collect();
        (train_assignments, sizes)
    } else {
        let mut full_assignments = vec![0u32; n];
        assign_clusters_gemm(
            vectors,
            dim,
            &centroids,
            k,
            is_cosine,
            &mut full_assignments,
        );
        let mut sizes = vec![0u32; k];
        for &c in &full_assignments {
            sizes[c as usize] += 1;
        }
        (full_assignments, sizes)
    };

    Ok(KMeansResult {
        cluster_count: k as u32,
        vector_dim: dim,
        centroids,
        assignments,
        cluster_sizes,
        iterations_run,
    })
}

/// Assigns every row in `vectors` (`n x dim`) to its nearest centroid in `centroids` (`k x dim`)
/// using cache-tiled `matrixmultiply::sgemm` parallelized across `B = 512` row tiles with `rayon`.
///
/// Minimizing `||x - c||^2 = ||x||^2 - 2(<x, c> - 0.5 * ||c||^2)` is equivalent to maximizing
/// `<x, c> - 0.5 * ||c||^2`, avoiding `||x||^2` computation and catastrophic cancellation.
fn assign_clusters_gemm(
    vectors: &[f32],
    dim: usize,
    centroids: &[f32],
    k: usize,
    normalize_rows: bool,
    assignments: &mut [u32],
) {
    if assignments.is_empty() || dim == 0 || k == 0 {
        return;
    }

    let c_half_norm_sq: Vec<f32> = centroids
        .chunks_exact(dim)
        .map(|c| {
            let norm_sq: f64 = c.iter().map(|&x| (x as f64) * (x as f64)).sum();
            (0.5 * norm_sq) as f32
        })
        .collect();

    assignments
        .par_chunks_mut(GEMM_TILE_ROWS)
        .zip(vectors.par_chunks(GEMM_TILE_ROWS * dim))
        .for_each_init(
            || {
                let norm_buf = if normalize_rows {
                    vec![0.0f32; GEMM_TILE_ROWS * dim]
                } else {
                    Vec::new()
                };
                (vec![0.0f32; GEMM_TILE_ROWS * k], norm_buf)
            },
            |(out_buf, norm_buf), (assign_tile, vec_tile)| {
                let m = assign_tile.len();
                let x_slice: &[f32] = if normalize_rows {
                    let needed = m * dim;
                    norm_buf[..needed].copy_from_slice(vec_tile);
                    for row in norm_buf[..needed].chunks_exact_mut(dim) {
                        normalize_in_place(row);
                    }
                    &norm_buf[..needed]
                } else {
                    vec_tile
                };

                // SAFETY:
                // - `m > 0`, `dim > 0`, `k > 0`.
                // - `x_slice` has length `m * dim` (row-major: rsa = dim, csa = 1).
                // - `centroids` has length `k * dim`, viewed transposed as `dim x k`
                //   (rsb = 1, csb = dim).
                // - `out_buf` has length >= `m * k` (row-major: rsc = k, csc = 1) and does not
                //   alias `x_slice` or `centroids`.
                unsafe {
                    matrixmultiply::sgemm(
                        m,
                        dim,
                        k,
                        1.0,
                        x_slice.as_ptr(),
                        dim as isize,
                        1,
                        centroids.as_ptr(),
                        1,
                        dim as isize,
                        0.0,
                        out_buf.as_mut_ptr(),
                        k as isize,
                        1,
                    );
                }

                for r in 0..m {
                    let row = &out_buf[r * k..(r + 1) * k];
                    let mut best_c = 0usize;
                    let mut best_score = f32::NEG_INFINITY;
                    for (c, (&dot, &half_norm)) in row.iter().zip(c_half_norm_sq.iter()).enumerate()
                    {
                        let score = dot - half_norm;
                        if score > best_score {
                            best_score = score;
                            best_c = c;
                        }
                    }
                    assign_tile[r] = best_c as u32;
                }
            },
        );
}

fn init_kmeans_pp(work_vecs: &[f32], n: usize, dim: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut centroids = Vec::with_capacity(k * dim);

    let first_idx = rng.random_range(0..n);
    centroids.extend_from_slice(&work_vecs[first_idx * dim..(first_idx + 1) * dim]);

    let mut min_dist_sq = vec![f32::INFINITY; n];
    let num_chunks = n.div_ceil(INIT_CHUNK_ROWS);
    let mut chunk_sums = vec![0.0f64; num_chunks];

    for c_idx in 1..k {
        let last_centroid = &centroids[(c_idx - 1) * dim..c_idx * dim];
        min_dist_sq
            .par_chunks_mut(INIT_CHUNK_ROWS)
            .zip(work_vecs.par_chunks(INIT_CHUNK_ROWS * dim))
            .zip(chunk_sums.par_iter_mut())
            .for_each(|((dist_chunk, vec_chunk), chunk_sum)| {
                let mut sum = 0.0f64;
                for (min_d, v) in dist_chunk.iter_mut().zip(vec_chunk.chunks_exact(dim)) {
                    let d = l2_squared_simd(v, last_centroid);
                    if d < *min_d {
                        *min_d = d;
                    }
                    let cur = *min_d;
                    if cur.is_finite() && cur > 0.0 {
                        sum += cur as f64;
                    }
                }
                *chunk_sum = sum;
            });

        let total: f64 = chunk_sums.iter().sum();

        let chosen = if total > 0.0 && total.is_finite() {
            let target = rng.random_range(0.0..total);
            let mut acc = 0.0f64;
            let mut picked = None;
            for (chunk_idx, &c_sum) in chunk_sums.iter().enumerate() {
                if acc + c_sum < target {
                    acc += c_sum;
                    continue;
                }
                let start = chunk_idx * INIT_CHUNK_ROWS;
                let end = (start + INIT_CHUNK_ROWS).min(n);
                for (offset, &d) in min_dist_sq[start..end].iter().enumerate() {
                    if d.is_finite() && d > 0.0 {
                        acc += d as f64;
                        if acc >= target {
                            picked = Some(start + offset);
                            break;
                        }
                    }
                }
                if picked.is_some() {
                    break;
                }
            }
            picked.unwrap_or_else(|| {
                min_dist_sq
                    .iter()
                    .rposition(|&d| d.is_finite() && d > 0.0)
                    .unwrap_or(c_idx % n)
            })
        } else {
            rng.random_range(0..n)
        };

        centroids.extend_from_slice(&work_vecs[chosen * dim..(chosen + 1) * dim]);
    }

    centroids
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
    use super::*;

    fn brute_nearest_centroid(v: &[f32], centroids: &[f32], k: usize, dim: usize) -> u32 {
        let mut best_c = 0usize;
        let mut best_dist = f32::INFINITY;
        for c in 0..k {
            let centroid = &centroids[c * dim..(c + 1) * dim];
            let mut sum = 0.0f32;
            for (&x, &y) in v.iter().zip(centroid.iter()) {
                let d = x - y;
                sum += d * d;
            }
            if sum < best_dist {
                best_dist = sum;
                best_c = c;
            }
        }
        best_c as u32
    }

    #[test]
    fn gemm_assignment_matches_brute_force_across_tile_boundaries() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x1234_5678);
        for (n, dim, k) in [(1, 1, 1), (511, 13, 7), (512, 64, 16), (1100, 128, 33)] {
            let vectors: Vec<f32> = (0..n * dim)
                .map(|_| rng.random_range(-2.0f32..2.0f32))
                .collect();
            let centroids: Vec<f32> = (0..k * dim)
                .map(|_| rng.random_range(-2.0f32..2.0f32))
                .collect();

            let mut gemm_out = vec![0u32; n];
            assign_clusters_gemm(&vectors, dim, &centroids, k, false, &mut gemm_out);

            for i in 0..n {
                let v = &vectors[i * dim..(i + 1) * dim];
                let expected = brute_nearest_centroid(v, &centroids, k, dim);
                if gemm_out[i] != expected {
                    // Allow exact tie up to 1e-5 floating-point tolerance between sgemm and L2.
                    let c_gemm =
                        &centroids[gemm_out[i] as usize * dim..(gemm_out[i] as usize + 1) * dim];
                    let c_exp = &centroids[expected as usize * dim..(expected as usize + 1) * dim];
                    let d_gemm = l2_squared_simd(v, c_gemm);
                    let d_exp = l2_squared_simd(v, c_exp);
                    assert!(
                        (d_gemm - d_exp).abs() <= 1e-4 * d_exp.abs().max(1.0),
                        "n={n} dim={dim} k={k} i={i}: gemm={} (d={d_gemm}) != exp={expected} (d={d_exp})",
                        gemm_out[i]
                    );
                }
            }
        }
    }

    #[test]
    fn subsampled_kmeans_is_deterministic_and_accurate() {
        let dim = 32usize;
        let true_k = 16usize;
        let n = 1500usize;
        let mut rng = ChaCha8Rng::seed_from_u64(999);

        let mut centers = vec![0.0f32; true_k * dim];
        for c in 0..true_k {
            centers[c * dim + (c % dim)] = 10.0;
            centers[c * dim + ((c * 3 + 1) % dim)] = -5.0;
        }

        let mut vectors = Vec::with_capacity(n * dim);
        for i in 0..n {
            let c = i % true_k;
            for d in 0..dim {
                vectors.push(centers[c * dim + d] + rng.random_range(-0.15f32..0.15f32));
            }
        }

        let cfg = IvfBuildConfig {
            cluster_count: Some(true_k as u32),
            max_iters: 15,
            seed: 42,
        };
        let sample_cfg = Some(KMeansSampleConfig {
            min_samples: 256,
            samples_per_cluster: 16,
            max_samples: None,
        });

        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let res1 = fit_kmeans_with_sampling(&vectors, dim, metric, cfg, sample_cfg).unwrap();
            let res2 = fit_kmeans_with_sampling(&vectors, dim, metric, cfg, sample_cfg).unwrap();
            assert_eq!(res1, res2, "subsampled kmeans must be deterministic");
            assert_eq!(res1.cluster_count, true_k as u32);
            assert_eq!(res1.assignments.len(), n);
            assert_eq!(res1.cluster_sizes.iter().sum::<u32>(), n as u32);

            if matches!(metric, DistanceMetric::Cosine) {
                for c in 0..true_k {
                    let cen = &res1.centroids[c * dim..(c + 1) * dim];
                    let norm: f32 = cen.iter().map(|x| x * x).sum::<f32>().sqrt();
                    assert!(
                        (norm - 1.0).abs() < 1e-4,
                        "cosine centroid {c} not normalized: {norm}"
                    );
                }
            }
        }

        // When N <= S, default sampling matches sampling=None bit-for-bit.
        let small_n = 200usize;
        let small_vecs = &vectors[..small_n * dim];
        let res_default = fit_kmeans(small_vecs, dim, DistanceMetric::L2, cfg).unwrap();
        let res_full =
            fit_kmeans_with_sampling(small_vecs, dim, DistanceMetric::L2, cfg, None).unwrap();
        assert_eq!(res_default, res_full);
    }

    #[test]
    fn kmeans_edge_cases_and_tiny_sample_config() {
        assert!(fit_kmeans(&[], 0, DistanceMetric::L2, IvfBuildConfig::default()).is_err());
        assert!(fit_kmeans(
            &[1.0, 2.0, 3.0],
            2,
            DistanceMetric::L2,
            IvfBuildConfig::default()
        )
        .is_err());

        let empty = fit_kmeans(&[], 4, DistanceMetric::L2, IvfBuildConfig::default()).unwrap();
        assert_eq!(empty.cluster_count, 0);
        assert!(empty.centroids.is_empty());

        let single_cluster_cfg = IvfBuildConfig {
            cluster_count: Some(1),
            max_iters: 5,
            seed: 7,
        };
        let vecs = vec![1.0f32; 20 * 4];
        let res = fit_kmeans(&vecs, 4, DistanceMetric::L2, single_cluster_cfg).unwrap();
        assert_eq!(res.cluster_count, 1);
        assert_eq!(res.cluster_sizes, vec![20]);

        // Even with max_samples smaller than k, s clamps safely to k.
        let tiny_sample = Some(KMeansSampleConfig {
            min_samples: 2,
            samples_per_cluster: 1,
            max_samples: Some(2),
        });
        let res_tiny = fit_kmeans_with_sampling(
            &vecs,
            4,
            DistanceMetric::L2,
            IvfBuildConfig {
                cluster_count: Some(5),
                max_iters: 5,
                seed: 7,
            },
            tiny_sample,
        )
        .unwrap();
        assert_eq!(res_tiny.cluster_count, 5);
        assert_eq!(res_tiny.cluster_sizes.iter().sum::<u32>(), 20);
    }
}
