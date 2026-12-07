use floe_core::DistanceMetric;
use floe_core::{FloeError, Result};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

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

/// Runs deterministic K-Means++ initialization + parallel Lloyd iterations over row-major `vectors`.
pub fn fit_kmeans(
    vectors: &[f32],
    dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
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

    // For Cosine, normalize working copies to unit length (spherical K-Means).
    // For L2 and DotProduct, cluster in Euclidean space so arithmetic mean centroids
    // minimize quantization error ||v - c|| and bound |<q, v> - <q, c>|.
    let work_vecs: Vec<f32> = match metric {
        DistanceMetric::Cosine => {
            let mut normalized = vectors.to_vec();
            normalized
                .par_chunks_exact_mut(dim)
                .for_each(normalize_in_place);
            normalized
        }
        DistanceMetric::L2 | DistanceMetric::DotProduct => vectors.to_vec(),
    };

    let mut centroids = init_kmeans_pp(&work_vecs, n, dim, k, config.seed);
    let mut assignments = vec![0u32; n];
    let mut counts = vec![0usize; k];
    let mut iterations_run = 0usize;

    let max_iters = config.max_iters.max(1);
    for iter in 0..max_iters {
        iterations_run = iter + 1;

        let new_assignments: Vec<u32> = work_vecs
            .par_chunks_exact(dim)
            .map(|v| nearest_centroid_idx(v, &centroids, k, dim))
            .collect();

        let mut changed = 0usize;
        counts.fill(0);
        for (i, &c) in new_assignments.iter().enumerate() {
            if assignments[i] != c || iter == 0 {
                changed += 1;
            }
            assignments[i] = c;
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
            for (i, &c) in assignments.iter().enumerate() {
                if c as usize == largest_c {
                    let v = &work_vecs[i * dim..(i + 1) * dim];
                    let d = sq_l2(v, largest_centroid);
                    if d > farthest_dist {
                        farthest_dist = d;
                        farthest_idx = Some(i);
                    }
                }
            }

            if let Some(idx) = farthest_idx {
                assignments[idx] = empty_c as u32;
                counts[largest_c] -= 1;
                counts[empty_c] += 1;
                centroids[empty_c * dim..(empty_c + 1) * dim]
                    .copy_from_slice(&work_vecs[idx * dim..(idx + 1) * dim]);
                split_occurred = true;
            }
        }

        // Build deterministic per-cluster member lists so parallel centroid reduction is bit-exact.
        let mut members: Vec<Vec<usize>> = counts.iter().map(|&c| Vec::with_capacity(c)).collect();
        for (i, &c) in assignments.iter().enumerate() {
            members[c as usize].push(i);
        }

        let normalize_centroids = matches!(metric, DistanceMetric::Cosine);
        centroids
            .par_chunks_exact_mut(dim)
            .enumerate()
            .for_each(|(c, centroid_out)| {
                let cluster_members = &members[c];
                if cluster_members.is_empty() {
                    return;
                }
                let mut acc = vec![0.0f64; dim];
                for &doc_idx in cluster_members {
                    let v = &work_vecs[doc_idx * dim..(doc_idx + 1) * dim];
                    for (a, &x) in acc.iter_mut().zip(v.iter()) {
                        *a += x as f64;
                    }
                }
                let inv = 1.0 / (cluster_members.len() as f64);
                for (out, a) in centroid_out.iter_mut().zip(acc.iter()) {
                    *out = (*a * inv) as f32;
                }
                if normalize_centroids {
                    normalize_in_place(centroid_out);
                }
            });

        if changed == 0 && !split_occurred {
            break;
        }
    }

    let cluster_sizes = counts.into_iter().map(|c| c as u32).collect();

    Ok(KMeansResult {
        cluster_count: k as u32,
        vector_dim: dim,
        centroids,
        assignments,
        cluster_sizes,
        iterations_run,
    })
}

fn init_kmeans_pp(work_vecs: &[f32], n: usize, dim: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut centroids = Vec::with_capacity(k * dim);

    let first_idx = rng.random_range(0..n);
    centroids.extend_from_slice(&work_vecs[first_idx * dim..(first_idx + 1) * dim]);

    let mut min_dist_sq = vec![f32::INFINITY; n];

    for c_idx in 1..k {
        let last_centroid = &centroids[(c_idx - 1) * dim..c_idx * dim];
        min_dist_sq
            .par_iter_mut()
            .zip(work_vecs.par_chunks_exact(dim))
            .for_each(|(min_d, v)| {
                let d = sq_l2(v, last_centroid);
                if d < *min_d {
                    *min_d = d;
                }
            });

        let total: f64 = min_dist_sq
            .iter()
            .map(|&d| {
                if d.is_finite() && d > 0.0 {
                    d as f64
                } else {
                    0.0
                }
            })
            .sum();

        let chosen = if total > 0.0 && total.is_finite() {
            let target = rng.random_range(0.0..total);
            let mut acc = 0.0f64;
            let mut picked = None;
            for (i, &d) in min_dist_sq.iter().enumerate() {
                if d.is_finite() && d > 0.0 {
                    acc += d as f64;
                    if acc >= target {
                        picked = Some(i);
                        break;
                    }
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
fn nearest_centroid_idx(v: &[f32], centroids: &[f32], k: usize, dim: usize) -> u32 {
    let mut best_c = 0usize;
    let mut best_dist = f32::INFINITY;
    for c in 0..k {
        let centroid = &centroids[c * dim..(c + 1) * dim];
        let d = sq_l2(v, centroid);
        if d < best_dist {
            best_dist = d;
            best_c = c;
        }
    }
    best_c as u32
}

#[inline]
fn sq_l2(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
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
