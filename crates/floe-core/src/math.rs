use crate::DistanceMetric;

/// Computes dot product `<a, b>`.
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Computes cosine similarity `<a, b> / (||a|| * ||b||)` in `[-1.0, 1.0]`.
/// Returns `0.0` if either vector has zero (or non-finite) norm.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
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

/// Computes negated squared L2 distance `-||a - b||^2` (higher is closer, `<= 0.0`).
pub fn neg_l2_squared(a: &[f32], b: &[f32]) -> f32 {
    let sq: f32 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum();
    -sq
}

/// Computes higher-is-better similarity score according to `metric`.
pub fn score_vector(metric: DistanceMetric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        DistanceMetric::Cosine => cosine_similarity(a, b),
        DistanceMetric::DotProduct => dot_product(a, b),
        DistanceMetric::L2 => neg_l2_squared(a, b),
    }
}
