use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use floe_core::DistanceMetric;
use floe_index_vec::bq::padded_bits_for_dim;
use floe_index_vec::simd::{
    bq_and_popcount_4bit_batch_scalar, bq_and_popcount_4bit_batch_simd,
    bq_xor_popcount_batch_scalar, bq_xor_popcount_batch_simd, score_fp32_batch_scalar,
    score_fp32_batch_simd,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn bench_fp32_kernels(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let batch_size = 1000usize;

    for dim in [128usize, 768, 1536] {
        let query: Vec<f32> = (0..dim)
            .map(|_| rng.random_range(-1.0f32..1.0f32))
            .collect();
        let matrix: Vec<f32> = (0..batch_size * dim)
            .map(|_| rng.random_range(-1.0f32..1.0f32))
            .collect();
        let mut out = vec![0.0f32; batch_size];

        for (metric_name, metric) in [
            ("dot", DistanceMetric::DotProduct),
            ("l2", DistanceMetric::L2),
            ("cosine", DistanceMetric::Cosine),
        ] {
            let mut group = c.benchmark_group(format!("fp32_{metric_name}"));
            group.bench_with_input(BenchmarkId::new("scalar", dim), &dim, |b, &d| {
                b.iter(|| {
                    score_fp32_batch_scalar(
                        metric,
                        black_box(&query),
                        black_box(&matrix),
                        d,
                        black_box(&mut out),
                    );
                });
            });
            group.bench_with_input(BenchmarkId::new("simd", dim), &dim, |b, &d| {
                b.iter(|| {
                    score_fp32_batch_simd(
                        metric,
                        black_box(&query),
                        black_box(&matrix),
                        d,
                        black_box(&mut out),
                    );
                });
            });
            group.finish();
        }
    }
}

fn bench_bq_kernels(c: &mut Criterion) {
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let batch_size = 1000usize;

    for dim in [128usize, 768, 1536] {
        let padded_bits = padded_bits_for_dim(dim).expect("padded bits");
        let words = (padded_bits as usize) / 64;
        let q_code: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
        let flat_codes: Vec<u64> = (0..batch_size * words)
            .map(|_| rng.random::<u64>())
            .collect();
        let mut out = vec![0u32; batch_size];

        let mut group = c.benchmark_group("bq_xor_popcount");
        group.bench_with_input(BenchmarkId::new("scalar", padded_bits), &words, |b, &w| {
            b.iter(|| {
                bq_xor_popcount_batch_scalar(
                    black_box(&q_code),
                    black_box(&flat_codes),
                    w,
                    black_box(&mut out),
                );
            });
        });
        group.bench_with_input(BenchmarkId::new("simd", padded_bits), &words, |b, &w| {
            b.iter(|| {
                bq_xor_popcount_batch_simd(
                    black_box(&q_code),
                    black_box(&flat_codes),
                    w,
                    black_box(&mut out),
                );
            });
        });
        group.finish();

        let p0: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
        let p1: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
        let p2: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
        let p3: Vec<u64> = (0..words).map(|_| rng.random::<u64>()).collect();
        let mut out_w = vec![0u32; batch_size];
        let mut out_p = vec![0u32; batch_size];
        let mut g4 = c.benchmark_group("bq_and_popcount_4bit");
        g4.bench_with_input(BenchmarkId::new("scalar", padded_bits), &words, |b, &w| {
            b.iter(|| {
                bq_and_popcount_4bit_batch_scalar(
                    black_box(&p0),
                    black_box(&p1),
                    black_box(&p2),
                    black_box(&p3),
                    black_box(&flat_codes),
                    w,
                    black_box(&mut out_w),
                    black_box(&mut out_p),
                );
            });
        });
        g4.bench_with_input(BenchmarkId::new("simd", padded_bits), &words, |b, &w| {
            b.iter(|| {
                bq_and_popcount_4bit_batch_simd(
                    black_box(&p0),
                    black_box(&p1),
                    black_box(&p2),
                    black_box(&p3),
                    black_box(&flat_codes),
                    w,
                    black_box(&mut out_w),
                    black_box(&mut out_p),
                );
            });
        });
        g4.finish();
    }
}

criterion_group!(benches, bench_fp32_kernels, bench_bq_kernels);
criterion_main!(benches);
