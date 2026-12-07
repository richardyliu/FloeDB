use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use floe_bench::datasets::{fetch_sift1m, DEFAULT_SIFT1M_DIR};
use floe_bench::step1::{run_step1_benchmark, write_step1_outputs, Step1BenchConfig};
use floe_bench::step2::{run_step2_benchmark, write_step2_outputs, Step2BenchConfig};
use floe_bench::step3::{run_step3_benchmark, write_step3_outputs, Step3BenchConfig};
use floe_bench::step4::{run_step4_benchmark, write_step4_outputs, Step4BenchConfig};
use floe_bench::step5::{run_step5_benchmark, write_step5_outputs, Step5BenchConfig};
use floe_bench::step6::{run_step6_benchmark, write_step6_outputs, Step6BenchConfig};
use floe_bench::v07::{run_v07_real_benchmark, write_v07_outputs, V07BenchConfig};
use floe_core::DistanceMetric;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMetric {
    L2,
    Cosine,
    Dot,
}

impl From<CliMetric> for DistanceMetric {
    fn from(value: CliMetric) -> Self {
        match value {
            CliMetric::L2 => DistanceMetric::L2,
            CliMetric::Cosine => DistanceMetric::Cosine,
            CliMetric::Dot => DistanceMetric::DotProduct,
        }
    }
}

#[derive(Debug, Subcommand)]
enum DatasetCommands {
    /// Download and verify the official TEXMEX SIFT-1M dataset into the local cache directory.
    FetchSift1m {
        /// Local cache directory for `sift_base.fvecs`, `sift_query.fvecs`, `sift_groundtruth.ivecs`.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        cache_dir: PathBuf,
    },
}

#[derive(Debug, Parser)]
#[command(
    name = "floe-bench",
    about = "Floe benchmark runner and adversarial QA CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run Step 1 (v0.1-wal) write contention and brute-force WAL query benchmarks.
    Step1 {
        /// Output directory for step1_wal.csv and step1_wal.json.
        #[arg(long, default_value = "docs/bench_data")]
        output_dir: PathBuf,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 20261206)]
        seed: u64,
        /// Number of concurrent writer tasks.
        #[arg(long, default_value_t = 64)]
        writers: usize,
        /// Total mixed write ops across all writers.
        #[arg(long, default_value_t = 10_000)]
        total_write_ops: usize,
        /// Document count for the brute-force WAL query benchmark.
        #[arg(long, default_value_t = 10_000)]
        query_doc_count: usize,
        /// Vector dimensionality.
        #[arg(long, default_value_t = 128)]
        vector_dim: usize,
    },
    /// Run Step 2 (v0.2-ivf) 2-RTT IVF clustering Recall@10 vs n_probe benchmark.
    Step2 {
        /// Output directory for step2_ivf_curve.csv and step2_ivf_curve.json.
        #[arg(long, default_value = "docs/bench_data")]
        output_dir: PathBuf,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026120602)]
        seed: u64,
        /// Number of vectors to index (>= 100,000).
        #[arg(long, default_value_t = 100_000)]
        doc_count: usize,
        /// Vector dimensionality.
        #[arg(long, default_value_t = 128)]
        vector_dim: usize,
        /// Synthetic RTT in milliseconds injected per ObjectStore call.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
        /// Number of cold queries per n_probe point.
        #[arg(long, default_value_t = 25)]
        queries: usize,
    },
    /// Run Step 3 (v0.3-cache) 3-tier Pufferfish latency staircase, Singleflight, and 3-node failover benchmarks.
    Step3 {
        /// Output directory for step3_pufferfish.csv and step3_pufferfish.json.
        #[arg(long, default_value = "docs/bench_data")]
        output_dir: PathBuf,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026120603)]
        seed: u64,
        /// Number of vectors to index (>= 500,000).
        #[arg(long, default_value_t = 500_000)]
        doc_count: usize,
        /// Vector dimensionality.
        #[arg(long, default_value_t = 128)]
        vector_dim: usize,
        /// Synthetic RTT in milliseconds injected per ObjectStore call.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
        /// Number of queries per tier.
        #[arg(long, default_value_t = 20)]
        queries: usize,
        /// Cache chunk size in bytes.
        #[arg(long, default_value_t = 128 * 1024)]
        chunk_size: u64,
    },
    /// Run Step 4 (v0.4-spfresh-bq) BQ footprint, oversampling curve, and SPFresh streaming benchmarks.
    Step4 {
        /// Output directory for step4_bq_simd.csv and step4_bq_simd.json.
        #[arg(long, default_value = "docs/bench_data")]
        output_dir: PathBuf,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026120604)]
        seed: u64,
        /// Document count for the BQ oversampling curve.
        #[arg(long, default_value_t = 100_000)]
        oversample_doc_count: usize,
        /// Synthetic RTT in milliseconds injected per ObjectStore call.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
    },
    /// Run Step 5 (v0.5-hybrid) selectivity curve, BM25 Block-Max WAND, and Hybrid RRF benchmarks.
    Step5 {
        /// Output directory for step5_hybrid.csv and step5_hybrid.json.
        #[arg(long, default_value = "docs/bench_data")]
        output_dir: PathBuf,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026120605)]
        seed: u64,
        /// Document count (>= 100,000).
        #[arg(long, default_value_t = 100_000)]
        doc_count: usize,
        /// Vector dimensionality.
        #[arg(long, default_value_t = 128)]
        vector_dim: usize,
        /// IVF cluster count (K >= 512).
        #[arg(long, default_value_t = 781)]
        cluster_count: u32,
        /// Synthetic RTT in milliseconds injected per ObjectStore call.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
        /// Number of queries per point.
        #[arg(long, default_value_t = 20)]
        queries: usize,
    },
    /// Run Step 6 (v0.6-branch-bench) full CoW branching, GC, 500k E2E curve, and cloud cost suite.
    Step6 {
        /// Output directory for step6_final.csv, step6_final.json, and step6_final.md.
        #[arg(long, default_value = "docs/bench_data")]
        output_dir: PathBuf,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026120606)]
        seed: u64,
        /// Document count for E2E 500k-1M curve.
        #[arg(long, default_value_t = 500_000)]
        e2e_doc_count: usize,
        /// Synthetic RTT in milliseconds injected per ObjectStore call.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
        /// Number of queries per workload/tier.
        #[arg(long, default_value_t = 15)]
        queries: usize,
    },
    /// Dataset management commands (e.g., fetching and verifying TEXMEX SIFT-1M).
    Dataset {
        #[command(subcommand)]
        command: DatasetCommands,
    },
    /// Run v0.7 production-hardening real-world benchmark suite (SIFT-1M / real embeddings, Range-BQ A/B, SPFresh WA, Shared-Cluster GC).
    V07RealBench {
        /// Output directory for v07_real_bench.{csv,json,md}, v07_bq_comparison.{csv,json}, and v07_spfresh_wa.{csv,json}.
        #[arg(long, default_value = "docs/bench_data")]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// Optional custom base corpus in TEXMEX `.fvecs` format.
        #[arg(long)]
        dataset_fvecs: Option<PathBuf>,
        /// Optional custom queries in TEXMEX `.fvecs` format.
        #[arg(long)]
        queries_fvecs: Option<PathBuf>,
        /// Optional exact ground truth in TEXMEX `.ivecs` format.
        #[arg(long)]
        gt_ivecs: Option<PathBuf>,
        /// Optional custom base corpus in JSONL (`{"id": "...", "vector": [...]}`) format.
        #[arg(long)]
        dataset_jsonl: Option<PathBuf>,
        /// Optional custom base corpus in raw packed little-endian `f32` binary format.
        #[arg(long)]
        dataset_f32_bin: Option<PathBuf>,
        /// Vector dimensionality (required for `--dataset-f32-bin`).
        #[arg(long)]
        dim: Option<usize>,
        /// Distance metric (`l2`, `cosine`, or `dot`).
        #[arg(long, value_enum, default_value_t = CliMetric::L2)]
        metric: CliMetric,
        /// Optional cap on base vector count (omit for full 1,000,000 SIFT-1M).
        #[arg(long)]
        base_limit: Option<usize>,
        /// Number of evaluation queries against exact ground truth.
        #[arg(long, default_value_t = 100)]
        queries: usize,
        /// IVF cluster count (default 2048 for 1M SIFT-1M -> ~488 vecs/cluster).
        #[arg(long, default_value_t = 2048)]
        clusters: u32,
        /// Synthetic RTT in milliseconds injected per ObjectStore call.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
        /// Skip the adversarial Hard-Distribution 768d Cosine curve.
        #[arg(long, default_value_t = false)]
        skip_hard_fallback: bool,
        /// Explicitly run the adversarial Hard-Distribution 768d Cosine curve (enabled by default unless `--skip-hard-fallback` is set).
        #[arg(long, default_value_t = false)]
        run_hard_768d: bool,
        /// Document count for the adversarial Hard-Distribution 768d Cosine curve.
        #[arg(long, default_value_t = 100_000)]
        hard_docs: usize,
        /// Document count for Part 2 Full-BQ vs Range-Read BQ A/B comparison.
        #[arg(long, default_value_t = 500_000)]
        bq_ab_docs: usize,
        /// Document count for Part 3 Monolithic vs Sharded SPFresh write-amplification comparison.
        #[arg(long, default_value_t = 200_000)]
        spfresh_docs: usize,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026120607)]
        seed: u64,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Step1 {
            output_dir,
            seed,
            writers,
            total_write_ops,
            query_doc_count,
            vector_dim,
        } => {
            let config = Step1BenchConfig {
                seed,
                writers,
                total_write_ops,
                query_doc_count,
                vector_dim,
                ..Default::default()
            };
            let report = run_step1_benchmark(config).await?;
            write_step1_outputs(&report, &output_dir)?;

            println!("=== Step 1 (v0.1-wal) Benchmark Complete ===");
            for w in &report.write_results {
                println!(
                    "[WRITE] {} | ops={} (upserts={}, overwrites={}, deletes={}) | elapsed={:.2}ms | {:.1} ops/s | wal_segs={} | amp={:.2}x | cas_puts={} | cas_conflicts={} | p50={:.2}ms p95={:.2}ms p99={:.2}ms | live_docs={} gen={} viol={}",
                    w.scenario,
                    w.total_ops,
                    w.upserts,
                    w.overwrites,
                    w.deletes,
                    w.elapsed_ms,
                    w.ops_per_sec,
                    w.wal_segments_written,
                    w.group_commit_amp_ratio,
                    w.cas_put_count,
                    w.cas_conflict_count,
                    w.p50_ms,
                    w.p95_ms,
                    w.p99_ms,
                    w.final_live_docs,
                    w.final_generation,
                    w.immutability_violations,
                );
            }
            for q in &report.query_results {
                println!(
                    "[QUERY] {} | docs={} dim={} segs={} | rtt={}ms | Recall@10={:.4} | p50={:.2}ms p95={:.2}ms p99={:.2}ms | avg_rtts={:.2} | avg_bytes_read={} | scanned={}",
                    q.scenario,
                    q.doc_count,
                    q.vector_dim,
                    q.wal_segments,
                    q.synthetic_rtt_ms,
                    q.recall_at_10,
                    q.p50_ms,
                    q.p95_ms,
                    q.p99_ms,
                    q.avg_rtts,
                    q.avg_bytes_read,
                    q.wal_docs_scanned_per_query,
                );
            }
            println!(
                "Outputs written to {}/step1_wal.csv and {}/step1_wal.json",
                output_dir.display(),
                output_dir.display()
            );
        }
        Commands::Step2 {
            output_dir,
            seed,
            doc_count,
            vector_dim,
            synthetic_rtt_ms,
            queries,
        } => {
            let config = Step2BenchConfig {
                seed,
                doc_count,
                vector_dim,
                synthetic_rtt_ms,
                queries,
                ..Default::default()
            };
            let report = run_step2_benchmark(config).await?;
            write_step2_outputs(&report, &output_dir)?;

            println!(
                "=== Step 2 (v0.2-ivf) Benchmark Complete (docs={}, dim={}, K={}, build={:.1}ms, centroids={}B, postings={}B) ===",
                report.config.doc_count,
                report.config.vector_dim,
                report.actual_clusters,
                report.index_build_ms,
                report.centroids_bytes,
                report.postings_total_bytes,
            );
            for p in &report.curve {
                println!(
                    "[n_probe={:>2}] Recall@10={:.4} | p50={:.2}ms p95={:.2}ms p99={:.2}ms | avg_rtts={:.2} | gets={:.1} ranges={:.1} | bytes_read={} | postings={:.3}% | viol={}",
                    p.n_probe,
                    p.recall_at_10,
                    p.cold_p50_ms,
                    p.cold_p95_ms,
                    p.cold_p99_ms,
                    p.avg_rtts,
                    p.get_count,
                    p.get_range_count,
                    p.bytes_read,
                    p.postings_pct_read,
                    p.immutability_violations,
                );
            }
            println!(
                "Outputs written to {}/step2_ivf_curve.csv and {}/step2_ivf_curve.json",
                output_dir.display(),
                output_dir.display()
            );
        }
        Commands::Step3 {
            output_dir,
            seed,
            doc_count,
            vector_dim,
            synthetic_rtt_ms,
            queries,
            chunk_size,
        } => {
            let config = Step3BenchConfig {
                seed,
                doc_count,
                vector_dim,
                synthetic_rtt_ms,
                queries,
                chunk_size,
                ..Default::default()
            };
            let report = run_step3_benchmark(config).await?;
            write_step3_outputs(&report, &output_dir)?;

            println!(
                "=== Step 3 (v0.3-cache) Benchmark Complete (docs={}, dim={}, K={}, build={:.1}ms, centroids={}B, postings={}B) ===",
                report.config.doc_count,
                report.config.vector_dim,
                report.actual_clusters,
                report.index_build_ms,
                report.centroids_bytes,
                report.postings_total_bytes,
            );
            for t in &report.tiers {
                println!(
                    "[TIER {:<9} {:<8}] Recall@10={:.4} | p50={:.2}ms p95={:.2}ms p99={:.2}ms | rtts={:.2} | ram={:.1} nvme={:.1} obj={:.1} | obj_bytes={} | viol={}",
                    t.tier,
                    t.consistency,
                    t.recall_at_10,
                    t.p50_ms,
                    t.p95_ms,
                    t.p99_ms,
                    t.avg_rtts,
                    t.avg_ram_hits,
                    t.avg_nvme_hits,
                    t.avg_obj_store_hits,
                    t.avg_obj_bytes_read,
                    t.immutability_violations,
                );
            }
            println!(
                "[SINGLEFLIGHT x{}] single_obj_bytes={} burst_obj_bytes={} amp={:.4}x | single_ops={} burst_ops={} fetches={} coalesced={} | elapsed={:.2}ms",
                report.singleflight.concurrency,
                report.singleflight.single_query_obj_bytes,
                report.singleflight.burst_obj_bytes,
                report.singleflight.amplification_ratio,
                report.singleflight.single_query_obj_ops,
                report.singleflight.burst_obj_ops,
                report.singleflight.obj_store_fetches,
                report.singleflight.singleflight_coalesced,
                report.singleflight.elapsed_ms,
            );
            println!(
                "[FAILOVER 3-NODE] primary={} -> failover={} | pre={} post={} | errors={} | post_p50={:.2}ms post_p99={:.2}ms",
                report.failover.primary_node,
                report.failover.failover_node,
                report.failover.pre_kill_queries,
                report.failover.post_kill_queries,
                report.failover.errors,
                report.failover.post_kill_p50_ms,
                report.failover.post_kill_p99_ms,
            );
            println!(
                "Outputs written to {}/step3_pufferfish.csv and {}/step3_pufferfish.json",
                output_dir.display(),
                output_dir.display()
            );
        }
        Commands::Step4 {
            output_dir,
            seed,
            oversample_doc_count,
            synthetic_rtt_ms,
        } => {
            let config = Step4BenchConfig {
                seed,
                oversample_doc_count,
                synthetic_rtt_ms,
                ..Default::default()
            };
            let report = run_step4_benchmark(config).await?;
            write_step4_outputs(&report, &output_dir)?;

            println!("=== Step 4 (v0.4-spfresh-bq) Benchmark Complete ===");
            for f in &report.footprints {
                println!(
                    "[FOOTPRINT dim={}] fp32={}B bq_total={}B bq_codes={}B | total_ratio={:.2}x code_ratio={:.2}x",
                    f.vector_dim,
                    f.fp32_bytes,
                    f.bq_total_bytes,
                    f.bq_code_only_bytes,
                    f.total_compression_ratio,
                    f.code_compression_ratio,
                );
            }
            for o in &report.oversample_curve {
                println!(
                    "[OVERSAMPLE {:>2}x] Recall@10={:.4} | cold_p50={:.2}ms warm_p50={:.2}ms hot_p50={:.2}ms | rtts={:.2} ranges={:.1} postings={:.3}% | viol={}",
                    o.oversample_factor,
                    o.recall_at_10,
                    o.cold_p50_ms,
                    o.warm_p50_ms,
                    o.hot_p50_ms,
                    o.avg_rtts,
                    o.avg_get_range_count,
                    o.postings_pct_read,
                    o.immutability_violations,
                );
            }
            let s = &report.spfresh_stream;
            println!(
                "[SPFRESH STREAM] init={} +{} -{} ({} rounds, {:.1}ms) | global_kmeans={} inc={} splits={} merges={} | final_docs={} clusters={} | Recall@10={:.4} | viol={}",
                s.initial_docs,
                s.streamed_upserts,
                s.streamed_deletes,
                s.rounds,
                s.elapsed_ms,
                s.global_kmeans_runs,
                s.incremental_updates,
                s.splits_triggered,
                s.merges_triggered,
                s.final_doc_count,
                s.final_clusters,
                s.recall_at_10,
                s.immutability_violations,
            );
            println!(
                "Outputs written to {}/step4_bq_simd.csv and {}/step4_bq_simd.json",
                output_dir.display(),
                output_dir.display()
            );
        }
        Commands::Step5 {
            output_dir,
            seed,
            doc_count,
            vector_dim,
            cluster_count,
            synthetic_rtt_ms,
            queries,
        } => {
            let config = Step5BenchConfig {
                seed,
                doc_count,
                vector_dim,
                cluster_count,
                synthetic_rtt_ms,
                queries,
                ..Default::default()
            };
            let report = run_step5_benchmark(config).await?;
            write_step5_outputs(&report, &output_dir)?;

            println!(
                "=== Step 5 (v0.5-hybrid) Benchmark Complete (docs={}, dim={}, K={}, build={:.1}ms, postings={}B, attrs={}B, bm25_dict={}B, bm25_postings={}B) ===",
                report.config.doc_count,
                report.config.vector_dim,
                report.actual_clusters,
                report.index_build_ms,
                report.postings_total_bytes,
                report.attrs_total_bytes,
                report.bm25_dict_bytes,
                report.bm25_postings_total_bytes,
            );
            for s in &report.selectivity_curve {
                println!(
                    "[FILTER {:<26} {:<9}] Recall@10={:.4} | p50={:.2}ms p95={:.2}ms p99={:.2}ms | rtts={:.2} | postings={:.3}% ({}B, full={}) | attrs={}B | pruned={:.1} probed={:.1} | viol={}",
                    s.scenario,
                    s.tier,
                    s.recall_at_10,
                    s.p50_ms,
                    s.p95_ms,
                    s.p99_ms,
                    s.avg_rtts,
                    s.postings_pct_read,
                    s.postings_bytes_read,
                    s.full_postings_gets,
                    s.attrs_bytes_read,
                    s.clusters_pruned,
                    s.clusters_probed,
                    s.immutability_violations,
                );
            }
            for h in &report.bm25_and_hybrid {
                println!(
                    "[{:<14} {:<9}] Recall@10={:.4} MRR@10={:.4} delta={:.2e} | p50={:.2}ms p95={:.2}ms p99={:.2}ms | rtts={:.2} | decoded={:.1} pruned={:.1} | postings={:.3}% bm25_postings={:.3}% | viol={}",
                    h.mode,
                    h.tier,
                    h.recall_at_10,
                    h.mrr_at_10,
                    h.max_bm25_score_delta,
                    h.p50_ms,
                    h.p95_ms,
                    h.p99_ms,
                    h.avg_rtts,
                    h.blocks_decoded,
                    h.blocks_pruned,
                    h.postings_pct_read,
                    h.bm25_postings_pct_read,
                    h.immutability_violations,
                );
            }
            println!(
                "Outputs written to {}/step5_hybrid.csv and {}/step5_hybrid.json",
                output_dir.display(),
                output_dir.display()
            );
        }
        Commands::Step6 {
            output_dir,
            seed,
            e2e_doc_count,
            synthetic_rtt_ms,
            queries,
        } => {
            let config = Step6BenchConfig {
                seed,
                e2e_doc_count,
                synthetic_rtt_ms,
                e2e_queries: queries,
                ..Default::default()
            };
            let report = run_step6_benchmark(config).await?;
            write_step6_outputs(&report, &output_dir)?;

            println!("=== Step 6 (v0.6-branch-bench) Final Benchmark Complete ===");
            let c = &report.cow_branch;
            println!(
                "[COW 1M BRANCH] docs={} dim={} K={} | p50={:.3}ms p95={:.3}ms p99={:.3}ms | idx_copied={}B wal_copied={}B | isolated={} | viol={}",
                c.doc_count,
                c.vector_dim,
                c.cluster_count,
                c.branch_p50_ms,
                c.branch_p95_ms,
                c.branch_p99_ms,
                c.index_bytes_copied,
                c.wal_bytes_copied,
                c.four_way_isolation_verified,
                c.immutability_violations,
            );
            let g = &report.gc_stress;
            println!(
                "[GC STRESS] conc_writes={} conc_queries={} | protected_ttl={} | reclaimed_wal={} reclaimed_idx={} | losses={} | viol={}",
                g.concurrent_writes_completed,
                g.concurrent_queries_completed,
                g.protected_objects_during_ttl,
                g.reclaimed_wal_objects,
                g.reclaimed_index_objects,
                g.active_or_inflight_losses,
                g.immutability_violations,
            );
            let w = &report.write_throughput;
            println!(
                "[WRITE 64W] ops={} elapsed={:.1}ms ({:.1} ops/s) | wal_segs={} amp={:.2}x | p50={:.2}ms p99={:.2}ms | viol={}",
                w.total_ops,
                w.elapsed_ms,
                w.ops_per_sec,
                w.wal_segments_written,
                w.group_commit_amp_ratio,
                w.p50_ms,
                w.p99_ms,
                w.immutability_violations,
            );
            for q in &report.e2e_query_curve {
                println!(
                    "[E2E 500K {:<20} {:<9}] Recall@10={:.4} | p50={:.2}ms p95={:.2}ms p99={:.2}ms | rtts={:.2} ranges={:.1} | postings={:.3}% full={} | viol={}",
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
                );
            }
            for m in &report.cost_model {
                println!(
                    "[COST {:<4} 768d] HNSW=${:.2}/mo | Floe_S3=${:.2}/mo ({:.1}% savings) | Floe_R2_NVMe=${:.2}/mo ({:.1}% savings)",
                    m.scale_label,
                    m.hnsw_ram_cluster_monthly_usd,
                    m.floe_s3_serverless_monthly_usd,
                    m.savings_vs_hnsw_serverless_pct,
                    m.floe_r2_cached_nvme_monthly_usd,
                    m.savings_vs_hnsw_cached_pct,
                );
            }
            println!(
                "Outputs written to {}/step6_final.{{csv,json,md}}",
                output_dir.display(),
            );
        }
        Commands::Dataset { command } => match command {
            DatasetCommands::FetchSift1m { cache_dir } => {
                let paths = fetch_sift1m(&cache_dir)?;
                let base_len = fs::metadata(&paths.base_fvecs)?.len();
                let query_len = fs::metadata(&paths.query_fvecs)?.len();
                let gt_len = fs::metadata(&paths.gt_ivecs)?.len();
                println!("=== SIFT-1M Verified ===");
                println!(
                    "base_fvecs : {} ({} bytes)",
                    paths.base_fvecs.display(),
                    base_len
                );
                println!(
                    "query_fvecs: {} ({} bytes)",
                    paths.query_fvecs.display(),
                    query_len
                );
                println!(
                    "gt_ivecs   : {} ({} bytes)",
                    paths.gt_ivecs.display(),
                    gt_len
                );
            }
        },
        Commands::V07RealBench {
            output_dir,
            sift_dir,
            dataset_fvecs,
            queries_fvecs,
            gt_ivecs,
            dataset_jsonl,
            dataset_f32_bin,
            dim,
            metric,
            base_limit,
            queries,
            clusters,
            synthetic_rtt_ms,
            skip_hard_fallback,
            run_hard_768d,
            hard_docs,
            bq_ab_docs,
            spfresh_docs,
            seed,
        } => {
            let effective_run_hard = run_hard_768d || !skip_hard_fallback;
            let config = V07BenchConfig {
                seed,
                sift_dir,
                dataset_fvecs,
                queries_fvecs,
                gt_ivecs,
                dataset_jsonl,
                dataset_f32_bin,
                dim,
                metric: metric.into(),
                base_limit,
                queries,
                clusters,
                synthetic_rtt_ms,
                skip_hard_fallback: !effective_run_hard,
                run_hard_768d: effective_run_hard,
                hard_doc_count: hard_docs,
                bq_ab_doc_count: bq_ab_docs,
                spfresh_docs,
                ..Default::default()
            };
            let report = run_v07_real_benchmark(config).await?;
            write_v07_outputs(&report, &output_dir)?;

            println!(
                "=== v0.7 Production Hardening Benchmark Complete (primary={}) ===",
                report.primary_dataset_name
            );
            for p in &report.real_bench {
                println!(
                    "[REAL {:<28} {:<13} n_probe={:>2} os={:>2}x] Recall@10={:.4} | cold_p50={:.2}ms warm_p50={:.2}ms hot_p50={:.2}ms | rtts={:.2} | bq_full={} bq={:.3}% pst={:.3}% | viol={}",
                    p.dataset,
                    p.sweep_kind,
                    p.n_probe,
                    p.bq_oversample,
                    p.recall_at_10,
                    p.cold_p50_ms,
                    p.warm_nvme_p50_ms,
                    p.hot_ram_p50_ms,
                    p.cold_avg_rtts,
                    p.bq_full_get_count,
                    p.bq_pct_read,
                    p.postings_pct_read,
                    p.immutability_violations,
                );
            }
            for b in &report.bq_comparison {
                println!(
                    "[BQ A/B {:<26} {:<15}] Recall@10={:.4} | bq_full={} bq={:.3}% ({}B) pst={:.3}% | cold_p50={:.2}ms warm_p50={:.2}ms hot_p50={:.2}ms | rtts(S/E)={:.2}/{:.2} | viol={}",
                    b.variant,
                    b.storage_layout,
                    b.recall_at_10,
                    b.bq_full_get_count,
                    b.bq_pct_read,
                    b.bq_bytes_read,
                    b.postings_pct_read,
                    b.cold_p50_ms,
                    b.warm_nvme_p50_ms,
                    b.hot_ram_p50_ms,
                    b.avg_rtts_strong,
                    b.avg_rtts_eventual,
                    b.immutability_violations,
                );
            }
            for w in &report.spfresh_wa {
                println!(
                    "[SPFRESH WA {:<15}] docs={} K={} (+{} -{}) | kmeans={} | WA/round={:.2}% (cum={:.2}%) | reused={} rewritten={} splits={} merges={} | Recall@10={:.4} | viol={}",
                    w.storage_layout,
                    w.initial_docs,
                    w.initial_clusters,
                    w.incremental_upserts,
                    w.incremental_deletes,
                    w.global_kmeans_runs,
                    w.write_amplification_pct,
                    w.write_amplification_cumulative_pct,
                    w.clusters_reused,
                    w.clusters_rewritten,
                    w.splits_triggered,
                    w.merges_triggered,
                    w.post_update_recall_at_10,
                    w.immutability_violations,
                );
            }
            let g = &report.gc_audit;
            println!(
                "[GC AUDIT] queries={} | deleted_clusters={} deleted_idx={} deleted_wal={} protected={} | errs={} viol={} verified={}",
                g.concurrent_queries_completed,
                g.deleted_cluster_objects,
                g.deleted_index_objects,
                g.deleted_wal_objects,
                g.protected_objects,
                g.missing_or_corrupt_errors,
                g.immutability_violations,
                g.all_branches_verified,
            );
            println!(
                "Outputs written to {}/v07_real_bench.{{csv,json,md}}, v07_bq_comparison.{{csv,json}}, and v07_spfresh_wa.{{csv,json}}",
                output_dir.display(),
            );
        }
    }

    Ok(())
}
