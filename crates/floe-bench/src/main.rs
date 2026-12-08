use std::fs;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use floe_bench::ablations::{
    run_ablation_chunk_size, run_ablation_filter_selectivity, run_ablation_quantization,
    run_sift1m_multirepeat, ChunkAblationConfig, FilterAblationConfig, QuantAblationConfig,
    SiftMultiRepeatConfig,
};
use floe_bench::cloud::{run_cloud_benchmark, write_cloud_outputs, CloudBackend, CloudBenchConfig};
use floe_bench::datasets::{fetch_sift1m, DEFAULT_SIFT1M_DIR};
use floe_bench::highdim::{
    run_beir_hybrid_benchmark, run_gist_benchmark, write_beir_hybrid_outputs, write_gist_outputs,
    BeirHybridConfig, GistBenchConfig, DEFAULT_BEIR_FIQA_DIR, DEFAULT_GIST1M_DIR,
};
use floe_bench::step1::{run_step1_benchmark, write_step1_outputs, Step1BenchConfig};
use floe_bench::step2::{run_step2_benchmark, write_step2_outputs, Step2BenchConfig};
use floe_bench::step3::{run_step3_benchmark, write_step3_outputs, Step3BenchConfig};
use floe_bench::step4::{run_step4_benchmark, write_step4_outputs, Step4BenchConfig};
use floe_bench::step5::{run_step5_benchmark, write_step5_outputs, Step5BenchConfig};
use floe_bench::step6::{run_step6_benchmark, write_step6_outputs, Step6BenchConfig};
use floe_bench::v07::{run_v07_real_benchmark, write_v07_outputs, V07BenchConfig};
use floe_bench::v08::{
    run_v08_hedge_bench, run_v08_spfresh_bench, run_v08_wal_bench, HedgeBenchConfig,
    SpfreshBenchConfig, WalBenchConfig, DEFAULT_V08_OUTPUT_DIR,
};
use floe_core::DistanceMetric;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMetric {
    L2,
    Cosine,
    Dot,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCloudBackend {
    R2,
    S3,
}

impl From<CliCloudBackend> for CloudBackend {
    fn from(value: CliCloudBackend) -> Self {
        match value {
            CliCloudBackend::R2 => CloudBackend::R2,
            CliCloudBackend::S3 => CloudBackend::S3,
        }
    }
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
        #[arg(long, default_value_t = 256 * 1024)]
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
    /// Run live real-cloud object-storage benchmark against Cloudflare R2 or AWS S3.
    CloudBench {
        /// Target cloud backend (`r2` or `s3`).
        #[arg(long, value_enum)]
        backend: CliCloudBackend,
        /// Path to `.env.bench` file containing cloud credentials (never printed).
        #[arg(long, default_value = ".env.bench")]
        env_file: PathBuf,
        /// Output directory for `real_cloud_{r2,s3}.{json,csv}`.
        #[arg(long, default_value = "paper/data")]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// SIFT-1M document count to upload and query (default 500,000).
        #[arg(long, default_value_t = 500_000)]
        doc_count: usize,
        /// IVF cluster count (default 2048).
        #[arg(long, default_value_t = 2048)]
        clusters: u32,
        /// Number of stratified queries per operating point (default 100).
        #[arg(long, default_value_t = 100)]
        queries: usize,
        /// Number of independent cold query repeats (default 3).
        #[arg(long, default_value_t = 3)]
        cold_repeats: usize,
        /// Concurrent writers for Phase 1 real-cloud CAS + WAL test.
        #[arg(long, default_value_t = 16)]
        cas_writers: usize,
        /// Total mixed ops for Phase 1 real-cloud CAS + WAL test.
        #[arg(long, default_value_t = 640)]
        cas_total_ops: usize,
        /// Document count for Phase 3 real-cloud SPFresh incremental update test.
        #[arg(long, default_value_t = 100_000)]
        spfresh_docs: usize,
        /// Cluster count for Phase 3 real-cloud SPFresh test.
        #[arg(long, default_value_t = 512)]
        spfresh_clusters: u32,
        /// Incremental SPFresh update rounds on real cloud.
        #[arg(long, default_value_t = 2)]
        spfresh_rounds: usize,
        /// Concurrent object upload workers.
        #[arg(long, default_value_t = 32)]
        upload_concurrency: usize,
        /// Skip temporary bucket object cleanup (NOT recommended).
        #[arg(long, default_value_t = false)]
        no_cleanup: bool,
    },
    /// Run TEXMEX GIST-1M (960d L2) high-dimensional benchmark.
    #[command(alias = "highdim-gist")]
    GistBench {
        /// Output directory for `highdim_gist.{json,csv}`.
        #[arg(long, default_value = "paper/data")]
        output_dir: PathBuf,
        /// Local GIST-1M cache directory.
        #[arg(long, default_value = DEFAULT_GIST1M_DIR)]
        gist_dir: PathBuf,
        /// Optional cap on base vectors (default 200,000; pass `--base-limit 1000000` for full 1M).
        #[arg(long, default_value = "200000")]
        base_limit: Option<usize>,
        /// Number of evaluation queries.
        #[arg(long, default_value_t = 100)]
        queries: usize,
        /// IVF cluster count.
        #[arg(long, default_value_t = 1024)]
        clusters: u32,
        /// K-Means iterations.
        #[arg(long, default_value_t = 8)]
        max_iters: usize,
        /// Synthetic RTT in ms.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
    },
    /// Run BEIR real-world hybrid (768d dense + BM25 + RRF) benchmark with real qrels.
    BeirHybrid {
        /// Output directory for `beir_fiqa_hybrid.{json,csv}`.
        #[arg(long, default_value = "paper/data")]
        output_dir: PathBuf,
        /// Prepared BEIR directory (`corpus_embedded.jsonl`, `queries_embedded.jsonl`, `qrels_test.tsv`).
        #[arg(long, default_value = DEFAULT_BEIR_FIQA_DIR)]
        data_dir: PathBuf,
        /// Logical dataset name.
        #[arg(long, default_value = "beir_fiqa_768d")]
        dataset_name: String,
        /// IVF cluster count.
        #[arg(long, default_value_t = 256)]
        clusters: u32,
        /// Optional cap on evaluated qrel queries (omit to evaluate all).
        #[arg(long)]
        max_eval_queries: Option<usize>,
        /// Number of stratified queries measured in Cold mode for latency/byte telemetry.
        #[arg(long, default_value_t = 100)]
        cold_latency_queries: usize,
        /// Number of stratified queries for the 768d vector-only ANN sweep.
        #[arg(long, default_value_t = 100)]
        ann_sweep_queries: usize,
        /// Synthetic RTT in ms.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
    },
    /// Run Ablation 1: Quantization & FWHT Rotation (`128d` SIFT-1M and optional high-dim).
    AblationQuant {
        /// Output directory for `ablations_quantization.{json,csv}`.
        #[arg(long, default_value = "paper/data")]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// SIFT-1M base vector limit.
        #[arg(long, default_value_t = 200_000)]
        sift_base_limit: usize,
        /// SIFT-1M cluster count.
        #[arg(long, default_value_t = 1024)]
        sift_clusters: u32,
        /// SIFT-1M query count.
        #[arg(long, default_value_t = 500)]
        sift_queries: usize,
        /// Optional high-dim `.fvecs` base file (e.g. GIST-1M `gist_base.fvecs`).
        #[arg(long)]
        highdim_fvecs: Option<PathBuf>,
        /// Optional high-dim `.fvecs` query file.
        #[arg(long)]
        highdim_queries: Option<PathBuf>,
        /// Optional high-dim `.ivecs` ground truth file.
        #[arg(long)]
        highdim_gt: Option<PathBuf>,
        /// High-dim distance metric.
        #[arg(long, value_enum, default_value_t = CliMetric::L2)]
        highdim_metric: CliMetric,
        /// Logical name for the high-dim dataset.
        #[arg(long, default_value = "gist_960d")]
        highdim_name: String,
        /// Optional high-dim base vector limit.
        #[arg(long)]
        highdim_base_limit: Option<usize>,
        /// High-dim cluster count.
        #[arg(long, default_value_t = 512)]
        highdim_clusters: u32,
        /// High-dim query count.
        #[arg(long, default_value_t = 200)]
        highdim_queries_limit: usize,
    },
    /// Run Ablation 2: NVMe Cache Chunk Size (`64 KiB` vs `128 KiB` vs `256 KiB`).
    AblationChunk {
        /// Output directory for `ablations_chunk_size.{json,csv}`.
        #[arg(long, default_value = "paper/data")]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// SIFT-1M base vector limit.
        #[arg(long, default_value_t = 500_000)]
        base_limit: usize,
        /// IVF cluster count.
        #[arg(long, default_value_t = 2048)]
        clusters: u32,
        /// `n_probe` operating point.
        #[arg(long, default_value_t = 32)]
        n_probe: usize,
        /// BQ oversample factor.
        #[arg(long, default_value_t = 12)]
        bq_oversample: usize,
        /// Independent repeats.
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        /// Warm NVMe queries per repeat.
        #[arg(long, default_value_t = 500)]
        warm_queries: usize,
        /// Cold queries per repeat.
        #[arg(long, default_value_t = 100)]
        cold_queries: usize,
        /// Synthetic RTT in ms.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
    },
    /// Run Ablation 3: Filter Selectivity & Wave-1 Cluster Pruning (`50%`, `10%`, `1%`, `0.1%`).
    AblationFilter {
        /// Output directory for `ablations_filter_selectivity.{json,csv}`.
        #[arg(long, default_value = "paper/data")]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// Document count.
        #[arg(long, default_value_t = 200_000)]
        doc_count: usize,
        /// IVF cluster count.
        #[arg(long, default_value_t = 1024)]
        clusters: u32,
        /// Evaluation queries per selectivity point.
        #[arg(long, default_value_t = 100)]
        queries: usize,
        /// Independent repeats.
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        /// Base `n_probe` before dynamic expansion.
        #[arg(long, default_value_t = 16)]
        base_n_probe: usize,
        /// BQ oversample factor.
        #[arg(long, default_value_t = 12)]
        bq_oversample: usize,
        /// Synthetic RTT in ms.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
    },
    /// Run statistically rigorous multi-repeat TEXMEX SIFT-1M sweeps (1,000 Warm/Hot & 100 Cold x 3 repeats).
    Sift1mMultirepeat {
        /// Output directory for `sift1m_multirepeat.{json,csv}`.
        #[arg(long, default_value = "paper/data")]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// Optional cap on base vectors (omit for full 1,000,000).
        #[arg(long)]
        base_limit: Option<usize>,
        /// IVF cluster count.
        #[arg(long, default_value_t = 2048)]
        clusters: u32,
        /// Queries per Warm NVMe and Hot RAM repeat.
        #[arg(long, default_value_t = 1_000)]
        warm_hot_queries: usize,
        /// Stratified queries per Cold repeat.
        #[arg(long, default_value_t = 100)]
        cold_queries: usize,
        /// Independent repeats.
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        /// Synthetic RTT in ms.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
    },
    /// Run v0.8 cold range-read tail-hedging benchmark under 40ms synthetic RTT + straggler injection.
    V08HedgeBench {
        /// Output directory for `v08_hedge_bench.{json,csv}`.
        #[arg(long, default_value = DEFAULT_V08_OUTPUT_DIR)]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// Number of indexed vectors.
        #[arg(long, default_value_t = 100_000)]
        doc_count: usize,
        /// IVF cluster count.
        #[arg(long, default_value_t = 512)]
        clusters: u32,
        /// Number of cold queries per mode.
        #[arg(long, default_value_t = 100)]
        queries: usize,
        /// `n_probe` operating point.
        #[arg(long, default_value_t = 32)]
        n_probe: usize,
        /// Synthetic RTT in ms.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
        /// Straggler injection probability in `[0, 1]`.
        #[arg(long, default_value_t = 0.06)]
        tail_probability: f64,
        /// Injected straggler tail delay in ms.
        #[arg(long, default_value_t = 250)]
        tail_delay_ms: u64,
    },
    /// Run v0.8 pipelined 1-RTT vs unpipelined 2-RTT 16-writer WAL benchmark under 40ms synthetic RTT.
    V08WalBench {
        /// Output directory for `v08_wal_bench.{json,csv}`.
        #[arg(long, default_value = DEFAULT_V08_OUTPUT_DIR)]
        output_dir: PathBuf,
        /// Number of concurrent writers.
        #[arg(long, default_value_t = 16)]
        writers: usize,
        /// Sequential append operations issued by each writer.
        #[arg(long, default_value_t = 16)]
        ops_per_writer: usize,
        /// Maximum ops per WAL batch (`2` ensures queued batches pipeline while prior batch commits).
        #[arg(long, default_value_t = 2)]
        max_batch_ops: usize,
        /// Synthetic RTT in ms.
        #[arg(long, default_value_t = 40)]
        synthetic_rtt_ms: u64,
    },
    /// Run v0.8 selective-load SPFresh (200k SIFT, 3 rounds) and `doc_locator_map.bin` GC benchmark.
    V08SpfreshBench {
        /// Output directory for `v08_spfresh_bench.{json,csv}`.
        #[arg(long, default_value = DEFAULT_V08_OUTPUT_DIR)]
        output_dir: PathBuf,
        /// Local SIFT-1M cache directory.
        #[arg(long, default_value = DEFAULT_SIFT1M_DIR)]
        sift_dir: PathBuf,
        /// Initial vector count.
        #[arg(long, default_value_t = 200_000)]
        doc_count: usize,
        /// Initial IVF cluster count.
        #[arg(long, default_value_t = 1024)]
        clusters: u32,
        /// Incremental SPFresh compaction rounds.
        #[arg(long, default_value_t = 3)]
        rounds: usize,
        /// Number of evaluation queries for post-update Recall@10.
        #[arg(long, default_value_t = 30)]
        queries: usize,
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
        Commands::CloudBench {
            backend,
            env_file,
            output_dir,
            sift_dir,
            doc_count,
            clusters,
            queries,
            cold_repeats,
            cas_writers,
            cas_total_ops,
            spfresh_docs,
            spfresh_clusters,
            spfresh_rounds,
            upload_concurrency,
            no_cleanup,
        } => {
            let cloud_backend: CloudBackend = backend.into();
            let config = CloudBenchConfig {
                backend: cloud_backend,
                env_file,
                sift_dir,
                doc_count,
                clusters,
                queries,
                cold_repeats,
                cas_writers,
                cas_total_ops,
                spfresh_docs,
                spfresh_clusters,
                spfresh_rounds,
                upload_concurrency,
                cleanup: !no_cleanup,
                ..Default::default()
            };
            let report = run_cloud_benchmark(config).await?;
            write_cloud_outputs(&report, &output_dir, cloud_backend.as_str())?;
            println!(
                "=== Real-Cloud Benchmark Complete ({}) ===",
                cloud_backend.as_str()
            );
            println!(
                "[CONNECTIVITY] ok={} get={:.1}ms range={:.1}ms put_nx={:.1}ms cas_match={:.1}ms",
                report.connectivity.all_passed,
                report.connectivity.get_ms,
                report.connectivity.get_range_ms,
                report.connectivity.put_if_not_exists_ms,
                report.connectivity.put_if_match_ms,
            );
            for cas in &report.cas_results {
                println!(
                    "[CAS {}] ops={} elapsed={:.1}ms {:.1} ops/s | segs={} amp={:.2}x | conflicts={} | p50={:.1}ms p95={:.1}ms p99={:.1}ms | lost={} viol={}",
                    cas.scenario,
                    cas.total_ops,
                    cas.elapsed_ms,
                    cas.ops_per_sec,
                    cas.wal_segments_written,
                    cas.group_commit_amp_ratio,
                    cas.cas_conflict_count,
                    cas.p50_ms,
                    cas.p95_ms,
                    cas.p99_ms,
                    cas.lost_writes,
                    cas.immutability_violations,
                );
            }
            for s in &report.sift_sweeps {
                println!(
                    "[SWEEP np={:>2}] Recall@10={:.4} | Cold p50/p95/p99={:.1}/{:.1}/{:.1}ms | Warm(E)={:.2}ms Warm(S)={:.1}ms | Hot(E)={:.2}ms Hot(S)={:.1}ms | bq_full={} pst_full={} viol={}",
                    s.n_probe,
                    s.recall_at_10,
                    s.cold_p50_ms,
                    s.cold_p95_ms,
                    s.cold_p99_ms,
                    s.warm_nvme_eventual_p50_ms,
                    s.warm_nvme_strong_p50_ms,
                    s.hot_ram_eventual_p50_ms,
                    s.hot_ram_strong_p50_ms,
                    s.bq_full_get_count,
                    s.postings_full_get_count,
                    s.immutability_violations,
                );
            }
            let sp = &report.spfresh;
            println!(
                "[SPFRESH] docs={} K={} rounds={} | kmeans={} | WA/rd={:.2}% (cum={:.2}%) | reused={} rewritten={} | Recall@10={:.4} | bq_full={} pst_full={} viol={}",
                sp.initial_docs,
                sp.initial_clusters,
                sp.rounds,
                sp.global_kmeans_runs,
                sp.write_amplification_pct,
                sp.write_amplification_cumulative_pct,
                sp.clusters_reused,
                sp.clusters_rewritten,
                sp.post_update_recall_at_10,
                sp.bq_full_get_count,
                sp.postings_full_get_count,
                sp.immutability_violations,
            );
            println!(
                "[CLEANUP] enabled={} deleted={} remaining={}",
                report.cleanup.enabled,
                report.cleanup.deleted_objects,
                report.cleanup.remaining_objects,
            );
            println!(
                "Outputs written to {}/real_cloud_{}.{{json,csv}}",
                output_dir.display(),
                cloud_backend.as_str(),
            );
        }
        Commands::GistBench {
            output_dir,
            gist_dir,
            base_limit,
            queries,
            clusters,
            max_iters,
            synthetic_rtt_ms,
        } => {
            let config = GistBenchConfig {
                gist_dir,
                base_limit,
                queries,
                clusters,
                max_iters,
                synthetic_rtt_ms,
                ..Default::default()
            };
            let report = run_gist_benchmark(config).await?;
            write_gist_outputs(&report, &output_dir)?;
            println!(
                "=== GIST-1M (960d L2) Complete (docs={}, K={}, build={:.1}ms, BQ compression={:.2}x storage / {:.2}x code) ===",
                report.doc_count,
                report.actual_clusters,
                report.index_build_ms,
                report.compression.storage_compression_ratio,
                report.compression.code_compression_ratio,
            );
            for p in &report.sweeps {
                println!(
                    "[{:<13} np={:>2} os={:>2}x] Recall@10={:.4} | Cold={:.1}ms Warm={:.2}ms Hot={:.2}ms | bq={:.2}% pst={:.2}% | full(bq/pst)={}/{} viol={}",
                    p.sweep_kind,
                    p.n_probe,
                    p.bq_oversample,
                    p.recall_at_10,
                    p.cold_p50_ms,
                    p.warm_nvme_p50_ms,
                    p.hot_ram_p50_ms,
                    p.bq_pct_read,
                    p.postings_pct_read,
                    p.bq_full_get_count,
                    p.postings_full_get_count,
                    p.immutability_violations,
                );
            }
            println!(
                "Outputs written to {}/highdim_gist.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::BeirHybrid {
            output_dir,
            data_dir,
            dataset_name,
            clusters,
            max_eval_queries,
            cold_latency_queries,
            ann_sweep_queries,
            synthetic_rtt_ms,
        } => {
            let config = BeirHybridConfig {
                data_dir,
                dataset_name,
                clusters,
                max_eval_queries,
                cold_latency_queries,
                ann_sweep_queries,
                synthetic_rtt_ms,
                ..Default::default()
            };
            let report = run_beir_hybrid_benchmark(config).await?;
            write_beir_hybrid_outputs(&report, &output_dir)?;
            println!(
                "=== BEIR Hybrid Complete (docs={}, dim={}, K={}, eval_q={}) ===",
                report.corpus_docs,
                report.vector_dim,
                report.actual_clusters,
                report.evaluated_qrel_queries,
            );
            for m in &report.retrieval_modes {
                println!(
                    "[{:<24} np={:>2}] NDCG@10={:.4} MRR@10={:.4} Recall@10={:.4} | Cold={:.1}ms Warm={:.2}ms Hot={:.2}ms | viol={}",
                    m.mode,
                    m.n_probe,
                    m.ndcg_at_10,
                    m.mrr_at_10,
                    m.recall_at_10,
                    m.cold_p50_ms,
                    m.warm_nvme_p50_ms,
                    m.hot_ram_p50_ms,
                    m.immutability_violations,
                );
            }
            println!(
                "Outputs written to {}/beir_fiqa_hybrid.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::AblationQuant {
            output_dir,
            sift_dir,
            sift_base_limit,
            sift_clusters,
            sift_queries,
            highdim_fvecs,
            highdim_queries,
            highdim_gt,
            highdim_metric,
            highdim_name,
            highdim_base_limit,
            highdim_clusters,
            highdim_queries_limit,
        } => {
            let config = QuantAblationConfig {
                output_dir: output_dir.clone(),
                sift_dir,
                sift_base_limit,
                sift_clusters,
                sift_queries,
                highdim_fvecs,
                highdim_queries,
                highdim_gt,
                highdim_metric: highdim_metric.into(),
                highdim_name,
                highdim_base_limit,
                highdim_clusters,
                highdim_queries_limit,
                ..Default::default()
            };
            let report = run_ablation_quantization(config).await?;
            println!(
                "=== Ablation 1 (Quantization & Rotation) Complete ({} rows) ===",
                report.points.len()
            );
            for p in &report.points {
                println!(
                    "[{} {}d {:<22} np={:>2} os={:>2}x] Recall@10={:.4} | Hot={:.2}ms | pst={:.2}%",
                    p.dataset,
                    p.dim,
                    p.mode,
                    p.n_probe,
                    p.bq_oversample,
                    p.recall_at_10,
                    p.hot_p50_ms,
                    p.postings_pct_read,
                );
            }
            println!(
                "Outputs written to {}/ablations_quantization.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::AblationChunk {
            output_dir,
            sift_dir,
            base_limit,
            clusters,
            n_probe,
            bq_oversample,
            repeats,
            warm_queries,
            cold_queries,
            synthetic_rtt_ms,
        } => {
            let config = ChunkAblationConfig {
                output_dir: output_dir.clone(),
                sift_dir,
                base_limit,
                clusters,
                n_probe,
                bq_oversample,
                repeats,
                warm_queries,
                cold_queries,
                synthetic_rtt_ms,
                ..Default::default()
            };
            let report = run_ablation_chunk_size(config).await?;
            println!(
                "=== Ablation 2 (NVMe Chunk Size) Complete ({} rows) ===",
                report.points.len()
            );
            for p in &report.points {
                println!(
                    "[chunk={:>3}KiB] Warm p50={:.2}+/-{:.2}ms p99={:.2}ms | Cold p50={:.1}ms | GETs={:.1} | byte_amp={:.2}x | files={}",
                    p.chunk_size_kib,
                    p.warm_nvme_p50_ms,
                    p.warm_nvme_p50_std_ms,
                    p.warm_nvme_p99_ms,
                    p.cold_p50_ms,
                    p.avg_obj_get_ranges_per_cold_query,
                    p.byte_read_amplification,
                    p.nvme_chunk_files_created,
                );
            }
            println!(
                "Outputs written to {}/ablations_chunk_size.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::AblationFilter {
            output_dir,
            sift_dir,
            doc_count,
            clusters,
            queries,
            repeats,
            base_n_probe,
            bq_oversample,
            synthetic_rtt_ms,
        } => {
            let config = FilterAblationConfig {
                output_dir: output_dir.clone(),
                sift_dir,
                doc_count,
                clusters,
                queries,
                repeats,
                base_n_probe,
                bq_oversample,
                synthetic_rtt_ms,
                ..Default::default()
            };
            let report = run_ablation_filter_selectivity(config).await?;
            println!(
                "=== Ablation 3 (Filter Selectivity) Complete ({} rows) ===",
                report.points.len()
            );
            for p in &report.points {
                println!(
                    "[{:<10} sel={:>5.1}%] Recall@10={:.4} | pruned={}/{} ({:.1}%) | probed={:.1} | pst={:.2}% | Warm={:.2}ms Hot={:.2}ms",
                    p.distribution,
                    p.selectivity_pct,
                    p.recall_at_10,
                    p.clusters_pruned_wave1,
                    p.total_clusters,
                    p.pruned_pct,
                    p.clusters_probed,
                    p.postings_pct_read,
                    p.warm_p50_ms,
                    p.hot_p50_ms,
                );
            }
            println!(
                "Outputs written to {}/ablations_filter_selectivity.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::Sift1mMultirepeat {
            output_dir,
            sift_dir,
            base_limit,
            clusters,
            warm_hot_queries,
            cold_queries,
            repeats,
            synthetic_rtt_ms,
        } => {
            let config = SiftMultiRepeatConfig {
                output_dir: output_dir.clone(),
                sift_dir,
                base_limit,
                clusters,
                warm_hot_queries,
                cold_queries,
                repeats,
                synthetic_rtt_ms,
                ..Default::default()
            };
            let report = run_sift1m_multirepeat(config).await?;
            println!(
                "=== SIFT-1M Multi-Repeat Complete (docs={}, K={}, build={:.1}s, disk={:.1}MiB, peak_rss_build={:.1}MiB, serve={:.1}MiB) ===",
                report.doc_count,
                report.clusters,
                report.index_build_s,
                report.total_index_bytes as f64 / (1024.0 * 1024.0),
                report.peak_rss_build_mib,
                report.peak_rss_serve_mib,
            );
            for p in &report.points {
                println!(
                    "[{:<13} np={:>2} os={:>2}x] Recall@10={:.4} | Cold={:.1}+/-{:.1}ms | Warm={:.2}+/-{:.2}ms | Hot={:.2}+/-{:.2}ms (QPS={:.1})",
                    p.sweep_kind,
                    p.n_probe,
                    p.bq_oversample,
                    p.recall_at_10,
                    p.cold_p50_ms,
                    p.cold_p50_std_ms,
                    p.warm_nvme_p50_ms,
                    p.warm_nvme_p50_std_ms,
                    p.hot_ram_p50_ms,
                    p.hot_ram_p50_std_ms,
                    p.hot_ram_qps,
                );
            }
            println!(
                "Outputs written to {}/sift1m_multirepeat.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::V08HedgeBench {
            output_dir,
            sift_dir,
            doc_count,
            clusters,
            queries,
            n_probe,
            synthetic_rtt_ms,
            tail_probability,
            tail_delay_ms,
        } => {
            let config = HedgeBenchConfig {
                output_dir: output_dir.clone(),
                sift_dir,
                doc_count,
                clusters,
                queries,
                n_probe,
                synthetic_rtt_ms,
                tail_probability,
                tail_delay_ms,
                ..Default::default()
            };
            let report = run_v08_hedge_bench(config).await?;
            println!(
                "=== v0.8 Hedge Bench Complete (dataset={}, p99_reduction={:.1}%) ===",
                report.dataset, report.p99_reduction_pct
            );
            for r in [&report.unhedged, &report.hedged] {
                println!(
                    "[{:<8}] Recall@10={:.4} | Cold p50={:.1}ms p95={:.1}ms p99={:.1}ms | reqs={} hedges={} won={} extra={:.2}% | viol={}",
                    r.mode,
                    r.recall_at_10,
                    r.cold_p50_ms,
                    r.cold_p95_ms,
                    r.cold_p99_ms,
                    r.primary_requests,
                    r.hedges_issued,
                    r.hedges_won,
                    r.extra_get_pct,
                    r.immutability_violations,
                );
            }
            println!(
                "Outputs written to {}/v08_hedge_bench.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::V08WalBench {
            output_dir,
            writers,
            ops_per_writer,
            max_batch_ops,
            synthetic_rtt_ms,
        } => {
            let config = WalBenchConfig {
                output_dir: output_dir.clone(),
                writers,
                ops_per_writer,
                max_batch_ops,
                synthetic_rtt_ms,
                ..Default::default()
            };
            let report = run_v08_wal_bench(config).await?;
            println!(
                "=== v0.8 Pipelined WAL Bench Complete (speedup={:.2}x) ===",
                report.throughput_speedup
            );
            for r in [&report.unpipelined, &report.pipelined] {
                println!(
                    "[{:<16}] ops={} batches={} pipelined={} | {:.1}ms ({:.1} ops/s) | p50={:.1}ms p99={:.1}ms | conflicts={} lost={} viol={}",
                    r.mode,
                    r.total_ops,
                    r.batches_committed,
                    r.pipelined_batches,
                    r.elapsed_ms,
                    r.ops_per_sec,
                    r.p50_ms,
                    r.p99_ms,
                    r.cas_conflicts,
                    r.lost_writes,
                    r.immutability_violations,
                );
            }
            println!(
                "Outputs written to {}/v08_wal_bench.{{json,csv}}",
                output_dir.display(),
            );
        }
        Commands::V08SpfreshBench {
            output_dir,
            sift_dir,
            doc_count,
            clusters,
            rounds,
            queries,
        } => {
            let config = SpfreshBenchConfig {
                output_dir: output_dir.clone(),
                sift_dir,
                doc_count,
                clusters,
                rounds,
                queries,
                ..Default::default()
            };
            let report = run_v08_spfresh_bench(config).await?;
            println!(
                "=== v0.8 SPFresh Selective Bench Complete (dataset={}, docs={}, K={}, post_Recall@10={:.4}) ===",
                report.dataset, report.initial_docs, report.initial_clusters, report.post_update_recall_at_10
            );
            for r in &report.rounds {
                println!(
                    "[ROUND {}] +{} -{} | kmeans={} | prior_pst_read={:.2}% ({}/{}B) | WA={:.2}% | reused={} rewritten={} splits={} merges={} | viol={}",
                    r.round,
                    r.upserts,
                    r.deletes,
                    r.global_kmeans_runs,
                    r.prior_pst_read_pct,
                    r.prior_pst_bytes_read,
                    r.total_pst_bytes,
                    r.write_amplification_pct,
                    r.clusters_reused,
                    r.clusters_rewritten,
                    r.splits_triggered,
                    r.merges_triggered,
                    r.immutability_violations,
                );
            }
            println!(
                "[GC AUDIT] deleted_locator_map={} deleted_idx={} deleted_clusters={} protected={} branch_verified={} viol={}",
                report.gc_audit.deleted_locator_map_objects,
                report.gc_audit.deleted_index_objects,
                report.gc_audit.deleted_cluster_objects,
                report.gc_audit.protected_objects,
                report.gc_audit.branch_verified,
                report.gc_audit.immutability_violations,
            );
            println!(
                "Outputs written to {}/v08_spfresh_bench.{{json,csv}}",
                output_dir.display(),
            );
        }
    }

    Ok(())
}
