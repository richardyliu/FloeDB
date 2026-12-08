#!/usr/bin/env python3
"""Publication-grade external baseline benchmark harness for the Floe arXiv paper.

Compares identically defined metrics across:
  - hnswlib         (in-memory HNSW baseline, isolated build & serve subprocesses)
  - qdrant_ram      (Qdrant Docker, in-memory vectors & HNSW graph, gRPC)
  - qdrant_mmap     (Qdrant Docker, on-disk mmap vectors & HNSW graph, gRPC)
  - lancedb_ivf_pq  (LanceDB disk-backed IVF-PQ, isolated build & serve subprocesses)
  - lancedb_ivf_flat(LanceDB disk-backed IVF-Flat, isolated build & serve subprocesses)

Outputs structured JSON and flat CSV to `paper/data/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling modules resolve cleanly regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset_io import load_dataset
from metrics import collect_system_metadata
from workers import run_qdrant_baseline

ALL_BASELINES = [
    "hnswlib",
    "qdrant_ram",
    "qdrant_mmap",
    "lancedb_ivf_pq",
    "lancedb_ivf_flat",
]

CSV_COLUMNS = [
    "dataset",
    "doc_count",
    "dim",
    "metric",
    "gt_source",
    "queries",
    "top_k",
    "baseline",
    "operating_point",
    "ef_search",
    "nprobes",
    "refine_factor",
    "recall_at_k",
    "st_p50_ms",
    "st_p95_ms",
    "st_p99_ms",
    "st_mean_ms",
    "st_qps",
    "mt_threads",
    "mt_p50_ms",
    "mt_p95_ms",
    "mt_p99_ms",
    "mt_mean_ms",
    "mt_qps",
    "cold_operating_point",
    "cold_first_query_ms",
    "cold_p50_ms",
    "cold_p95_ms",
    "cold_p99_ms",
    "index_build_sec",
    "load_sec",
    "build_peak_rss_mib",
    "serve_rss_after_load_mib",
    "serve_steady_rss_mib",
    "serve_peak_rss_mib",
    "on_disk_mib",
    "on_disk_bytes",
]


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _run_isolated_worker(task: str, cfg: dict[str, Any], tmp_dir: Path) -> dict[str, Any]:
    cfg_path = tmp_dir / f"{task}_cfg.json"
    res_path = tmp_dir / f"{task}_res.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "workers.py"),
        "--task",
        task,
        "--config-json",
        str(cfg_path),
        "--result-json",
        str(res_path),
    ]
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker task '{task}' failed with exit code {proc.returncode}")
    return json.loads(res_path.read_text())


def _merge_build_serve(build_res: dict[str, Any], serve_res: dict[str, Any]) -> dict[str, Any]:
    merged = dict(build_res)
    merged.update(serve_res)
    return merged


def _select_matched_operating_points(
    points: list[dict[str, Any]], targets: tuple[float, ...] = (0.90, 0.95, 0.98)
) -> dict[str, Any]:
    """Select the fastest operating point meeting each target Recall@k (or closest below)."""
    matched: dict[str, Any] = {}
    for target in targets:
        key = f"recall_ge_{int(round(target * 100))}"
        qualifying = [p for p in points if p["recall_at_k"] >= target]
        if qualifying:
            best = min(qualifying, key=lambda p: p["st_p50_ms"])
            matched[key] = {
                "met_target": True,
                "operating_point": best["operating_point"],
                "recall_at_k": best["recall_at_k"],
                "st_p50_ms": best["st_p50_ms"],
                "st_p99_ms": best["st_p99_ms"],
                "st_qps": best["st_qps"],
                "mt_qps": best["mt_qps"],
            }
        elif points:
            best = max(points, key=lambda p: p["recall_at_k"])
            matched[key] = {
                "met_target": False,
                "operating_point": best["operating_point"],
                "recall_at_k": best["recall_at_k"],
                "st_p50_ms": best["st_p50_ms"],
                "st_p99_ms": best["st_p99_ms"],
                "st_qps": best["st_qps"],
                "mt_qps": best["mt_qps"],
            }
    return matched


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = SCRIPT_DIR.parent.parent
    parser = argparse.ArgumentParser(
        description="Run reproducible external vector DB baselines (hnswlib, Qdrant RAM/mmap, LanceDB IVF-PQ/IVF-Flat).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset arguments
    ds = parser.add_argument_group("Dataset")
    ds.add_argument(
        "--sift-dir",
        default=str(repo_root / ".floe-data/datasets/sift1m"),
        help="Directory containing sift_base.fvecs, sift_query.fvecs, sift_groundtruth.ivecs",
    )
    ds.add_argument("--dataset-fvecs", default=None, help="Custom base vectors .fvecs path (overrides --sift-dir)")
    ds.add_argument("--queries-fvecs", default=None, help="Custom query vectors .fvecs path")
    ds.add_argument("--gt-ivecs", default=None, help="Optional exact ground-truth .ivecs path")
    ds.add_argument("--dataset-name", default=None, help="Logical dataset label for JSON/CSV output")
    ds.add_argument("--metric", default="l2", choices=["l2", "cosine", "dot"], help="Distance metric")
    ds.add_argument("--base-limit", type=int, default=None, help="Optional cap on base vectors (e.g. 5000 for smoke test)")
    ds.add_argument("--query-limit", type=int, default=1000, help="Number of queries to evaluate")
    ds.add_argument("--top-k", type=int, default=10, help="Top-k for Recall@k and search limit")
    ds.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic clustered vectors instead of fvecs")
    ds.add_argument("--synthetic-dim", type=int, default=128, help="Vector dimension when --synthetic is set")

    # Baseline selection & sweeps
    bm = parser.add_argument_group("Baselines & Sweeps")
    bm.add_argument(
        "--baselines",
        default="all",
        help=f"Comma-separated list from {ALL_BASELINES} or 'all'",
    )
    bm.add_argument("--hnsw-m", type=int, default=16, help="HNSW M parameter (hnswlib & Qdrant)")
    bm.add_argument("--hnsw-ef-construct", type=int, default=200, help="HNSW ef_construction (hnswlib & Qdrant)")
    bm.add_argument(
        "--hnsw-ef-sweep",
        default="16,32,64,128,256,512",
        help="Comma-separated ef_search sweep for hnswlib",
    )
    bm.add_argument(
        "--qdrant-ef-sweep",
        default="16,32,64,128,256,512",
        help="Comma-separated hnsw_ef sweep for Qdrant RAM & mmap",
    )
    bm.add_argument("--ivf-partitions", type=int, default=None, help="LanceDB IVF partitions (auto if omitted)")
    bm.add_argument("--pq-sub-vectors", type=int, default=None, help="LanceDB PQ sub-vectors (auto dim//8 if omitted)")
    bm.add_argument(
        "--lancedb-nprobes-sweep",
        default="8,16,32,64,128",
        help="Comma-separated nprobes sweep for LanceDB IVF-PQ & IVF-Flat",
    )
    bm.add_argument(
        "--lancedb-refine-sweep",
        default="1,10,20",
        help="Comma-separated refine_factor sweep for LanceDB IVF-PQ",
    )

    # Execution & hardware settings
    ex = parser.add_argument_group("Execution & Runtime")
    ex.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4), help="Concurrency threads for multi-thread QPS")
    ex.add_argument("--build-threads", type=int, default=os.cpu_count() or 8, help="Threads for index construction")
    ex.add_argument("--warmup-queries", type=int, default=50, help="Warmup queries before each operating point")
    ex.add_argument("--cold-queries", type=int, default=10, help="Cold queries measured immediately after reload/restart")
    ex.add_argument("--seed", type=int, default=20261206, help="Deterministic seed")
    ex.add_argument("--qdrant-image", default="qdrant/qdrant:latest", help="Docker image for Qdrant")
    ex.add_argument("--qdrant-http-port", type=int, default=16333, help="Host HTTP port for Qdrant container")
    ex.add_argument("--qdrant-grpc-port", type=int, default=16334, help="Host gRPC port for Qdrant container")
    ex.add_argument("--qdrant-batch-size", type=int, default=2000, help="Upsert batch size for Qdrant bulk load")

    # Output arguments
    out = parser.add_argument_group("Output & Storage")
    out.add_argument(
        "--output-dir",
        default=str(repo_root / "paper/data"),
        help="Directory for structured JSON and CSV results",
    )
    out.add_argument(
        "--output-prefix",
        default=None,
        help="Filename prefix for JSON/CSV outputs (defaults to baselines_<dataset_name>)",
    )
    out.add_argument(
        "--work-dir",
        default=None,
        help="Working directory for temporary persisted indexes (defaults to system temp dir)",
    )
    out.add_argument(
        "--keep-indexes",
        action="store_true",
        help="Keep persisted index directories after run instead of cleaning up",
    )

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.baselines.strip().lower() == "all":
        selected = list(ALL_BASELINES)
    else:
        selected = [b.strip() for b in args.baselines.split(",") if b.strip()]
        invalid = [b for b in selected if b not in ALL_BASELINES]
        if invalid:
            parser.error(f"Unknown baselines {invalid}. Valid choices: {ALL_BASELINES}")

    dataset_kwargs = {
        "sift_dir": args.sift_dir if args.dataset_fvecs is None else None,
        "dataset_fvecs": args.dataset_fvecs,
        "queries_fvecs": args.queries_fvecs,
        "gt_ivecs": args.gt_ivecs,
        "dataset_name": args.dataset_name,
        "metric": args.metric,
        "base_limit": args.base_limit,
        "query_limit": args.query_limit,
        "top_k": args.top_k,
        "synthetic": args.synthetic,
        "synthetic_base": args.base_limit or 5000,
        "synthetic_queries": args.query_limit,
        "synthetic_dim": args.synthetic_dim,
    }

    print(f"[baselines] Loading dataset metadata & exact ground truth...", flush=True)
    bundle = load_dataset(**dataset_kwargs)
    print(
        f"[baselines] Dataset={bundle.name} N={bundle.num_base:,} D={bundle.dim} "
        f"Q={bundle.num_queries:,} metric={bundle.metric} gt_source={bundle.gt_source}",
        flush=True,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or f"baselines_{bundle.name}"

    owns_work_dir = args.work_dir is None
    work_dir = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix=f"floe_baselines_{bundle.name}_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    # Save queries & ground truth once as compact .npy files so serve subprocesses
    # never load the large base vector matrix into RSS!
    queries_npy = work_dir / "queries.npy"
    gt_npy = work_dir / "gt.npy"
    np.save(queries_npy, bundle.queries)
    np.save(gt_npy, bundle.ground_truth)

    dataset_summary = {
        "name": bundle.name,
        "doc_count": bundle.num_base,
        "dim": bundle.dim,
        "metric": bundle.metric,
        "queries": bundle.num_queries,
        "top_k": args.top_k,
        "gt_source": bundle.gt_source,
    }
    # Release base vectors from orchestrator RAM before running baselines
    del bundle

    common_cfg = {
        "dataset_kwargs": dataset_kwargs,
        "queries_npy": str(queries_npy),
        "gt_npy": str(gt_npy),
        "top_k": args.top_k,
        "hnsw_m": args.hnsw_m,
        "hnsw_ef_construct": args.hnsw_ef_construct,
        "hnsw_ef_sweep": _parse_int_list(args.hnsw_ef_sweep),
        "qdrant_ef_sweep": _parse_int_list(args.qdrant_ef_sweep),
        "ivf_partitions": args.ivf_partitions,
        "pq_sub_vectors": args.pq_sub_vectors,
        "lancedb_nprobes_sweep": _parse_int_list(args.lancedb_nprobes_sweep),
        "lancedb_refine_sweep": _parse_int_list(args.lancedb_refine_sweep),
        "mt_threads": args.threads,
        "build_threads": args.build_threads,
        "warmup_queries": args.warmup_queries,
        "cold_queries": args.cold_queries,
        "seed": args.seed,
        "qdrant_image": args.qdrant_image,
        "qdrant_http_port": args.qdrant_http_port,
        "qdrant_grpc_port": args.qdrant_grpc_port,
        "qdrant_batch_size": args.qdrant_batch_size,
    }

    results: list[dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    try:
        for baseline in selected:
            print(f"\n[baselines] === Running {baseline} ===", flush=True)
            b_idx_dir = work_dir / f"idx_{baseline}"
            b_cfg = dict(common_cfg, index_dir=str(b_idx_dir))

            if baseline == "hnswlib":
                b_res = _run_isolated_worker("hnswlib_build", b_cfg, work_dir)
                s_res = _run_isolated_worker("hnswlib_serve", b_cfg, work_dir)
                combined = _merge_build_serve(b_res, s_res)
            elif baseline in ("lancedb_ivf_pq", "lancedb_ivf_flat"):
                b_cfg["variant"] = "ivf_pq" if baseline == "lancedb_ivf_pq" else "ivf_flat"
                b_res = _run_isolated_worker("lancedb_build", b_cfg, work_dir)
                s_res = _run_isolated_worker("lancedb_serve", b_cfg, work_dir)
                combined = _merge_build_serve(b_res, s_res)
            elif baseline in ("qdrant_ram", "qdrant_mmap"):
                b_cfg["mode"] = "ram" if baseline == "qdrant_ram" else "mmap"
                combined = run_qdrant_baseline(b_cfg)
            else:
                raise ValueError(f"Unhandled baseline: {baseline}")

            combined["matched_operating_points"] = _select_matched_operating_points(combined["points"])
            results.append(combined)

            print(
                f"[baselines] {baseline}: build={combined['index_build_sec']:.2f}s "
                f"build_rss={combined['build_peak_rss_mib']:.1f}MiB "
                f"serve_rss={combined['serve_steady_rss_mib']:.1f}MiB "
                f"disk={combined['on_disk_mib']:.2f}MiB "
                f"cold_q0={combined['cold']['cold_first_query_ms']:.2f}ms",
                flush=True,
            )
            if not args.keep_indexes and b_idx_dir.exists():
                shutil.rmtree(b_idx_dir, ignore_errors=True)
    finally:
        if not args.keep_indexes and owns_work_dir and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)

    total_wall_sec = time.perf_counter() - t_suite0
    payload = {
        "schema_version": "1.0",
        "methodology": {
            "recall_definition": "mean_q(|pred[:k] intersect gt[:k]| / k)",
            "cold_cache_method": "fresh_subprocess_or_docker_container_restart_before_warmup",
            "memory_isolation": "separate_build_and_serve_subprocesses_for_local_libs_docker_stats_for_qdrant",
            "mt_concurrency": "ThreadPoolExecutor_individual_queries",
        },
        "system": collect_system_metadata(args.qdrant_image),
        "cli_args": vars(args),
        "dataset": dataset_summary,
        "total_wall_sec": total_wall_sec,
        "baselines": results,
    }

    json_path = out_dir / f"{prefix}.json"
    csv_path = out_dir / f"{prefix}.csv"

    json_path.write_text(json.dumps(payload, indent=2))

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for b in results:
            cold = b["cold"]
            for pt in b["points"]:
                writer.writerow(
                    {
                        "dataset": dataset_summary["name"],
                        "doc_count": dataset_summary["doc_count"],
                        "dim": dataset_summary["dim"],
                        "metric": dataset_summary["metric"],
                        "gt_source": dataset_summary["gt_source"],
                        "queries": dataset_summary["queries"],
                        "top_k": dataset_summary["top_k"],
                        "baseline": b["baseline"],
                        "operating_point": pt["operating_point"],
                        "ef_search": pt["ef_search"],
                        "nprobes": pt["nprobes"],
                        "refine_factor": pt["refine_factor"],
                        "recall_at_k": f"{pt['recall_at_k']:.6f}",
                        "st_p50_ms": f"{pt['st_p50_ms']:.4f}",
                        "st_p95_ms": f"{pt['st_p95_ms']:.4f}",
                        "st_p99_ms": f"{pt['st_p99_ms']:.4f}",
                        "st_mean_ms": f"{pt['st_mean_ms']:.4f}",
                        "st_qps": f"{pt['st_qps']:.2f}",
                        "mt_threads": pt["mt_threads"],
                        "mt_p50_ms": f"{pt['mt_p50_ms']:.4f}",
                        "mt_p95_ms": f"{pt['mt_p95_ms']:.4f}",
                        "mt_p99_ms": f"{pt['mt_p99_ms']:.4f}",
                        "mt_mean_ms": f"{pt['mt_mean_ms']:.4f}",
                        "mt_qps": f"{pt['mt_qps']:.2f}",
                        "cold_operating_point": cold.get("cold_operating_point", ""),
                        "cold_first_query_ms": f"{cold['cold_first_query_ms']:.4f}",
                        "cold_p50_ms": f"{cold['cold_p50_ms']:.4f}",
                        "cold_p95_ms": f"{cold['cold_p95_ms']:.4f}",
                        "cold_p99_ms": f"{cold['cold_p99_ms']:.4f}",
                        "index_build_sec": f"{b['index_build_sec']:.4f}",
                        "load_sec": f"{b['load_sec']:.4f}",
                        "build_peak_rss_mib": f"{b['build_peak_rss_mib']:.2f}",
                        "serve_rss_after_load_mib": f"{b['serve_rss_after_load_mib']:.2f}",
                        "serve_steady_rss_mib": f"{b['serve_steady_rss_mib']:.2f}",
                        "serve_peak_rss_mib": f"{b['serve_peak_rss_mib']:.2f}",
                        "on_disk_mib": f"{b['on_disk_mib']:.3f}",
                        "on_disk_bytes": b["on_disk_bytes"],
                    }
                )

    print(f"\n[baselines] Done in {total_wall_sec:.2f}s.")
    print(f"[baselines] JSON: {json_path}")
    print(f"[baselines] CSV:  {csv_path}")

    # Print concise summary table at matched ~0.95 recall (or best available)
    print("\nSummary (Best operating point >= 0.95 Recall@k, or max recall):")
    header = (
        f"{'Baseline':<18} {'OpPoint':<22} {'R@k':>7} {'ST p50':>9} {'ST p99':>9} "
        f"{'ST QPS':>9} {'MT QPS':>9} {'Cold q0':>9} {'BuildRSS':>10} {'ServeRSS':>10} {'DiskMiB':>9} {'BuildS':>8}"
    )
    print(header)
    print("-" * len(header))
    for b in results:
        m95 = b["matched_operating_points"].get("recall_ge_95", {})
        print(
            f"{b['baseline']:<18} {str(m95.get('operating_point', '-')):<22} "
            f"{m95.get('recall_at_k', 0.0):>7.4f} "
            f"{m95.get('st_p50_ms', 0.0):>8.3f}m "
            f"{m95.get('st_p99_ms', 0.0):>8.3f}m "
            f"{m95.get('st_qps', 0.0):>9.1f} "
            f"{m95.get('mt_qps', 0.0):>9.1f} "
            f"{b['cold']['cold_first_query_ms']:>8.2f}m "
            f"{b['build_peak_rss_mib']:>9.1f}M "
            f"{b['serve_steady_rss_mib']:>9.1f}M "
            f"{b['on_disk_mib']:>9.2f} "
            f"{b['index_build_sec']:>8.2f}"
        )


if __name__ == "__main__":
    main()
