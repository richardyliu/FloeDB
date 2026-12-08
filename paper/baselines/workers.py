"""Isolated worker routines for external vector DB baselines.

For in-process libraries (hnswlib, LanceDB), `run_baselines.py` invokes this
module in TWO separate subprocesses per baseline:
  1. `build` subprocess: loads base vectors, builds & persists the index,
     measures exact build time, build peak RSS (MiB), and on-disk footprint.
  2. `serve` subprocess: starts fresh without loading base vectors, loads the
     persisted index from disk, measures cold first-query latency, serving RSS
     (after load, steady-state, and peak), warmup, Recall@k, single-thread
     latency/QPS, and multi-thread latency/QPS across all operating points.

For Qdrant (RAM and mmap modes), Docker containers provide full process
isolation; the Qdrant worker stops and restarts a fresh container between
build and serve phases so cold latency and serving RSS are cleanly isolated.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from dataset_io import compute_recall_at_k, load_dataset
from metrics import (
    MIB,
    MemorySampler,
    dir_size_bytes,
    get_current_rss_mib,
    get_docker_mem_mib,
    get_process_max_rss_mib,
    summarize_latencies,
)


# ---------------------------------------------------------------------------
# Common query benchmarking primitives (IDENTICAL across every baseline)
# ---------------------------------------------------------------------------


def _run_cold_queries(
    query_fn: Callable[[np.ndarray], list[int]],
    queries: np.ndarray,
    num_cold: int,
) -> dict[str, Any]:
    """Run the first `num_cold` queries BEFORE any warmup on a freshly opened index."""
    n = min(num_cold, queries.shape[0])
    latencies_ms: list[float] = []
    for i in range(n):
        t0 = time.perf_counter()
        _ = query_fn(queries[i])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    stats = summarize_latencies(latencies_ms)
    return {
        "cold_queries": n,
        "cold_first_query_ms": latencies_ms[0] if latencies_ms else 0.0,
        "cold_p50_ms": stats["p50_ms"],
        "cold_p95_ms": stats["p95_ms"],
        "cold_p99_ms": stats["p99_ms"],
        "cold_mean_ms": stats["mean_ms"],
    }


def _run_operating_point(
    *,
    query_fn_st: Callable[[np.ndarray], list[int]],
    query_fn_mt_factory: Callable[[], Callable[[np.ndarray], list[int]]],
    queries: np.ndarray,
    gt: np.ndarray,
    top_k: int,
    warmup_queries: int,
    mt_threads: int,
) -> dict[str, Any]:
    """Evaluate a single operating point with identical ST and MT timing & Recall@k."""
    n_q = queries.shape[0]
    n_warm = min(warmup_queries, n_q)
    for i in range(n_warm):
        _ = query_fn_st(queries[i])

    # Single-thread sequential evaluation (latencies + exact predictions for Recall@k)
    st_latencies_ms: list[float] = []
    preds: list[list[int]] = []
    t_st_start = time.perf_counter()
    for i in range(n_q):
        t0 = time.perf_counter()
        ids = query_fn_st(queries[i])
        st_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds.append(ids)
    t_st_elapsed = time.perf_counter() - t_st_start

    recall = compute_recall_at_k(preds, gt, top_k)
    st_stats = summarize_latencies(st_latencies_ms)
    st_qps = n_q / t_st_elapsed if t_st_elapsed > 0 else 0.0

    # Multi-thread concurrent evaluation (per-query tasks across ThreadPoolExecutor)
    tls = threading.local()

    def _mt_worker(idx: int) -> float:
        fn = getattr(tls, "fn", None)
        if fn is None:
            fn = query_fn_mt_factory()
            tls.fn = fn
        t0 = time.perf_counter()
        _ = fn(queries[idx])
        return (time.perf_counter() - t0) * 1000.0

    t_mt_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=mt_threads) as pool:
        mt_latencies_ms = list(pool.map(_mt_worker, range(n_q)))
    t_mt_elapsed = time.perf_counter() - t_mt_start

    mt_stats = summarize_latencies(mt_latencies_ms)
    mt_qps = n_q / t_mt_elapsed if t_mt_elapsed > 0 else 0.0

    return {
        "recall_at_k": recall,
        "st_p50_ms": st_stats["p50_ms"],
        "st_p95_ms": st_stats["p95_ms"],
        "st_p99_ms": st_stats["p99_ms"],
        "st_mean_ms": st_stats["mean_ms"],
        "st_qps": st_qps,
        "mt_threads": mt_threads,
        "mt_p50_ms": mt_stats["p50_ms"],
        "mt_p95_ms": mt_stats["p95_ms"],
        "mt_p99_ms": mt_stats["p99_ms"],
        "mt_mean_ms": mt_stats["mean_ms"],
        "mt_qps": mt_qps,
    }


# ---------------------------------------------------------------------------
# 1. hnswlib workers (isolated build & serve subprocesses)
# ---------------------------------------------------------------------------


def _hnswlib_space(metric: str) -> str:
    return {"l2": "l2", "cosine": "cosine", "dot": "ip"}[metric]


def hnswlib_build(cfg: dict[str, Any]) -> dict[str, Any]:
    import hnswlib

    bundle = load_dataset(**cfg["dataset_kwargs"])
    index_dir = Path(cfg["index_dir"])
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "index.bin"

    space = _hnswlib_space(bundle.metric)
    m = int(cfg["hnsw_m"])
    ef_c = int(cfg["hnsw_ef_construct"])
    build_threads = int(cfg["build_threads"])
    seed = int(cfg["seed"])

    sampler = MemorySampler(get_current_rss_mib, interval_sec=0.05).start()
    t0 = time.perf_counter()
    index = hnswlib.Index(space=space, dim=bundle.dim)
    index.init_index(max_elements=bundle.num_base, ef_construction=ef_c, M=m, random_seed=seed)
    index.set_num_threads(build_threads)
    ids = np.arange(bundle.num_base, dtype=np.int64)
    index.add_items(bundle.base, ids)
    t_build_only = time.perf_counter() - t0
    index.save_index(str(index_path))
    t_total = time.perf_counter() - t0
    sampled_peak = sampler.stop()
    os_peak = get_process_max_rss_mib()

    meta = {
        "space": space,
        "dim": bundle.dim,
        "num_base": bundle.num_base,
        "M": m,
        "ef_construction": ef_c,
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    disk_bytes = dir_size_bytes(index_dir)

    return {
        "baseline": "hnswlib",
        "index_build_sec": t_total,
        "index_build_in_ram_sec": t_build_only,
        "build_peak_rss_mib": max(sampled_peak, os_peak),
        "build_sampled_peak_rss_mib": sampled_peak,
        "on_disk_bytes": disk_bytes,
        "on_disk_mib": disk_bytes / MIB,
        "index_params": meta,
    }


def hnswlib_serve(cfg: dict[str, Any]) -> dict[str, Any]:
    import hnswlib

    # Load ONLY queries and ground truth (keep serving RSS strictly free of base vectors!)
    queries = np.load(cfg["queries_npy"])
    gt = np.load(cfg["gt_npy"])
    index_dir = Path(cfg["index_dir"])
    meta = json.loads((index_dir / "meta.json").read_text())
    index_path = index_dir / "index.bin"

    sampler = MemorySampler(get_current_rss_mib, interval_sec=0.05).start()
    t_load0 = time.perf_counter()
    index = hnswlib.Index(space=meta["space"], dim=int(meta["dim"]))
    index.load_index(str(index_path), max_elements=int(meta["num_base"]))
    index.set_num_threads(1)
    load_sec = time.perf_counter() - t_load0
    rss_after_load = get_current_rss_mib()

    top_k = int(cfg["top_k"])
    ef_sweep = [int(x) for x in cfg["hnsw_ef_sweep"]]
    default_cold_ef = max(top_k, ef_sweep[len(ef_sweep) // 2])
    index.set_ef(default_cold_ef)

    def _query_one(q: np.ndarray) -> list[int]:
        labels, _dists = index.knn_query(q, k=top_k)
        return [int(x) for x in labels[0]]

    cold_stats = _run_cold_queries(_query_one, queries, int(cfg["cold_queries"]))
    cold_stats["cold_operating_point"] = f"ef={default_cold_ef}"

    points: list[dict[str, Any]] = []
    for ef in ef_sweep:
        if ef < top_k:
            continue
        index.set_ef(ef)
        res = _run_operating_point(
            query_fn_st=_query_one,
            query_fn_mt_factory=lambda: _query_one,
            queries=queries,
            gt=gt,
            top_k=top_k,
            warmup_queries=int(cfg["warmup_queries"]),
            mt_threads=int(cfg["mt_threads"]),
        )
        res["operating_point"] = f"ef={ef}"
        res["ef_search"] = ef
        res["nprobes"] = None
        res["refine_factor"] = None
        res["rss_mib_snapshot"] = get_current_rss_mib()
        points.append(res)

    rss_steady = get_current_rss_mib()
    sampled_peak = sampler.stop()
    os_peak = get_process_max_rss_mib()

    return {
        "baseline": "hnswlib",
        "load_sec": load_sec,
        "serve_rss_after_load_mib": rss_after_load,
        "serve_steady_rss_mib": rss_steady,
        "serve_peak_rss_mib": max(sampled_peak, os_peak),
        "cold": cold_stats,
        "points": points,
    }


# ---------------------------------------------------------------------------
# 2. LanceDB workers (IVF-PQ and IVF-Flat, isolated build & serve subprocesses)
# ---------------------------------------------------------------------------


def _default_ivf_partitions(num_base: int, override: Optional[int]) -> int:
    if override is not None:
        return min(int(override), max(1, num_base // 4))
    if num_base >= 500_000:
        return 2048
    if num_base >= 50_000:
        return 512
    return max(16, min(256, int(round(math.sqrt(num_base)))))


def _default_pq_sub_vectors(dim: int, override: Optional[int]) -> int:
    if override is not None:
        if dim % int(override) != 0:
            raise ValueError(f"pq_sub_vectors={override} must divide dim={dim}")
        return int(override)
    target = max(1, dim // 8)
    for sv in range(target, 0, -1):
        if dim % sv == 0:
            return sv
    return 1


def lancedb_build(cfg: dict[str, Any]) -> dict[str, Any]:
    import lancedb
    import pyarrow as pa

    variant = cfg["variant"]  # "ivf_pq" or "ivf_flat"
    baseline_name = f"lancedb_{variant}"
    bundle = load_dataset(**cfg["dataset_kwargs"])
    index_dir = Path(cfg["index_dir"])
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    num_partitions = _default_ivf_partitions(bundle.num_base, cfg.get("ivf_partitions"))
    num_sub_vectors = (
        _default_pq_sub_vectors(bundle.dim, cfg.get("pq_sub_vectors"))
        if variant == "ivf_pq"
        else None
    )

    sampler = MemorySampler(get_current_rss_mib, interval_sec=0.05).start()
    t0 = time.perf_counter()

    db = lancedb.connect(str(index_dir))
    ids_arr = pa.array(np.arange(bundle.num_base, dtype=np.int64), type=pa.int64())
    flat_vals = pa.array(bundle.base.reshape(-1), type=pa.float32())
    vec_arr = pa.FixedSizeListArray.from_arrays(flat_vals, bundle.dim)
    arrow_tbl = pa.table({"id": ids_arr, "vector": vec_arr})

    tbl = db.create_table("vectors", data=arrow_tbl, mode="overwrite")
    t_ingest = time.perf_counter() - t0

    t_idx0 = time.perf_counter()
    if variant == "ivf_pq":
        tbl.create_index(
            metric=bundle.metric,
            num_partitions=num_partitions,
            num_sub_vectors=num_sub_vectors,
            index_type="IVF_PQ",
            vector_column_name="vector",
            replace=True,
            wait_timeout=timedelta(hours=2),
        )
    elif variant == "ivf_flat":
        tbl.create_index(
            metric=bundle.metric,
            num_partitions=num_partitions,
            index_type="IVF_FLAT",
            vector_column_name="vector",
            replace=True,
            wait_timeout=timedelta(hours=2),
        )
    else:
        raise ValueError(f"Unknown LanceDB variant: {variant}")

    t_idx = time.perf_counter() - t_idx0
    t_total = time.perf_counter() - t0
    sampled_peak = sampler.stop()
    os_peak = get_process_max_rss_mib()

    meta = {
        "variant": variant,
        "index_type": "IVF_PQ" if variant == "ivf_pq" else "IVF_FLAT",
        "metric": bundle.metric,
        "dim": bundle.dim,
        "num_base": bundle.num_base,
        "num_partitions": num_partitions,
        "num_sub_vectors": num_sub_vectors,
    }
    (index_dir / "bench_meta.json").write_text(json.dumps(meta, indent=2))
    disk_bytes = dir_size_bytes(index_dir)

    return {
        "baseline": baseline_name,
        "index_build_sec": t_total,
        "ingest_sec": t_ingest,
        "index_create_sec": t_idx,
        "build_peak_rss_mib": max(sampled_peak, os_peak),
        "build_sampled_peak_rss_mib": sampled_peak,
        "on_disk_bytes": disk_bytes,
        "on_disk_mib": disk_bytes / MIB,
        "index_params": meta,
    }


def lancedb_serve(cfg: dict[str, Any]) -> dict[str, Any]:
    import lancedb

    variant = cfg["variant"]
    baseline_name = f"lancedb_{variant}"
    queries = np.load(cfg["queries_npy"])
    gt = np.load(cfg["gt_npy"])
    index_dir = Path(cfg["index_dir"])
    meta = json.loads((index_dir / "bench_meta.json").read_text())
    metric = meta["metric"]
    num_partitions = int(meta["num_partitions"])
    top_k = int(cfg["top_k"])

    sampler = MemorySampler(get_current_rss_mib, interval_sec=0.05).start()
    t_load0 = time.perf_counter()
    db = lancedb.connect(str(index_dir))
    tbl = db.open_table("vectors")
    load_sec = time.perf_counter() - t_load0
    rss_after_load = get_current_rss_mib()

    def _make_query_fn(nprobes: int, refine_factor: Optional[int]) -> Callable[[np.ndarray], list[int]]:
        def _q(q_vec: np.ndarray) -> list[int]:
            builder = tbl.search(q_vec, vector_column_name="vector").metric(metric).nprobes(nprobes)
            if refine_factor is not None and refine_factor > 1:
                builder = builder.refine_factor(refine_factor)
            res = builder.select(["id", "_distance"]).limit(top_k).to_arrow()
            return [int(x) for x in res["id"].to_pylist()]

        return _q

    raw_nprobes = [int(x) for x in cfg["lancedb_nprobes_sweep"]]
    nprobes_sweep = sorted({min(p, num_partitions) for p in raw_nprobes if p >= 1})

    if variant == "ivf_pq":
        refine_sweep = [int(x) for x in cfg["lancedb_refine_sweep"]]
        cold_np = nprobes_sweep[min(len(nprobes_sweep) - 1, len(nprobes_sweep) // 2)]
        cold_rf = refine_sweep[min(len(refine_sweep) - 1, 1)] if len(refine_sweep) > 1 else refine_sweep[0]
        cold_fn = _make_query_fn(cold_np, cold_rf)
        cold_label = f"nprobes={cold_np},refine={cold_rf}"
        combos = [(np_, rf) for np_ in nprobes_sweep for rf in refine_sweep]
    else:
        cold_np = nprobes_sweep[min(len(nprobes_sweep) - 1, len(nprobes_sweep) // 2)]
        cold_fn = _make_query_fn(cold_np, None)
        cold_label = f"nprobes={cold_np}"
        combos = [(np_, None) for np_ in nprobes_sweep]

    cold_stats = _run_cold_queries(cold_fn, queries, int(cfg["cold_queries"]))
    cold_stats["cold_operating_point"] = cold_label

    points: list[dict[str, Any]] = []
    for nprobes, refine_factor in combos:
        qfn = _make_query_fn(nprobes, refine_factor)
        res = _run_operating_point(
            query_fn_st=qfn,
            query_fn_mt_factory=lambda _np=nprobes, _rf=refine_factor: _make_query_fn(_np, _rf),
            queries=queries,
            gt=gt,
            top_k=top_k,
            warmup_queries=int(cfg["warmup_queries"]),
            mt_threads=int(cfg["mt_threads"]),
        )
        res["operating_point"] = (
            f"nprobes={nprobes},refine={refine_factor}"
            if refine_factor is not None
            else f"nprobes={nprobes}"
        )
        res["ef_search"] = None
        res["nprobes"] = nprobes
        res["refine_factor"] = refine_factor
        res["rss_mib_snapshot"] = get_current_rss_mib()
        points.append(res)

    rss_steady = get_current_rss_mib()
    sampled_peak = sampler.stop()
    os_peak = get_process_max_rss_mib()

    return {
        "baseline": baseline_name,
        "load_sec": load_sec,
        "serve_rss_after_load_mib": rss_after_load,
        "serve_steady_rss_mib": rss_steady,
        "serve_peak_rss_mib": max(sampled_peak, os_peak),
        "cold": cold_stats,
        "points": points,
    }


# ---------------------------------------------------------------------------
# 3. Qdrant Docker runner (RAM mode and on-disk mmap mode)
# ---------------------------------------------------------------------------


def _qdrant_distance(metric: str):
    from qdrant_client import models

    return {
        "l2": models.Distance.EUCLID,
        "cosine": models.Distance.COSINE,
        "dot": models.Distance.DOT,
    }[metric]


def _docker_rm_force(container_name: str) -> None:
    subprocess.run(
        ["docker", "rm", "-f", container_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _start_qdrant_container(
    *,
    image: str,
    container_name: str,
    storage_dir: Path,
    http_port: int,
    grpc_port: int,
    ready_timeout_sec: float = 60.0,
) -> dict[str, Any]:
    import urllib.request

    _docker_rm_force(container_name)
    storage_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            container_name,
            "-p",
            f"127.0.0.1:{http_port}:6333",
            "-p",
            f"127.0.0.1:{grpc_port}:6334",
            "-v",
            f"{storage_dir.resolve()}:/qdrant/storage",
            "-e",
            "QDRANT__TELEMETRY_DISABLED=true",
            image,
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    deadline = time.perf_counter() + ready_timeout_sec
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{http_port}/readyz", timeout=2.0) as resp:
                if resp.status == 200:
                    with urllib.request.urlopen(f"http://127.0.0.1:{http_port}/", timeout=2.0) as info:
                        return json.loads(info.read().decode("utf-8"))
        except Exception:
            time.sleep(0.25)

    logs = subprocess.run(["docker", "logs", container_name], capture_output=True, text=True, check=False)
    _docker_rm_force(container_name)
    raise RuntimeError(f"Qdrant container {container_name} failed readiness check:\n{logs.stdout}\n{logs.stderr}")


def _wait_qdrant_collection_ready(
    client: Any,
    collection_name: str,
    expected_points: int,
    *,
    require_indexed: bool = True,
    timeout_sec: float = 7200.0,
) -> Any:
    """Wait for Qdrant collection to finish indexing / recovery.

    In Qdrant 1.20+, a freshly restarted or idle-optimized collection can report
    status GREY even when `points_count == indexed_vectors_count == N` and
    `optimizer_status == "ok"`. Accept GREEN immediately, or GREY once all
    points are present (and indexed when `require_indexed=True`) and optimizer
    status is OK for two consecutive checks.
    """
    from qdrant_client.models import CollectionStatus, OptimizersStatusOneOf

    deadline = time.perf_counter() + timeout_sec
    last_info = None
    grey_ok_streak = 0
    while time.perf_counter() < deadline:
        info = client.get_collection(collection_name)
        last_info = info
        pts = info.points_count or 0
        idx_pts = info.indexed_vectors_count or 0
        opt_ok = info.optimizer_status == OptimizersStatusOneOf.OK or info.optimizer_status == "ok"
        indexed_ok = (not require_indexed) or (idx_pts >= expected_points)

        if pts >= expected_points and indexed_ok and opt_ok:
            if info.status == CollectionStatus.GREEN:
                return info
            if info.status == CollectionStatus.GREY:
                grey_ok_streak += 1
                if not require_indexed or grey_ok_streak >= 3:
                    return info
            else:
                grey_ok_streak = 0
        else:
            grey_ok_streak = 0
        time.sleep(0.5)
    raise TimeoutError(f"Qdrant collection '{collection_name}' did not become ready: {last_info}")


def run_qdrant_baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run full Qdrant build -> stop -> cold restart -> serve benchmark in Docker."""
    from qdrant_client import QdrantClient, models

    mode = cfg["mode"]  # "ram" or "mmap"
    baseline_name = f"qdrant_{mode}"
    is_mmap = mode == "mmap"

    bundle = load_dataset(**cfg["dataset_kwargs"])
    storage_dir = Path(cfg["index_dir"])
    if storage_dir.exists():
        shutil.rmtree(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)

    image = str(cfg["qdrant_image"])
    http_port = int(cfg["qdrant_http_port"])
    grpc_port = int(cfg["qdrant_grpc_port"])
    container_name = f"floe-bench-{baseline_name}-{os.getpid()}"
    collection_name = f"bench_{mode}"

    m = int(cfg["hnsw_m"])
    ef_c = int(cfg["hnsw_ef_construct"])
    batch_size = int(cfg.get("qdrant_batch_size", 2000))
    top_k = int(cfg["top_k"])
    ef_sweep = [int(x) for x in cfg["qdrant_ef_sweep"]]

    server_info: dict[str, Any] = {}
    # ---------------- Phase A: Build & Index ----------------
    try:
        server_info = _start_qdrant_container(
            image=image,
            container_name=container_name,
            storage_dir=storage_dir,
            http_port=http_port,
            grpc_port=grpc_port,
        )
        client = QdrantClient(
            host="127.0.0.1",
            port=http_port,
            grpc_port=grpc_port,
            prefer_grpc=True,
            timeout=120.0,
        )
        sampler = MemorySampler(lambda: get_docker_mem_mib(container_name), interval_sec=0.5).start()
        t_build0 = time.perf_counter()

        # In Qdrant, memmap_threshold is in KB:
        # - mmap mode: on_disk=True + hnsw on_disk=True + memmap_threshold=1 (1 KB -> always mmap)
        # - ram mode:  on_disk=False + hnsw on_disk=False + memmap_threshold=100_000_000 (100 GB -> never mmap)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=bundle.dim,
                distance=_qdrant_distance(bundle.metric),
                on_disk=is_mmap,
            ),
            hnsw_config=models.HnswConfigDiff(
                m=m,
                ef_construct=ef_c,
                full_scan_threshold=10,
                on_disk=is_mmap,
            ),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=100,
                memmap_threshold=1 if is_mmap else 100_000_000,
            ),
            on_disk_payload=is_mmap,
        )

        # Bulk upload in batches via gRPC
        n_total = bundle.num_base
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            is_last = end >= n_total
            ids_batch = list(range(start, end))
            vecs_batch = bundle.base[start:end].tolist()
            client.upsert(
                collection_name=collection_name,
                points=models.Batch(ids=ids_batch, vectors=vecs_batch),
                wait=is_last,
            )

        info_after_build = _wait_qdrant_collection_ready(
            client, collection_name, n_total, require_indexed=True
        )
        t_build_sec = time.perf_counter() - t_build0
        build_peak_rss = sampler.stop()
        client.close()

        # Graceful stop so Qdrant flushes WAL & segments cleanly before measuring on-disk size
        subprocess.run(["docker", "stop", "-t", "30", container_name], check=False, stdout=subprocess.DEVNULL)
    finally:
        _docker_rm_force(container_name)

    disk_bytes = dir_size_bytes(storage_dir)
    # Free base matrix from Python RAM before serving phase
    queries = bundle.queries
    gt = bundle.ground_truth
    dim = bundle.dim
    num_base = bundle.num_base
    del bundle

    # ---------------- Phase B: Cold Container Restart & Serving ----------------
    try:
        t_load0 = time.perf_counter()
        _start_qdrant_container(
            image=image,
            container_name=container_name,
            storage_dir=storage_dir,
            http_port=http_port,
            grpc_port=grpc_port,
        )
        client = QdrantClient(
            host="127.0.0.1",
            port=http_port,
            grpc_port=grpc_port,
            prefer_grpc=True,
            timeout=120.0,
        )
        _wait_qdrant_collection_ready(
            client, collection_name, num_base, require_indexed=False
        )
        load_sec = time.perf_counter() - t_load0

        serve_sampler = MemorySampler(lambda: get_docker_mem_mib(container_name), interval_sec=0.5).start()
        rss_after_load = get_docker_mem_mib(container_name) or 0.0

        def _make_query_fn(cli: QdrantClient, ef: int) -> Callable[[np.ndarray], list[int]]:
            params = models.SearchParams(hnsw_ef=ef, exact=False)

            def _q(q_vec: np.ndarray) -> list[int]:
                resp = cli.query_points(
                    collection_name=collection_name,
                    query=q_vec,
                    search_params=params,
                    limit=top_k,
                    with_payload=False,
                    with_vectors=False,
                )
                return [int(pt.id) for pt in resp.points]

            return _q

        default_cold_ef = max(top_k, ef_sweep[len(ef_sweep) // 2])
        cold_stats = _run_cold_queries(_make_query_fn(client, default_cold_ef), queries, int(cfg["cold_queries"]))
        cold_stats["cold_operating_point"] = f"ef={default_cold_ef}"

        # Keep track of per-thread clients so we can cleanly close them after each sweep
        points: list[dict[str, Any]] = []
        for ef in ef_sweep:
            if ef < top_k:
                continue
            mt_clients: list[QdrantClient] = []
            mt_lock = threading.Lock()

            def _mt_factory(_ef: int = ef) -> Callable[[np.ndarray], list[int]]:
                c = QdrantClient(
                    host="127.0.0.1",
                    port=http_port,
                    grpc_port=grpc_port,
                    prefer_grpc=True,
                    timeout=120.0,
                )
                with mt_lock:
                    mt_clients.append(c)
                return _make_query_fn(c, _ef)

            res = _run_operating_point(
                query_fn_st=_make_query_fn(client, ef),
                query_fn_mt_factory=_mt_factory,
                queries=queries,
                gt=gt,
                top_k=top_k,
                warmup_queries=int(cfg["warmup_queries"]),
                mt_threads=int(cfg["mt_threads"]),
            )
            for c in mt_clients:
                try:
                    c.close()
                except Exception:
                    pass

            res["operating_point"] = f"ef={ef}"
            res["ef_search"] = ef
            res["nprobes"] = None
            res["refine_factor"] = None
            res["rss_mib_snapshot"] = get_docker_mem_mib(container_name) or 0.0
            points.append(res)

        rss_steady = get_docker_mem_mib(container_name) or 0.0
        serve_peak_rss = serve_sampler.stop()
        client.close()
    finally:
        _docker_rm_force(container_name)

    return {
        "baseline": baseline_name,
        "server_info": server_info,
        "index_build_sec": t_build_sec,
        "build_peak_rss_mib": build_peak_rss,
        "on_disk_bytes": disk_bytes,
        "on_disk_mib": disk_bytes / MIB,
        "load_sec": load_sec,
        "serve_rss_after_load_mib": rss_after_load,
        "serve_steady_rss_mib": rss_steady,
        "serve_peak_rss_mib": max(serve_peak_rss, rss_after_load, rss_steady),
        "cold": cold_stats,
        "index_params": {
            "mode": mode,
            "on_disk": is_mmap,
            "M": m,
            "ef_construct": ef_c,
            "dim": dim,
            "num_base": num_base,
            "indexed_vectors_count": getattr(info_after_build, "indexed_vectors_count", None),
            "segments_count": getattr(info_after_build, "segments_count", None),
        },
        "points": points,
    }


# ---------------------------------------------------------------------------
# Subprocess CLI entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Internal worker entrypoint for run_baselines.py")
    parser.add_argument("--task", required=True, choices=["hnswlib_build", "hnswlib_serve", "lancedb_build", "lancedb_serve"])
    parser.add_argument("--config-json", required=True)
    parser.add_argument("--result-json", required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config_json).read_text())
    dispatch = {
        "hnswlib_build": hnswlib_build,
        "hnswlib_serve": hnswlib_serve,
        "lancedb_build": lancedb_build,
        "lancedb_serve": lancedb_serve,
    }
    res = dispatch[args.task](cfg)
    Path(args.result_json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
