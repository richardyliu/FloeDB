"""Dataset loading, exact ground-truth computation, and recall utilities.

Supports TEXMEX .fvecs/.ivecs binary formats (SIFT-1M, GIST-1M, or custom
high-dimensional corpora exported as .fvecs/.ivecs) plus a deterministic
synthetic generator for quick smoke tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class DatasetBundle:
    """Loaded evaluation dataset with exact top-k ground truth."""

    name: str
    metric: str  # "l2", "cosine", or "dot"
    base: np.ndarray  # (N, D) float32 C-contiguous
    queries: np.ndarray  # (Q, D) float32 C-contiguous
    ground_truth: np.ndarray  # (Q, K_gt) int32 C-contiguous
    gt_source: str  # "ivecs_file" or "exact_bruteforce"

    @property
    def num_base(self) -> int:
        return int(self.base.shape[0])

    @property
    def num_queries(self) -> int:
        return int(self.queries.shape[0])

    @property
    def dim(self) -> int:
        return int(self.base.shape[1])


def read_fvecs(path: str | os.PathLike[str], limit: Optional[int] = None) -> np.ndarray:
    """Read TEXMEX .fvecs file into a C-contiguous float32 array of shape (N, D)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"fvecs file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 4:
        raise ValueError(f"fvecs file too small ({file_size} bytes): {p}")

    with p.open("rb") as f:
        dim = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
    if dim <= 0 or dim > 65536:
        raise ValueError(f"Invalid vector dimension {dim} in {p}")

    row_bytes = (dim + 1) * 4
    if file_size % row_bytes != 0:
        raise ValueError(
            f"fvecs file size {file_size} is not a multiple of row size {row_bytes} (dim={dim}): {p}"
        )
    total_vecs = file_size // row_bytes
    count = total_vecs if limit is None else min(total_vecs, limit)

    raw = np.fromfile(p, dtype=np.int32, count=count * (dim + 1)).reshape(count, dim + 1)
    if count > 0 and not np.all(raw[:, 0] == dim):
        raise ValueError(f"Inconsistent dimension headers in fvecs file: {p}")

    vecs = raw[:, 1:].view(np.float32)
    return np.ascontiguousarray(vecs, dtype=np.float32)


def read_ivecs(path: str | os.PathLike[str], limit: Optional[int] = None) -> np.ndarray:
    """Read TEXMEX .ivecs file into a C-contiguous int32 array of shape (N, K)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"ivecs file not found: {p}")
    file_size = p.stat().st_size
    if file_size < 4:
        raise ValueError(f"ivecs file too small ({file_size} bytes): {p}")

    with p.open("rb") as f:
        k = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
    if k <= 0 or k > 65536:
        raise ValueError(f"Invalid ground-truth width {k} in {p}")

    row_bytes = (k + 1) * 4
    if file_size % row_bytes != 0:
        raise ValueError(
            f"ivecs file size {file_size} is not a multiple of row size {row_bytes} (k={k}): {p}"
        )
    total_rows = file_size // row_bytes
    count = total_rows if limit is None else min(total_rows, limit)

    raw = np.fromfile(p, dtype=np.int32, count=count * (k + 1)).reshape(count, k + 1)
    if count > 0 and not np.all(raw[:, 0] == k):
        raise ValueError(f"Inconsistent width headers in ivecs file: {p}")

    return np.ascontiguousarray(raw[:, 1:], dtype=np.int32)


def write_fvecs(path: str | os.PathLike[str], arr: np.ndarray) -> None:
    """Write float32 array (N, D) in TEXMEX .fvecs format."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n, d = arr.shape
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = arr.view(np.int32)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.tofile(path)


def write_ivecs(path: str | os.PathLike[str], arr: np.ndarray) -> None:
    """Write int32 array (N, K) in TEXMEX .ivecs format."""
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    n, k = arr.shape
    out = np.empty((n, k + 1), dtype=np.int32)
    out[:, 0] = k
    out[:, 1:] = arr
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.tofile(path)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def compute_exact_ground_truth(
    base: np.ndarray,
    queries: np.ndarray,
    top_k: int,
    metric: str,
    query_batch: int = 128,
    base_chunk: int = 100_000,
) -> np.ndarray:
    """Compute exact top-k ground truth IDs using chunked BLAS matrix products.

    Returns int32 array of shape (Q, top_k) sorted from nearest to farthest.
    """
    metric = metric.lower()
    if metric not in ("l2", "cosine", "dot"):
        raise ValueError(f"Unsupported metric: {metric}")

    n_base = base.shape[0]
    n_queries = queries.shape[0]
    k = min(top_k, n_base)

    if metric == "cosine":
        base_eval = _l2_normalize(base)
        queries_eval = _l2_normalize(queries)
    else:
        base_eval = base
        queries_eval = queries

    # Precompute squared L2 norms of base if needed
    base_sq = np.sum(base_eval * base_eval, axis=1, dtype=np.float32) if metric == "l2" else None
    gt = np.empty((n_queries, k), dtype=np.int32)

    for q_start in range(0, n_queries, query_batch):
        q_end = min(q_start + query_batch, n_queries)
        q_blk = queries_eval[q_start:q_end]  # (B, D)
        b_size = q_end - q_start

        # Maintain running top-k scores (we always minimize distance: L2^2 or -dot)
        best_dists = np.full((b_size, k), np.inf, dtype=np.float32)
        best_ids = np.full((b_size, k), -1, dtype=np.int32)

        q_sq = np.sum(q_blk * q_blk, axis=1, keepdims=True, dtype=np.float32) if metric == "l2" else None

        for b_start in range(0, n_base, base_chunk):
            b_end = min(b_start + base_chunk, n_base)
            x_blk = base_eval[b_start:b_end]  # (C, D)
            c_size = b_end - b_start

            dots = q_blk @ x_blk.T  # (B, C)
            if metric == "l2":
                assert q_sq is not None and base_sq is not None
                dists = q_sq + base_sq[b_start:b_end][None, :] - 2.0 * dots
                np.maximum(dists, 0.0, out=dists)
            else:
                # For cosine and dot, larger inner product is closer -> minimize -dot
                dists = -dots

            local_k = min(k, c_size)
            part_idx = np.argpartition(dists, kth=local_k - 1, axis=1)[:, :local_k]
            row_idx = np.arange(b_size)[:, None]
            part_dists = dists[row_idx, part_idx]
            part_ids = (part_idx + b_start).astype(np.int32)

            cand_dists = np.concatenate([best_dists, part_dists], axis=1)
            cand_ids = np.concatenate([best_ids, part_ids], axis=1)

            keep = np.argpartition(cand_dists, kth=k - 1, axis=1)[:, :k]
            best_dists = cand_dists[row_idx, keep]
            best_ids = cand_ids[row_idx, keep]

        # Final exact sort within top-k
        order = np.argsort(best_dists, axis=1)
        row_idx = np.arange(b_size)[:, None]
        gt[q_start:q_end] = best_ids[row_idx, order]

    return gt


def generate_synthetic_dataset(
    num_base: int = 5000,
    num_queries: int = 100,
    dim: int = 128,
    metric: str = "l2",
    top_k: int = 10,
    seed: int = 20261206,
) -> DatasetBundle:
    """Generate a realistic clustered Gaussian dataset for smoke testing."""
    rng = np.random.default_rng(seed)
    n_clusters = max(16, min(128, num_base // 50))
    centers = rng.standard_normal((n_clusters, dim), dtype=np.float32) * 3.0
    assign = rng.integers(0, n_clusters, size=num_base)
    base = centers[assign] + rng.standard_normal((num_base, dim), dtype=np.float32) * 0.6

    q_assign = rng.integers(0, n_clusters, size=num_queries)
    queries = centers[q_assign] + rng.standard_normal((num_queries, dim), dtype=np.float32) * 0.6

    if metric == "cosine":
        base = _l2_normalize(base)
        queries = _l2_normalize(queries)
    else:
        base = np.ascontiguousarray(base, dtype=np.float32)
        queries = np.ascontiguousarray(queries, dtype=np.float32)

    gt = compute_exact_ground_truth(base, queries, top_k=max(top_k, 100), metric=metric)
    return DatasetBundle(
        name=f"synthetic_{num_base}_{dim}d_{metric}",
        metric=metric,
        base=base,
        queries=queries,
        ground_truth=gt,
        gt_source="exact_bruteforce",
    )


def load_dataset(
    *,
    sift_dir: Optional[str] = None,
    dataset_fvecs: Optional[str] = None,
    queries_fvecs: Optional[str] = None,
    gt_ivecs: Optional[str] = None,
    dataset_name: Optional[str] = None,
    metric: str = "l2",
    base_limit: Optional[int] = None,
    query_limit: Optional[int] = None,
    top_k: int = 10,
    synthetic: bool = False,
    synthetic_base: int = 5000,
    synthetic_queries: int = 100,
    synthetic_dim: int = 128,
) -> DatasetBundle:
    """Load dataset from CLI specification and ensure exact ground truth."""
    metric = metric.lower()
    if metric not in ("l2", "cosine", "dot"):
        raise ValueError(f"Unsupported metric '{metric}'. Expected one of: l2, cosine, dot.")

    if synthetic:
        bundle = generate_synthetic_dataset(
            num_base=base_limit or synthetic_base,
            num_queries=query_limit or synthetic_queries,
            dim=synthetic_dim,
            metric=metric,
            top_k=top_k,
        )
        if dataset_name:
            bundle.name = dataset_name
        return bundle

    if dataset_fvecs is None:
        if sift_dir is None:
            raise ValueError("Must specify either --sift-dir, --dataset-fvecs, or --synthetic.")
        sdir = Path(sift_dir)
        dataset_fvecs = str(sdir / "sift_base.fvecs")
        queries_fvecs = queries_fvecs or str(sdir / "sift_query.fvecs")
        gt_ivecs = gt_ivecs or str(sdir / "sift_groundtruth.ivecs")
        default_name = f"sift1m_{metric}" if base_limit is None else f"sift_{base_limit}_{metric}"
    else:
        if queries_fvecs is None:
            raise ValueError("--queries-fvecs is required when --dataset-fvecs is provided.")
        stem = Path(dataset_fvecs).stem
        default_name = f"{stem}_{metric}" if base_limit is None else f"{stem}_{base_limit}_{metric}"

    base_path = Path(dataset_fvecs)
    full_file_size = base_path.stat().st_size
    with base_path.open("rb") as f:
        full_dim = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
    full_base_count = full_file_size // ((full_dim + 1) * 4)

    base = read_fvecs(dataset_fvecs, limit=base_limit)
    queries = read_fvecs(queries_fvecs, limit=query_limit)

    if base.shape[1] != queries.shape[1]:
        raise ValueError(
            f"Dimension mismatch: base dim={base.shape[1]} vs queries dim={queries.shape[1]}"
        )

    use_gt_file = (
        gt_ivecs is not None
        and Path(gt_ivecs).exists()
        and base.shape[0] == full_base_count
    )

    if use_gt_file:
        gt = read_ivecs(gt_ivecs, limit=queries.shape[0])
        if gt.shape[0] < queries.shape[0] or gt.shape[1] < top_k:
            raise ValueError(
                f"Ground-truth file shape {gt.shape} insufficient for Q={queries.shape[0]}, top_k={top_k}"
            )
        gt_source = "ivecs_file"
    else:
        gt = compute_exact_ground_truth(base, queries, top_k=max(top_k, 100), metric=metric)
        gt_source = "exact_bruteforce"

    return DatasetBundle(
        name=dataset_name or default_name,
        metric=metric,
        base=base,
        queries=queries,
        ground_truth=gt,
        gt_source=gt_source,
    )


def compute_recall_at_k(pred_ids: list[list[int]] | np.ndarray, gt_ids: np.ndarray, k: int) -> float:
    """Compute mean Recall@k across all queries.

    Identical definition across every baseline:
        Recall@k(q) = |pred[:k] ∩ gt[:k]| / k
    """
    n_queries = len(pred_ids)
    if n_queries == 0:
        return 0.0
    total = 0.0
    for i in range(n_queries):
        gt_set = set(int(x) for x in gt_ids[i, :k])
        # Deduplicate predictions while preserving order, take top-k
        seen: set[int] = set()
        hits = 0
        for pid in pred_ids[i]:
            ipid = int(pid)
            if ipid in seen:
                continue
            seen.add(ipid)
            if ipid in gt_set:
                hits += 1
            if len(seen) >= k:
                break
        total += hits / float(k)
    return total / float(n_queries)
