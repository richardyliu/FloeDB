"""Standardized memory, disk, latency, and system metadata measurement helpers."""

from __future__ import annotations

import http.client
import importlib.metadata
import json
import os
import platform
import re
import resource
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import psutil

MIB = 1024.0 * 1024.0


def get_current_rss_mib(pid: Optional[int] = None) -> float:
    """Return current process RSS in MiB via psutil."""
    proc = psutil.Process(pid or os.getpid())
    return proc.memory_info().rss / MIB


def get_process_max_rss_mib() -> float:
    """Return OS-reported peak RSS (ru_maxrss) of current process in MiB.

    macOS reports ru_maxrss in bytes; Linux reports ru_maxrss in KiB.
    """
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / MIB
    return (ru * 1024.0) / MIB


_DOCKER_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)")

_UNIT_TO_BYTES = {
    "b": 1.0,
    "kb": 1e3,
    "mb": 1e6,
    "gb": 1e9,
    "tb": 1e12,
    "kib": 1024.0,
    "mib": 1024.0 ** 2,
    "gib": 1024.0 ** 3,
    "tib": 1024.0 ** 4,
}


def parse_docker_mem_mib(mem_usage: str) -> float:
    """Parse docker stats '{{.MemUsage}}' (e.g. '332.3MiB / 7.653GiB') into MiB."""
    used_part = mem_usage.split("/")[0].strip()
    m = _DOCKER_SIZE_RE.match(used_part)
    if not m:
        raise ValueError(f"Could not parse docker memory usage string: {mem_usage!r}")
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit not in _UNIT_TO_BYTES:
        raise ValueError(f"Unknown docker memory unit {unit!r} in {mem_usage!r}")
    return (val * _UNIT_TO_BYTES[unit]) / MIB


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Lightweight HTTP-over-Unix-domain-socket client (no fork/subprocess)."""

    def __init__(self, sock_path: str, timeout: float = 5.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._sock_path = sock_path
        self._timeout = timeout

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self._timeout)
        sock.connect(self._sock_path)
        self.sock = sock


def _find_docker_socket() -> Optional[str]:
    candidates = [
        "/var/run/docker.sock",
        str(Path.home() / ".docker/run/docker.sock"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _get_docker_mem_mib_socket(container_name: str, sock_path: str) -> Optional[float]:
    conn: Optional[_UnixHTTPConnection] = None
    try:
        conn = _UnixHTTPConnection(sock_path, timeout=5.0)
        quoted = urllib.parse.quote(container_name, safe="")
        conn.request("GET", f"/containers/{quoted}/stats?stream=false&one-shot=true")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            return None
        data = json.loads(body)
        ms = data.get("memory_stats") or {}
        usage = ms.get("usage")
        if usage is None:
            return None
        stats = ms.get("stats") or {}
        # Match Docker CLI `docker stats` MemUsage calculation:
        # cgroup v2 subtracts inactive_file; cgroup v1 subtracts total_inactive_file / cache.
        cache = stats.get("inactive_file")
        if cache is None:
            cache = stats.get("total_inactive_file", stats.get("cache", 0))
        used = max(0, int(usage) - int(cache or 0))
        return used / MIB
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def get_docker_mem_mib(container_name: str) -> Optional[float]:
    """Query container memory usage in MiB via Docker Engine Unix socket (fallback: CLI).

    Using the Docker Unix socket avoids calling fork()/subprocess while gRPC C-core
    threads are active in the benchmark process.
    """
    sock_path = _find_docker_socket()
    if sock_path is not None:
        val = _get_docker_mem_mib_socket(container_name, sock_path)
        if val is not None:
            return val
    try:
        res = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container_name],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        line = res.stdout.strip().splitlines()[0]
        return parse_docker_mem_mib(line)
    except Exception:
        return None


class MemorySampler:
    """Background polling sampler for peak & steady-state RSS in MiB."""

    def __init__(self, sample_fn: Callable[[], Optional[float]], interval_sec: float = 0.05) -> None:
        self._sample_fn = sample_fn
        self._interval = interval_sec
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: list[float] = []
        self.peak_mib: float = 0.0

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            val = self._sample_fn()
            if val is not None:
                self.samples.append(val)
                if val > self.peak_mib:
                    self.peak_mib = val
            self._stop_evt.wait(self._interval)

    def start(self) -> "MemorySampler":
        val = self._sample_fn()
        if val is not None:
            self.samples.append(val)
            self.peak_mib = max(self.peak_mib, val)
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> float:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        val = self._sample_fn()
        if val is not None:
            self.samples.append(val)
            if val > self.peak_mib:
                self.peak_mib = val
        return self.peak_mib

    @property
    def last_mib(self) -> float:
        return self.samples[-1] if self.samples else 0.0


def dir_size_bytes(path: str | os.PathLike[str]) -> int:
    """Compute exact recursive byte size of all regular files under path."""
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(p):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                total += os.path.getsize(fpath)
            except OSError:
                pass
    return total


def summarize_latencies(latencies_ms: list[float] | np.ndarray) -> dict[str, float]:
    """Compute p50, p95, p99, mean, min, max in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return {
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "mean_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
    return {
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "p99_ms": float(p99),
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def _safe_pkg_version(dist_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_docker_image_info(image: str) -> dict[str, Any]:
    """Inspect local Docker image digest/created/architecture."""
    try:
        res = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                image,
                "--format",
                "{{json .RepoDigests}}||{{.Created}}||{{.Architecture}}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        parts = res.stdout.strip().split("||")
        return {
            "image": image,
            "repo_digests": parts[0] if len(parts) > 0 else "",
            "created": parts[1] if len(parts) > 1 else "",
            "architecture": parts[2] if len(parts) > 2 else "",
        }
    except Exception as exc:
        return {"image": image, "error": str(exc)}


def collect_system_metadata(qdrant_image: str = "qdrant/qdrant:latest") -> dict[str, Any]:
    """Collect reproducible hardware, OS, Python, package, and Docker metadata."""
    vm = psutil.virtual_memory()
    pkgs = [
        "hnswlib",
        "lancedb",
        "qdrant-client",
        "numpy",
        "scipy",
        "pyarrow",
        "psutil",
        "matplotlib",
        "pandas",
        "datasets",
        "sentence-transformers",
    ]
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gib": round(vm.total / (1024.0 ** 3), 2),
        "python_version": platform.python_version(),
        "packages": {pkg: _safe_pkg_version(pkg) for pkg in pkgs},
        "qdrant_docker": get_docker_image_info(qdrant_image),
    }
