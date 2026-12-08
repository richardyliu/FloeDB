# Floe

**An open-source, object-storage-native hybrid search engine in Rust. Search more, pay for idle nothing.**

**Floe** is a serverless vector, full-text (BM25), and filtered search engine written from scratch in Rust (**70,033 lines** across 12 crates: 61,032 src + 9,001 integration tests, zero wrapped search engines), designed to run directly on top of cloud object storage—AWS S3, Cloudflare R2, MinIO, or local disk. Instead of keeping every dataset pinned in expensive, always-on RAM clusters, Floe lets cold data rest cheaply in a bucket and warms active namespaces into local NVMe and sub-millisecond parsed RAM caches on demand.

No cluster sizing. No Raft/ZooKeeper/Kafka. No paying for dormant tenants. Just point Floe at object storage and let it handle the rest.

---

## Key Features (`v0.8`)

- **Object-Storage First (Zero Consensus Middleware)**: All durable state—manifests, immutable WAL segments, v2.1 FP16 centroids, 1-bit RaBitQ codes, cluster-sharded postings, `doc_locator_map.bin`, BM25 indexes, and Roaring Bitmap filters—lives in S3, R2, MinIO, or local storage. Only `manifest.json` mutates, strictly via ETag CAS.
- **Sub-Millisecond Parsed Tier-1 RAM & 256 KiB NVMe Cache**: Frequently queried namespaces warm into local 256 KiB aligned NVMe chunks and pre-CRC-verified, 64-byte-aligned parsed RAM blocks (`Arc<ParsedClusterBlock>` / `Arc<ParsedBqBlock>`), achieving **`0.50 ms` p50 on SIFT-1M** and **`0.68–0.70 ms` p50 on GIST-960d** with singleflight thundering-herd coalescing (`1.0000×` burst byte amplification).
- **Cloud Tail-Latency & Write-Path Hardening**:
  - **Bounded Cancellation-Safe Hedged Range Reads**: Strictly immutable-key hedging (`1.6×` rolling winning `p50`, `<= 10%` extra GET cap) cuts Cold p99 by **`-27.3%`** (`956.1 ms -> 695.2 ms` at `5.55%` extra GETs).
  - **Pipelined 1-RTT Group-Commit WAL**: Overlaps batch `k+1` conditional PUT with batch `k` manifest CAS for **`1.95×`** higher write throughput (`43.9 ops/s` at 40 ms RTT; **`48.0 ops/s`** on live AWS S3) with zero lost writes.
- **Fast Builds & Selective-Load SPFresh**:
  - **Subsampled GEMM K-Means (`matrixmultiply`)**: Indexes 1M × 128d SIFT-1M in **`27.9 s`** and 200k × 960d GIST-960d in **`15.7 s`**.
  - **Selective-Load SPFresh (`doc_locator_map.bin`)**: Prefix-compressed per-snapshot locator maps cut incremental compaction read amplification by **`21.2×`** (`4.7%` prior postings read) and hold write amplification to **`5.41%–6.47%`/round** with **`0` global K-Means rebuilds**.
- **Hybrid Search & Extreme-Selectivity Filtering**: Combine semantic vector search, Block-Max WAND BM25, and Roaring Bitmap metadata filtering via **cardinality-aware `dynamic_n_probe`** (`0.999` Recall@10 at `0.1%` uniform selectivity, `1.000` at `0.1%` clustered) and **deferred-payload weighted Hybrid RRF** (`0.4777` R@10 on BEIR FiQA).
- **Instant Zero-Copy Branching & MCP Support**: Fork a 1M-doc namespace in `10.9 ms` with `0 B` copied, backed by fail-closed cross-branch GC, an Axum HTTP REST + Prometheus `/metrics` server, and built-in MCP tools for coding agents.

---

## How Floe Works

Most vector databases assume every dataset must live in RAM forever. Real-world AI workloads are deeply long-tail: most namespaces sit idle until a user or agent queries them.

Floe flips that model around:

1. **Cold by default** — Object storage is the single source of truth. A 3-wave range-read query (`centroids.bin` v2.1 FP16 -> parallel `<ulid>.bq` 1-bit RaBitQ range reads -> parallel `<ulid>.pst` FP32 SIMD rerank) downloads only `1.7%–3.5%` of index data (`0` full-file GETs) with bounded hedged reads taming cloud tail latency.
2. **Warm & Hot on demand** — Active slices land in 256 KiB NVMe chunks and zero-copy parsed Tier-1 RAM blocks (`Arc<ParsedClusterBlock>` / `Arc<ParsedBqBlock>`), dropping latency from cloud RTTs to `< 1 ms`.
3. **Always fresh** — Pipelined 1-RTT group-commit WAL writes are immediately visible on `Strong` queries, while selective-load SPFresh background compaction maintains clusters incrementally without global rebuilds.

---

## Verified `v0.8` Benchmark Highlights

Measured on Apple M4 Max (`14` cores, `36 GiB` RAM, `rustc`, `256 KiB` default NVMe chunks, `40 ms` synthetic RTT for local cloud-physics tests; live WAN benchmarks against AWS S3 `us-east-2` and Cloudflare R2 `auto`).

### 1. Core Engine & `v0.8` Subsystem Benchmarks

| Capability | Scale / Config | Measured `v0.8` Result |
| :--- | :--- | :--- |
| **TEXMEX SIFT-1M (`L2`, 3 repeats)** | `1,000,000 × 128d`, `K=2048`, `27.9 s` build | **`0.9604` R@10** (`np=64, 12x`): Hot **`0.50 ms`** p50 (`1,969 QPS`), Warm `9.18 ms`, Cold `569.9 ms` (`1.67%` pst) · **`0.9726` R@10** (`np=64, 16x`): Hot **`0.64 ms`** (`1.89%` pst) |
| **High-Dim GIST-960d (`L2`)** | `200,000 × 960d`, `K=1024`, `15.7 s` build | **`0.974–0.980` R@10** (`np=64, 4x–12x`): Hot **`0.68–0.70 ms`** p50, Warm `23.2–33.9 ms`, Cold `731.6–958.3 ms` (`27.6×` BQ compression) |
| **Live AWS S3 (`us-east-2`)** | `500k` SIFT-1M, `K=2048` + 640-op CAS + SPFresh | Pipelined CAS **`48.0 ops/s`** (`0` conflicts, `0` lost); Query Hot(E) **`0.28–0.42 ms`**, Warm(E) `2.99–5.93 ms`, Cold `764–1,498 ms` (`0.882–0.971` R@10); SPFresh **`5.41%` WA/rd** |
| **Live Cloudflare R2 (`auto`)** | `500k` SIFT-1M, `K=2048` + 640-op CAS + SPFresh | Pipelined CAS **`17.2 ops/s`** (`0` conflicts, `0` lost); Query Hot(E) **`0.31–0.47 ms`**, Warm(E) `2.98–5.05 ms`, Cold `698–835 ms` (`0.882–0.971` R@10); SPFresh **`5.41%` WA/rd** |
| **Selective-Load SPFresh (`doc_locator_map.bin`)** | `200k` SIFT-1M, `K=1024`, 3 inc rounds (+2.4k/-81) | **`21.2×` lower read amp** (`4.66%–4.77%` prior `.pst` read), **`6.47%` avg WA/rd** (`5.41%` on live S3/R2), **`0` global K-Means**, `0.9500` R@10, cross-branch GC verified |
| **Filtered Vector Search (`dynamic_n_probe`)** | `200k` SIFT-1M, `K=1024`, `0.1%` selectivity | Uniform `0.1%`: **`0.999` R@10** (`82.6%` pruned, `3.59%` pst, Hot `1.28 ms`) · Clustered `0.1%`: **`1.000` R@10** (`99.9%` pruned, `0.10%` pst, Hot `0.23 ms`) |
| **BEIR FiQA Hybrid (648 qrel queries)** | `57,638` docs, `768d` cosine + BM25 | Deferred-payload **Weighted RRF (`0.75/0.25`)**: **`0.4777` R@10** (`0.3851` nDCG@10, Cold `649.8 ms` vs `695.8 ms` unweighted `0.4568` R@10; BM25-only `0.3009` R@10) |
| **Bounded Hedged Range Reads** | `100k` SIFT-1M, `40 ms` RTT + 6% `250 ms` tail | **`-27.3%` Cold p99** (`956.1 -> 695.2 ms`, Cold p50 `695.4 -> 387.6 ms`) at `5.55%` extra GETs (`<= 10%` cap), `0` immutability violations |
| **Pipelined 1-RTT Group-Commit WAL** | `16` writers, `256` ops, `40 ms` synthetic RTT | **`1.95×` throughput** (`22.49 -> 43.91 ops/s`, p50 `707.4 -> 358.6 ms`), `0` conflicts, `0` lost writes |
| **Chunk Size & v2.1 FP16 Centroids** | `500k` SIFT-1M, `64 / 128 / 256 KiB` chunks | `256 KiB` cuts Cold p50 `515.2 -> 390.1 ms` & `get_range` amp `3.14× -> 1.79×` (`1.00×` byte amp); FP16 vs FP32 Recall@10 delta `1.11e-16` |
| **Singleflight & CoW Branching** | 50-way burst / 1M-doc namespace branch | **`1.0000×`** burst byte amplification (`2,793` coalesced waits); **`10.93 ms` p50** branch with **`0 B`** copied |

### 2. Head-to-Head Baseline Comparison (Same Apple M4 Max Host)

Floe's Hot RAM tier compared directly against in-memory and disk-backed vector engines at matched high-recall operating points (`R@10 ≈ 0.96–0.98`):

| Engine | SIFT-1M (`1M × 128d`) R@10 / p50 / Build | GIST-960d (`200k × 960d`) R@10 / p50 / Build | Idle Storage Model |
| :--- | :--- | :--- | :--- |
| **Floe `v0.8` (Hot RAM)** | **`0.9604`** / **`0.50 ms`** / **`27.9 s`** (`np=64, 12x`) | **`0.9800`** / **`0.70 ms`** / **`15.7 s`** (`np=64, 12x`; `0.68 ms` at `4x`, `0.974`) | **Object Storage (`$0` idle RAM)** |
| **`hnswlib` (in-process C++)** | `0.9575` / `0.17 ms` / `34.9 s` (`ef=64`) | `0.9726` / `2.21 ms` / `33.0 s` (`ef=256`) | Pinned local RAM (`816–836 MiB`) |
| **Qdrant-RAM (Docker)** | `0.9787` / `0.67 ms` / `36.0 s` (`ef=32`) | `0.9639` / `2.51 ms` / `26.6 s` (`ef=64`; `3.05 ms` at `0.984`) | Pinned server RAM (`1.37–1.92 GiB`) |
| **Qdrant-mmap (Docker)** | `0.9790` / `2.30 ms` / `41.0 s` (`ef=32`) | `0.9671` / `2.71 ms` / `27.8 s` (`ef=64`; `2.85 ms` at `0.986`) | Local mmap disk (`1.34 GiB`) |
| **LanceDB IVF-PQ** | `0.9685` / `2.02 ms` / `6.5 s` (`np=64, r=10`) | `0.9567` / `4.40 ms` / `11.8 s` (`np=128, r=20`) | Columnar disk/object (`509–749 MiB`) |
| **LanceDB IVF-Flat** | `0.9833` / `0.68 ms` / `4.1 s` (`np=64`) | `0.9435` / `0.99 ms` / `4.2 s` (`np=64`; `1.36 ms` at `0.987`) | Columnar disk/object (`982–1,469 MiB`) |

> On high-dimensional `960d` GIST embeddings, Floe's 1-bit RaBitQ SIMD filtering + parsed Tier-1 cache achieves **`3.2×` lower Hot p50 than `hnswlib`** (`0.70 ms` vs `2.21 ms`) and **`3.6×–6.3×` lower latency than Qdrant and LanceDB IVF-PQ**, while building **`2.1×` faster than `hnswlib`** and costing zero RAM when idle.

---

## Status

All 8 milestones (`v0.1-wal` through `v0.8`) are implemented and verified (`0` clippy warnings, `70,033` lines of Rust across 12 crates):

- [x] `v0.1-wal` — Object-storage backend, CAS manifest & group-commit WAL
- [x] `v0.2-ivf` — 2-RTT range-read IVF clustering index & SoA binary format
- [x] `v0.3-cache` — 3-tier Pufferfish cache (RAM + NVMe + Singleflight) & Rendezvous router
- [x] `v0.4-spfresh-bq` — SPFresh incremental clustering, 1-bit RaBitQ BQ & NEON/AVX2 SIMD
- [x] `v0.5-hybrid` — BM25 Block-Max WAND, Roaring Bitmap filters & hybrid RRF
- [x] `v0.6-branch-bench` — Instant CoW branching, safe reference-counted GC, HTTP/MCP server
- [x] `v0.7-production-hardening` — Real SIFT-1M, 3-wave Range-Read BQ, cluster-sharded SPFresh & pluggable MCP embedders
- [x] `v0.8` — Parsed Tier-1 RAM cache, subsampled GEMM K-Means, 256 KiB chunks, v2.1 FP16 centroids, bounded hedged range reads, pipelined 1-RTT WAL, selective-load SPFresh (`doc_locator_map.bin`), cardinality-aware `dynamic_n_probe`, deferred-payload weighted RRF & live S3/R2 validation

---

## Quick Start

```bash
# Run full release test suite
cargo test --workspace --release

# Start HTTP REST + Prometheus /metrics server (LocalFS + NVMe cache)
cargo run --release -p floe-server -- --mode http --bind 0.0.0.0:8080 --storage localfs --data-dir ./data --nvme-dir ./nvme

# Start MCP Server mode (offline deterministic 128d hash embedder)
cargo run --release -p floe-server -- --mode mcp --storage localfs --data-dir ./data --nvme-dir ./nvme

# Start MCP Server with local Ollama semantic embeddings (free & private, 768d)
cargo run --release -p floe-server -- --mode mcp --storage localfs --data-dir ./data --nvme-dir ./nvme \
  --embed-provider ollama --embed-url http://127.0.0.1:11434 --embed-model nomic-embed-text --embed-dim 768

# Start MCP Server with OpenAI / Voyage / OpenAI-compatible embeddings (reads FLOE_EMBED_API_KEY or OPENAI_API_KEY)
export OPENAI_API_KEY=sk-...
cargo run --release -p floe-server -- --mode mcp --storage localfs --data-dir ./data --nvme-dir ./nvme \
  --embed-provider openai-compat --embed-url https://api.openai.com/v1 --embed-model text-embedding-3-small --embed-dim 1536

# Start MinIO + 2-node Floe cluster demo
docker compose up --build

# Download official TEXMEX SIFT-1M and reproduce v0.8 benchmarks
cargo run --release -p floe-bench -- dataset fetch-sift1m
cargo run --release -p floe-bench -- sift1m-multirepeat --output-dir ./bench_out
cargo run --release -p floe-bench -- v08-hedge-bench --output-dir ./bench_out
cargo run --release -p floe-bench -- v08-wal-bench --output-dir ./bench_out
cargo run --release -p floe-bench -- v08-spfresh-bench --output-dir ./bench_out
```

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
