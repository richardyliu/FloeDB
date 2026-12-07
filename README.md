# Floe

**An open-source, object-storage-native search engine for AI. Search more, pay for idle nothing.**

**Floe** is a serverless vector and full-text search engine built in Rust, designed to run directly on top of cloud object storage—like AWS S3, Cloudflare R2, MinIO, or your local disk. Instead of keeping every dataset pinned in expensive, always-on RAM clusters, Floe lets cold data rest cheaply in a bucket and warms up active namespaces into local NVMe and memory in milliseconds.

No cluster sizing. No paying for dormant tenants. Just point Floe at object storage and let it handle the rest.

---

## Key Features

- **Object-Storage First**: Store millions of vectors and documents directly in S3, R2, or local storage—dramatically lower storage costs with zero idle compute.
- **Fast When It Matters**: Frequently accessed namespaces automatically warm into local NVMe SSD and memory for millisecond-level queries, then cool back down when idle.
- **Hybrid Search Built In**: Combine semantic vector search, keyword search (BM25), and metadata filtering in a single query.
- **Designed for Multi-Tenant AI**: Give every user, workspace, repository, or agent its own lightweight namespace without managing shards or provisioning capacity.
- **Instant Branching**: Fork an entire namespace in milliseconds with zero data copied—ideal for Git-aligned code search, A/B experiments, and isolated agent runs.
- **Simple to Self-Host**: Written from scratch in Rust with zero external database dependencies, exposing a clean HTTP API alongside built-in MCP support for coding agents.

---

## Built For

- **Codebase Search & Coding Agents** — Index hundreds of repositories and mirror Git branches instantaneously.
- **Multi-Tenant RAG & SaaS** — Serve thousands of long-tail workspaces without burning your budget on idle memory.
- **Personal Knowledge Bases** — Keep notes, papers, and archives searchable across devices straight from an R2 or S3 bucket.
- **AI Agent Memory** — Give agents durable, searchable long-term context with instant snapshots and rollback.

---

## How Floe Works

Most vector databases assume your entire dataset must live in RAM forever. In practice, real-world AI workloads are deeply long-tail: most namespaces sit quietly until a user or agent suddenly needs them.

Floe flips that model around:

1. **Cold by default** — Your bucket is the single source of truth. Idle namespaces cost pennies per gigabyte.
2. **Warm on demand** — The moment a namespace is queried, Floe pulls only the slices it needs and caches them on local NVMe and RAM.
3. **Always fresh** — New writes are immediately searchable, while background indexing keeps queries fast as your data grows.

---

## Status

All 7 milestones (`v0.1-wal` through `v0.7-production-hardening`) are implemented and verified (`135/135` release tests passing, `0` clippy/manifest warnings):

- [x] Durable object-storage backend & strong-consistent writes (`v0.1-wal`)
- [x] Fast cold-start vector search directly over object storage (`v0.2-ivf`)
- [x] Automatic NVMe & RAM tiered caching & Rendezvous routing (`v0.3-cache`)
- [x] SPFresh incremental clustering, 1-bit Binary Quantization & SIMD acceleration (`v0.4-spfresh-bq`)
- [x] Full-text search (BM25 Block-Max WAND), Roaring Bitmap metadata filtering & hybrid RRF (`v0.5-hybrid`)
- [x] Instant CoW branching, safe reference-counted GC, HTTP/MCP server & benchmarks (`v0.6-branch-bench`)
- [x] Real SIFT-1M benchmarks, Range-Read BQ, cluster-sharded SPFresh storage + shared-cluster GC & pluggable MCP embedders (`v0.7-production-hardening`)

---

## Verified Benchmark Highlights

Measured on Apple M4 Max (`rustc 1.100.1`, `40ms` synthetic ObjectStore RTT, `128 KiB` NVMe chunks):

| Capability | Scale / Config | Measured Result |
| :--- | :--- | :--- |
| **Real TEXMEX SIFT-1M (`L2`)** | `1,000,000 × 128d`, `K=2048`, `100` queries | **`0.9540` Recall@10** (`n_probe=32`, `1.781%` BQ, `1.160%` pst) / **`0.9810`** (`n_probe=64, 16x`, `0` full gets) |
| **Range-Read BQ vs. Full-BQ A/B** | `500,000 × 128d` SIFT-1M, `n_probe=32`, `40ms` RTT | **51.0x fewer BQ bytes** (`14.02 MB -> 274.8 KB`, `0` full BQ gets), Warm NVMe **`10.57 ms`**, Hot RAM **`4.75 ms`** (`0.9400` Recall@10) |
| **Cluster-Sharded SPFresh WA** | `200,000 × 128d` SIFT-1M, `K=1024`, 3 inc rounds | **`5.50%` WA/round** (vs. `100.78%` monolithic = **18.3x reduction**), **`0` global K-Means**, `2,992` clean clusters reused, `0.9440` Recall@10 |
| **64-Writer Group-Commit WAL** | `10,000` mixed upserts/deletes | **2,177.4 ops/s** (1-node, `48.08x` batch amp, `0` lost writes) |
| **3-Tier Cache Staircase** | `500k` vecs, `n_probe=16`, `40ms` RTT | Cold `405.34 ms` -> Warm NVMe **`11.60 ms`** -> Hot RAM **`4.44 ms`** |
| **Singleflight Coalescing** | `50` simultaneous cold queries | **1.0000x** byte amplification (`2,793` coalesced waits) |
| **1-Bit RaBitQ BQ + NEON SIMD** | `128d`–`768d` | **18.1x–21.9x** smaller than FP32; **4.39x–9.80x** FP32 & **7.25x–9.70x** BQ SIMD speedup |
| **1% Filtered Vector Search** | `100k` vecs, `K=781`, `40ms` RTT | **1.0000 Recall@10**, **`2.874%`** of postings (`221` clusters pruned) |
| **BM25 Block-Max WAND** | `100k` docs vs naive exact oracle | **`0.00e0`** max score delta, `195.2` blocks pruned, **`1.479%`** of postings |
| **Instant CoW Branching & GC** | `1M` docs (`parent` + `3` branches) + GC chaos | **`10.934 ms` p50**, **`0 B`** copied, `0` errors across shared-cluster concurrent GC |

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

# Download official TEXMEX SIFT-1M and run the v0.7 real-world benchmark suite
cargo run --release -p floe-bench -- dataset fetch-sift1m
cargo run --release -p floe-bench -- v07-real-bench --output-dir docs/bench_data
```

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
