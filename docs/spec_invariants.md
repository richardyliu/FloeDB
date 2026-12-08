# Floe Architectural Invariants (`spec_invariants.md`)

> **Status:** Frozen hard red lines. Any PR, agent patch, or benchmark violating an invariant MUST be rejected by the Adversarial QA Agent.

---

### Invariant 1 — Strict Object Immutability
Every WAL file (`wal/*.wal`), every index file (`indexes/<ulid>/*`), and every sharded cluster object (`clusters/<cluster_ulid>.{pst,bq}`) is **write-once, never modified in place**. Only `manifest.json` mutates. Because data objects are immutable, RAM and NVMe caches NEVER require cache invalidation for data blocks.
- **Verification:** `InstrumentedObjectStore` asserts zero overwrites on any key matching `*/wal/*`, `*/indexes/*`, or `*/clusters/*`.

### Invariant 2 — Atomic CAS-Only Coordination & Pipelined 1-RTT WAL Safety
Floe MUST NEVER depend on Raft, Paxos, ZooKeeper, etcd, or Kafka. All state transitions (`append_batch`, `index_namespace`, `branch_namespace`, `gc_sweep`) MUST commit via `put_if_match` / `put_if_not_exists` on `manifest.json` with monotonic `generation` increments.
- **Pipelined 1-RTT WAL Linearizability & Orphan-Safety (`v0.8`):** When `enable_pipelining = true`, `GroupCommitWalWriter` may overlap batch `k+1`'s speculative `put_if_not_exists` with batch `k`'s `manifest.json` CAS using a flush-loop-scoped manifest cache (dropped on idle exit). On any `PreconditionFailed` CAS conflict:
  1. Neither `batch_k.seq` nor `spec_batch.seq` may ever be overwritten or reused (`min_next_seq` strictly advances past `spec_batch.seq`; any speculatively written WAL remains an unreferenced orphan for TTL GC).
  2. `spec_batch.items` MUST be returned to `staged_batches` in strict FIFO order and `batch_k` MUST reload the authoritative manifest and re-upload under a fresh monotonic sequence number.
- **Verification:** 64-writer concurrent CAS stress test + pipelined-vs-external CAS contention test (`v08_gate_6a`) prove 0 lost writes, 0 immutability violations, monotonic `generation` history, and `>= 1.6×` speedup (measured `1.95×` at 40 ms RTT).

### Invariant 3 — Bounded Object-Storage RTTs & No Full-Index / Full-BQ Downloads
On an indexed namespace (Step 2+ / v0.7+), a cold vector query MUST NEVER download the full `postings.bin`, full `bq_codes.bin`, or scan non-selected clusters:
- **Range-Read BQ Cold Path (`full_bq_prefetch_threshold_bytes = 0`, default in v0.7+):**
  - **0 full-file GETs** on `bq_codes.bin` (`bq_full_get_count == 0`) and **0 full-file GETs** on `postings.bin` / `*.pst` / `*.bq`.
  - Total BQ bytes transferred per cold query on ≥500k vectors: **< 5%** of total BQ storage size.
  - Total postings bytes downloaded per cold query on ≥100k vectors: **< 5%** of total postings storage size.
  - Total index RTT waves per cold BQ vector query: **≤ 3** (Centroids -> Parallel BQ Range/Cluster Reads -> Parallel Postings Rerank Reads; **≤ 2** when centroids are cached).
- **Verification:** Hard assertion on `InstrumentedObjectStore::snapshot()` inside automated QA tests.

### Invariant 4 — Strong Read-After-Write Consistency
Once `upsert` or `delete` returns `Ok(seq)`, every subsequent `ConsistencyLevel::Strong` query MUST reflect all mutations up to at least `seq`. Queries MUST merge results from `active_index` with all unindexed WAL segments (`wal_seq > indexed_wal_seq`), with newer `wal_seq` strictly overriding older versions and `DeleteTombstone` suppressing deleted IDs from the index.
- **Verification:** Randomized write-then-immediately-query property tests comparing Floe against an exact in-memory `HashMap` oracle.

### Invariant 5 — First-Principles Implementation (No Engine Wrapping)
No wrapping external vector or full-text search libraries (`hnsw`, `usearch`, `tantivy`, `lancedb`, `faiss`, `qdrant`, `sqlite-vec`). Clustering (K-Means / SPFresh), binary quantization, SIMD distance kernels, BM25 inverted index + WAND scoring, WAL framing, and 3-tier caching MUST be implemented directly in Floe's workspace crates.
- **Verification:** `Cargo.toml` / `Cargo.lock` dependency audit in CI & QA review.

### Invariant 6 — Singleflight & Cache Coherence (No Thundering Herd)
When $N$ concurrent queries miss the RAM and NVMe caches on the exact same immutable `(key, chunk)`, the cache layer MUST coalesce them via Singleflight so only **1** request hits the underlying `ObjectStore`.
- **Verification:** 50-way concurrent cold-query barrier test asserts `get_range_count` and `bytes_read` equal 1x single-query traffic.

### Invariant 7 — Incremental Maintenance, Selective-Load SPFresh & Bounded Write Amplification
Once SPFresh is implemented (Step 4+ / v0.7+ / v0.8+), ingesting incremental WAL batches MUST route vectors to existing centroids, apply localized cluster Split/Merge rather than re-running global K-Means over the full dataset, **reuse clean clusters by reference with 0 bytes rewritten** in `v2` cluster-sharded storage, and **avoid reading clean `.pst` blocks** via `doc_locator_map.bin` (`v0.8`):
- `global_kmeans_runs == 0` during incremental ingestion.
- Incremental write amplification (`bytes_written_during_incremental_index / total_index_bytes`) **< 10%** for 1%–2% localized updates (measured `5.41%–6.47%`/round).
- Selective-load read amplification (`prior_pst_bytes_read / total_pst_bytes`) **< 10%** for localized updates (measured `4.66%–4.77%`, a **21.2×** reduction vs. full `.pst` reload).
- **Verification:** Telemetry & `InstrumentedObjectStore` byte-read/written assertions during incremental ingestion stress tests (`v08_gate_6b`).

### Invariant 8 — Zero-Copy Branching & Safe Shared-Cluster / Locator-Map Garbage Collection
1. `branch(src_ns, dst_ns)` MUST complete in **$O(1)$ time with 0 copied index/WAL/cluster data bytes**.
2. Garbage Collection MUST traverse all active manifests, retained index snapshots, AND all CoW child branch manifests (including `centroids.bin` v2 cluster references and snapshot-scoped `doc_locator_map.bin` objects — Theorem 3) and MUST NEVER delete any WAL, index, `doc_locator_map.bin`, or shared cluster object still referenced by any live snapshot or within `retention_ttl` of creation/retirement. Snapshot cleanup deletes data files first and `index_meta.json` last.
- **Verification:** `InstrumentedObjectStore` byte-written assertion on branch + multi-branch shared-cluster & `doc_locator_map.bin` GC chaos test (`v08_gate_6b`).

### Invariant 9 — Zero-Panic Hot Path & Checksummed Persistence
No `unwrap()`, `expect()`, or `panic!()` in query, write, cache, or server hot paths. All persisted binary files MUST verify Magic bytes, version, and CRC32C checksums, returning `FloeError::CorruptData` on bit-rot or truncation.
- **Verification:** Bit-flip corruption tests + `cargo clippy --all-targets -- -D warnings`.

### Invariant 10 — Mandatory Honest Benchmarking & Writeup Logging
No synthetic/guessed metrics may ever be written into docs or benchmarks. Every completed milestone (`v0.1-wal` through `v0.8`) MUST run real reproducible benchmarks, archive raw outputs, record measured numbers + engineering lessons in `docs/WRITEUP_LOG.md`, and cut the milestone Git tag.

### Invariant 11 — Bounded, Cancellation-Safe Hedged Reads on Immutable Keys Only (`v0.8`)
`HedgedObjectStore` MUST strictly gate hedging on `floe_core::is_immutable_key(key)` — mutable objects (`manifest.json`) and write/delete operations MUST NEVER be hedged.
- Hedge trigger delay MUST be computed from a rolling `p50` window (`window_size = 128`, `min_samples = 8`, `p50_multiplier = 1.6`, floor `min_hedge_delay = 5 ms`) updated **exclusively with winning `Ok` latencies** so stragglers never poison the threshold.
- Extra GET overhead MUST be hard-capped via atomic CAS reservation at `(hedges_issued + 1) <= floor(primary_requests * max_extra_fraction)` (`max_extra_fraction = 0.10` default; measured `5.55%` extra GETs yielding `-27.3%` Cold p99).
- Losing futures MUST be dropped immediately on winner completion (cancellation safety), while an early `Err` from one branch falls back to awaiting the surviving branch.
- **Verification:** `v08_hedge_bench` & `HedgedObjectStore` unit/gate tests assert `0` immutability violations, `extra_get_pct <= 10%`, and significant p99 reduction under tail injection.

### Invariant 12 — Selectivity-Aware Filtered Probing & Deferred-Payload Weighted Hybrid RRF (`v0.8`)
1. Filtered vector search MUST apply cardinality-aware `dynamic_n_probe` (`s_hat^(-0.58)` for `s_hat < 0.25`, `s_hat^(-0.50)` for `0.25 <= s_hat < 0.75`, capped at `k_cap = min(candidate_clusters, max(K/4, 64, 4*base_n_probe))`) after Wave-1 cluster pruning so recall remains `>= 0.92` down to `0.1%` selectivity without full-index scans (`0` full postings GETs).
2. Clean indexed Hybrid RRF (no unindexed WAL shadows, no filter) MUST fuse vector and BM25 rankings on `(cluster_id, local_slot)` *before* fetching `.pst` payloads for BM25-only candidates, materializing payloads strictly for winning `top_k` documents (supporting configurable `with_rrf_weights(vector_weight, bm25_weight)`, default `0.75 / 0.25`).
- **Verification:** `ablation-filter`, `beir-hybrid`, and `v08_upgrade_gate` (Gate 5 & hybrid WAL/filter rank-distortion tests).
