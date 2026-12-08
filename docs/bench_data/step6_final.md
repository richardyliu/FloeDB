# Floe Step 6 (`v0.6-branch-bench`) Final Benchmark Report

## 1. 1M-Doc Zero-Copy CoW Branching & Safe GC

- **1M-doc Branch Latency (`parent_1m` -> 10 branches, 16d, 64 clusters):** p50 = `10.934 ms`, p95 = `14.197 ms`, p99 = `14.197 ms`
- **Bytes Copied:** `index_bytes_copied = 0`, `wal_bytes_copied = 0`, avg manifest = `635 B`, 4-way isolation = `true`, violations = `0`
- **Safe GC Stress:** concurrent ops = `4 writes + 4 queries`, protected within TTL = `19` objects, reclaimed = `5 WAL + 7 index` objects, active/in-flight losses = `0`, violations = `0`

## 2. Write Throughput (64 Concurrent Writers, 10,000 Mixed Ops)

- **1570.6 ops/s** (`6366.9 ms` total), WAL segments = `265`, group-commit amplification = `37.74x`, p50 = `40.24 ms`, p95 = `49.88 ms`, p99 = `144.66 ms`, violations = `0`

## 3. End-to-End 500k Vectors (128d Cosine, K=1024, 40ms Synthetic RTT)

| Workload | Tier | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | Avg RTTs | `get_range` | `postings.bin` % | Full Gets | Violations |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_vector_bq8x` | Cold | 0.9533 | 453.94 | 598.51 | 781.29 | 3.00 | 16.00 | 0.391% | 0 | 0 |
| `pure_vector_bq8x` | Warm_NVMe | 0.9533 | 36.19 | 42.87 | 43.96 | 0.00 | 0.00 | 0.000% | 0 | 0 |
| `pure_vector_bq8x` | Hot_RAM | 0.9533 | 10.94 | 11.62 | 11.84 | 0.00 | 0.00 | 0.000% | 0 | 0 |
| `filtered_vector_1pct` | Cold | 1.0000 | 789.62 | 1042.35 | 1109.91 | 5.00 | 90.93 | 1.746% | 0 | 0 |
| `filtered_vector_1pct` | Warm_NVMe | 1.0000 | 52.86 | 61.04 | 64.12 | 0.00 | 0.00 | 0.000% | 0 | 0 |
| `filtered_vector_1pct` | Hot_RAM | 1.0000 | 19.96 | 22.32 | 22.73 | 0.00 | 0.00 | 0.000% | 0 | 0 |
| `hybrid_rrf_k60` | Cold | 1.0000 | 2430.71 | 2508.18 | 2559.28 | 5.00 | 295.93 | 5.185% | 0 | 0 |
| `hybrid_rrf_k60` | Warm_NVMe | 1.0000 | 218.73 | 229.27 | 232.88 | 0.00 | 0.00 | 0.000% | 0 | 0 |
| `hybrid_rrf_k60` | Hot_RAM | 1.0000 | 151.05 | 158.10 | 167.02 | 0.00 | 0.00 | 0.000% | 0 | 0 |

## 4. Monthly Cloud Cost Comparison Model (768d, 10M Queries/mo)

> Grounded in measured `768d` BQ compression (`21.90x`, ~140 B/vec) and measured 500k S3 GET counts; assumes AWS S3 `$0.023/GB-mo` + `$0.0004/1K GETs`, Cloudflare R2 `$0.015/GB-mo`, Cloud RAM `$7.50/GB-mo`, NVMe `$0.35/GB-mo`.

| Scale | HNSW RAM (GB) | Floe BQ RAM (GB) | Floe Object Storage (GB) | HNSW RAM Cluster ($/mo) | Floe S3 Serverless ($/mo) | Floe R2 + NVMe/BQ ($/mo) | Savings (Serverless / Cached) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10M | 42.9 | 1.3 | 37.2 | $321.87 | $76.86 | $12.96 | 76.1% / 96.0% |
| 100M | 429.2 | 13.1 | 371.9 | $3218.65 | $84.55 | $129.59 | 97.4% / 96.0% |
| 1B | 4291.5 | 130.6 | 3719.3 | $32186.51 | $161.54 | $1295.95 | 99.5% / 96.0% |
