# Floe v0.7 Production Hardening — Real-World Benchmark Summary

## Part 1: Real-World Recall / Latency / Byte-Budget Curve

| Dataset | Sweep | Docs | Dim | K | `n_probe` | `bq_os` | Recall@10 | Cold p50 (ms) | Cold p95 (ms) | Warm NVMe p50 (ms) | Hot RAM p50 (ms) | Cold RTTs | BQ Full Gets | BQ % | Postings % | Viol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sift1m_l2 | n_probe | 1000000 | 128 | 2048 | 4 | 12 | 0.6660 | 362.81 | 619.31 | 4.99 | 1.88 | 4.00 | 0 | 0.237% | 0.237% | 0 |
| sift1m_l2 | n_probe | 1000000 | 128 | 2048 | 8 | 12 | 0.7980 | 393.92 | 602.16 | 26.15 | 3.22 | 4.00 | 0 | 0.467% | 0.450% | 0 |
| sift1m_l2 | n_probe | 1000000 | 128 | 2048 | 16 | 12 | 0.8950 | 503.43 | 732.71 | 30.23 | 5.69 | 4.00 | 0 | 0.911% | 0.767% | 0 |
| sift1m_l2 | n_probe | 1000000 | 128 | 2048 | 32 | 12 | 0.9540 | 629.25 | 845.48 | 32.89 | 12.08 | 4.00 | 0 | 1.781% | 1.160% | 0 |
| sift1m_l2 | n_probe | 1000000 | 128 | 2048 | 64 | 12 | 0.9760 | 821.68 | 1037.11 | 25.71 | 13.40 | 4.00 | 0 | 3.484% | 1.513% | 0 |
| sift1m_l2 | bq_oversample | 1000000 | 128 | 2048 | 64 | 4 | 0.8760 | 636.27 | 961.82 | 44.65 | 10.27 | 4.00 | 0 | 3.484% | 0.844% | 0 |
| sift1m_l2 | bq_oversample | 1000000 | 128 | 2048 | 64 | 8 | 0.9500 | 774.64 | 1037.81 | 21.26 | 11.10 | 4.00 | 0 | 3.484% | 1.250% | 0 |
| sift1m_l2 | bq_oversample | 1000000 | 128 | 2048 | 64 | 12 | 0.9760 | 811.21 | 1013.33 | 33.65 | 14.94 | 4.00 | 0 | 3.484% | 1.513% | 0 |
| sift1m_l2 | bq_oversample | 1000000 | 128 | 2048 | 64 | 16 | 0.9810 | 790.19 | 984.47 | 23.23 | 12.82 | 4.00 | 0 | 3.484% | 1.702% | 0 |
| hard_zipf_isotropic_fallback | n_probe | 100000 | 768 | 512 | 4 | 12 | 0.6020 | 574.90 | 967.97 | 8.46 | 3.01 | 4.00 | 0 | 0.893% | 0.892% | 0 |
| hard_zipf_isotropic_fallback | n_probe | 100000 | 768 | 512 | 8 | 12 | 0.7280 | 652.53 | 981.73 | 12.03 | 4.87 | 4.00 | 0 | 1.659% | 1.626% | 0 |
| hard_zipf_isotropic_fallback | n_probe | 100000 | 768 | 512 | 16 | 12 | 0.8160 | 779.23 | 1065.96 | 18.35 | 10.21 | 4.00 | 0 | 3.229% | 3.022% | 0 |
| hard_zipf_isotropic_fallback | n_probe | 100000 | 768 | 512 | 32 | 12 | 0.8920 | 976.82 | 1384.55 | 29.87 | 18.18 | 4.00 | 0 | 6.365% | 5.079% | 0 |
| hard_zipf_isotropic_fallback | n_probe | 100000 | 768 | 512 | 64 | 12 | 0.9480 | 1363.95 | 1916.57 | 46.93 | 30.00 | 4.00 | 0 | 12.852% | 7.472% | 0 |

## Part 2: Full-BQ vs. Range-Read BQ Cold Byte-Budget A/B Comparison

| Variant | Layout | Docs | K | `n_probe` | Recall@10 | BQ Full Gets | BQ Bytes | BQ % | Postings % | Cold p50 (ms) | Warm NVMe p50 (ms) | Hot RAM p50 (ms) | RTTs (Strong/Eventual) | Viol |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v06_full_bq_prefetch | monolithic | 500000 | 2048 | 32 | 0.9400 | 25 | 14016428 | 100.000% | 1.424% | 486.18 | 39.37 | 11.74 | 4.00 / 3.00 | 0 |
| v07_range_read_bq_sharded | cluster_sharded | 500000 | 2048 | 32 | 0.9400 | 0 | 274818 | 1.948% | 1.424% | 485.43 | 10.57 | 4.75 | 4.00 / 3.00 | 0 |

## Part 3: Monolithic vs. Cluster-Sharded SPFresh Write Amplification

| Layout | Initial Docs | K | Inc Upserts | Inc Deletes | Global KMeans | Index Bytes | Bytes Written (Total) | WA / Round (%) | WA Cumulative (%) | Reused | Rewritten | Splits | Merges | Post Recall@10 | Viol |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| monolithic | 200000 | 1024 | 2400 | 157 | 0 | 115285758 | 348565029 | 100.78% | 302.35% | 0 | 3068 | 6 | 5 | 0.9440 | 0 |
| cluster_sharded | 200000 | 1024 | 2400 | 157 | 0 | 115483824 | 19050679 | 5.50% | 16.50% | 2992 | 76 | 6 | 5 | 0.9440 | 0 |

## Part 4: Cross-Branch Shared-Cluster GC Chaos Audit

- Initial docs: `2000` across `32` sharded clusters
- Concurrent queries completed across 3 branches during GC: `182`
- Deleted cluster objects (`.pst`/`.bq`): `76`
- Deleted index objects: `5` | Deleted WAL objects: `4`
- Protected live/shared objects: `249`
- Missing or corrupt errors: `0`
- Immutability violations: `0`
- All 3 branches verified post-GC: `true`
