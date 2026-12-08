# Floe Storage & Wire Format Specification (`spec_storage_format.md`)

> **Status:** Frozen v2.1 contract (backward-compatible with v1 and v2.0 FP32 snapshots; amend only via Lead Architect approval).
> **Scope:** Exact object-storage paths, `manifest.json` schema, and binary file layouts (`v1` monolithic, `v2` cluster-sharded + Range-Read BQ, `v2.1` FP16 centroids, and `FLOELOC1` `doc_locator_map.bin`).

---

## 1. Object Storage Prefix Layout

All keys live under a single bucket/root prefix:

```text
namespaces/
└── <namespace_id>/                       # Valid chars: [a-zA-Z0-9_-]{1,64}
    ├── manifest.json                     # ONLY mutable object (updated strictly via CAS)
    ├── wal/
    │   └── <seq:016>.wal                 # Immutable 16-digit zero-padded sequence (e.g. 0000000000000001.wal)
    ├── clusters/                         # NEW in v2: Immutable cluster-sharded objects (shared across snapshots & CoW branches)
    │   ├── <cluster_ulid>.pst            # Immutable single-cluster postings file (CommonHeader v2 + ClusterBlock + CRC32C)
    │   └── <cluster_ulid>.bq             # Immutable single-cluster BQ file (CommonHeader v2 + BqHeader + BqClusterBlock + CRC32C)
    └── indexes/
        └── <index_ulid>/                 # Immutable snapshot directory (26-char ULID)
            ├── index_meta.json           # Snapshot metadata & quantization/layout config
            ├── centroids.bin             # Cluster centroids (v2.1 FP16 default / v2.0 FP32) + byte-range & object-key directory + BQ params
            ├── doc_locator_map.bin       # NEW in v0.8: Prefix-compressed doc_id -> (cluster_id, local_slot, wal_seq) map for selective-load SPFresh
            ├── bm25_dict.bin             # Sorted term dictionary -> posting ranges
            ├── bm25_postings.bin         # Block-compressed BM25 postings + block-max scores
            ├── attrs.bin                 # Cluster-scoped Roaring Bitmaps & numeric summaries
            ├── [bq_codes.bin]            # v1 / monolithic layout only
            └── [postings.bin]            # v1 / monolithic layout only
```

### Cluster-Sharded Immutability (`v2`)
- Every object under `namespaces/<ns>/clusters/` is **write-once, never overwritten** (Invariant 1).
- During incremental SPFresh updates, **clean (unmodified) clusters are reused by reference** in the new snapshot's `centroids.bin` with **0 bytes rewritten**.
- Only dirty, newly split, or merged clusters write new `<cluster_ulid>.pst` and `<cluster_ulid>.bq` objects.
- CoW branches (`child_ns`) and newer snapshots may reference cluster objects owned under a parent namespace (`namespaces/<src_ns>/clusters/<ulid>.{pst,bq}`). `gc_sweep` traverses all active and retained snapshots' `centroids.bin` across all namespaces and branches before deleting any `.pst`/`.bq` object.

---

## 2. `manifest.json` Schema (UTF-8 JSON)

```json
{
  "schema_version": 1,
  "namespace": "my_docs",
  "generation": 42,
  "latest_wal_seq": 18,
  "indexed_wal_seq": 15,
  "schema": {
    "vector_dim": 768,
    "metric": "cosine",
    "attributes": {
      "tenant_id": { "type": "string", "filterable": true, "fts": false },
      "body":      { "type": "string", "filterable": false, "fts": true },
      "created_at":{ "type": "i64",    "filterable": true, "fts": false }
    }
  },
  "active_index": {
    "index_id": "01JEX9K2M4N6P8Q0R2S4T6V8W0",
    "prefix": "namespaces/my_docs/indexes/01JEX9K2M4N6P8Q0R2S4T6V8W0",
    "indexed_wal_seq": 15,
    "doc_count": 500000,
    "cluster_count": 1024
  },
  "parent_branch": null,
  "wal_files": [
    {
      "seq": 16,
      "key": "namespaces/my_docs/wal/0000000000000016.wal",
      "byte_len": 131072,
      "op_count": 250,
      "created_at_ms": 1764990000000
    }
  ],
  "retained_indexes": [
    {
      "prefix": "namespaces/my_docs/indexes/01JEX8A0B1C2D3E4F5G6H7J8K9",
      "retired_at_ms": 1764989900000
    }
  ]
}
```

### CoW Branching (`parent_branch`)
When `branch(src_ns, dst_ns)` is called, `dst_ns/manifest.json` is initialized with `generation = 1`, copies `active_index` and the snapshot slice of `wal_files` by **reference** (pointing to `src_ns` object keys), sets:
```json
"parent_branch": {
  "source_namespace": "src_ns",
  "branched_at_wal_seq": 18,
  "branched_at_ms": 1764990100000
}
```
Subsequent writes to `dst_ns` append new WALs under `namespaces/dst_ns/wal/` with `seq > branched_at_wal_seq`. Zero underlying index bytes are copied.

---

## 3. Global Binary Framing Rules

- **Byte Order:** Little-Endian (`to_le_bytes` / `from_le_bytes`) for every integer and float.
- **Common File Header (16 bytes):**
  - `[0..8]`   `magic: [u8; 8]` (ASCII file signature, listed below)
  - `[8..12]`  `format_version: u32` (`1` for legacy monolithic snapshots, `2` for cluster-sharded + Range-Read BQ)
  - `[12..16]` `header_len: u32` (total header bytes including fixed metadata)
- **Common File Footer (4 bytes):**
  - `[EOF-4..EOF]` `crc32c: u32` computed over `[0..EOF-4]`. Readers MUST verify checksums on full reads and chunk/block checksums on range reads.

| File | 8-Byte Magic | Supported Versions |
| :--- | :--- | :--- |
| `*.wal` | `FLOEWAL1` | `1` |
| `centroids.bin` | `FLOECEN1` | `1` (`header_len=28`), `2` (`header_len=44`, byte 27 `centroid_dtype`: `0`=FP32, `1`=FP16) |
| `doc_locator_map.bin` | `FLOELOC1` | `1` (fixed records, `header_len=28`), `2` (sorted prefix + LEB128, `header_len=28`, v0.8 default) |
| `postings.bin` / `*.pst` | `FLOEPST1` | `1` (monolithic), `2` (single-cluster sharded) |
| `bq_codes.bin` / `*.bq` | `FLOEBQ01` | `1` (monolithic), `2` (single-cluster sharded) |
| `bm25_dict.bin` | `FLOEFDI1` | `1` |
| `bm25_postings.bin` | `FLOEFPS1` | `1` |
| `attrs.bin` | `FLOEATR1` | `1` |

---

## 4. WAL Segment Format (`<seq:016>.wal`)

```text
[Common Header: 16B, magic="FLOEWAL1"]
[seq: u64][created_at_ms: u64][op_count: u32][reserved: u32]
[Op Record 0] ... [Op Record N-1]
[CRC32C Footer: 4B]
```

Each `Op Record`:
- `op_type: u8` (`1 = Upsert`, `2 = DeleteTombstone`)
- `doc_id_len: u32` + `doc_id: [u8; doc_id_len]` (UTF-8 external ID)
- `record_crc32c: u32`
- If `Upsert`:
  - `vector_dim: u32` + `vector: [f32; vector_dim]`
  - `attrs_json_len: u32` + `attrs_json: [u8; attrs_json_len]` (canonical JSON map of attributes)

---

## 5. Index Binary Formats (Range-Read Oriented)

### 5.1 `centroids.bin` (Fetched in Wave #1 — `v1` & `v2`)

#### Format v1 (Legacy Monolithic, `format_version = 1`, `header_len = 28`)
```text
[Common Header: 16B, magic="FLOECEN1", format_version=1, header_len=28]
[cluster_count: u32][vector_dim: u32][metric: u8][quant_type: u8][reserved: u16]
[Cluster Directory Entry v1 x cluster_count]:  # Fixed 40 bytes each
  - cluster_id:       u32
  - doc_count:        u32
  - postings_offset:  u64    # Exact byte offset in <index_prefix>/postings.bin
  - postings_len:     u64    # Exact byte length for 1 get_range() call
  - bq_offset:        u64    # Exact byte offset in <index_prefix>/bq_codes.bin
  - bq_len:           u32    # Exact byte length in <index_prefix>/bq_codes.bin
  - attr_offset_idx:  u32    # Index into attrs.bin cluster directory
[Centroid Matrix: cluster_count * vector_dim * 4 bytes (f32, contiguous row-major)]
[CRC32C Footer: 4B]
```

#### Format v2 / v2.1 (Range-Read BQ + Cluster-Sharded Storage + FP16 Centroids, `format_version = 2`, `header_len = 44`)
Embeds global BQ metadata directly in the header so **0 full-file GETs** of `bq_codes.bin` are required, stores per-cluster immutable object keys in a compact UTF-8 key table following the centroid matrix, and repurposes header byte `27` (formerly `reserved = 0` in v2.0) as `centroid_dtype` for backward-compatible IEEE-754 binary16 centroid compression:
```text
[Common Header: 16B, magic="FLOECEN1", format_version=2, header_len=44]
[cluster_count: u32][vector_dim: u32][metric: u8][quant_type: u8][storage_layout: u8][centroid_dtype: u8]
[bq_padded_bits: u32][bq_rotation_seed: u64][key_table_len: u32]
[Cluster Directory Entry v2 x cluster_count]:  # Fixed 56 bytes each (8-byte aligned)
  - cluster_id:        u32
  - doc_count:         u32
  - postings_offset:   u64    # Exact byte offset in postings object (16 for sharded *.pst)
  - postings_len:      u64    # Exact byte length for 1 get_range() call
  - bq_offset:         u64    # Exact byte offset in BQ object (40 for sharded *.bq)
  - bq_len:            u32    # Exact byte length of BQ cluster block
  - attr_offset_idx:   u32    # Index into attrs.bin cluster directory
  - postings_key_off:  u32    # Byte offset into Key Table (if postings_key_len == 0 -> <index_prefix>/postings.bin)
  - postings_key_len:  u16    # Byte length in Key Table
  - bq_key_len:        u16    # Byte length in Key Table
  - bq_key_off:        u32    # Byte offset into Key Table (if bq_key_len == 0 -> <index_prefix>/bq_codes.bin)
  - reserved:          u32    # 0
[Centroid Matrix: cluster_count * vector_dim * elem_bytes (row-major; elem_bytes=2 for FP16, 4 for FP32)]
[Key Table: key_table_len bytes (packed UTF-8 object keys, e.g. namespaces/<ns>/clusters/<ulid>.pst)]
[CRC32C Footer: 4B]
```
- `storage_layout`: `0 = Monolithic` (`postings.bin` + `bq_codes.bin`), `1 = ClusterSharded` (`namespaces/<ns>/clusters/<ulid>.{pst,bq}`).
- `centroid_dtype` (byte offset `27`):
  - `0 = CENTROID_DTYPE_FP32` (4 bytes/elem, IEEE-754 `f32` LE) — **100% backward compatible with v2.0 snapshots** where byte `27` was `0`.
  - `1 = CENTROID_DTYPE_FP16` (2 bytes/elem, IEEE-754 binary16 `u16` LE, round-to-nearest-even with subnormal/Inf/NaN support) — **default in `v0.8`** (`encode_v2()`). Halves centroid matrix transfer size with negligible (`1.11e-16`) Recall@10 delta; decoded to `f32` on load into `ParsedCentroids`. Any other value returns `FloeError::CorruptData`.
- Persistent `cluster_id`: In `v2` SPFresh incremental updates, clean clusters keep their exact `cluster_id`, `ClusterBlock` bytes, and `BqClusterBlock` bytes without rewriting or renumbering.

### 5.1b `doc_locator_map.bin` (Selective-Load SPFresh Metadata — NEW in `v0.8`)
Stored alongside `centroids.bin` in `namespaces/<ns>/indexes/<index_ulid>/doc_locator_map.bin`. Maps every live `doc_id` in the snapshot to `(cluster_id, local_slot, wal_seq)` plus `next_internal_id` so incremental SPFresh compactions identify dirty clusters without downloading clean `.pst` cluster files:
```text
[Common Header: 16B, magic="FLOELOC1", format_version=1|2, header_len=28]
[entry_count: u64][next_internal_id: u32]
[Encoded Records x entry_count]
[CRC32C Footer: 4B]
```
- **Format `v1` (fixed framing, min 20 B/entry):**
  - `[doc_id_len: u32][doc_id: utf8][cluster_id: u32][local_slot: u32][wal_seq: u64]`.
- **Format `v2` (default in `v0.8`; lexicographically sorted by `doc_id` with prefix compression + LEB128 varints, min 3 B/entry):**
  - `tag: u8`:
    - Bit 7 (`0x80`, `V2_TAG_SAME_WAL_SEQ`): `1` if `wal_seq == prev_wal_seq` (omits `wal_seq` varint), `0` otherwise.
    - Bits `6..3` (`prefix_tag`): shared prefix length with previous `doc_id` (`0..=14` literal; `15` signals a following LEB128 `u64` `prefix_len`).
    - Bits `2..0` (`suffix_tag`): suffix byte length (`0..=6` literal; `7` signals a following LEB128 `u64` `suffix_len`).
  - `[optional LEB128 prefix_len][optional LEB128 suffix_len][suffix: utf8 bytes]`
  - `[cluster_id: LEB128 u64 -> u32][local_slot: LEB128 u64 -> u32][optional wal_seq: LEB128 u64 if bit 7 == 0]`.
- **Backward Compatibility & GC:** If `doc_locator_map.bin` is absent on a legacy v0.7 snapshot, the indexer falls back to loading all `.pst` blocks and emits `doc_locator_map.bin` on the newly published snapshot. Because it lives under `indexes/<index_ulid>/`, `gc_sweep` protects it across all active manifests, retained snapshots within `retention_ttl`, and CoW child branches, and reclaims it with expired snapshots (reporting `deleted_locator_map_objects`).

### 5.2 `postings.bin` & Sharded `<cluster_ulid>.pst` (Fetched in Wave #3 via Parallel `get_range`)
Each cluster block at `[postings_offset .. postings_offset + postings_len]` is **self-contained and Struct-of-Arrays (SoA) aligned**:
- In **v1 monolithic `postings.bin`**: `[Common Header: 16B, magic="FLOEPST1", v1][ClusterBlock 0]...[ClusterBlock K-1][CRC32C Footer: 4B]`.
- In **v2 sharded `<cluster_ulid>.pst`**: `[Common Header: 16B, magic="FLOEPST1", v2][ClusterBlock][CRC32C Footer: 4B]` (so `postings_offset = 16`, `postings_len = block_bytes.len()`).
```text
[Cluster Block Header: 24B]
  - cluster_id: u32
  - doc_count:  u32
  - vector_dim: u32
  - flags:      u32
  - block_crc:  u32
  - reserved:   u32
[internal_ids: u32 * doc_count]                 # Contiguous u32 array
[wal_seqs:     u64 * doc_count]                 # Monotonic version for WAL merge/override
[vectors:      f32 * doc_count * vector_dim]    # 64-byte aligned contiguous SIMD matrix
[doc_id_offsets: u32 * (doc_count + 1)]         # Offsets into packed UTF-8 external doc_id blob
[doc_id_blob:    bytes]
[payload_offsets: u32 * (doc_count + 1)]        # Offsets into packed JSON attribute blob
[payload_blob:    bytes]
```

### 5.3 `bq_codes.bin` & Sharded `<cluster_ulid>.bq` (Fetched in Wave #2 via Parallel `get_range`)
- In **v1 monolithic `bq_codes.bin`**: `[Common Header: 16B, magic="FLOEBQ01", v1, header_len=40][BQ Header: 24B][BqClusterBlock 0]...[BqClusterBlock K-1][CRC32C Footer: 4B]`.
- In **v2 sharded `<cluster_ulid>.bq`**: `[Common Header: 16B, magic="FLOEBQ01", v2, header_len=40][BQ Header: 24B, cluster_count=1][BqClusterBlock][CRC32C Footer: 4B]` (so `bq_offset = 40`, `bq_len = bq_block_bytes.len()`).
```text
[Common Header: 16B, magic="FLOEBQ01"]
[vector_dim: u32][padded_bits: u32][rotation_seed: u64][cluster_count: u32][reserved: u32]
[Per-Cluster BQ Block at bq_offset .. bq_offset + bq_len]:
  - doc_count:      u32
  - block_crc:      u32
  - internal_ids:   [u32; doc_count]
  - codes:          [u64; doc_count * (padded_bits / 64)]  # Bit-packed 1-bit codes
  - norms:          [f32; doc_count]                       # L2 norm for rescoring
  - corrections:    [f32; doc_count]                       # RaBitQ inner-product correction factor
[CRC32C Footer: 4B]
```
- **Range-Read BQ Execution (Default Cold Path, `full_bq_prefetch_threshold_bytes = 0`):**
  1. Wave 1: Fetch `centroids.bin` only (never full-GET `bq_codes.bin`).
  2. Wave 2: Parallel `get_immutable_range` for ONLY the selected `n_probe` clusters' `(bq_key, bq_offset..bq_offset+bq_len)` blocks (for `v1` snapshots lacking header params in `centroids.bin`, batch `[0..40]` header range in the same parallel Wave 2). Score with SIMD 4-bit RaBitQ.
  3. Wave 3: Parallel `get_immutable_range` for ONLY the surviving Stage-1 candidate clusters' `(postings_key, postings_offset..postings_offset+postings_len)` blocks for exact FP32 SIMD reranking.

### 5.4 `bm25_dict.bin` & `bm25_postings.bin`
- **`bm25_dict.bin`**: `[Header][total_docs: u64][avg_doc_len: f32][k1: f32][b: f32][term_count: u32]` followed by sorted `[term_len: u16][term_utf8][df: u32][postings_offset: u64][postings_len: u32][max_term_score: f32]`.
- **`bm25_postings.bin`**: Each term's range contains fixed blocks of 128 postings: `[block_max_doc_id: u32][block_max_score: f32][delta-encoded doc_ids][tf: u16 array]`, enabling Block-Max WAND early termination.

### 5.5 `attrs.bin` (Cluster-Aware Metadata Filters)
- `[Header][cluster_count: u32][attr_schema_table]` followed by per-cluster directory entries pointing to:
  - **Categorical / Exact attributes**: serialized `RoaringBitmap` per `(cluster_id, attr_name, value)` mapping local slot indices (`0..doc_count`).
  - **Numeric attributes**: per-cluster `[min_val, max_val]` summary (for zero-read cluster pruning) + columnar typed array (`i64`/`f64`) for exact slot evaluation.

---

## 6. Tiered Cache & Parsed RAM Representation (`v0.8`)

- **Tier-2 NVMe Chunk Alignment:** `TieredCacheConfig::default().chunk_size = 262_144` (**256 KiB**, upgraded from 128 KiB in `v0.8`). Ranges larger than `chunk_size` are split on `chunk_size` boundaries (`[(start, next_boundary), ...]`), preserving `1.00×` byte read amplification while cutting cold `get_range` call amplification to `1.79×` (500k SIFT-1M, `n_probe=32`).
- **64-Byte Aligned Tier-1 Byte Buffers:** Tier-1 RAM promotes NVMe/ObjectStore payloads into 64-byte-aligned `Aligned64Buffer` (`#[repr(C, align(64))]`) chunks so SIMD vector views never incur misaligned loads.
- **Parsed Tier-1 RAM Cache (`ParsedBlockCache`, 768 MiB default LRU):** Caches pre-CRC-verified, 64-byte-aligned `Arc<ParsedCentroids>`, `Arc<ParsedBqBlock>`, and `Arc<ParsedClusterBlock>` keyed by `(key, start, end)` and validated against Tier-1 byte buffer `(source_ptr, source_len)`. Shared across vector and FTS readers to bypass redundant CRC-32C and binary decoding on Hot RAM hits.
