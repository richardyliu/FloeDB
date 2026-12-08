use floe_core::codec::crc32c::{crc32c, Crc32cHasher};
use floe_core::codec::framing::{
    read_slice, read_u16_le, read_u32_le, read_u64_le, read_u8, verify_crc32c_footer, CommonHeader,
    ATTRS_HEADER_LEN, MAGIC_ATTRS,
};
use floe_core::{AttributeType, FloeError, Result};
use roaring::RoaringBitmap;

pub const BLOOM_BYTES: usize = 32; // 256-bit compact Bloom filter per cluster per string field
pub const CLUSTER_DIR_ENTRY_LEN: usize = 20;
pub const ATTRS_CLUSTER_BLOCK_HEADER_LEN: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttrFieldSchema {
    pub name: String,
    pub attr_type: AttributeType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttrClusterDirEntry {
    pub cluster_id: u32,
    pub doc_count: u32,
    pub cluster_block_offset: u64,
    pub cluster_block_len: u32,
}

/// Compact 256-bit deterministic double-hash Bloom filter (`splitmix64` over FNV-1a).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StringBloom256 {
    pub bits: [u8; BLOOM_BYTES],
}

impl StringBloom256 {
    pub fn insert(&mut self, value: &str) {
        let (h1, h2) = bloom_hashes(value.as_bytes());
        for k in 0..3u64 {
            let bit = ((h1.wrapping_add(k.wrapping_mul(h2))) & 255) as usize;
            self.bits[bit >> 3] |= 1u8 << (bit & 7);
        }
    }

    #[inline]
    pub fn might_contain(&self, value: &str) -> bool {
        let (h1, h2) = bloom_hashes(value.as_bytes());
        for k in 0..3u64 {
            let bit = ((h1.wrapping_add(k.wrapping_mul(h2))) & 255) as usize;
            if (self.bits[bit >> 3] & (1u8 << (bit & 7))) == 0 {
                return false;
            }
        }
        true
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn bloom_hashes(bytes: &[u8]) -> (u64, u64) {
    let mut fnv: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        fnv ^= b as u64;
        fnv = fnv.wrapping_mul(0x0100_0000_01b3);
    }
    let h1 = splitmix64(fnv ^ (bytes.len() as u64));
    let h2 = splitmix64(h1 ^ 0x517c_c1b7_2722_0a95) | 1;
    (h1, h2)
}

/// Per-cluster per-field Wave-1 summary used to prune non-matching clusters without Wave-2 reads.
#[derive(Debug, Clone, PartialEq)]
pub enum ClusterFieldSummary {
    I64 {
        has_value: bool,
        has_null: bool,
        min_val: i64,
        max_val: i64,
    },
    F64 {
        has_value: bool,
        has_null: bool,
        has_nan: bool,
        min_val: f64,
        max_val: f64,
    },
    Bool {
        has_true: bool,
        has_false: bool,
        has_null: bool,
    },
    String {
        has_non_null: bool,
        has_null: bool,
        bloom: StringBloom256,
    },
}

/// Verified Wave-1 summary decoded from `[0 .. summary_total_len]` of `attrs.bin`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedAttrSummary {
    pub cluster_count: u32,
    pub summary_total_len: u64,
    pub fields: Vec<AttrFieldSchema>,
    pub directory: Vec<AttrClusterDirEntry>,
    /// Flattened `cluster_count * fields.len()` summaries.
    pub cluster_summaries: Vec<ClusterFieldSummary>,
}

impl LoadedAttrSummary {
    pub fn field_index(&self, name: &str) -> Option<(usize, AttributeType)> {
        self.fields
            .binary_search_by(|f| f.name.as_str().cmp(name))
            .ok()
            .map(|idx| (idx, self.fields[idx].attr_type))
    }

    pub fn cluster_summary(&self, cluster_idx: usize, field_idx: usize) -> &ClusterFieldSummary {
        &self.cluster_summaries[cluster_idx * self.fields.len() + field_idx]
    }

    /// Looks up the directory entry for `cluster_id` (O(1) fast path when dense, linear fallback).
    pub fn cluster_entry(&self, cluster_id: u32) -> Option<&AttrClusterDirEntry> {
        if let Some(entry) = self.directory.get(cluster_id as usize) {
            if entry.cluster_id == cluster_id {
                return Some(entry);
            }
        }
        self.directory.iter().find(|e| e.cluster_id == cluster_id)
    }

    /// Returns the document count recorded in `attrs.bin` for `cluster_id`, if present.
    pub fn cluster_doc_count(&self, cluster_id: u32) -> Option<u32> {
        self.cluster_entry(cluster_id).map(|e| e.doc_count)
    }

    /// Returns the sum of `doc_count` across all clusters in `directory`.
    pub fn total_doc_count(&self) -> u64 {
        self.directory.iter().map(|e| e.doc_count as u64).sum()
    }

    /// Reads `summary_total_len` from an initial prefix buffer (>= 28 bytes).
    pub fn peek_summary_total_len(key: &str, prefix: &[u8]) -> Result<u64> {
        CommonHeader::decode(key, prefix, MAGIC_ATTRS, ATTRS_HEADER_LEN)?;
        if prefix.len() < 28 {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated attrs.bin summary header: expected >= 28 bytes, got {}",
                    prefix.len()
                ),
            });
        }
        let total = read_u64_le(key, prefix, 20)?;
        if total < 36 {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("invalid attrs.bin summary_total_len {total}"),
            });
        }
        Ok(total)
    }

    /// Decodes and CRC32C-verifies the Wave-1 summary from `[0..summary_total_len]`.
    pub fn decode(key: &str, data: &[u8]) -> Result<Self> {
        let total_len = Self::peek_summary_total_len(key, data)? as usize;
        if data.len() < total_len {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated attrs.bin summary: expected {total_len} bytes, got {}",
                    data.len()
                ),
            });
        }
        let summary_bytes = &data[..total_len];
        let payload = &summary_bytes[..total_len - 4];
        let expected_crc = read_u32_le(key, summary_bytes, total_len - 4)?;
        let actual_crc = crc32c(payload);
        if actual_crc != expected_crc {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "attrs.bin Wave-1 summary CRC32C mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
                ),
            });
        }

        let cluster_count = read_u32_le(key, payload, 16)?;
        let field_count = read_u32_le(key, payload, 28)? as usize;
        let mut cursor = 32usize;

        let mut fields = Vec::with_capacity(field_count.min(1024));
        let mut prev_name: Option<String> = None;
        for idx in 0..field_count {
            let name_len = read_u16_le(key, payload, cursor)? as usize;
            cursor += 2;
            let name_bytes = read_slice(key, payload, cursor, name_len)?;
            cursor += name_len;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|e| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!("invalid UTF-8 in attrs schema field {idx}: {e}"),
                })?
                .to_string();
            if let Some(ref prev) = prev_name {
                if name.as_str() <= prev.as_str() {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("attrs schema fields not strictly sorted at {idx}"),
                    });
                }
            }
            prev_name = Some(name.clone());
            let type_tag = read_u8(key, payload, cursor)?;
            cursor += 1;
            let attr_type = u8_to_attr_type(key, type_tag)?;
            fields.push(AttrFieldSchema { name, attr_type });
        }

        let cc = cluster_count as usize;
        let mut directory = Vec::with_capacity(cc.min(65_536));
        for _ in 0..cc {
            let cluster_id = read_u32_le(key, payload, cursor)?;
            let doc_count = read_u32_le(key, payload, cursor + 4)?;
            let cluster_block_offset = read_u64_le(key, payload, cursor + 8)?;
            let cluster_block_len = read_u32_le(key, payload, cursor + 16)?;
            cursor += CLUSTER_DIR_ENTRY_LEN;
            directory.push(AttrClusterDirEntry {
                cluster_id,
                doc_count,
                cluster_block_offset,
                cluster_block_len,
            });
        }

        let summary_count = cc
            .checked_mul(field_count)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "attrs summary entry count overflow".to_string(),
            })?;
        let mut cluster_summaries = Vec::with_capacity(summary_count.min(262_144));
        for _ in 0..cc {
            for f in &fields {
                match f.attr_type {
                    AttributeType::I64 => {
                        let flags = read_u8(key, payload, cursor)?;
                        let min_val = read_i64_le(key, payload, cursor + 1)?;
                        let max_val = read_i64_le(key, payload, cursor + 9)?;
                        cursor += 17;
                        cluster_summaries.push(ClusterFieldSummary::I64 {
                            has_value: (flags & 1) != 0,
                            has_null: (flags & 2) != 0,
                            min_val,
                            max_val,
                        });
                    }
                    AttributeType::F64 => {
                        let flags = read_u8(key, payload, cursor)?;
                        let min_val = read_f64_le(key, payload, cursor + 1)?;
                        let max_val = read_f64_le(key, payload, cursor + 9)?;
                        cursor += 17;
                        cluster_summaries.push(ClusterFieldSummary::F64 {
                            has_value: (flags & 1) != 0,
                            has_null: (flags & 2) != 0,
                            has_nan: (flags & 4) != 0,
                            min_val,
                            max_val,
                        });
                    }
                    AttributeType::Bool => {
                        let flags = read_u8(key, payload, cursor)?;
                        cursor += 1;
                        cluster_summaries.push(ClusterFieldSummary::Bool {
                            has_true: (flags & 1) != 0,
                            has_false: (flags & 2) != 0,
                            has_null: (flags & 4) != 0,
                        });
                    }
                    AttributeType::String | AttributeType::StringList => {
                        let flags = read_u8(key, payload, cursor)?;
                        cursor += 1;
                        let bloom_slice = read_slice(key, payload, cursor, BLOOM_BYTES)?;
                        cursor += BLOOM_BYTES;
                        let mut bits = [0u8; BLOOM_BYTES];
                        bits.copy_from_slice(bloom_slice);
                        cluster_summaries.push(ClusterFieldSummary::String {
                            has_non_null: (flags & 1) != 0,
                            has_null: (flags & 2) != 0,
                            bloom: StringBloom256 { bits },
                        });
                    }
                }
            }
        }

        if cursor != payload.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "attrs Wave-1 summary trailing bytes: parsed {cursor}, payload {}",
                    payload.len()
                ),
            });
        }

        Ok(Self {
            cluster_count,
            summary_total_len: total_len as u64,
            fields,
            directory,
            cluster_summaries,
        })
    }
}

/// Zero-copy verified view over a single Wave-2 cluster attribute block from `attrs.bin`.
#[derive(Debug)]
pub struct AttrClusterBlockSlice<'a> {
    key: &'a str,
    block: &'a [u8],
    pub cluster_id: u32,
    pub doc_count: u32,
    fields: &'a [AttrFieldSchema],
    field_offsets: Vec<u32>,
}

/// Decoded field values for one field in a Wave-2 cluster attribute block.
#[derive(Debug, Clone)]
pub enum DecodedClusterField {
    String {
        non_null: RoaringBitmap,
        values: Vec<(String, RoaringBitmap)>,
    },
    Bool {
        non_null: RoaringBitmap,
        true_bm: RoaringBitmap,
        false_bm: RoaringBitmap,
    },
    I64 {
        present: RoaringBitmap,
        values: Vec<i64>,
    },
    F64 {
        present: RoaringBitmap,
        values: Vec<f64>,
    },
}

impl<'a> AttrClusterBlockSlice<'a> {
    pub fn decode(
        key: &'a str,
        block: &'a [u8],
        fields: &'a [AttrFieldSchema],
        expected_cluster_id: Option<u32>,
        expected_doc_count: Option<u32>,
    ) -> Result<Self> {
        if block.len() < ATTRS_CLUSTER_BLOCK_HEADER_LEN {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated attrs cluster block header: expected >= {ATTRS_CLUSTER_BLOCK_HEADER_LEN}, got {}",
                    block.len()
                ),
            });
        }
        let cluster_id = read_u32_le(key, block, 0)?;
        let doc_count = read_u32_le(key, block, 4)?;
        let expected_crc = read_u32_le(key, block, 8)?;

        let mut hasher = Crc32cHasher::new();
        hasher.update(&block[..8]);
        hasher.update(&[0u8; 4]);
        hasher.update(&block[12..]);
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "attrs cluster {cluster_id} block_crc mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
                ),
            });
        }

        if let Some(exp_cid) = expected_cluster_id {
            if cluster_id != exp_cid {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!(
                        "attrs cluster_id mismatch: expected {exp_cid}, got {cluster_id}"
                    ),
                });
            }
        }
        if let Some(exp_dc) = expected_doc_count {
            if doc_count != exp_dc {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!(
                        "attrs cluster {cluster_id} doc_count mismatch: expected {exp_dc}, got {doc_count}"
                    ),
                });
            }
        }

        let field_count = fields.len();
        let offsets_bytes = field_count * 4;
        if block.len() < ATTRS_CLUSTER_BLOCK_HEADER_LEN + offsets_bytes {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("truncated attrs cluster {cluster_id} field offset table"),
            });
        }
        let mut field_offsets = Vec::with_capacity(field_count);
        for i in 0..field_count {
            let off = read_u32_le(key, block, ATTRS_CLUSTER_BLOCK_HEADER_LEN + i * 4)?;
            if (off as usize) > block.len() {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!(
                        "attrs cluster {cluster_id} field {i} offset {off} out of bounds ({})",
                        block.len()
                    ),
                });
            }
            field_offsets.push(off);
        }

        Ok(Self {
            key,
            block,
            cluster_id,
            doc_count,
            fields,
            field_offsets,
        })
    }

    /// Decodes only the requested `field_idx` inside this cluster block.
    pub fn decode_field(&self, field_idx: usize) -> Result<DecodedClusterField> {
        let schema = self
            .fields
            .get(field_idx)
            .ok_or_else(|| FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!("attrs field_idx {field_idx} out of bounds"),
            })?;
        let start = self.field_offsets[field_idx] as usize;
        let end = if field_idx + 1 < self.field_offsets.len() {
            self.field_offsets[field_idx + 1] as usize
        } else {
            self.block.len()
        };
        if start > end || end > self.block.len() {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!(
                    "attrs field {field_idx} slice [{start}..{end}) invalid for block len {}",
                    self.block.len()
                ),
            });
        }
        let slice = &self.block[start..end];
        let mut cursor = 0usize;

        match schema.attr_type {
            AttributeType::String | AttributeType::StringList => {
                let non_null = read_roaring_bounded(self.key, slice, &mut cursor, self.doc_count)?;
                let distinct_count = read_u32_le(self.key, slice, cursor)? as usize;
                cursor += 4;
                let mut values = Vec::with_capacity(distinct_count.min(65_536));
                for _ in 0..distinct_count {
                    let val_len = read_u32_le(self.key, slice, cursor)? as usize;
                    cursor += 4;
                    let val_bytes = read_slice(self.key, slice, cursor, val_len)?;
                    cursor += val_len;
                    let val_str = std::str::from_utf8(val_bytes)
                        .map_err(|e| FloeError::CorruptData {
                            key: self.key.to_string(),
                            reason: format!("invalid UTF-8 in attrs cluster value: {e}"),
                        })?
                        .to_string();
                    let bm = read_roaring_bounded(self.key, slice, &mut cursor, self.doc_count)?;
                    values.push((val_str, bm));
                }
                if cursor != slice.len() {
                    return Err(FloeError::CorruptData {
                        key: self.key.to_string(),
                        reason: format!(
                            "attrs string field trailing bytes: parsed {cursor}, slice {}",
                            slice.len()
                        ),
                    });
                }
                Ok(DecodedClusterField::String { non_null, values })
            }
            AttributeType::Bool => {
                let non_null = read_roaring_bounded(self.key, slice, &mut cursor, self.doc_count)?;
                let true_bm = read_roaring_bounded(self.key, slice, &mut cursor, self.doc_count)?;
                let false_bm = read_roaring_bounded(self.key, slice, &mut cursor, self.doc_count)?;
                if cursor != slice.len() {
                    return Err(FloeError::CorruptData {
                        key: self.key.to_string(),
                        reason: format!(
                            "attrs bool field trailing bytes: parsed {cursor}, slice {}",
                            slice.len()
                        ),
                    });
                }
                Ok(DecodedClusterField::Bool {
                    non_null,
                    true_bm,
                    false_bm,
                })
            }
            AttributeType::I64 => {
                let present = read_roaring_bounded(self.key, slice, &mut cursor, self.doc_count)?;
                let dc = self.doc_count as usize;
                let expected_bytes = dc * 8;
                let vals_slice = read_slice(self.key, slice, cursor, expected_bytes)?;
                cursor += expected_bytes;
                if cursor != slice.len() {
                    return Err(FloeError::CorruptData {
                        key: self.key.to_string(),
                        reason: format!(
                            "attrs i64 field trailing bytes: parsed {cursor}, slice {}",
                            slice.len()
                        ),
                    });
                }
                let mut values = Vec::with_capacity(dc);
                for chunk in vals_slice.as_chunks::<8>().0 {
                    values.push(i64::from_le_bytes(*chunk));
                }
                Ok(DecodedClusterField::I64 { present, values })
            }
            AttributeType::F64 => {
                let present = read_roaring_bounded(self.key, slice, &mut cursor, self.doc_count)?;
                let dc = self.doc_count as usize;
                let expected_bytes = dc * 8;
                let vals_slice = read_slice(self.key, slice, cursor, expected_bytes)?;
                cursor += expected_bytes;
                if cursor != slice.len() {
                    return Err(FloeError::CorruptData {
                        key: self.key.to_string(),
                        reason: format!(
                            "attrs f64 field trailing bytes: parsed {cursor}, slice {}",
                            slice.len()
                        ),
                    });
                }
                let mut values = Vec::with_capacity(dc);
                for chunk in vals_slice.as_chunks::<8>().0 {
                    values.push(f64::from_le_bytes(*chunk));
                }
                Ok(DecodedClusterField::F64 { present, values })
            }
        }
    }
}

/// Validates an entire `attrs.bin` file (file CRC32C footer, Wave-1 summary CRC32C, and all
/// Wave-2 cluster block CRCs).
pub fn verify_attrs_file(key: &str, data: &[u8]) -> Result<LoadedAttrSummary> {
    let payload = verify_crc32c_footer(key, data)?;
    let summary = LoadedAttrSummary::decode(key, payload)?;
    for entry in &summary.directory {
        let start = entry.cluster_block_offset as usize;
        let end = start
            .checked_add(entry.cluster_block_len as usize)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "attrs cluster block range overflow".to_string(),
            })?;
        let block = payload
            .get(start..end)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "attrs cluster {} range [{start}..{end}) out of bounds ({})",
                    entry.cluster_id,
                    payload.len()
                ),
            })?;
        let view = AttrClusterBlockSlice::decode(
            key,
            block,
            &summary.fields,
            Some(entry.cluster_id),
            Some(entry.doc_count),
        )?;
        for fidx in 0..summary.fields.len() {
            view.decode_field(fidx)?;
        }
    }
    Ok(summary)
}

#[inline]
pub(crate) fn attr_type_to_u8(t: AttributeType) -> u8 {
    match t {
        AttributeType::String => 0,
        AttributeType::I64 => 1,
        AttributeType::F64 => 2,
        AttributeType::Bool => 3,
        AttributeType::StringList => 4,
    }
}

#[inline]
pub(crate) fn u8_to_attr_type(key: &str, v: u8) -> Result<AttributeType> {
    match v {
        0 => Ok(AttributeType::String),
        1 => Ok(AttributeType::I64),
        2 => Ok(AttributeType::F64),
        3 => Ok(AttributeType::Bool),
        4 => Ok(AttributeType::StringList),
        other => Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unknown AttributeType byte {other}"),
        }),
    }
}

#[inline]
fn read_i64_le(key: &str, data: &[u8], offset: usize) -> Result<i64> {
    Ok(read_u64_le(key, data, offset)? as i64)
}

#[inline]
fn read_f64_le(key: &str, data: &[u8], offset: usize) -> Result<f64> {
    Ok(f64::from_bits(read_u64_le(key, data, offset)?))
}

#[inline]
fn read_roaring_bounded(
    key: &str,
    data: &[u8],
    cursor: &mut usize,
    doc_count: u32,
) -> Result<RoaringBitmap> {
    let len = read_u32_le(key, data, *cursor)? as usize;
    *cursor += 4;
    let bytes = read_slice(key, data, *cursor, len)?;
    *cursor += len;
    let bm = RoaringBitmap::deserialize_from(bytes).map_err(|e| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("corrupt RoaringBitmap in attrs block: {e}"),
    })?;
    if let Some(max_slot) = bm.max() {
        if max_slot >= doc_count {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "RoaringBitmap slot {max_slot} out of bounds for cluster doc_count {doc_count}"
                ),
            });
        }
    }
    Ok(bm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaded_attr_summary_cluster_doc_count_dense_and_sparse() {
        let summary = LoadedAttrSummary {
            cluster_count: 3,
            summary_total_len: 64,
            fields: Vec::new(),
            directory: vec![
                AttrClusterDirEntry {
                    cluster_id: 10,
                    doc_count: 42,
                    cluster_block_offset: 64,
                    cluster_block_len: 12,
                },
                AttrClusterDirEntry {
                    cluster_id: 1,
                    doc_count: 17,
                    cluster_block_offset: 76,
                    cluster_block_len: 12,
                },
                AttrClusterDirEntry {
                    cluster_id: 2,
                    doc_count: 99,
                    cluster_block_offset: 88,
                    cluster_block_len: 12,
                },
            ],
            cluster_summaries: Vec::new(),
        };

        assert_eq!(summary.cluster_doc_count(10), Some(42));
        assert_eq!(summary.cluster_doc_count(1), Some(17));
        assert_eq!(summary.cluster_doc_count(2), Some(99));
        assert_eq!(summary.cluster_doc_count(0), None);
        assert_eq!(summary.total_doc_count(), 158);
    }
}
