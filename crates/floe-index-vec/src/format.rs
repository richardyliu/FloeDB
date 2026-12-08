use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use floe_core::codec::crc32c::Crc32cHasher;
use floe_core::codec::framing::{
    append_crc32c_footer, read_f32_vec_le, read_slice, read_u16_le, read_u32_le, read_u64_le,
    read_u8, verify_crc32c_footer, CommonHeader, CENTROIDS_HEADER_LEN, CENTROIDS_V2_DIR_ENTRY_LEN,
    CENTROIDS_V2_HEADER_LEN, FORMAT_VERSION, FORMAT_VERSION_V2, MAGIC_CENTROIDS, MAGIC_POSTINGS,
    POSTINGS_HEADER_LEN,
};
use floe_core::{
    index_file_key, AttrValue, ClusterFilterMask, DistanceMetric, DocId, FloeError, Result,
    ScoredInternalDoc, WalSeq,
};
use roaring::RoaringBitmap;

use crate::simd::{score_fp32_batch_simd, score_vector_simd};

pub const CLUSTER_DIRECTORY_ENTRY_LEN: usize = 40;
pub const CLUSTER_DIRECTORY_ENTRY_V2_LEN: usize = CENTROIDS_V2_DIR_ENTRY_LEN;
pub const CLUSTER_BLOCK_HEADER_LEN: usize = 24;
pub const CLUSTER_ALIGNMENT: usize = 64;

pub const CENTROID_DTYPE_FP32: u8 = 0;
pub const CENTROID_DTYPE_FP16: u8 = 1;

fn u8_to_centroid_dtype(key: &str, value: u8) -> Result<u8> {
    match value {
        CENTROID_DTYPE_FP32 | CENTROID_DTYPE_FP16 => Ok(value),
        other => Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unknown centroid_dtype byte {other}"),
        }),
    }
}

fn centroid_dtype_elem_bytes(dtype: u8) -> usize {
    match dtype {
        CENTROID_DTYPE_FP16 => 2,
        _ => 4,
    }
}

/// Pure-Rust IEEE-754 binary16 conversion with round-to-nearest-even, subnormal, Inf, and NaN support.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_mant = ((mant >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let mut f16_exp = (unbiased + 15) as u32;
        let top = mant >> 13;
        let rem = mant & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (top & 1) == 1);
        let mut rounded_mant = top + u32::from(round_up);
        if rounded_mant >= 0x0400 {
            f16_exp += 1;
            rounded_mant = 0;
            if f16_exp >= 31 {
                return sign | 0x7C00;
            }
        }
        return sign | ((f16_exp as u16) << 10) | (rounded_mant as u16);
    }

    if unbiased < -25 || exp == 0 {
        return sign;
    }

    // Subnormal range: unbiased in [-25, -15], exp in [102, 112].
    let sig = 0x0080_0000 | mant;
    let shift = (126 - exp) as u32; // in [14, 24]
    let top = sig >> shift;
    let rem_mask = (1u32 << shift) - 1;
    let rem = sig & rem_mask;
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && (top & 1) == 1);
    let rounded = top + u32::from(round_up);
    sign | (rounded as u16)
}

/// Pure-Rust IEEE-754 binary16 to binary32 conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let shift = mant.leading_zeros() - 22;
        let exp_f32 = 112 - shift;
        let mant_f32 = ((mant << (shift + 1)) & 0x03FF) << 13;
        return f32::from_bits(sign | (exp_f32 << 23) | mant_f32);
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let exp_f32 = (exp as u32) + 112;
    let mant_f32 = mant << 13;
    f32::from_bits(sign | (exp_f32 << 23) | mant_f32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum StorageLayout {
    Monolithic = 0,
    #[default]
    ClusterSharded = 1,
}

impl StorageLayout {
    pub fn as_str(self) -> &'static str {
        match self {
            StorageLayout::Monolithic => "monolithic",
            StorageLayout::ClusterSharded => "cluster_sharded",
        }
    }
}

fn storage_layout_to_u8(layout: StorageLayout) -> u8 {
    layout as u8
}

fn u8_to_storage_layout(key: &str, value: u8) -> Result<StorageLayout> {
    match value {
        0 => Ok(StorageLayout::Monolithic),
        1 => Ok(StorageLayout::ClusterSharded),
        other => Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unknown storage_layout byte {other}"),
        }),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum QuantType {
    None = 0,
    Rabitq1Bit = 1,
}

fn metric_to_u8(metric: DistanceMetric) -> u8 {
    match metric {
        DistanceMetric::Cosine => 0,
        DistanceMetric::L2 => 1,
        DistanceMetric::DotProduct => 2,
    }
}

fn u8_to_metric(key: &str, value: u8) -> Result<DistanceMetric> {
    match value {
        0 => Ok(DistanceMetric::Cosine),
        1 => Ok(DistanceMetric::L2),
        2 => Ok(DistanceMetric::DotProduct),
        other => Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unknown distance metric byte {other}"),
        }),
    }
}

fn quant_to_u8(quant: QuantType) -> u8 {
    quant as u8
}

fn u8_to_quant(key: &str, value: u8) -> Result<QuantType> {
    match value {
        0 => Ok(QuantType::None),
        1 => Ok(QuantType::Rabitq1Bit),
        other => Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unknown quantization type byte {other}"),
        }),
    }
}

/// Fixed 40-byte (v1) or 56-byte (v2) cluster directory entry in `centroids.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterDirectoryEntry {
    pub cluster_id: u32,
    pub doc_count: u32,
    pub postings_offset: u64,
    pub postings_len: u64,
    pub bq_offset: u64,
    pub bq_len: u32,
    pub attr_offset_idx: u32,
    pub postings_key_off: u32,
    pub postings_key_len: u16,
    pub bq_key_len: u16,
    pub bq_key_off: u32,
}

impl ClusterDirectoryEntry {
    pub fn write_to(&self, buf: &mut Vec<u8>) {
        self.write_to_v1(buf);
    }

    pub fn write_to_v1(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.cluster_id.to_le_bytes());
        buf.extend_from_slice(&self.doc_count.to_le_bytes());
        buf.extend_from_slice(&self.postings_offset.to_le_bytes());
        buf.extend_from_slice(&self.postings_len.to_le_bytes());
        buf.extend_from_slice(&self.bq_offset.to_le_bytes());
        buf.extend_from_slice(&self.bq_len.to_le_bytes());
        buf.extend_from_slice(&self.attr_offset_idx.to_le_bytes());
    }

    pub fn write_to_v2(&self, buf: &mut Vec<u8>) {
        self.write_to_v1(buf);
        buf.extend_from_slice(&self.postings_key_off.to_le_bytes());
        buf.extend_from_slice(&self.postings_key_len.to_le_bytes());
        buf.extend_from_slice(&self.bq_key_len.to_le_bytes());
        buf.extend_from_slice(&self.bq_key_off.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
    }

    pub fn decode(key: &str, data: &[u8], offset: usize) -> Result<Self> {
        let cluster_id = read_u32_le(key, data, offset)?;
        let doc_count = read_u32_le(key, data, offset + 4)?;
        let postings_offset = read_u64_le(key, data, offset + 8)?;
        let postings_len = read_u64_le(key, data, offset + 16)?;
        let bq_offset = read_u64_le(key, data, offset + 24)?;
        let bq_len = read_u32_le(key, data, offset + 32)?;
        let attr_offset_idx = read_u32_le(key, data, offset + 36)?;
        Ok(Self {
            cluster_id,
            doc_count,
            postings_offset,
            postings_len,
            bq_offset,
            bq_len,
            attr_offset_idx,
            postings_key_off: 0,
            postings_key_len: 0,
            bq_key_len: 0,
            bq_key_off: 0,
        })
    }

    pub fn decode_v2(key: &str, data: &[u8], offset: usize) -> Result<Self> {
        let mut entry = Self::decode(key, data, offset)?;
        entry.postings_key_off = read_u32_le(key, data, offset + 40)?;
        entry.postings_key_len = read_u16_le(key, data, offset + 44)?;
        entry.bq_key_len = read_u16_le(key, data, offset + 46)?;
        entry.bq_key_off = read_u32_le(key, data, offset + 48)?;
        let _reserved = read_u32_le(key, data, offset + 52)?;
        Ok(entry)
    }
}

fn resolve_key_table_entry(
    file_key: &str,
    key_table: &[u8],
    key_off: u32,
    key_len: u16,
    index_prefix: &str,
    fallback_file: &str,
) -> Result<String> {
    if key_len == 0 {
        return Ok(index_file_key(index_prefix, fallback_file));
    }
    let slice = read_slice(file_key, key_table, key_off as usize, key_len as usize)?;
    let s = std::str::from_utf8(slice).map_err(|e| FloeError::CorruptData {
        key: file_key.to_string(),
        reason: format!("invalid UTF-8 cluster key in centroids key_table: {e}"),
    })?;
    Ok(s.to_string())
}

/// Decoded `centroids.bin` file (v1 monolithic or v2 monolithic/cluster-sharded).
#[derive(Debug, Clone, PartialEq)]
pub struct CentroidsFile {
    pub format_version: u32,
    pub cluster_count: u32,
    pub vector_dim: u32,
    pub metric: DistanceMetric,
    pub quant_type: QuantType,
    pub storage_layout: StorageLayout,
    pub bq_padded_bits: u32,
    pub bq_rotation_seed: u64,
    pub directory: Vec<ClusterDirectoryEntry>,
    pub centroids: Vec<f32>,
    pub key_table: Vec<u8>,
}

impl CentroidsFile {
    /// Packs optional per-cluster postings and BQ object keys into a contiguous UTF-8 key table,
    /// populating `postings_key_off/len` and `bq_key_off/len` in `entries`.
    pub fn build_key_table(
        entries: &mut [ClusterDirectoryEntry],
        postings_keys: &[Option<String>],
        bq_keys: &[Option<String>],
    ) -> Result<Vec<u8>> {
        if entries.len() != postings_keys.len() || entries.len() != bq_keys.len() {
            return Err(FloeError::InvalidQuery(format!(
                "key table input len mismatch: entries={}, postings_keys={}, bq_keys={}",
                entries.len(),
                postings_keys.len(),
                bq_keys.len()
            )));
        }
        let mut table = Vec::new();
        for ((entry, pst_opt), bq_opt) in entries
            .iter_mut()
            .zip(postings_keys.iter())
            .zip(bq_keys.iter())
        {
            if let Some(ref pk) = pst_opt {
                let bytes = pk.as_bytes();
                let off = u32::try_from(table.len()).map_err(|_| {
                    FloeError::InvalidQuery("centroids key_table exceeds u32".to_string())
                })?;
                let len = u16::try_from(bytes.len()).map_err(|_| {
                    FloeError::InvalidQuery(format!(
                        "cluster postings key exceeds u16 length: {}",
                        bytes.len()
                    ))
                })?;
                table.extend_from_slice(bytes);
                entry.postings_key_off = off;
                entry.postings_key_len = len;
            } else {
                entry.postings_key_off = 0;
                entry.postings_key_len = 0;
            }

            if let Some(ref bk) = bq_opt {
                let bytes = bk.as_bytes();
                let off = u32::try_from(table.len()).map_err(|_| {
                    FloeError::InvalidQuery("centroids key_table exceeds u32".to_string())
                })?;
                let len = u16::try_from(bytes.len()).map_err(|_| {
                    FloeError::InvalidQuery(format!(
                        "cluster BQ key exceeds u16 length: {}",
                        bytes.len()
                    ))
                })?;
                table.extend_from_slice(bytes);
                entry.bq_key_off = off;
                entry.bq_key_len = len;
            } else {
                entry.bq_key_off = 0;
                entry.bq_key_len = 0;
            }
        }
        Ok(table)
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        match self.format_version {
            FORMAT_VERSION => self.encode_v1(),
            FORMAT_VERSION_V2 => self.encode_v2(),
            other => Err(FloeError::InvalidQuery(format!(
                "unsupported centroids format_version {other}"
            ))),
        }
    }

    /// Encodes `self` in legacy v1 monolithic format (`format_version = 1`, 28B header, 40B dir entries).
    pub fn encode_v1(&self) -> Result<Vec<u8>> {
        let cluster_count = self.cluster_count as usize;
        let vector_dim = self.vector_dim as usize;
        if self.directory.len() != cluster_count {
            return Err(FloeError::InvalidQuery(format!(
                "centroids directory len {} does not match cluster_count {cluster_count}",
                self.directory.len()
            )));
        }
        let expected_floats = cluster_count
            .checked_mul(vector_dim)
            .ok_or_else(|| FloeError::InvalidQuery("centroid matrix size overflow".to_string()))?;
        if self.centroids.len() != expected_floats {
            return Err(FloeError::InvalidQuery(format!(
                "centroids float len {} does not match cluster_count * vector_dim ({expected_floats})",
                self.centroids.len()
            )));
        }

        let total_capacity = (CENTROIDS_HEADER_LEN as usize)
            + cluster_count * CLUSTER_DIRECTORY_ENTRY_LEN
            + expected_floats * 4
            + 4;
        let mut buf = Vec::with_capacity(total_capacity);
        CommonHeader::new(MAGIC_CENTROIDS, CENTROIDS_HEADER_LEN).write_to(&mut buf);
        buf.extend_from_slice(&self.cluster_count.to_le_bytes());
        buf.extend_from_slice(&self.vector_dim.to_le_bytes());
        buf.push(metric_to_u8(self.metric));
        buf.push(quant_to_u8(self.quant_type));
        buf.extend_from_slice(&0u16.to_le_bytes()); // reserved

        for entry in &self.directory {
            entry.write_to_v1(&mut buf);
        }
        for &v in &self.centroids {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        append_crc32c_footer(&mut buf);
        Ok(buf)
    }

    /// Encodes `self` in v2 format (`format_version = 2`, 44B header, 56B dir entries, key table).
    /// Emits FP16 (`CENTROID_DTYPE_FP16`) by default; use [`Self::encode_v2_fp32`] for FP32 encoding.
    pub fn encode_v2(&self) -> Result<Vec<u8>> {
        self.encode_v2_fp16()
    }

    /// Encodes `self` in v2 format with FP32 centroids (`centroid_dtype = CENTROID_DTYPE_FP32`).
    pub fn encode_v2_fp32(&self) -> Result<Vec<u8>> {
        self.encode_v2_with_dtype(CENTROID_DTYPE_FP32)
    }

    /// Encodes `self` in v2 format with IEEE-754 binary16 centroids (`centroid_dtype = CENTROID_DTYPE_FP16`).
    pub fn encode_v2_fp16(&self) -> Result<Vec<u8>> {
        self.encode_v2_with_dtype(CENTROID_DTYPE_FP16)
    }

    fn encode_v2_with_dtype(&self, centroid_dtype: u8) -> Result<Vec<u8>> {
        let cluster_count = self.cluster_count as usize;
        let vector_dim = self.vector_dim as usize;
        if self.directory.len() != cluster_count {
            return Err(FloeError::InvalidQuery(format!(
                "centroids directory len {} does not match cluster_count {cluster_count}",
                self.directory.len()
            )));
        }
        let expected_floats = cluster_count
            .checked_mul(vector_dim)
            .ok_or_else(|| FloeError::InvalidQuery("centroid matrix size overflow".to_string()))?;
        if self.centroids.len() != expected_floats {
            return Err(FloeError::InvalidQuery(format!(
                "centroids float len {} does not match cluster_count * vector_dim ({expected_floats})",
                self.centroids.len()
            )));
        }
        let key_table_len = u32::try_from(self.key_table.len()).map_err(|_| {
            FloeError::InvalidQuery("centroids key_table exceeds u32 length".to_string())
        })?;

        for entry in &self.directory {
            if entry.postings_key_len > 0 {
                let slice = read_slice(
                    "centroids.bin",
                    &self.key_table,
                    entry.postings_key_off as usize,
                    entry.postings_key_len as usize,
                )?;
                if std::str::from_utf8(slice).is_err() {
                    return Err(FloeError::InvalidQuery(
                        "non-UTF-8 postings key in centroids key_table".to_string(),
                    ));
                }
            }
            if entry.bq_key_len > 0 {
                let slice = read_slice(
                    "centroids.bin",
                    &self.key_table,
                    entry.bq_key_off as usize,
                    entry.bq_key_len as usize,
                )?;
                if std::str::from_utf8(slice).is_err() {
                    return Err(FloeError::InvalidQuery(
                        "non-UTF-8 BQ key in centroids key_table".to_string(),
                    ));
                }
            }
        }

        let elem_bytes = centroid_dtype_elem_bytes(centroid_dtype);
        let total_capacity = (CENTROIDS_V2_HEADER_LEN as usize)
            + cluster_count * CLUSTER_DIRECTORY_ENTRY_V2_LEN
            + expected_floats * elem_bytes
            + self.key_table.len()
            + 4;
        let mut buf = Vec::with_capacity(total_capacity);
        CommonHeader::new_versioned(MAGIC_CENTROIDS, FORMAT_VERSION_V2, CENTROIDS_V2_HEADER_LEN)
            .write_to(&mut buf);
        buf.extend_from_slice(&self.cluster_count.to_le_bytes());
        buf.extend_from_slice(&self.vector_dim.to_le_bytes());
        buf.push(metric_to_u8(self.metric));
        buf.push(quant_to_u8(self.quant_type));
        buf.push(storage_layout_to_u8(self.storage_layout));
        buf.push(centroid_dtype);
        buf.extend_from_slice(&self.bq_padded_bits.to_le_bytes());
        buf.extend_from_slice(&self.bq_rotation_seed.to_le_bytes());
        buf.extend_from_slice(&key_table_len.to_le_bytes());

        for entry in &self.directory {
            entry.write_to_v2(&mut buf);
        }
        if centroid_dtype == CENTROID_DTYPE_FP16 {
            for &v in &self.centroids {
                buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        } else {
            for &v in &self.centroids {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        buf.extend_from_slice(&self.key_table);

        append_crc32c_footer(&mut buf);
        Ok(buf)
    }

    pub fn decode(key: &str, data: &[u8]) -> Result<Self> {
        let payload = verify_crc32c_footer(key, data)?;
        let hdr = CommonHeader::decode_versioned(
            key,
            payload,
            MAGIC_CENTROIDS,
            &[
                (FORMAT_VERSION, CENTROIDS_HEADER_LEN),
                (FORMAT_VERSION_V2, CENTROIDS_V2_HEADER_LEN),
            ],
        )?;

        let cluster_count = read_u32_le(key, payload, 16)?;
        let vector_dim = read_u32_le(key, payload, 20)?;
        let metric = u8_to_metric(key, read_u8(key, payload, 24)?)?;
        let quant_type = u8_to_quant(key, read_u8(key, payload, 25)?)?;

        let (
            header_len,
            dir_entry_len,
            storage_layout,
            centroid_dtype,
            bq_padded_bits,
            bq_rotation_seed,
            key_table_len,
        ) = if hdr.format_version == FORMAT_VERSION {
            let _reserved = read_u16_le(key, payload, 26)?;
            (
                CENTROIDS_HEADER_LEN as usize,
                CLUSTER_DIRECTORY_ENTRY_LEN,
                StorageLayout::Monolithic,
                CENTROID_DTYPE_FP32,
                0u32,
                0u64,
                0usize,
            )
        } else {
            let layout = u8_to_storage_layout(key, read_u8(key, payload, 26)?)?;
            let dtype = u8_to_centroid_dtype(key, read_u8(key, payload, 27)?)?;
            let padded_bits = read_u32_le(key, payload, 28)?;
            let rotation_seed = read_u64_le(key, payload, 32)?;
            let kt_len = read_u32_le(key, payload, 40)? as usize;
            (
                CENTROIDS_V2_HEADER_LEN as usize,
                CLUSTER_DIRECTORY_ENTRY_V2_LEN,
                layout,
                dtype,
                padded_bits,
                rotation_seed,
                kt_len,
            )
        };

        let cc = cluster_count as usize;
        let dim = vector_dim as usize;
        let dir_bytes = cc
            .checked_mul(dir_entry_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "centroids directory size overflow".to_string(),
            })?;
        let centroid_floats = cc.checked_mul(dim).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "centroids matrix float count overflow".to_string(),
        })?;
        let elem_bytes = centroid_dtype_elem_bytes(centroid_dtype);
        let centroid_bytes =
            centroid_floats
                .checked_mul(elem_bytes)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "centroids matrix byte size overflow".to_string(),
                })?;
        let expected_len = header_len
            .checked_add(dir_bytes)
            .and_then(|v| v.checked_add(centroid_bytes))
            .and_then(|v| v.checked_add(key_table_len))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "centroids file expected length overflow".to_string(),
            })?;

        if payload.len() != expected_len {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "centroids payload length mismatch: expected {expected_len}, got {}",
                    payload.len()
                ),
            });
        }

        let mut directory = Vec::with_capacity(cc.min(65_536));
        let mut cursor = header_len;
        for _ in 0..cc {
            let entry = if hdr.format_version == FORMAT_VERSION {
                ClusterDirectoryEntry::decode(key, payload, cursor)?
            } else {
                ClusterDirectoryEntry::decode_v2(key, payload, cursor)?
            };
            directory.push(entry);
            cursor += dir_entry_len;
        }

        let centroids = if centroid_dtype == CENTROID_DTYPE_FP16 {
            read_f16_vec_le(key, payload, cursor, centroid_floats)?
        } else {
            read_f32_vec_le(key, payload, cursor, centroid_floats)?
        };
        cursor += centroid_bytes;
        let key_table = payload[cursor..expected_len].to_vec();

        if hdr.format_version == FORMAT_VERSION_V2 && !key_table.is_empty() {
            for entry in &directory {
                if entry.postings_key_len > 0 {
                    let slice = read_slice(
                        key,
                        &key_table,
                        entry.postings_key_off as usize,
                        entry.postings_key_len as usize,
                    )?;
                    if std::str::from_utf8(slice).is_err() {
                        return Err(FloeError::CorruptData {
                            key: key.to_string(),
                            reason: "invalid UTF-8 postings key in centroids key_table".to_string(),
                        });
                    }
                }
                if entry.bq_key_len > 0 {
                    let slice = read_slice(
                        key,
                        &key_table,
                        entry.bq_key_off as usize,
                        entry.bq_key_len as usize,
                    )?;
                    if std::str::from_utf8(slice).is_err() {
                        return Err(FloeError::CorruptData {
                            key: key.to_string(),
                            reason: "invalid UTF-8 BQ key in centroids key_table".to_string(),
                        });
                    }
                }
            }
        }

        Ok(Self {
            format_version: hdr.format_version,
            cluster_count,
            vector_dim,
            metric,
            quant_type,
            storage_layout,
            bq_padded_bits,
            bq_rotation_seed,
            directory,
            centroids,
            key_table,
        })
    }

    #[inline]
    pub fn centroid(&self, cluster_idx: usize) -> Option<&[f32]> {
        let dim = self.vector_dim as usize;
        let start = cluster_idx.checked_mul(dim)?;
        let end = start.checked_add(dim)?;
        self.centroids.get(start..end)
    }

    pub fn postings_key(
        &self,
        entry: &ClusterDirectoryEntry,
        index_prefix: &str,
    ) -> Result<String> {
        resolve_key_table_entry(
            "centroids.bin",
            &self.key_table,
            entry.postings_key_off,
            entry.postings_key_len,
            index_prefix,
            "postings.bin",
        )
    }

    pub fn bq_key(&self, entry: &ClusterDirectoryEntry, index_prefix: &str) -> Result<String> {
        resolve_key_table_entry(
            "centroids.bin",
            &self.key_table,
            entry.bq_key_off,
            entry.bq_key_len,
            index_prefix,
            "bq_codes.bin",
        )
    }
}

/// Zero-copy verified view over `centroids.bin` bytes (v1 or v2) for hot-path Wave-1 centroid
/// scoring without allocating/copying the cluster directory or centroid matrix.
#[derive(Debug)]
pub struct CentroidsSlice<'a> {
    key: &'a str,
    pub format_version: u32,
    pub cluster_count: u32,
    pub vector_dim: u32,
    pub metric: DistanceMetric,
    pub quant_type: QuantType,
    pub storage_layout: StorageLayout,
    pub centroid_dtype: u8,
    pub bq_padded_bits: u32,
    pub bq_rotation_seed: u64,
    dir_entry_len: usize,
    dir_bytes: &'a [u8],
    centroids_bytes: &'a [u8],
    key_table: &'a [u8],
}

/// Cluster selected by Wave-1 centroid search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectedCluster {
    pub cluster_idx: usize,
    pub entry: ClusterDirectoryEntry,
    pub score: f32,
}

impl<'a> CentroidsSlice<'a> {
    pub fn is_fp16(&self) -> bool {
        self.centroid_dtype == CENTROID_DTYPE_FP16
    }

    pub fn decode(key: &'a str, data: &'a [u8]) -> Result<Self> {
        let payload = verify_crc32c_footer(key, data)?;
        let hdr = CommonHeader::decode_versioned(
            key,
            payload,
            MAGIC_CENTROIDS,
            &[
                (FORMAT_VERSION, CENTROIDS_HEADER_LEN),
                (FORMAT_VERSION_V2, CENTROIDS_V2_HEADER_LEN),
            ],
        )?;

        let cluster_count = read_u32_le(key, payload, 16)?;
        let vector_dim = read_u32_le(key, payload, 20)?;
        let metric = u8_to_metric(key, read_u8(key, payload, 24)?)?;
        let quant_type = u8_to_quant(key, read_u8(key, payload, 25)?)?;

        let (
            header_len,
            dir_entry_len,
            storage_layout,
            centroid_dtype,
            bq_padded_bits,
            bq_rotation_seed,
            key_table_len,
        ) = if hdr.format_version == FORMAT_VERSION {
            let _reserved = read_u16_le(key, payload, 26)?;
            (
                CENTROIDS_HEADER_LEN as usize,
                CLUSTER_DIRECTORY_ENTRY_LEN,
                StorageLayout::Monolithic,
                CENTROID_DTYPE_FP32,
                0u32,
                0u64,
                0usize,
            )
        } else {
            let layout = u8_to_storage_layout(key, read_u8(key, payload, 26)?)?;
            let dtype = u8_to_centroid_dtype(key, read_u8(key, payload, 27)?)?;
            let padded_bits = read_u32_le(key, payload, 28)?;
            let rotation_seed = read_u64_le(key, payload, 32)?;
            let kt_len = read_u32_le(key, payload, 40)? as usize;
            (
                CENTROIDS_V2_HEADER_LEN as usize,
                CLUSTER_DIRECTORY_ENTRY_V2_LEN,
                layout,
                dtype,
                padded_bits,
                rotation_seed,
                kt_len,
            )
        };

        let cc = cluster_count as usize;
        let dim = vector_dim as usize;
        let dir_bytes_len =
            cc.checked_mul(dir_entry_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "centroids directory size overflow".to_string(),
                })?;
        let elem_bytes = centroid_dtype_elem_bytes(centroid_dtype);
        let centroid_bytes = cc
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "centroids matrix byte size overflow".to_string(),
            })?;
        let expected_len = header_len
            .checked_add(dir_bytes_len)
            .and_then(|v| v.checked_add(centroid_bytes))
            .and_then(|v| v.checked_add(key_table_len))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "centroids file expected length overflow".to_string(),
            })?;

        if payload.len() != expected_len {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "centroids payload length mismatch: expected {expected_len}, got {}",
                    payload.len()
                ),
            });
        }

        let dir_start = header_len;
        let cen_start = dir_start + dir_bytes_len;
        let key_table_start = cen_start + centroid_bytes;

        Ok(Self {
            key,
            format_version: hdr.format_version,
            cluster_count,
            vector_dim,
            metric,
            quant_type,
            storage_layout,
            centroid_dtype,
            bq_padded_bits,
            bq_rotation_seed,
            dir_entry_len,
            dir_bytes: &payload[dir_start..cen_start],
            centroids_bytes: &payload[cen_start..key_table_start],
            key_table: &payload[key_table_start..expected_len],
        })
    }

    pub fn entry(&self, cluster_idx: usize) -> Result<ClusterDirectoryEntry> {
        if cluster_idx >= self.cluster_count as usize {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!(
                    "cluster_idx {cluster_idx} out of bounds ({})",
                    self.cluster_count
                ),
            });
        }
        let off = cluster_idx * self.dir_entry_len;
        if self.format_version == FORMAT_VERSION {
            ClusterDirectoryEntry::decode(self.key, self.dir_bytes, off)
        } else {
            ClusterDirectoryEntry::decode_v2(self.key, self.dir_bytes, off)
        }
    }

    pub fn postings_key(
        &self,
        entry: &ClusterDirectoryEntry,
        index_prefix: &str,
    ) -> Result<String> {
        resolve_key_table_entry(
            self.key,
            self.key_table,
            entry.postings_key_off,
            entry.postings_key_len,
            index_prefix,
            "postings.bin",
        )
    }

    pub fn bq_key(&self, entry: &ClusterDirectoryEntry, index_prefix: &str) -> Result<String> {
        resolve_key_table_entry(
            self.key,
            self.key_table,
            entry.bq_key_off,
            entry.bq_key_len,
            index_prefix,
            "bq_codes.bin",
        )
    }

    pub fn centroid_vec(&self, cluster_idx: usize) -> Result<Vec<f32>> {
        if cluster_idx >= self.cluster_count as usize {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!(
                    "cluster_idx {cluster_idx} out of bounds ({})",
                    self.cluster_count
                ),
            });
        }
        let dim = self.vector_dim as usize;
        if self.centroid_dtype == CENTROID_DTYPE_FP16 {
            read_f16_vec_le(self.key, self.centroids_bytes, cluster_idx * dim * 2, dim)
        } else {
            read_f32_vec_le(self.key, self.centroids_bytes, cluster_idx * dim * 4, dim)
        }
    }

    /// Selects up to `n_probe` non-empty clusters (filtered by `allowed_clusters`) sorted by
    /// descending similarity to `query` without copying the full centroid matrix.
    pub fn select_top_clusters(
        &self,
        query: &[f32],
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<ClusterDirectoryEntry>> {
        let selected = self.select_top_clusters_with_scores(query, n_probe, allowed_clusters)?;
        Ok(selected.into_iter().map(|s| s.entry).collect())
    }

    /// Selects up to `n_probe` non-empty clusters with their centroid index and similarity score.
    pub fn select_top_clusters_with_scores(
        &self,
        query: &[f32],
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<SelectedCluster>> {
        let dim = self.vector_dim as usize;
        if query.len() != dim {
            return Err(FloeError::InvalidQuery(format!(
                "query vector_dim {} does not match index vector_dim {dim}",
                query.len()
            )));
        }
        let cc = self.cluster_count as usize;
        if cc == 0 || n_probe == 0 {
            return Ok(Vec::new());
        }

        let is_fp16 = self.centroid_dtype == CENTROID_DTYPE_FP16;

        let aligned_centroids: Option<&[f32]> = if !is_fp16 && cfg!(target_endian = "little") {
            // SAFETY: `align_to` validates pointer alignment at runtime.
            let (prefix, aligned, suffix) = unsafe { self.centroids_bytes.align_to::<f32>() };
            if prefix.is_empty() && suffix.is_empty() {
                Some(aligned)
            } else {
                None
            }
        } else {
            None
        };

        let mut scratch = if aligned_centroids.is_none() {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };

        let mut batch_scores = Vec::new();
        if allowed_clusters.is_none() {
            if is_fp16 {
                let decoded = read_f16_vec_le(self.key, self.centroids_bytes, 0, cc * dim)?;
                batch_scores.resize(cc, 0.0f32);
                score_fp32_batch_simd(self.metric, query, &decoded, dim, &mut batch_scores);
            } else if let Some(floats) = aligned_centroids {
                batch_scores.resize(cc, 0.0f32);
                score_fp32_batch_simd(self.metric, query, floats, dim, &mut batch_scores);
            }
        }

        let mut heap: BinaryHeap<MinScoreEntry> = BinaryHeap::with_capacity(n_probe + 1);

        for idx in 0..cc {
            let dir_off = idx * self.dir_entry_len;
            let cluster_id = read_u32_le(self.key, self.dir_bytes, dir_off)?;
            let doc_count = read_u32_le(self.key, self.dir_bytes, dir_off + 4)?;
            let postings_len = read_u64_le(self.key, self.dir_bytes, dir_off + 16)?;
            if doc_count == 0 || postings_len == 0 {
                continue;
            }
            if let Some(mask) = allowed_clusters {
                if !mask.allowed_clusters.contains(cluster_id) {
                    continue;
                }
            }

            let score = if !batch_scores.is_empty() {
                batch_scores[idx]
            } else if is_fp16 {
                copy_unaligned_f16(
                    &self.centroids_bytes[idx * dim * 2..(idx + 1) * dim * 2],
                    &mut scratch,
                );
                score_vector_simd(self.metric, query, &scratch)
            } else {
                match aligned_centroids {
                    Some(floats) => {
                        score_vector_simd(self.metric, query, &floats[idx * dim..(idx + 1) * dim])
                    }
                    None => {
                        copy_unaligned_f32(
                            &self.centroids_bytes[idx * dim * 4..(idx + 1) * dim * 4],
                            &mut scratch,
                        );
                        score_vector_simd(self.metric, query, &scratch)
                    }
                }
            };

            let entry = MinScoreEntry {
                slot: idx,
                key_tie: cluster_id,
                score,
            };
            if heap.len() < n_probe {
                heap.push(entry);
            } else if let Some(min_top) = heap.peek() {
                if entry.better_than(min_top) {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }

        let mut chosen: Vec<MinScoreEntry> = heap.into_iter().collect();
        chosen.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.key_tie.cmp(&b.key_tie))
        });

        let mut out = Vec::with_capacity(chosen.len());
        for item in chosen {
            out.push(SelectedCluster {
                cluster_idx: item.slot,
                entry: self.entry(item.slot)?,
                score: item.score,
            });
        }
        Ok(out)
    }
}

/// Owned representation of one SoA cluster block in `postings.bin`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterBlock {
    pub cluster_id: u32,
    pub vector_dim: u32,
    pub flags: u32,
    pub internal_ids: Vec<u32>,
    pub wal_seqs: Vec<WalSeq>,
    /// Row-major `doc_count * vector_dim` floats.
    pub vectors: Vec<f32>,
    pub doc_ids: Vec<DocId>,
    pub attributes: Vec<BTreeMap<String, AttrValue>>,
}

impl ClusterBlock {
    pub fn doc_count(&self) -> usize {
        self.internal_ids.len()
    }

    pub fn encode_block(&self) -> Result<Vec<u8>> {
        let doc_count = self.internal_ids.len();
        let dim = self.vector_dim as usize;
        if self.wal_seqs.len() != doc_count
            || self.doc_ids.len() != doc_count
            || self.attributes.len() != doc_count
        {
            return Err(FloeError::InvalidQuery(
                "ClusterBlock SoA array lengths do not match".to_string(),
            ));
        }
        let expected_vec_len = doc_count.checked_mul(dim).ok_or_else(|| {
            FloeError::InvalidQuery("ClusterBlock vector len overflow".to_string())
        })?;
        if self.vectors.len() != expected_vec_len {
            return Err(FloeError::InvalidQuery(format!(
                "ClusterBlock vectors len {} != {expected_vec_len}",
                self.vectors.len()
            )));
        }

        let doc_count_u32 = u32::try_from(doc_count).map_err(|_| {
            FloeError::InvalidQuery(format!("ClusterBlock doc_count overflow: {doc_count}"))
        })?;

        let mut doc_id_offsets = Vec::with_capacity(doc_count + 1);
        let mut doc_id_blob = Vec::new();
        doc_id_offsets.push(0u32);
        for id in &self.doc_ids {
            doc_id_blob.extend_from_slice(id.as_bytes());
            let off = u32::try_from(doc_id_blob.len())
                .map_err(|_| FloeError::InvalidQuery("doc_id_blob exceeds u32 size".to_string()))?;
            doc_id_offsets.push(off);
        }

        let mut payload_offsets = Vec::with_capacity(doc_count + 1);
        let mut payload_blob = Vec::new();
        payload_offsets.push(0u32);
        for attrs in &self.attributes {
            let json = serde_json::to_vec(attrs).map_err(|e| {
                FloeError::Storage(format!("failed to serialize attributes JSON: {e}"))
            })?;
            payload_blob.extend_from_slice(&json);
            let off = u32::try_from(payload_blob.len()).map_err(|_| {
                FloeError::InvalidQuery("payload_blob exceeds u32 size".to_string())
            })?;
            payload_offsets.push(off);
        }

        let pre_pad_len = CLUSTER_BLOCK_HEADER_LEN + doc_count * 12;
        let pad = (CLUSTER_ALIGNMENT - (pre_pad_len % CLUSTER_ALIGNMENT)) % CLUSTER_ALIGNMENT;

        let total_len = pre_pad_len
            + pad
            + expected_vec_len * 4
            + (doc_count + 1) * 4
            + doc_id_blob.len()
            + (doc_count + 1) * 4
            + payload_blob.len();

        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(&self.cluster_id.to_le_bytes());
        buf.extend_from_slice(&doc_count_u32.to_le_bytes());
        buf.extend_from_slice(&self.vector_dim.to_le_bytes());
        buf.extend_from_slice(&self.flags.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // placeholder for block_crc
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved

        for &id in &self.internal_ids {
            buf.extend_from_slice(&id.to_le_bytes());
        }
        for &seq in &self.wal_seqs {
            buf.extend_from_slice(&seq.to_le_bytes());
        }
        buf.resize(buf.len() + pad, 0u8);
        for &v in &self.vectors {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &off in &doc_id_offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        buf.extend_from_slice(&doc_id_blob);
        for &off in &payload_offsets {
            buf.extend_from_slice(&off.to_le_bytes());
        }
        buf.extend_from_slice(&payload_blob);

        // Compute block_crc with bytes [16..20] zeroed (already zero in placeholder).
        let mut hasher = Crc32cHasher::new();
        hasher.update(&buf);
        let block_crc = hasher.finalize();
        buf[16..20].copy_from_slice(&block_crc.to_le_bytes());

        Ok(buf)
    }

    pub fn decode(
        key: &str,
        block: &[u8],
        expected_cluster_id: Option<u32>,
        expected_vector_dim: Option<u32>,
    ) -> Result<Self> {
        let view = ClusterBlockSlice::decode(key, block, expected_cluster_id, expected_vector_dim)?;
        let doc_count = view.doc_count();
        let dim = view.vector_dim();

        let internal_ids = read_u32_vec_le(key, block, view.internal_ids_off, doc_count)?;
        let wal_seqs = read_u64_vec_le(key, block, view.wal_seqs_off, doc_count)?;
        let vectors = read_f32_vec_le(key, block, view.vectors_off, doc_count * dim)?;

        let mut doc_ids = Vec::with_capacity(doc_count.min(65_536));
        let mut attributes = Vec::with_capacity(doc_count.min(65_536));
        for slot in 0..doc_count {
            doc_ids.push(view.doc_id(slot)?);
            attributes.push(view.attributes(slot)?);
        }

        Ok(Self {
            cluster_id: view.cluster_id,
            vector_dim: view.vector_dim,
            flags: view.flags,
            internal_ids,
            wal_seqs,
            vectors,
            doc_ids,
            attributes,
        })
    }
}

/// Zero-copy, alignment-safe verified view over a single `postings.bin` cluster block.
#[derive(Debug)]
pub struct ClusterBlockSlice<'a> {
    key: &'a str,
    block: &'a [u8],
    pub cluster_id: u32,
    pub doc_count: u32,
    pub vector_dim: u32,
    pub flags: u32,
    internal_ids_off: usize,
    wal_seqs_off: usize,
    vectors_off: usize,
    doc_id_offsets_off: usize,
    doc_id_blob_off: usize,
    doc_id_blob_len: usize,
    payload_offsets_off: usize,
    payload_blob_off: usize,
    payload_blob_len: usize,
}

impl<'a> ClusterBlockSlice<'a> {
    pub fn decode(
        key: &'a str,
        block: &'a [u8],
        expected_cluster_id: Option<u32>,
        expected_vector_dim: Option<u32>,
    ) -> Result<Self> {
        if block.len() < CLUSTER_BLOCK_HEADER_LEN {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated cluster block header: expected >= {CLUSTER_BLOCK_HEADER_LEN} bytes, got {}",
                    block.len()
                ),
            });
        }

        let cluster_id = read_u32_le(key, block, 0)?;
        let doc_count = read_u32_le(key, block, 4)?;
        let vector_dim = read_u32_le(key, block, 8)?;
        let flags = read_u32_le(key, block, 12)?;
        let expected_crc = read_u32_le(key, block, 16)?;
        let _reserved = read_u32_le(key, block, 20)?;

        let mut hasher = Crc32cHasher::new();
        hasher.update(&block[..16]);
        hasher.update(&[0u8; 4]);
        hasher.update(&block[20..]);
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "cluster {cluster_id} block_crc mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
                ),
            });
        }

        if let Some(exp_cid) = expected_cluster_id {
            if cluster_id != exp_cid {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!("cluster_id mismatch: expected {exp_cid}, got {cluster_id}"),
                });
            }
        }
        if let Some(exp_dim) = expected_vector_dim {
            if vector_dim != exp_dim {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!(
                        "cluster {cluster_id} vector_dim mismatch: expected {exp_dim}, got {vector_dim}"
                    ),
                });
            }
        }

        let dc = doc_count as usize;
        let dim = vector_dim as usize;
        let internal_ids_off = CLUSTER_BLOCK_HEADER_LEN;
        let internal_ids_len = dc.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "internal_ids size overflow".to_string(),
        })?;
        let wal_seqs_off = internal_ids_off
            .checked_add(internal_ids_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "wal_seqs offset overflow".to_string(),
            })?;
        let wal_seqs_len = dc.checked_mul(8).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "wal_seqs size overflow".to_string(),
        })?;
        let pre_pad_end =
            wal_seqs_off
                .checked_add(wal_seqs_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "pre_pad_end overflow".to_string(),
                })?;
        let pad = (CLUSTER_ALIGNMENT - (pre_pad_end % CLUSTER_ALIGNMENT)) % CLUSTER_ALIGNMENT;
        let vectors_off = pre_pad_end
            .checked_add(pad)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "vectors offset overflow".to_string(),
            })?;
        let vectors_len = dc
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "vectors byte length overflow".to_string(),
            })?;
        let doc_id_offsets_off =
            vectors_off
                .checked_add(vectors_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "doc_id_offsets offset overflow".to_string(),
                })?;
        let offsets_entries = dc.checked_add(1).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "offsets entry count overflow".to_string(),
        })?;
        let offsets_bytes =
            offsets_entries
                .checked_mul(4)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "offsets byte length overflow".to_string(),
                })?;

        let doc_id_blob_off = doc_id_offsets_off
            .checked_add(offsets_bytes)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_id_blob offset overflow".to_string(),
            })?;
        if block.len() < doc_id_blob_off {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated cluster {cluster_id} block before doc_id_blob: len {}",
                    block.len()
                ),
            });
        }
        let doc_id_blob_len =
            validate_offset_endpoints(key, block, doc_id_offsets_off, offsets_entries, "doc_id")?;

        let payload_offsets_off =
            doc_id_blob_off
                .checked_add(doc_id_blob_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "payload_offsets offset overflow".to_string(),
                })?;
        let payload_blob_off = payload_offsets_off
            .checked_add(offsets_bytes)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "payload_blob offset overflow".to_string(),
            })?;
        if block.len() < payload_blob_off {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated cluster {cluster_id} block before payload_blob: len {}",
                    block.len()
                ),
            });
        }
        let payload_blob_len =
            validate_offset_endpoints(key, block, payload_offsets_off, offsets_entries, "payload")?;

        let expected_end = payload_blob_off
            .checked_add(payload_blob_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "cluster block end overflow".to_string(),
            })?;
        if block.len() != expected_end {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "cluster {cluster_id} block length mismatch: expected {expected_end}, got {}",
                    block.len()
                ),
            });
        }

        Ok(Self {
            key,
            block,
            cluster_id,
            doc_count,
            vector_dim,
            flags,
            internal_ids_off,
            wal_seqs_off,
            vectors_off,
            doc_id_offsets_off,
            doc_id_blob_off,
            doc_id_blob_len,
            payload_offsets_off,
            payload_blob_off,
            payload_blob_len,
        })
    }

    pub fn doc_count(&self) -> usize {
        self.doc_count as usize
    }

    pub fn vector_dim(&self) -> usize {
        self.vector_dim as usize
    }

    pub fn internal_id(&self, slot: usize) -> Result<u32> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        read_u32_le(self.key, self.block, self.internal_ids_off + slot * 4)
    }

    pub fn wal_seq(&self, slot: usize) -> Result<WalSeq> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        read_u64_le(self.key, self.block, self.wal_seqs_off + slot * 8)
    }

    pub fn doc_id(&self, slot: usize) -> Result<DocId> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        let start = read_u32_le(self.key, self.block, self.doc_id_offsets_off + slot * 4)? as usize;
        let end = read_u32_le(
            self.key,
            self.block,
            self.doc_id_offsets_off + (slot + 1) * 4,
        )? as usize;
        if start > end || end > self.doc_id_blob_len {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!(
                    "invalid doc_id offset range [{start}..{end}) for blob len {}",
                    self.doc_id_blob_len
                ),
            });
        }
        let slice = read_slice(
            self.key,
            self.block,
            self.doc_id_blob_off + start,
            end - start,
        )?;
        let s = std::str::from_utf8(slice).map_err(|e| FloeError::CorruptData {
            key: self.key.to_string(),
            reason: format!("invalid UTF-8 doc_id at slot {slot}: {e}"),
        })?;
        Ok(s.to_string())
    }

    pub fn attributes(&self, slot: usize) -> Result<BTreeMap<String, AttrValue>> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        let start =
            read_u32_le(self.key, self.block, self.payload_offsets_off + slot * 4)? as usize;
        let end = read_u32_le(
            self.key,
            self.block,
            self.payload_offsets_off + (slot + 1) * 4,
        )? as usize;
        if start > end || end > self.payload_blob_len {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!(
                    "invalid payload offset range [{start}..{end}) for blob len {}",
                    self.payload_blob_len
                ),
            });
        }
        let slice = read_slice(
            self.key,
            self.block,
            self.payload_blob_off + start,
            end - start,
        )?;
        serde_json::from_slice(slice).map_err(|e| FloeError::CorruptData {
            key: self.key.to_string(),
            reason: format!("invalid attributes JSON at slot {slot}: {e}"),
        })
    }

    pub fn vector(&self, slot: usize) -> Result<Vec<f32>> {
        if slot >= self.doc_count() {
            return Err(FloeError::CorruptData {
                key: self.key.to_string(),
                reason: format!("slot {slot} out of bounds ({})", self.doc_count),
            });
        }
        let dim = self.vector_dim();
        read_f32_vec_le(self.key, self.block, self.vectors_off + slot * dim * 4, dim)
    }

    /// Scores all (or `allowed_slots`-filtered) vectors in this cluster block using an
    /// alignment-safe zero-copy fast path (`align_to::<f32>()`) with unaligned `from_le_bytes`
    /// fallback (Invariant 9), returning up to `top_k` `(slot, score)` pairs sorted descending.
    pub fn score_top_k(
        &self,
        metric: DistanceMetric,
        query: &[f32],
        allowed_slots: Option<&RoaringBitmap>,
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        let dc = self.doc_count();
        let dim = self.vector_dim();
        if dc == 0 || top_k == 0 || allowed_slots.is_some_and(|m| m.is_empty()) {
            return Ok(Vec::new());
        }
        if query.len() != dim {
            return Err(FloeError::InvalidQuery(format!(
                "query vector_dim {} != cluster vector_dim {dim}",
                query.len()
            )));
        }

        let vec_bytes = read_slice(self.key, self.block, self.vectors_off, dc * dim * 4)?;
        let aligned_slice: Option<&[f32]> = if cfg!(target_endian = "little") {
            // SAFETY: `align_to` inspects pointer alignment at runtime and returns empty prefix/suffix
            // only when `vec_bytes` is properly 4-byte aligned and its length is a multiple of 4.
            let (prefix, aligned, suffix) = unsafe { vec_bytes.align_to::<f32>() };
            if prefix.is_empty() && suffix.is_empty() {
                Some(aligned)
            } else {
                None
            }
        } else {
            None
        };

        let mut scratch = if aligned_slice.is_none() {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };

        let mut heap: BinaryHeap<MinScoreEntry> = BinaryHeap::with_capacity(top_k + 1);

        let mut push_score = |slot: usize, score: f32| {
            let entry = MinScoreEntry {
                slot,
                key_tie: slot as u32,
                score,
            };
            if heap.len() < top_k {
                heap.push(entry);
            } else if let Some(min_top) = heap.peek() {
                if entry.better_than(min_top) {
                    heap.pop();
                    heap.push(entry);
                }
            }
        };

        if let Some(mask) = allowed_slots {
            for slot_u32 in mask.iter() {
                let slot = slot_u32 as usize;
                if slot >= dc {
                    continue;
                }
                let score = match aligned_slice {
                    Some(floats) => {
                        let v = &floats[slot * dim..(slot + 1) * dim];
                        score_vector_simd(metric, query, v)
                    }
                    None => {
                        copy_unaligned_f32(
                            &vec_bytes[slot * dim * 4..(slot + 1) * dim * 4],
                            &mut scratch,
                        );
                        score_vector_simd(metric, query, &scratch)
                    }
                };
                push_score(slot, score);
            }
        } else {
            match aligned_slice {
                Some(floats) => {
                    let mut batch_scores = vec![0.0f32; dc];
                    score_fp32_batch_simd(metric, query, floats, dim, &mut batch_scores);
                    for (slot, &score) in batch_scores.iter().enumerate() {
                        push_score(slot, score);
                    }
                }
                None => {
                    for slot in 0..dc {
                        copy_unaligned_f32(
                            &vec_bytes[slot * dim * 4..(slot + 1) * dim * 4],
                            &mut scratch,
                        );
                        let score = score_vector_simd(metric, query, &scratch);
                        push_score(slot, score);
                    }
                }
            }
        }

        let mut out: Vec<(usize, f32)> = heap.into_iter().map(|e| (e.slot, e.score)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(out)
    }

    /// Scores ONLY the specified `slots` in this cluster block via SIMD FP32 kernels (Stage 2 rerank).
    pub fn score_selected_slots(
        &self,
        metric: DistanceMetric,
        query: &[f32],
        slots: &[usize],
    ) -> Result<Vec<(usize, f32)>> {
        let dc = self.doc_count();
        let dim = self.vector_dim();
        if slots.is_empty() || dc == 0 {
            return Ok(Vec::new());
        }
        if query.len() != dim {
            return Err(FloeError::InvalidQuery(format!(
                "query vector_dim {} != cluster vector_dim {dim}",
                query.len()
            )));
        }

        let vec_bytes = read_slice(self.key, self.block, self.vectors_off, dc * dim * 4)?;
        let aligned_slice: Option<&[f32]> = if cfg!(target_endian = "little") {
            let (prefix, aligned, suffix) = unsafe { vec_bytes.align_to::<f32>() };
            if prefix.is_empty() && suffix.is_empty() {
                Some(aligned)
            } else {
                None
            }
        } else {
            None
        };

        let mut scratch = if aligned_slice.is_none() {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };

        let mut out = Vec::with_capacity(slots.len());
        for &slot in slots {
            if slot >= dc {
                return Err(FloeError::CorruptData {
                    key: self.key.to_string(),
                    reason: format!("candidate slot {slot} out of bounds ({dc})"),
                });
            }
            let score = match aligned_slice {
                Some(floats) => {
                    score_vector_simd(metric, query, &floats[slot * dim..(slot + 1) * dim])
                }
                None => {
                    copy_unaligned_f32(
                        &vec_bytes[slot * dim * 4..(slot + 1) * dim * 4],
                        &mut scratch,
                    );
                    score_vector_simd(metric, query, &scratch)
                }
            };
            out.push((slot, score));
        }
        Ok(out)
    }

    pub fn extract_scored_doc(&self, slot: usize, score: f32) -> Result<ScoredInternalDoc> {
        self.extract_scored_doc_with_options(slot, score, true, true)
    }

    pub fn extract_scored_doc_with_options(
        &self,
        slot: usize,
        score: f32,
        include_attributes: bool,
        include_vector: bool,
    ) -> Result<ScoredInternalDoc> {
        Ok(ScoredInternalDoc {
            doc_id: self.doc_id(slot)?,
            internal_id: self.internal_id(slot)?,
            wal_seq: self.wal_seq(slot)?,
            score,
            attributes: if include_attributes {
                Some(self.attributes(slot)?)
            } else {
                None
            },
            vector: if include_vector {
                Some(self.vector(slot)?)
            } else {
                None
            },
        })
    }
}

/// Byte range `(offset, len)` of one cluster block inside `postings.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterByteRange {
    pub offset: u64,
    pub len: u64,
}

/// Encoded `postings.bin` buffer along with per-cluster byte ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPostings {
    pub bytes: Vec<u8>,
    pub ranges: Vec<ClusterByteRange>,
}

/// Encoder & decoder for full `postings.bin` files.
pub struct PostingsFile;

impl PostingsFile {
    /// Encodes `blocks` into `postings.bin` bytes (with 64-byte-aligned cluster offsets and
    /// trailing file CRC32C footer) and returns `EncodedPostings`.
    pub fn encode_blocks(blocks: &[ClusterBlock]) -> Result<EncodedPostings> {
        let mut buf = Vec::with_capacity(POSTINGS_HEADER_LEN as usize + blocks.len() * 128);
        CommonHeader::new(MAGIC_POSTINGS, POSTINGS_HEADER_LEN).write_to(&mut buf);

        let mut ranges = Vec::with_capacity(blocks.len());
        for block in blocks {
            let pad = (CLUSTER_ALIGNMENT - (buf.len() % CLUSTER_ALIGNMENT)) % CLUSTER_ALIGNMENT;
            buf.resize(buf.len() + pad, 0u8);

            let offset = buf.len() as u64;
            let encoded = block.encode_block()?;
            let len = encoded.len() as u64;
            buf.extend_from_slice(&encoded);
            ranges.push(ClusterByteRange { offset, len });
        }

        append_crc32c_footer(&mut buf);
        Ok(EncodedPostings { bytes: buf, ranges })
    }

    /// Encodes a single `ClusterBlock` into a v2 immutable sharded `<cluster_ulid>.pst` file:
    /// `[CommonHeader v2 (16B)][ClusterBlock][CRC32C Footer (4B)]`, returning `(bytes, 16..16+block_len)`.
    pub fn encode_single_cluster_v2(block: &ClusterBlock) -> Result<(Vec<u8>, ClusterByteRange)> {
        let encoded = block.encode_block()?;
        let offset = POSTINGS_HEADER_LEN as u64;
        let len = encoded.len() as u64;
        let mut buf = Vec::with_capacity((POSTINGS_HEADER_LEN as usize) + encoded.len() + 4);
        CommonHeader::new_versioned(MAGIC_POSTINGS, FORMAT_VERSION_V2, POSTINGS_HEADER_LEN)
            .write_to(&mut buf);
        buf.extend_from_slice(&encoded);
        append_crc32c_footer(&mut buf);
        Ok((buf, ClusterByteRange { offset, len }))
    }

    /// Decodes and verifies all cluster blocks in a monolithic v1 `postings.bin` or sharded v2
    /// `<cluster_ulid>.pst` file, checking file-level CRC32C and every block's `block_crc`.
    pub fn decode(
        key: &str,
        data: &[u8],
        expected_directory: Option<&[ClusterDirectoryEntry]>,
    ) -> Result<Vec<ClusterBlock>> {
        let payload = verify_crc32c_footer(key, data)?;
        let hdr = CommonHeader::decode_versioned(
            key,
            payload,
            MAGIC_POSTINGS,
            &[
                (FORMAT_VERSION, POSTINGS_HEADER_LEN),
                (FORMAT_VERSION_V2, POSTINGS_HEADER_LEN),
            ],
        )?;
        let is_v1 = hdr.format_version == FORMAT_VERSION;

        if let Some(dir) = expected_directory {
            let mut blocks = Vec::with_capacity(dir.len());
            for entry in dir {
                let off =
                    usize::try_from(entry.postings_offset).map_err(|_| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: "postings_offset exceeds usize".to_string(),
                    })?;
                let len =
                    usize::try_from(entry.postings_len).map_err(|_| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: "postings_len exceeds usize".to_string(),
                    })?;
                if is_v1 && !off.is_multiple_of(CLUSTER_ALIGNMENT) {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!(
                            "cluster {} postings_offset {off} is not 64-byte aligned",
                            entry.cluster_id
                        ),
                    });
                }
                let slice = read_slice(key, payload, off, len)?;
                let block = ClusterBlock::decode(key, slice, Some(entry.cluster_id), None)?;
                if block.doc_count() != entry.doc_count as usize {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!(
                            "cluster {} doc_count mismatch: dir {}, block {}",
                            entry.cluster_id,
                            entry.doc_count,
                            block.doc_count()
                        ),
                    });
                }
                blocks.push(block);
            }
            return Ok(blocks);
        }

        if payload.len() == POSTINGS_HEADER_LEN as usize {
            return Ok(Vec::new());
        }

        // Sequential decode when directory is not supplied.
        let mut cursor = POSTINGS_HEADER_LEN as usize;
        let mut blocks = Vec::new();
        while cursor < payload.len() {
            if is_v1 {
                let pad = (CLUSTER_ALIGNMENT - (cursor % CLUSTER_ALIGNMENT)) % CLUSTER_ALIGNMENT;
                cursor = cursor
                    .checked_add(pad)
                    .ok_or_else(|| FloeError::CorruptData {
                        key: key.to_string(),
                        reason: "cursor overflow while aligning cluster block".to_string(),
                    })?;
            }
            if cursor >= payload.len() {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "unexpected trailing bytes in postings.bin".to_string(),
                });
            }
            let block_len = ClusterBlockSlice::decode_prefix_len(key, &payload[cursor..])?;
            let block =
                ClusterBlock::decode(key, &payload[cursor..cursor + block_len], None, None)?;
            blocks.push(block);
            cursor += block_len;
        }
        Ok(blocks)
    }
}

impl<'a> ClusterBlockSlice<'a> {
    fn decode_prefix_len(key: &str, rem: &[u8]) -> Result<usize> {
        if rem.len() < CLUSTER_BLOCK_HEADER_LEN {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: "truncated cluster block header in postings.bin".to_string(),
            });
        }
        let dc = read_u32_le(key, rem, 4)? as usize;
        let dim = read_u32_le(key, rem, 8)? as usize;
        let pre_pad = dc
            .checked_mul(12)
            .and_then(|v| v.checked_add(CLUSTER_BLOCK_HEADER_LEN))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "cluster block header length overflow".to_string(),
            })?;
        let pad = (CLUSTER_ALIGNMENT - (pre_pad % CLUSTER_ALIGNMENT)) % CLUSTER_ALIGNMENT;
        let vectors_bytes = dc
            .checked_mul(dim)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "vectors byte len overflow".to_string(),
            })?;
        let offsets_entries = dc.checked_add(1).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "offsets entry count overflow".to_string(),
        })?;
        let offsets_bytes =
            offsets_entries
                .checked_mul(4)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "offsets byte len overflow".to_string(),
                })?;
        let doc_id_offsets_off = pre_pad
            .checked_add(pad)
            .and_then(|v| v.checked_add(vectors_bytes))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_id_offsets_off overflow".to_string(),
            })?;
        if doc_id_offsets_off.saturating_add(offsets_bytes) > rem.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: "truncated cluster block before doc_id_offsets".to_string(),
            });
        }
        let doc_id_blob_len =
            validate_offset_table(key, rem, doc_id_offsets_off, offsets_entries, "doc_id")?;
        let payload_offsets_off = doc_id_offsets_off
            .checked_add(offsets_bytes)
            .and_then(|v| v.checked_add(doc_id_blob_len))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "payload_offsets_off overflow".to_string(),
            })?;
        if payload_offsets_off.saturating_add(offsets_bytes) > rem.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: "truncated cluster block before payload_offsets".to_string(),
            });
        }
        let payload_blob_len =
            validate_offset_table(key, rem, payload_offsets_off, offsets_entries, "payload")?;
        let total = payload_offsets_off
            .checked_add(offsets_bytes)
            .and_then(|v| v.checked_add(payload_blob_len))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "cluster block total length overflow".to_string(),
            })?;
        if total > rem.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: "truncated cluster block payload_blob".to_string(),
            });
        }
        Ok(total)
    }
}

fn validate_offset_endpoints(
    key: &str,
    data: &[u8],
    table_off: usize,
    entries: usize,
    label: &str,
) -> Result<usize> {
    let first = read_u32_le(key, data, table_off)?;
    if first != 0 {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("{label} offset table must start with 0, got {first}"),
        });
    }
    let last = read_u32_le(key, data, table_off + (entries - 1) * 4)?;
    Ok(last as usize)
}

fn validate_offset_table(
    key: &str,
    data: &[u8],
    table_off: usize,
    entries: usize,
    label: &str,
) -> Result<usize> {
    let first = read_u32_le(key, data, table_off)?;
    if first != 0 {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("{label} offset table must start with 0, got {first}"),
        });
    }
    let mut prev = 0u32;
    for i in 1..entries {
        let cur = read_u32_le(key, data, table_off + i * 4)?;
        if cur < prev {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("{label} offset table not monotonic at entry {i}: {cur} < {prev}"),
            });
        }
        prev = cur;
    }
    Ok(prev as usize)
}

#[inline]
fn copy_unaligned_f32(bytes: &[u8], out: &mut [f32]) {
    for (dst, chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *dst = f32::from_le_bytes(*chunk);
    }
}

#[inline]
fn copy_unaligned_f16(bytes: &[u8], out: &mut [f32]) {
    for (dst, chunk) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *dst = f16_to_f32(u16::from_le_bytes(*chunk));
    }
}

fn read_f16_vec_le(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<f32>> {
    let byte_len = count.checked_mul(2).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("f16 slice count overflow: {count}"),
    })?;
    let bytes = read_slice(key, data, offset, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<2>().0 {
        out.push(f16_to_f32(u16::from_le_bytes(*chunk)));
    }
    Ok(out)
}

fn read_u32_vec_le(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<u32>> {
    let byte_len = count.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("u32 slice count overflow: {count}"),
    })?;
    let bytes = read_slice(key, data, offset, byte_len)?;
    if cfg!(target_endian = "little") {
        // SAFETY: `align_to` validates pointer alignment at runtime.
        let (prefix, aligned, suffix) = unsafe { bytes.align_to::<u32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return Ok(aligned.to_vec());
        }
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn read_u64_vec_le(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<u64>> {
    let byte_len = count.checked_mul(8).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("u64 slice count overflow: {count}"),
    })?;
    let bytes = read_slice(key, data, offset, byte_len)?;
    if cfg!(target_endian = "little") {
        // SAFETY: `align_to` validates pointer alignment at runtime.
        let (prefix, aligned, suffix) = unsafe { bytes.align_to::<u64>() };
        if prefix.is_empty() && suffix.is_empty() {
            return Ok(aligned.to_vec());
        }
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<8>().0 {
        out.push(u64::from_le_bytes(*chunk));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct MinScoreEntry {
    slot: usize,
    key_tie: u32,
    score: f32,
}

impl MinScoreEntry {
    /// Returns true if `self` is strictly better than `other` (higher score, or lower tie-break).
    #[inline]
    fn better_than(&self, other: &Self) -> bool {
        match self.score.total_cmp(&other.score) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => self.key_tie < other.key_tie,
        }
    }
}

impl PartialEq for MinScoreEntry {
    fn eq(&self, other: &Self) -> bool {
        self.key_tie == other.key_tie
            && self.slot == other.slot
            && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for MinScoreEntry {}

impl PartialOrd for MinScoreEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Inverted ordering for `BinaryHeap` so `peek()` holds the WORST element of the top-K set.
impl Ord for MinScoreEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.key_tie.cmp(&other.key_tie))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee754_f16_conversion_edge_cases() {
        // Zeros
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());

        // Exact values
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);

        // Overflow -> Inf
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(-70000.0), 0xFC00);
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());

        // Inf and NaN
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        let nan_bits = f32_to_f16(f32::NAN);
        assert!(f16_to_f32(nan_bits).is_nan());

        // Smallest subnormal: 2^-24
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16(min_sub), 0x0001);
        assert_eq!(f16_to_f32(0x0001), min_sub);

        // Largest subnormal: (1023) * 2^-24 = 2^-14 - 2^-24
        let max_sub = 1023.0 * min_sub;
        assert_eq!(f32_to_f16(max_sub), 0x03FF);
        assert_eq!(f16_to_f32(0x03FF), max_sub);

        // Smallest normal: 2^-14
        let min_norm = 2.0f32.powi(-14);
        assert_eq!(f32_to_f16(min_norm), 0x0400);
        assert_eq!(f16_to_f32(0x0400), min_norm);

        // Underflow to signed zero (round-to-nearest-even at 2^-25 -> 0)
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(-2.0f32.powi(-25)), 0x8000);

        // Round-to-nearest-even at 1.0 + 0.5 * ulp (ulp = 2^-10)
        let half_ulp = 2.0f32.powi(-11);
        // Even LSB (0) rounds down; odd LSB (1) rounds up
        assert_eq!(f32_to_f16(1.0 + half_ulp), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * half_ulp), 0x3C02);

        // Exhaustive check: every finite f16 bit pattern round-trips identically through f16_to_f32 -> f32_to_f16.
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f32(bits);
            if f.is_nan() {
                assert!(f16_to_f32(f32_to_f16(f)).is_nan());
            } else {
                assert_eq!(
                    f32_to_f16(f),
                    bits,
                    "round-trip failed for f16 bits {bits:#06x} ({f})"
                );
            }
        }
    }

    fn make_sample_centroids(cluster_count: u32, dim: u32) -> CentroidsFile {
        let mut entries = Vec::with_capacity(cluster_count as usize);
        let mut pst_keys = Vec::with_capacity(cluster_count as usize);
        let mut bq_keys = Vec::with_capacity(cluster_count as usize);
        let mut centroids = Vec::with_capacity((cluster_count * dim) as usize);

        for cid in 0..cluster_count {
            entries.push(ClusterDirectoryEntry {
                cluster_id: cid,
                doc_count: 10,
                postings_offset: 16,
                postings_len: 128,
                bq_offset: 40,
                bq_len: 64,
                attr_offset_idx: cid,
                postings_key_off: 0,
                postings_key_len: 0,
                bq_key_off: 0,
                bq_key_len: 0,
            });
            pst_keys.push(Some(format!("namespaces/ns/clusters/{cid:04}.pst")));
            bq_keys.push(Some(format!("namespaces/ns/clusters/{cid:04}.bq")));
            for d in 0..dim {
                let angle = ((cid * 17 + d * 7) as f32) * 0.13;
                centroids.push(angle.sin() * 2.5);
            }
        }
        let key_table = CentroidsFile::build_key_table(&mut entries, &pst_keys, &bq_keys)
            .expect("build key table");

        CentroidsFile {
            format_version: FORMAT_VERSION_V2,
            cluster_count,
            vector_dim: dim,
            metric: DistanceMetric::Cosine,
            quant_type: QuantType::Rabitq1Bit,
            storage_layout: StorageLayout::ClusterSharded,
            bq_padded_bits: dim.next_power_of_two().max(64),
            bq_rotation_seed: 42,
            directory: entries,
            centroids,
            key_table,
        }
    }

    #[test]
    fn centroids_fp16_and_fp32_roundtrip_and_corrupt_dtype_rejection() {
        let cen = make_sample_centroids(16, 64);

        // Default encode_v2 emits FP16 (byte[27] == 1), while encode_v2_fp32 emits FP32 (byte[27] == 0).
        let bytes_default = cen.encode_v2().expect("encode_v2");
        let bytes_fp32 = cen.encode_v2_fp32().expect("encode_v2_fp32");
        assert_eq!(bytes_fp32[27], CENTROID_DTYPE_FP32);

        // FP16 encoding emits byte[27] == 1 and saves exactly cluster_count * dim * 2 bytes.
        let bytes_fp16 = cen.encode_v2_fp16().expect("encode_v2_fp16");
        assert_eq!(bytes_default, bytes_fp16);
        assert_eq!(bytes_fp16[27], CENTROID_DTYPE_FP16);
        assert_eq!(
            bytes_fp32.len() - bytes_fp16.len(),
            (cen.cluster_count * cen.vector_dim * 2) as usize
        );

        // Both CentroidsFile::decode and CentroidsSlice::decode handle FP32 and FP16 transparently.
        let decoded_fp32 = CentroidsFile::decode("centroids.bin", &bytes_fp32).expect("decode32");
        assert_eq!(decoded_fp32, cen);
        let slice_fp32 = CentroidsSlice::decode("centroids.bin", &bytes_fp32).expect("slice32");
        assert_eq!(slice_fp32.centroid_dtype, CENTROID_DTYPE_FP32);
        assert!(!slice_fp32.is_fp16());

        let decoded_fp16 = CentroidsFile::decode("centroids.bin", &bytes_fp16).expect("decode16");
        assert_eq!(decoded_fp16.directory, cen.directory);
        assert_eq!(decoded_fp16.key_table, cen.key_table);
        for (a, b) in decoded_fp16.centroids.iter().zip(cen.centroids.iter()) {
            assert!((a - b).abs() < 5e-3, "fp16 error too large: {a} vs {b}");
        }

        let slice_fp16 = CentroidsSlice::decode("centroids.bin", &bytes_fp16).expect("slice16");
        assert_eq!(slice_fp16.centroid_dtype, CENTROID_DTYPE_FP16);
        assert!(slice_fp16.is_fp16());
        for cid in 0..cen.cluster_count as usize {
            assert_eq!(
                slice_fp16.centroid_vec(cid).expect("centroid_vec"),
                decoded_fp16.centroid(cid).expect("centroid").to_vec()
            );
        }

        // Corrupt dtype >= 2 with recomputed valid CRC must be rejected as CorruptData!
        let mut bad_dtype = bytes_fp16[..bytes_fp16.len() - 4].to_vec();
        bad_dtype[27] = 2;
        append_crc32c_footer(&mut bad_dtype);
        assert!(matches!(
            CentroidsFile::decode("centroids.bin", &bad_dtype),
            Err(FloeError::CorruptData { .. })
        ));
        assert!(matches!(
            CentroidsSlice::decode("centroids.bin", &bad_dtype),
            Err(FloeError::CorruptData { .. })
        ));
    }

    #[test]
    fn centroids_fp16_preserves_cluster_selection_recall_across_metrics() {
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let mut cen = make_sample_centroids(64, 128);
            cen.metric = metric;
            let bytes_fp32 = cen.encode_v2_fp32().expect("fp32");
            let bytes_fp16 = cen.encode_v2_fp16().expect("fp16");

            let s32 = CentroidsSlice::decode("centroids.bin", &bytes_fp32).expect("s32");
            let s16 = CentroidsSlice::decode("centroids.bin", &bytes_fp16).expect("s16");

            let mut mask = ClusterFilterMask::default();
            for cid in (0..64u32).step_by(2) {
                mask.allowed_clusters.insert(cid);
            }

            let mut overlap_unfiltered = 0usize;
            let mut overlap_filtered = 0usize;
            let num_queries = 16usize;
            let n_probe = 8usize;

            for q_idx in 0..num_queries {
                let mut query = cen.centroid(q_idx * 3).expect("c").to_vec();
                for (d, v) in query.iter_mut().enumerate() {
                    *v += ((d as f32) * 0.01) - 0.5;
                }

                let top32 = s32
                    .select_top_clusters_with_scores(&query, n_probe, None)
                    .expect("top32");
                let top16 = s16
                    .select_top_clusters_with_scores(&query, n_probe, None)
                    .expect("top16");
                for c16 in &top16 {
                    if top32
                        .iter()
                        .any(|c32| c32.entry.cluster_id == c16.entry.cluster_id)
                    {
                        overlap_unfiltered += 1;
                    }
                }

                let f32_sel = s32
                    .select_top_clusters_with_scores(&query, n_probe, Some(&mask))
                    .expect("f32");
                let f16_sel = s16
                    .select_top_clusters_with_scores(&query, n_probe, Some(&mask))
                    .expect("f16");
                for c16 in &f16_sel {
                    if f32_sel
                        .iter()
                        .any(|c32| c32.entry.cluster_id == c16.entry.cluster_id)
                    {
                        overlap_filtered += 1;
                    }
                }
            }

            let recall_unfiltered = overlap_unfiltered as f64 / (num_queries * n_probe) as f64;
            let recall_filtered = overlap_filtered as f64 / (num_queries * n_probe) as f64;
            assert!(
                recall_unfiltered >= 0.98,
                "metric {metric:?} FP16 unfiltered cluster overlap {recall_unfiltered:.3} < 0.98"
            );
            assert!(
                recall_filtered >= 0.98,
                "metric {metric:?} FP16 filtered cluster overlap {recall_filtered:.3} < 0.98"
            );
        }
    }
}
