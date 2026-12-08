use crate::codec::crc32c::crc32c;
use crate::{FloeError, Result};

pub const FORMAT_VERSION: u32 = 1;
pub const FORMAT_VERSION_V2: u32 = 2;
pub const COMMON_HEADER_LEN: usize = 16;
pub const FOOTER_CRC_LEN: usize = 4;

pub const MAGIC_WAL: [u8; 8] = *b"FLOEWAL1";
pub const MAGIC_CENTROIDS: [u8; 8] = *b"FLOECEN1";
pub const MAGIC_POSTINGS: [u8; 8] = *b"FLOEPST1";
pub const MAGIC_BQ: [u8; 8] = *b"FLOEBQ01";
pub const MAGIC_BM25_DICT: [u8; 8] = *b"FLOEFDI1";
pub const MAGIC_BM25_POSTINGS: [u8; 8] = *b"FLOEFPS1";
pub const MAGIC_ATTRS: [u8; 8] = *b"FLOEATR1";

pub const WAL_HEADER_LEN: u32 = 40;
pub const CENTROIDS_HEADER_LEN: u32 = 28;
pub const CENTROIDS_V2_HEADER_LEN: u32 = 44;
pub const CENTROIDS_V2_DIR_ENTRY_LEN: usize = 56;
pub const POSTINGS_HEADER_LEN: u32 = 16;
pub const BQ_HEADER_LEN: u32 = 40;
pub const BM25_DICT_HEADER_LEN: u32 = 40;
pub const BM25_POSTINGS_HEADER_LEN: u32 = 16;
pub const ATTRS_HEADER_LEN: u32 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommonHeader {
    pub magic: [u8; 8],
    pub format_version: u32,
    pub header_len: u32,
}

impl CommonHeader {
    pub fn new(magic: [u8; 8], header_len: u32) -> Self {
        Self {
            magic,
            format_version: FORMAT_VERSION,
            header_len,
        }
    }

    pub fn new_versioned(magic: [u8; 8], format_version: u32, header_len: u32) -> Self {
        Self {
            magic,
            format_version,
            header_len,
        }
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.magic);
        buf.extend_from_slice(&self.format_version.to_le_bytes());
        buf.extend_from_slice(&self.header_len.to_le_bytes());
    }

    pub fn decode(
        key: &str,
        data: &[u8],
        expected_magic: [u8; 8],
        expected_header_len: u32,
    ) -> Result<Self> {
        Self::decode_versioned(
            key,
            data,
            expected_magic,
            &[(FORMAT_VERSION, expected_header_len)],
        )
    }

    /// Decodes a [`CommonHeader`] accepting any `(format_version, header_len)` pair in
    /// `allowed_versions`.
    pub fn decode_versioned(
        key: &str,
        data: &[u8],
        expected_magic: [u8; 8],
        allowed_versions: &[(u32, u32)],
    ) -> Result<Self> {
        if data.len() < COMMON_HEADER_LEN {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated header: expected at least {COMMON_HEADER_LEN} bytes, got {}",
                    data.len()
                ),
            });
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&data[0..8]);
        if magic != expected_magic {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "magic mismatch: expected {:?}, got {:?}",
                    expected_magic, magic
                ),
            });
        }
        let format_version = read_u32_le(key, data, 8)?;
        let header_len = read_u32_le(key, data, 12)?;
        let matched = allowed_versions.iter().find(|&&(v, _)| v == format_version);
        let Some(&(_, expected_header_len)) = matched else {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("unsupported format_version: got {format_version}"),
            });
        };
        if header_len != expected_header_len {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "header_len mismatch for v{format_version}: expected {expected_header_len}, got {header_len}"
                ),
            });
        }
        if data.len() < header_len as usize {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated file header: expected {header_len} bytes, got {}",
                    data.len()
                ),
            });
        }
        Ok(Self {
            magic,
            format_version,
            header_len,
        })
    }
}

/// Extracts all unique external cluster object keys (`.pst` / `.bq`) referenced by a
/// CRC-verified `centroids.bin` file.
///
/// Returns an empty `Vec` for `v1` monolithic `centroids.bin` files (or `v2` monolithic files
/// with empty key tables). Used by `floe-wal` reference-counted GC without circular crate deps.
pub fn extract_centroids_cluster_keys(key: &str, data: &[u8]) -> Result<Vec<String>> {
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
    if hdr.format_version == FORMAT_VERSION {
        return Ok(Vec::new());
    }

    let cluster_count = read_u32_le(key, payload, 16)? as usize;
    let vector_dim = read_u32_le(key, payload, 20)? as usize;
    let centroid_dtype = payload[27];
    let centroid_elem_bytes = match centroid_dtype {
        0 => 4usize,
        1 => 2usize,
        other => {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("unknown centroid_dtype byte {other}"),
            });
        }
    };
    let key_table_len = read_u32_le(key, payload, 40)? as usize;

    let dir_bytes_len = cluster_count
        .checked_mul(CENTROIDS_V2_DIR_ENTRY_LEN)
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "v2 centroids directory size overflow".to_string(),
        })?;
    let centroid_bytes = cluster_count
        .checked_mul(vector_dim)
        .and_then(|v| v.checked_mul(centroid_elem_bytes))
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "v2 centroids matrix byte size overflow".to_string(),
        })?;
    let key_table_off = (CENTROIDS_V2_HEADER_LEN as usize)
        .checked_add(dir_bytes_len)
        .and_then(|v| v.checked_add(centroid_bytes))
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "v2 centroids key_table offset overflow".to_string(),
        })?;
    let expected_len =
        key_table_off
            .checked_add(key_table_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "v2 centroids expected length overflow".to_string(),
            })?;
    if payload.len() != expected_len {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!(
                "v2 centroids payload length mismatch: expected {expected_len}, got {}",
                payload.len()
            ),
        });
    }

    if key_table_len == 0 || cluster_count == 0 {
        return Ok(Vec::new());
    }

    let key_table = &payload[key_table_off..expected_len];
    let mut seen = std::collections::HashSet::with_capacity(cluster_count * 2);
    let mut out = Vec::with_capacity(cluster_count * 2);
    let dir_start = CENTROIDS_V2_HEADER_LEN as usize;

    for idx in 0..cluster_count {
        let off = dir_start + idx * CENTROIDS_V2_DIR_ENTRY_LEN;
        let pst_key_off = read_u32_le(key, payload, off + 40)? as usize;
        let pst_key_len = read_u16_le(key, payload, off + 44)? as usize;
        let bq_key_len = read_u16_le(key, payload, off + 46)? as usize;
        let bq_key_off = read_u32_le(key, payload, off + 48)? as usize;

        for (k_off, k_len) in [(pst_key_off, pst_key_len), (bq_key_off, bq_key_len)] {
            if k_len == 0 {
                continue;
            }
            let slice = read_slice(key, key_table, k_off, k_len)?;
            let s = std::str::from_utf8(slice).map_err(|e| FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("invalid UTF-8 cluster key in v2 centroids key table: {e}"),
            })?;
            if seen.insert(s.to_string()) {
                out.push(s.to_string());
            }
        }
    }

    Ok(out)
}

/// Appends the 4-byte little-endian CRC-32C footer computed over all preceding bytes.
pub fn append_crc32c_footer(buf: &mut Vec<u8>) {
    let checksum = crc32c(buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
}

/// Verifies the trailing 4-byte CRC-32C footer and returns the payload slice `[0..EOF-4]`.
pub fn verify_crc32c_footer<'a>(key: &str, data: &'a [u8]) -> Result<&'a [u8]> {
    if data.len() < FOOTER_CRC_LEN {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("file too short for CRC32C footer: {} bytes", data.len()),
        });
    }
    let split = data.len() - FOOTER_CRC_LEN;
    let payload = &data[..split];
    let expected = u32::from_le_bytes([
        data[split],
        data[split + 1],
        data[split + 2],
        data[split + 3],
    ]);
    let actual = crc32c(payload);
    if actual != expected {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("file CRC32C mismatch: expected {expected:#010x}, got {actual:#010x}"),
        });
    }
    Ok(payload)
}

#[inline]
pub fn read_u8(key: &str, data: &[u8], offset: usize) -> Result<u8> {
    data.get(offset)
        .copied()
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unexpected EOF reading u8 at offset {offset}"),
        })
}

#[inline]
pub fn read_u16_le(key: &str, data: &[u8], offset: usize) -> Result<u16> {
    let slice = data
        .get(offset..offset + 2)
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unexpected EOF reading u16 at offset {offset}"),
        })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
pub fn read_u32_le(key: &str, data: &[u8], offset: usize) -> Result<u32> {
    let slice = data
        .get(offset..offset + 4)
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unexpected EOF reading u32 at offset {offset}"),
        })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
pub fn read_u64_le(key: &str, data: &[u8], offset: usize) -> Result<u64> {
    let slice = data
        .get(offset..offset + 8)
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("unexpected EOF reading u64 at offset {offset}"),
        })?;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
pub fn read_f32_le(key: &str, data: &[u8], offset: usize) -> Result<f32> {
    Ok(f32::from_bits(read_u32_le(key, data, offset)?))
}

#[inline]
pub fn read_slice<'a>(key: &str, data: &'a [u8], offset: usize, len: usize) -> Result<&'a [u8]> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("length overflow at offset {offset} len {len}"),
        })?;
    data.get(offset..end).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("unexpected EOF reading {len} bytes at offset {offset}"),
    })
}

/// Safely reads `count` little-endian `f32` values from a potentially unaligned byte slice.
/// Uses zero-copy `align_to::<f32>()` fast path when aligned on little-endian targets,
/// falling back to unaligned `from_le_bytes` copy otherwise (Invariant 9).
pub fn read_f32_vec_le(key: &str, data: &[u8], offset: usize, count: usize) -> Result<Vec<f32>> {
    let byte_len = count.checked_mul(4).ok_or_else(|| FloeError::CorruptData {
        key: key.to_string(),
        reason: format!("f32 slice count overflow: {count}"),
    })?;
    let bytes = read_slice(key, data, offset, byte_len)?;
    if cfg!(target_endian = "little") {
        // SAFETY: `align_to` checks pointer alignment at runtime and returns any unaligned
        // prefix/suffix; when both prefix and suffix are empty, `aligned` covers all `count` f32s.
        let (prefix, aligned, suffix) = unsafe { bytes.align_to::<f32>() };
        if prefix.is_empty() && suffix.is_empty() {
            return Ok(aligned.to_vec());
        }
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}
