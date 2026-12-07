use std::collections::BTreeMap;

use crate::codec::crc32c::Crc32cHasher;
use crate::codec::framing::{
    append_crc32c_footer, read_f32_vec_le, read_slice, read_u32_le, read_u64_le, read_u8,
    verify_crc32c_footer, CommonHeader, MAGIC_WAL, WAL_HEADER_LEN,
};
use crate::{AttrValue, FloeError, Result, WalOp, WalSegment};

const OP_TYPE_UPSERT: u8 = 1;
const OP_TYPE_DELETE: u8 = 2;

impl WalSegment {
    /// Encodes this WAL segment into canonical little-endian binary bytes with per-record
    /// `record_crc32c` and trailing file CRC-32C footer.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let op_count = u32::try_from(self.ops.len()).map_err(|_| {
            FloeError::InvalidQuery(format!("WAL segment op_count overflow: {}", self.ops.len()))
        })?;

        let mut buf = Vec::with_capacity(WAL_HEADER_LEN as usize + self.ops.len() * 64 + 4);
        CommonHeader::new(MAGIC_WAL, WAL_HEADER_LEN).write_to(&mut buf);
        buf.extend_from_slice(&self.seq.to_le_bytes());
        buf.extend_from_slice(&self.created_at_ms.to_le_bytes());
        buf.extend_from_slice(&op_count.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved

        for op in &self.ops {
            match op {
                WalOp::Upsert {
                    id,
                    vector,
                    attributes,
                } => {
                    let doc_id_bytes = id.as_bytes();
                    let doc_id_len = u32::try_from(doc_id_bytes.len()).map_err(|_| {
                        FloeError::InvalidQuery("doc_id exceeds u32 length".to_string())
                    })?;
                    let vector_dim = u32::try_from(vector.len()).map_err(|_| {
                        FloeError::InvalidQuery("vector_dim exceeds u32 length".to_string())
                    })?;
                    let attrs_json = serde_json::to_vec(attributes).map_err(|e| {
                        FloeError::Storage(format!("failed to serialize attributes JSON: {e}"))
                    })?;
                    let attrs_json_len = u32::try_from(attrs_json.len()).map_err(|_| {
                        FloeError::InvalidQuery("attrs_json exceeds u32 length".to_string())
                    })?;

                    let mut crc = Crc32cHasher::new();
                    crc.update(&[OP_TYPE_UPSERT]);
                    crc.update(&doc_id_len.to_le_bytes());
                    crc.update(doc_id_bytes);
                    crc.update(&vector_dim.to_le_bytes());
                    for &v in vector {
                        crc.update(&v.to_le_bytes());
                    }
                    crc.update(&attrs_json_len.to_le_bytes());
                    crc.update(&attrs_json);
                    let record_crc32c = crc.finalize();

                    buf.push(OP_TYPE_UPSERT);
                    buf.extend_from_slice(&doc_id_len.to_le_bytes());
                    buf.extend_from_slice(doc_id_bytes);
                    buf.extend_from_slice(&record_crc32c.to_le_bytes());
                    buf.extend_from_slice(&vector_dim.to_le_bytes());
                    for &v in vector {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    buf.extend_from_slice(&attrs_json_len.to_le_bytes());
                    buf.extend_from_slice(&attrs_json);
                }
                WalOp::DeleteTombstone { id } => {
                    let doc_id_bytes = id.as_bytes();
                    let doc_id_len = u32::try_from(doc_id_bytes.len()).map_err(|_| {
                        FloeError::InvalidQuery("doc_id exceeds u32 length".to_string())
                    })?;

                    let mut crc = Crc32cHasher::new();
                    crc.update(&[OP_TYPE_DELETE]);
                    crc.update(&doc_id_len.to_le_bytes());
                    crc.update(doc_id_bytes);
                    let record_crc32c = crc.finalize();

                    buf.push(OP_TYPE_DELETE);
                    buf.extend_from_slice(&doc_id_len.to_le_bytes());
                    buf.extend_from_slice(doc_id_bytes);
                    buf.extend_from_slice(&record_crc32c.to_le_bytes());
                }
            }
        }

        append_crc32c_footer(&mut buf);
        Ok(buf)
    }

    /// Convenience helper returning [`bytes::Bytes`] ready for `ObjectStore` writes.
    pub fn encode_bytes(&self) -> Result<bytes::Bytes> {
        self.encode().map(bytes::Bytes::from)
    }

    /// Decodes and verifies a WAL segment from binary bytes, returning `FloeError::CorruptData`
    /// on magic/version/truncation/CRC mismatch or invalid UTF-8/JSON payloads.
    pub fn decode(key: &str, data: &[u8]) -> Result<Self> {
        let payload = verify_crc32c_footer(key, data)?;
        CommonHeader::decode(key, payload, MAGIC_WAL, WAL_HEADER_LEN)?;

        let seq = read_u64_le(key, payload, 16)?;
        let created_at_ms = read_u64_le(key, payload, 24)?;
        let op_count = read_u32_le(key, payload, 32)? as usize;
        let _reserved = read_u32_le(key, payload, 36)?;

        let mut cursor = WAL_HEADER_LEN as usize;
        let mut ops = Vec::with_capacity(op_count.min(65_536));

        for idx in 0..op_count {
            let op_type = read_u8(key, payload, cursor)?;
            cursor += 1;

            let doc_id_len = read_u32_le(key, payload, cursor)? as usize;
            cursor += 4;

            let doc_id_bytes = read_slice(key, payload, cursor, doc_id_len)?;
            cursor += doc_id_len;

            let record_crc32c = read_u32_le(key, payload, cursor)?;
            cursor += 4;

            let mut crc = Crc32cHasher::new();
            crc.update(&[op_type]);
            crc.update(&(doc_id_len as u32).to_le_bytes());
            crc.update(doc_id_bytes);

            let id = std::str::from_utf8(doc_id_bytes)
                .map_err(|e| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!("invalid UTF-8 doc_id in op {idx}: {e}"),
                })?
                .to_string();

            match op_type {
                OP_TYPE_UPSERT => {
                    let vector_dim = read_u32_le(key, payload, cursor)? as usize;
                    cursor += 4;

                    let vector_byte_len =
                        vector_dim
                            .checked_mul(4)
                            .ok_or_else(|| FloeError::CorruptData {
                                key: key.to_string(),
                                reason: format!("vector_dim overflow in op {idx}: {vector_dim}"),
                            })?;
                    let vector_bytes = read_slice(key, payload, cursor, vector_byte_len)?;
                    let vector = read_f32_vec_le(key, payload, cursor, vector_dim)?;
                    cursor += vector_byte_len;

                    let attrs_json_len = read_u32_le(key, payload, cursor)? as usize;
                    cursor += 4;

                    let attrs_json_bytes = read_slice(key, payload, cursor, attrs_json_len)?;
                    cursor += attrs_json_len;

                    crc.update(&(vector_dim as u32).to_le_bytes());
                    crc.update(vector_bytes);
                    crc.update(&(attrs_json_len as u32).to_le_bytes());
                    crc.update(attrs_json_bytes);
                    let actual_crc = crc.finalize();
                    if actual_crc != record_crc32c {
                        return Err(FloeError::CorruptData {
                            key: key.to_string(),
                            reason: format!(
                                "record {idx} CRC32C mismatch: expected {record_crc32c:#010x}, got {actual_crc:#010x}"
                            ),
                        });
                    }

                    let attributes: BTreeMap<String, AttrValue> =
                        serde_json::from_slice(attrs_json_bytes).map_err(|e| {
                            FloeError::CorruptData {
                                key: key.to_string(),
                                reason: format!("invalid attributes JSON in op {idx}: {e}"),
                            }
                        })?;

                    ops.push(WalOp::Upsert {
                        id,
                        vector,
                        attributes,
                    });
                }
                OP_TYPE_DELETE => {
                    let actual_crc = crc.finalize();
                    if actual_crc != record_crc32c {
                        return Err(FloeError::CorruptData {
                            key: key.to_string(),
                            reason: format!(
                                "record {idx} CRC32C mismatch: expected {record_crc32c:#010x}, got {actual_crc:#010x}"
                            ),
                        });
                    }
                    ops.push(WalOp::DeleteTombstone { id });
                }
                other => {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("unknown WAL op_type {other} in op {idx}"),
                    });
                }
            }
        }

        if cursor != payload.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "trailing bytes after {op_count} WAL records: parsed {cursor}, payload {}",
                    payload.len()
                ),
            });
        }

        Ok(Self {
            seq,
            created_at_ms,
            ops,
        })
    }
}
