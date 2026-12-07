use std::collections::BTreeMap;

use floe_core::codec::crc32c::Crc32cHasher;
use floe_core::codec::framing::{
    append_crc32c_footer, read_f32_le, read_slice, read_u16_le, read_u32_le, read_u64_le,
    verify_crc32c_footer, CommonHeader, BM25_DICT_HEADER_LEN, BM25_POSTINGS_HEADER_LEN,
    MAGIC_BM25_DICT, MAGIC_BM25_POSTINGS,
};
use floe_core::{FloeError, Result, WalSeq};

use crate::scoring::{Bm25Config, Bm25CorpusStats};

pub const BM25_BLOCK_SIZE: usize = 128;
pub const BM25_BLOCK_HEADER_LEN: usize = 18;
pub const DOC_LOCATOR_ENTRY_LEN: usize = 16;

/// Dictionary entry in `bm25_dict.bin` for a `"{field}\0{term}"` key.
#[derive(Debug, Clone, PartialEq)]
pub struct Bm25DictEntry {
    pub key: String,
    pub df: u32,
    pub postings_offset: u64,
    pub postings_len: u32,
    pub max_term_score: f32,
}

/// Per-field metadata entry stored in the `bm25_dict.bin` trailer.
#[derive(Debug, Clone, PartialEq)]
pub struct Bm25FieldMeta {
    pub field: String,
    pub avg_doc_len: f32,
}

/// Decoded `bm25_dict.bin` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Bm25Dict {
    pub total_docs: u64,
    pub avg_doc_len: f32,
    pub k1: f32,
    pub b: f32,
    pub terms: Vec<Bm25DictEntry>,
    pub fields: Vec<Bm25FieldMeta>,
    pub doc_lens_offset: u64,
    pub doc_lens_len: u64,
    pub doc_locator_offset: u64,
    pub doc_locator_len: u64,
}

impl Bm25Dict {
    pub fn config(&self) -> Bm25Config {
        Bm25Config {
            k1: self.k1,
            b: self.b,
        }
    }

    pub fn corpus_stats(&self) -> Bm25CorpusStats {
        let mut field_avg_doc_lens = BTreeMap::new();
        for f in &self.fields {
            field_avg_doc_lens.insert(f.field.clone(), f.avg_doc_len);
        }
        Bm25CorpusStats {
            total_docs: self.total_docs,
            k1: self.k1,
            b: self.b,
            field_avg_doc_lens,
        }
    }

    /// Binary-searches `terms` for `"{field}\0{term}"`.
    pub fn lookup_term(&self, field: &str, term: &str) -> Option<&Bm25DictEntry> {
        let mut search_key = String::with_capacity(field.len() + 1 + term.len());
        search_key.push_str(field);
        search_key.push('\0');
        search_key.push_str(term);
        self.terms
            .binary_search_by(|e| e.key.as_str().cmp(search_key.as_str()))
            .ok()
            .map(|idx| &self.terms[idx])
    }

    /// Finds `(field_idx, &Bm25FieldMeta)` for `field`.
    pub fn lookup_field(&self, field: &str) -> Option<(usize, &Bm25FieldMeta)> {
        self.fields
            .binary_search_by(|f| f.field.as_str().cmp(field))
            .ok()
            .map(|idx| (idx, &self.fields[idx]))
    }

    /// Byte range inside `bm25_postings.bin` for `field_idx`'s `[u32; total_docs]` doc-length array.
    pub fn field_doc_lens_range(
        &self,
        key: &str,
        field_idx: usize,
    ) -> Result<std::ops::Range<u64>> {
        if field_idx >= self.fields.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "field_idx {field_idx} out of bounds ({})",
                    self.fields.len()
                ),
            });
        }
        let array_bytes = self
            .total_docs
            .checked_mul(4)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_lens array byte size overflow".to_string(),
            })?;
        let rel_start =
            (field_idx as u64)
                .checked_mul(array_bytes)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "doc_lens relative start overflow".to_string(),
                })?;
        let start =
            self.doc_lens_offset
                .checked_add(rel_start)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "doc_lens start offset overflow".to_string(),
                })?;
        let end = start
            .checked_add(array_bytes)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_lens end offset overflow".to_string(),
            })?;
        let table_end = self
            .doc_lens_offset
            .checked_add(self.doc_lens_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_lens table end overflow".to_string(),
            })?;
        if end > table_end {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "doc_lens field range [{start}..{end}) exceeds doc_lens_len ({table_end})"
                ),
            });
        }
        Ok(start..end)
    }

    /// Byte range inside `bm25_postings.bin` for `internal_id`'s 16-byte [`DocLocatorEntry`].
    pub fn doc_locator_range(&self, key: &str, internal_id: u32) -> Result<std::ops::Range<u64>> {
        if (internal_id as u64) >= self.total_docs {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "internal_id {internal_id} out of bounds (total_docs {})",
                    self.total_docs
                ),
            });
        }
        let rel = (internal_id as u64) * (DOC_LOCATOR_ENTRY_LEN as u64);
        let start =
            self.doc_locator_offset
                .checked_add(rel)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "doc_locator start overflow".to_string(),
                })?;
        let end = start + (DOC_LOCATOR_ENTRY_LEN as u64);
        let table_end = self
            .doc_locator_offset
            .checked_add(self.doc_locator_len)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_locator table end overflow".to_string(),
            })?;
        if end > table_end {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "doc_locator entry [{start}..{end}) exceeds doc_locator_len ({table_end})"
                ),
            });
        }
        Ok(start..end)
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let term_count = u32::try_from(self.terms.len())
            .map_err(|_| FloeError::InvalidQuery("bm25 term_count exceeds u32".to_string()))?;
        let field_count = u32::try_from(self.fields.len())
            .map_err(|_| FloeError::InvalidQuery("bm25 field_count exceeds u32".to_string()))?;

        let mut buf = Vec::with_capacity(
            (BM25_DICT_HEADER_LEN as usize) + self.terms.len() * 32 + self.fields.len() * 16 + 40,
        );
        CommonHeader::new(MAGIC_BM25_DICT, BM25_DICT_HEADER_LEN).write_to(&mut buf);
        buf.extend_from_slice(&self.total_docs.to_le_bytes());
        buf.extend_from_slice(&self.avg_doc_len.to_le_bytes());
        buf.extend_from_slice(&self.k1.to_le_bytes());
        buf.extend_from_slice(&self.b.to_le_bytes());
        buf.extend_from_slice(&term_count.to_le_bytes());

        let mut prev_key: Option<&str> = None;
        for entry in &self.terms {
            if let Some(prev) = prev_key {
                if entry.key.as_str() <= prev {
                    return Err(FloeError::InvalidQuery(format!(
                        "bm25 terms must be strictly sorted: {:?} <= {:?}",
                        entry.key, prev
                    )));
                }
            }
            prev_key = Some(&entry.key);

            let key_bytes = entry.key.as_bytes();
            let term_len = u16::try_from(key_bytes.len()).map_err(|_| {
                FloeError::InvalidQuery(format!(
                    "bm25 term key exceeds u16 length: {}",
                    key_bytes.len()
                ))
            })?;
            buf.extend_from_slice(&term_len.to_le_bytes());
            buf.extend_from_slice(key_bytes);
            buf.extend_from_slice(&entry.df.to_le_bytes());
            buf.extend_from_slice(&entry.postings_offset.to_le_bytes());
            buf.extend_from_slice(&entry.postings_len.to_le_bytes());
            buf.extend_from_slice(&entry.max_term_score.to_le_bytes());
        }

        buf.extend_from_slice(&field_count.to_le_bytes());
        let mut prev_field: Option<&str> = None;
        for f in &self.fields {
            if let Some(prev) = prev_field {
                if f.field.as_str() <= prev {
                    return Err(FloeError::InvalidQuery(format!(
                        "bm25 fields must be strictly sorted: {:?} <= {:?}",
                        f.field, prev
                    )));
                }
            }
            prev_field = Some(&f.field);

            let name_bytes = f.field.as_bytes();
            let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
                FloeError::InvalidQuery(format!(
                    "bm25 field name exceeds u16 length: {}",
                    name_bytes.len()
                ))
            })?;
            buf.extend_from_slice(&name_len.to_le_bytes());
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(&f.avg_doc_len.to_le_bytes());
        }

        buf.extend_from_slice(&self.doc_lens_offset.to_le_bytes());
        buf.extend_from_slice(&self.doc_lens_len.to_le_bytes());
        buf.extend_from_slice(&self.doc_locator_offset.to_le_bytes());
        buf.extend_from_slice(&self.doc_locator_len.to_le_bytes());

        append_crc32c_footer(&mut buf);
        Ok(buf)
    }

    pub fn decode(key: &str, data: &[u8]) -> Result<Self> {
        let payload = verify_crc32c_footer(key, data)?;
        CommonHeader::decode(key, payload, MAGIC_BM25_DICT, BM25_DICT_HEADER_LEN)?;

        let total_docs = read_u64_le(key, payload, 16)?;
        let avg_doc_len = read_f32_le(key, payload, 24)?;
        let k1 = read_f32_le(key, payload, 28)?;
        let b = read_f32_le(key, payload, 32)?;
        let term_count = read_u32_le(key, payload, 36)? as usize;

        let mut cursor = BM25_DICT_HEADER_LEN as usize;
        let mut terms = Vec::with_capacity(term_count.min(65_536));
        let mut prev_term: Option<String> = None;

        for idx in 0..term_count {
            let term_len = read_u16_le(key, payload, cursor)? as usize;
            cursor += 2;
            let term_bytes = read_slice(key, payload, cursor, term_len)?;
            cursor += term_len;
            let term_key = std::str::from_utf8(term_bytes)
                .map_err(|e| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!("invalid UTF-8 in bm25 term {idx}: {e}"),
                })?
                .to_string();
            if let Some(ref prev) = prev_term {
                if term_key.as_str() <= prev.as_str() {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("bm25_dict terms not strictly sorted at index {idx}"),
                    });
                }
            }
            prev_term = Some(term_key.clone());

            let df = read_u32_le(key, payload, cursor)?;
            let postings_offset = read_u64_le(key, payload, cursor + 4)?;
            let postings_len = read_u32_le(key, payload, cursor + 12)?;
            let max_term_score = read_f32_le(key, payload, cursor + 16)?;
            cursor += 20;

            terms.push(Bm25DictEntry {
                key: term_key,
                df,
                postings_offset,
                postings_len,
                max_term_score,
            });
        }

        let field_count = read_u32_le(key, payload, cursor)? as usize;
        cursor += 4;
        let mut fields = Vec::with_capacity(field_count.min(1024));
        let mut prev_field: Option<String> = None;

        for idx in 0..field_count {
            let field_len = read_u16_le(key, payload, cursor)? as usize;
            cursor += 2;
            let field_bytes = read_slice(key, payload, cursor, field_len)?;
            cursor += field_len;
            let field_name = std::str::from_utf8(field_bytes)
                .map_err(|e| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!("invalid UTF-8 in bm25 field {idx}: {e}"),
                })?
                .to_string();
            if let Some(ref prev) = prev_field {
                if field_name.as_str() <= prev.as_str() {
                    return Err(FloeError::CorruptData {
                        key: key.to_string(),
                        reason: format!("bm25_dict fields not strictly sorted at index {idx}"),
                    });
                }
            }
            prev_field = Some(field_name.clone());

            let field_avg = read_f32_le(key, payload, cursor)?;
            cursor += 4;
            fields.push(Bm25FieldMeta {
                field: field_name,
                avg_doc_len: field_avg,
            });
        }

        let doc_lens_offset = read_u64_le(key, payload, cursor)?;
        let doc_lens_len = read_u64_le(key, payload, cursor + 8)?;
        let doc_locator_offset = read_u64_le(key, payload, cursor + 16)?;
        let doc_locator_len = read_u64_le(key, payload, cursor + 24)?;
        cursor += 32;

        if cursor != payload.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "bm25_dict trailing bytes: parsed {cursor}, payload {}",
                    payload.len()
                ),
            });
        }

        let expected_doc_lens_len = (field_count as u64)
            .checked_mul(total_docs)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_lens_len overflow".to_string(),
            })?;
        if doc_lens_len != expected_doc_lens_len {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "doc_lens_len mismatch: expected {expected_doc_lens_len}, got {doc_lens_len}"
                ),
            });
        }

        let expected_locator_len = total_docs
            .checked_mul(DOC_LOCATOR_ENTRY_LEN as u64)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_locator_len overflow".to_string(),
            })?;
        let locator_len_valid = if field_count == 0 {
            doc_locator_len == 0 || doc_locator_len == expected_locator_len
        } else {
            doc_locator_len == expected_locator_len
        };
        if !locator_len_valid {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "doc_locator_len mismatch: expected {expected_locator_len}, got {doc_locator_len}"
                ),
            });
        }

        Ok(Self {
            total_docs,
            avg_doc_len,
            k1,
            b,
            terms,
            fields,
            doc_lens_offset,
            doc_lens_len,
            doc_locator_offset,
            doc_locator_len,
        })
    }
}

/// 16-byte locator entry mapping `internal_id -> (cluster_id, local_slot, wal_seq)` in `bm25_postings.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocLocatorEntry {
    pub cluster_id: u32,
    pub local_slot: u32,
    pub wal_seq: WalSeq,
}

impl DocLocatorEntry {
    pub fn write_to(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.cluster_id.to_le_bytes());
        buf.extend_from_slice(&self.local_slot.to_le_bytes());
        buf.extend_from_slice(&self.wal_seq.to_le_bytes());
    }

    pub fn decode(key: &str, data: &[u8]) -> Result<Self> {
        if data.len() != DOC_LOCATOR_ENTRY_LEN {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "doc_locator entry length mismatch: expected {DOC_LOCATOR_ENTRY_LEN}, got {}",
                    data.len()
                ),
            });
        }
        Ok(Self {
            cluster_id: read_u32_le(key, data, 0)?,
            local_slot: read_u32_le(key, data, 4)?,
            wal_seq: read_u64_le(key, data, 8)?,
        })
    }
}

/// Lightweight metadata for a single 128-posting block parsed strictly from its 18-byte header,
/// without decompressing `delta_doc_ids` or `tf`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25BlockMeta {
    pub block_max_doc_id: u32,
    pub block_max_score: f32,
    pub count: u16,
    pub offset: usize,
    pub len: usize,
}

/// Scans block headers in a term's `bm25_postings.bin` slice without decoding varints or `tf`.
pub fn scan_term_block_headers(
    key: &str,
    term_bytes: &[u8],
    expected_df: Option<u32>,
) -> Result<Vec<Bm25BlockMeta>> {
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    let mut total_count = 0u64;

    while cursor < term_bytes.len() {
        if term_bytes.len() - cursor < BM25_BLOCK_HEADER_LEN {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("truncated bm25 block header at offset {cursor}"),
            });
        }
        let block_max_doc_id = read_u32_le(key, term_bytes, cursor)?;
        let block_max_score = read_f32_le(key, term_bytes, cursor + 4)?;
        let count = read_u16_le(key, term_bytes, cursor + 8)?;
        if count == 0 || (count as usize) > BM25_BLOCK_SIZE {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("invalid bm25 block count {count} at offset {cursor}"),
            });
        }
        let delta_len = read_u32_le(key, term_bytes, cursor + 14)? as usize;
        let tf_bytes = (count as usize) * 2;
        let block_len = BM25_BLOCK_HEADER_LEN
            .checked_add(delta_len)
            .and_then(|v| v.checked_add(tf_bytes))
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "bm25 block length overflow".to_string(),
            })?;
        if cursor + block_len > term_bytes.len() {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "truncated bm25 block body at offset {cursor}: need {block_len}, remaining {}",
                    term_bytes.len() - cursor
                ),
            });
        }

        blocks.push(Bm25BlockMeta {
            block_max_doc_id,
            block_max_score,
            count,
            offset: cursor,
            len: block_len,
        });
        cursor += block_len;
        total_count += count as u64;
    }

    if let Some(df) = expected_df {
        if total_count != df as u64 {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!("bm25 postings count {total_count} != dict df {df}"),
            });
        }
    }

    Ok(blocks)
}

/// Decoded 128-posting block with verified `block_crc`.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedBm25Block {
    pub block_max_doc_id: u32,
    pub block_max_score: f32,
    pub doc_ids: Vec<u32>,
    pub tfs: Vec<u16>,
}

/// Encodes up to `128` `(doc_id, tf)` postings into a single CRC-protected BM25 block.
pub fn encode_bm25_block(doc_ids: &[u32], tfs: &[u16], block_max_score: f32) -> Result<Vec<u8>> {
    if doc_ids.is_empty() || doc_ids.len() > BM25_BLOCK_SIZE || doc_ids.len() != tfs.len() {
        return Err(FloeError::InvalidQuery(format!(
            "invalid bm25 block sizes: doc_ids={}, tfs={}",
            doc_ids.len(),
            tfs.len()
        )));
    }

    let mut delta_buf = Vec::with_capacity(doc_ids.len() * 2);
    let mut prev = 0u32;
    for (i, &doc_id) in doc_ids.iter().enumerate() {
        let delta = if i == 0 {
            doc_id
        } else {
            if doc_id <= prev {
                return Err(FloeError::InvalidQuery(format!(
                    "bm25 block doc_ids must be strictly ascending: {doc_id} <= {prev}"
                )));
            }
            doc_id - prev
        };
        prev = doc_id;
        write_uvarint(delta, &mut delta_buf);
    }

    let block_max_doc_id = prev;
    let count = doc_ids.len() as u16;
    let delta_len = u32::try_from(delta_buf.len())
        .map_err(|_| FloeError::InvalidQuery("delta_doc_ids_len exceeds u32".to_string()))?;

    let total_len = BM25_BLOCK_HEADER_LEN + delta_buf.len() + tfs.len() * 2;
    let mut buf = Vec::with_capacity(total_len);
    buf.extend_from_slice(&block_max_doc_id.to_le_bytes());
    buf.extend_from_slice(&block_max_score.to_le_bytes());
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // block_crc placeholder at [10..14]
    buf.extend_from_slice(&delta_len.to_le_bytes());
    buf.extend_from_slice(&delta_buf);
    for &tf in tfs {
        buf.extend_from_slice(&tf.to_le_bytes());
    }

    let mut hasher = Crc32cHasher::new();
    hasher.update(&buf);
    let crc = hasher.finalize();
    buf[10..14].copy_from_slice(&crc.to_le_bytes());

    Ok(buf)
}

/// Decodes and CRC-verifies a single 128-posting block from `bm25_postings.bin`.
pub fn decode_bm25_block(key: &str, block: &[u8]) -> Result<DecodedBm25Block> {
    if block.len() < BM25_BLOCK_HEADER_LEN {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!(
                "truncated bm25 block: expected >= {BM25_BLOCK_HEADER_LEN}, got {}",
                block.len()
            ),
        });
    }

    let block_max_doc_id = read_u32_le(key, block, 0)?;
    let block_max_score = read_f32_le(key, block, 4)?;
    let count = read_u16_le(key, block, 8)? as usize;
    let expected_crc = read_u32_le(key, block, 10)?;
    let delta_len = read_u32_le(key, block, 14)? as usize;

    if count == 0 || count > BM25_BLOCK_SIZE {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!("invalid bm25 block posting count {count}"),
        });
    }

    let expected_len = BM25_BLOCK_HEADER_LEN
        .checked_add(delta_len)
        .and_then(|v| v.checked_add(count * 2))
        .ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "bm25 block size overflow".to_string(),
        })?;
    if block.len() != expected_len {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!(
                "bm25 block length mismatch: expected {expected_len}, got {}",
                block.len()
            ),
        });
    }

    let mut hasher = Crc32cHasher::new();
    hasher.update(&block[..10]);
    hasher.update(&[0u8; 4]);
    hasher.update(&block[14..]);
    let actual_crc = hasher.finalize();
    if actual_crc != expected_crc {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!(
                "bm25 block_crc mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ),
        });
    }

    let delta_slice = &block[BM25_BLOCK_HEADER_LEN..BM25_BLOCK_HEADER_LEN + delta_len];
    let mut delta_cursor = 0usize;
    let mut doc_ids = Vec::with_capacity(count);
    let mut prev = 0u32;
    for i in 0..count {
        let delta = read_uvarint(key, delta_slice, &mut delta_cursor)?;
        let doc_id = if i == 0 {
            delta
        } else {
            if delta == 0 {
                return Err(FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "zero delta inside bm25 block doc_ids".to_string(),
                });
            }
            prev.checked_add(delta)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "bm25 block doc_id overflow".to_string(),
                })?
        };
        prev = doc_id;
        doc_ids.push(doc_id);
    }
    if delta_cursor != delta_len {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!(
                "bm25 block delta_doc_ids trailing bytes: consumed {delta_cursor}, len {delta_len}"
            ),
        });
    }
    if prev != block_max_doc_id {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!(
                "bm25 block_max_doc_id mismatch: header {block_max_doc_id}, last doc_id {prev}"
            ),
        });
    }

    let tf_start = BM25_BLOCK_HEADER_LEN + delta_len;
    let mut tfs = Vec::with_capacity(count);
    for i in 0..count {
        tfs.push(read_u16_le(key, block, tf_start + i * 2)?);
    }

    Ok(DecodedBm25Block {
        block_max_doc_id,
        block_max_score,
        doc_ids,
        tfs,
    })
}

/// Validates an entire `bm25_postings.bin` buffer (header, footer CRC32C, and optionally every term block).
pub fn verify_bm25_postings_file(key: &str, data: &[u8], dict: Option<&Bm25Dict>) -> Result<()> {
    let payload = verify_crc32c_footer(key, data)?;
    CommonHeader::decode(key, payload, MAGIC_BM25_POSTINGS, BM25_POSTINGS_HEADER_LEN)?;

    if let Some(d) = dict {
        for entry in &d.terms {
            let start = entry.postings_offset as usize;
            let end = start
                .checked_add(entry.postings_len as usize)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: "term postings range overflow".to_string(),
                })?;
            let term_bytes = payload
                .get(start..end)
                .ok_or_else(|| FloeError::CorruptData {
                    key: key.to_string(),
                    reason: format!(
                        "term {:?} postings range [{start}..{end}) out of bounds",
                        entry.key
                    ),
                })?;
            let metas = scan_term_block_headers(key, term_bytes, Some(entry.df))?;
            for meta in metas {
                decode_bm25_block(key, &term_bytes[meta.offset..meta.offset + meta.len])?;
            }
        }
    }
    Ok(())
}

/// Decodes a field's `[u32; total_docs]` `doc_lens` slice fetched via `get_range`.
pub fn decode_doc_lens_slice(key: &str, bytes: &[u8], total_docs: u64) -> Result<Vec<u32>> {
    let expected_bytes =
        (total_docs as usize)
            .checked_mul(4)
            .ok_or_else(|| FloeError::CorruptData {
                key: key.to_string(),
                reason: "doc_lens byte length overflow".to_string(),
            })?;
    if bytes.len() != expected_bytes {
        return Err(FloeError::CorruptData {
            key: key.to_string(),
            reason: format!(
                "doc_lens slice length mismatch: expected {expected_bytes}, got {}",
                bytes.len()
            ),
        });
    }
    let count = total_docs as usize;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

#[inline]
fn write_uvarint(mut val: u32, buf: &mut Vec<u8>) {
    while val >= 0x80 {
        buf.push(((val as u8) & 0x7F) | 0x80);
        val >>= 7;
    }
    buf.push(val as u8);
}

#[inline]
fn read_uvarint(key: &str, data: &[u8], cursor: &mut usize) -> Result<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    loop {
        let byte = *data.get(*cursor).ok_or_else(|| FloeError::CorruptData {
            key: key.to_string(),
            reason: "unexpected EOF decoding LEB128 varint".to_string(),
        })?;
        *cursor += 1;
        let low = (byte & 0x7F) as u32;
        if shift >= 32 || (shift == 28 && low > 0x0F) {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: "LEB128 u32 varint overflow".to_string(),
            });
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}
