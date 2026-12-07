use std::collections::{BTreeMap, HashMap};

use bytes::Bytes;
use floe_core::codec::framing::{
    append_crc32c_footer, CommonHeader, BM25_POSTINGS_HEADER_LEN, MAGIC_BM25_POSTINGS,
};
use floe_core::{AttrValue, FloeError, NamespaceSchema, Result, WalSeq};

use crate::format::{
    encode_bm25_block, Bm25Dict, Bm25DictEntry, Bm25FieldMeta, DocLocatorEntry, BM25_BLOCK_SIZE,
    DOC_LOCATOR_ENTRY_LEN,
};
use crate::scoring::{bm25_idf, bm25_tf_norm, upper_bound_f32, Bm25Config};
use crate::tokenizer::{extract_field_tokens, select_fts_fields};

/// Document record passed to [`build_bm25_index`].
#[derive(Debug, Clone)]
pub struct FtsDocRecord<'a> {
    pub internal_id: u32,
    pub cluster_id: u32,
    pub local_slot: u32,
    pub wal_seq: WalSeq,
    pub attributes: &'a BTreeMap<String, AttrValue>,
}

/// Serialized `bm25_dict.bin` and `bm25_postings.bin` artifacts ready to upload.
#[derive(Debug, Clone)]
pub struct BuiltBm25Index {
    pub dict_bytes: Bytes,
    pub postings_bytes: Bytes,
    pub term_count: u32,
    pub total_docs: u64,
}

/// Builds deterministic `bm25_dict.bin` and `bm25_postings.bin` artifacts for all FTS fields.
///
/// - If `schema.attributes` is non-empty, indexes all fields where `attr_schema.fts == true`.
/// - If `schema.attributes` is empty (auto-init schema), indexes all `String` / `StringList`
///   fields observed across `docs`.
pub fn build_bm25_index(
    docs: &[FtsDocRecord<'_>],
    schema: &NamespaceSchema,
    config: Bm25Config,
) -> Result<BuiltBm25Index> {
    let fts_fields = select_fts_fields(schema, docs.iter().map(|d| d.attributes));
    let total_docs = docs.len() as u64;

    if docs.is_empty() {
        let mut postings_buf = Vec::with_capacity((BM25_POSTINGS_HEADER_LEN as usize) + 4);
        CommonHeader::new(MAGIC_BM25_POSTINGS, BM25_POSTINGS_HEADER_LEN)
            .write_to(&mut postings_buf);
        let doc_lens_offset = postings_buf.len() as u64;
        let doc_locator_offset = postings_buf.len() as u64;
        append_crc32c_footer(&mut postings_buf);

        let fields: Vec<Bm25FieldMeta> = fts_fields
            .into_iter()
            .map(|field| Bm25FieldMeta {
                field,
                avg_doc_len: 0.0,
            })
            .collect();

        let dict = Bm25Dict {
            total_docs: 0,
            avg_doc_len: 0.0,
            k1: config.k1,
            b: config.b,
            terms: Vec::new(),
            fields,
            doc_lens_offset,
            doc_lens_len: 0,
            doc_locator_offset,
            doc_locator_len: 0,
        };
        return Ok(BuiltBm25Index {
            dict_bytes: Bytes::from(dict.encode()?),
            postings_bytes: Bytes::from(postings_buf),
            term_count: 0,
            total_docs: 0,
        });
    }

    let n_docs = docs.len();
    let mut locators: Vec<Option<DocLocatorEntry>> = vec![None; n_docs];
    let mut ordered_recs: Vec<Option<&FtsDocRecord<'_>>> = vec![None; n_docs];

    for rec in docs {
        let idx = rec.internal_id as usize;
        if idx >= n_docs {
            return Err(FloeError::InvalidQuery(format!(
                "FtsDocRecord internal_id {} out of range 0..{n_docs}",
                rec.internal_id
            )));
        }
        if ordered_recs[idx].is_some() {
            return Err(FloeError::InvalidQuery(format!(
                "duplicate FtsDocRecord internal_id {}",
                rec.internal_id
            )));
        }
        ordered_recs[idx] = Some(rec);
        locators[idx] = Some(DocLocatorEntry {
            cluster_id: rec.cluster_id,
            local_slot: rec.local_slot,
            wal_seq: rec.wal_seq,
        });
    }

    let field_count = fts_fields.len();
    let mut doc_lens_per_field: Vec<Vec<u32>> = vec![vec![0u32; n_docs]; field_count];
    let mut field_avg_doc_lens: Vec<f32> = vec![0.0f32; field_count];

    // Map "{field}\0{term}" -> Vec<(internal_id, tf)> (already sorted by ascending internal_id!).
    let mut inverted: BTreeMap<String, (usize, Vec<(u32, u16)>)> = BTreeMap::new();
    let mut total_tokens_all_fields: u64 = 0;

    for (field_idx, field_name) in fts_fields.iter().enumerate() {
        let mut field_total_tokens: u64 = 0;
        for (internal_id, rec_opt) in ordered_recs.iter().enumerate() {
            let rec = rec_opt.ok_or_else(|| {
                FloeError::InvalidQuery(format!("missing internal_id {internal_id}"))
            })?;
            let tokens = extract_field_tokens(rec.attributes, field_name);
            let dl = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
            doc_lens_per_field[field_idx][internal_id] = dl;
            field_total_tokens += dl as u64;

            if tokens.is_empty() {
                continue;
            }
            let mut tf_counts: HashMap<String, u32> = HashMap::new();
            for tok in tokens {
                *tf_counts.entry(tok).or_insert(0) += 1;
            }
            for (term, tf) in tf_counts {
                let mut key = String::with_capacity(field_name.len() + 1 + term.len());
                key.push_str(field_name);
                key.push('\0');
                key.push_str(&term);
                let tf_u16 = u16::try_from(tf).unwrap_or(u16::MAX);
                let entry = inverted
                    .entry(key)
                    .or_insert_with(|| (field_idx, Vec::new()));
                entry.1.push((internal_id as u32, tf_u16));
            }
        }
        field_avg_doc_lens[field_idx] = (field_total_tokens as f64 / n_docs as f64) as f32;
        total_tokens_all_fields += field_total_tokens;
    }

    let overall_avg_doc_len = if field_count > 0 {
        (total_tokens_all_fields as f64 / (n_docs as f64 * field_count as f64)) as f32
    } else {
        0.0
    };

    let mut postings_buf = Vec::with_capacity(1024 + inverted.len() * 64 + n_docs * 20);
    CommonHeader::new(MAGIC_BM25_POSTINGS, BM25_POSTINGS_HEADER_LEN).write_to(&mut postings_buf);

    let mut dict_terms = Vec::with_capacity(inverted.len());
    for (key, (field_idx, postings)) in inverted {
        let df = u32::try_from(postings.len())
            .map_err(|_| FloeError::InvalidQuery("bm25 df exceeds u32".to_string()))?;
        let idf = bm25_idf(total_docs, df);
        let avg_dl = field_avg_doc_lens[field_idx];
        let field_lens = &doc_lens_per_field[field_idx];

        let postings_offset = postings_buf.len() as u64;
        let mut max_term_score = 0.0f32;

        for chunk in postings.chunks(BM25_BLOCK_SIZE) {
            let mut block_doc_ids = Vec::with_capacity(chunk.len());
            let mut block_tfs = Vec::with_capacity(chunk.len());
            let mut block_max_f64 = 0.0f64;

            for &(doc_id, tf) in chunk {
                block_doc_ids.push(doc_id);
                block_tfs.push(tf);
                let dl = field_lens[doc_id as usize];
                let score_f64 = idf * bm25_tf_norm(tf as u32, config.k1, config.b, dl, avg_dl);
                if score_f64 > block_max_f64 {
                    block_max_f64 = score_f64;
                }
            }

            let block_max_score = upper_bound_f32(block_max_f64);
            if block_max_score > max_term_score {
                max_term_score = block_max_score;
            }
            let encoded_block = encode_bm25_block(&block_doc_ids, &block_tfs, block_max_score)?;
            postings_buf.extend_from_slice(&encoded_block);
        }

        let postings_len = u32::try_from(postings_buf.len() as u64 - postings_offset)
            .map_err(|_| FloeError::InvalidQuery("bm25 postings_len exceeds u32".to_string()))?;

        dict_terms.push(Bm25DictEntry {
            key,
            df,
            postings_offset,
            postings_len,
            max_term_score,
        });
    }

    // Write doc_lens table: field_count contiguous [u32; total_docs] arrays.
    let doc_lens_offset = postings_buf.len() as u64;
    for lens in &doc_lens_per_field {
        for &dl in lens {
            postings_buf.extend_from_slice(&dl.to_le_bytes());
        }
    }
    let doc_lens_len = (postings_buf.len() as u64) - doc_lens_offset;

    // Write doc_locator table: [cluster_id: u32][local_slot: u32][wal_seq: u64] per internal_id.
    // When field_count == 0 (pure-vector snapshots), omit doc_locator (doc_locator_len = 0) to
    // avoid wasting 16B/doc on an unqueryable table.
    let doc_locator_offset = postings_buf.len() as u64;
    let doc_locator_len = if field_count == 0 {
        0
    } else {
        for loc_opt in &locators {
            let loc = loc_opt
                .ok_or_else(|| FloeError::InvalidQuery("missing doc locator entry".to_string()))?;
            loc.write_to(&mut postings_buf);
        }
        (n_docs as u64) * (DOC_LOCATOR_ENTRY_LEN as u64)
    };

    append_crc32c_footer(&mut postings_buf);

    let fields: Vec<Bm25FieldMeta> = fts_fields
        .into_iter()
        .zip(field_avg_doc_lens)
        .map(|(field, avg_doc_len)| Bm25FieldMeta { field, avg_doc_len })
        .collect();

    let term_count = u32::try_from(dict_terms.len())
        .map_err(|_| FloeError::InvalidQuery("bm25 term_count exceeds u32".to_string()))?;

    let dict = Bm25Dict {
        total_docs,
        avg_doc_len: overall_avg_doc_len,
        k1: config.k1,
        b: config.b,
        terms: dict_terms,
        fields,
        doc_lens_offset,
        doc_lens_len,
        doc_locator_offset,
        doc_locator_len,
    };

    Ok(BuiltBm25Index {
        dict_bytes: Bytes::from(dict.encode()?),
        postings_bytes: Bytes::from(postings_buf),
        term_count,
        total_docs,
    })
}
