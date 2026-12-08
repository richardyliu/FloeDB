use std::collections::{BTreeMap, BTreeSet};

use bytes::Bytes;
use floe_core::codec::crc32c::{crc32c, Crc32cHasher};
use floe_core::codec::framing::{
    append_crc32c_footer, CommonHeader, ATTRS_HEADER_LEN, MAGIC_ATTRS,
};
use floe_core::{AttrValue, AttributeType, FloeError, NamespaceSchema, Result};
use roaring::RoaringBitmap;

use crate::format::{
    attr_type_to_u8, AttrClusterDirEntry, AttrFieldSchema, ClusterFieldSummary, StringBloom256,
};

/// Per-cluster attribute slice passed to [`build_attrs_index`].
#[derive(Debug, Clone)]
pub struct AttrClusterInput<'a> {
    pub cluster_id: u32,
    pub attributes: &'a [BTreeMap<String, AttrValue>],
}

/// Serialized `attrs.bin` artifact ready for object storage upload.
#[derive(Debug, Clone)]
pub struct BuiltAttrsIndex {
    pub bytes: Bytes,
    pub cluster_count: u32,
    pub field_count: u32,
    pub summary_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InferredType {
    Pending,
    Known(AttributeType),
    Conflict,
}

/// Selects filterable fields from `schema` (if non-empty) or infers them from observed
/// attributes across `clusters` (when `schema.attributes` is empty).
///
/// Fields with incompatible mixed types across documents in schemaless mode (e.g. `Int`
/// and `String`) are omitted from `attrs.bin` so post-fetch `eval_filter` evaluates them safely.
pub fn select_filterable_fields(
    clusters: &[AttrClusterInput<'_>],
    schema: &NamespaceSchema,
) -> Vec<AttrFieldSchema> {
    if !schema.attributes.is_empty() {
        return schema
            .attributes
            .iter()
            .filter(|(_, s)| s.filterable)
            .map(|(name, s)| AttrFieldSchema {
                name: name.clone(),
                attr_type: s.attr_type,
            })
            .collect();
    }

    let mut inferred: BTreeMap<String, InferredType> = BTreeMap::new();
    for cluster in clusters {
        for attrs in cluster.attributes {
            for (name, val) in attrs {
                let obs = match val {
                    AttrValue::Null => InferredType::Pending,
                    AttrValue::Bool(_) => InferredType::Known(AttributeType::Bool),
                    AttrValue::Int(_) => InferredType::Known(AttributeType::I64),
                    AttrValue::Float(_) => InferredType::Known(AttributeType::F64),
                    AttrValue::String(_) => InferredType::Known(AttributeType::String),
                    AttrValue::StringList(_) => InferredType::Known(AttributeType::StringList),
                };
                inferred
                    .entry(name.clone())
                    .and_modify(|existing| {
                        *existing = merge_inferred_type(*existing, obs);
                    })
                    .or_insert(obs);
            }
        }
    }

    inferred
        .into_iter()
        .filter_map(|(name, state)| match state {
            InferredType::Known(attr_type) => Some(AttrFieldSchema { name, attr_type }),
            InferredType::Pending => Some(AttrFieldSchema {
                name,
                attr_type: AttributeType::String,
            }),
            InferredType::Conflict => None,
        })
        .collect()
}

fn merge_inferred_type(a: InferredType, b: InferredType) -> InferredType {
    match (a, b) {
        (InferredType::Conflict, _) | (_, InferredType::Conflict) => InferredType::Conflict,
        (InferredType::Pending, x) | (x, InferredType::Pending) => x,
        (InferredType::Known(x), InferredType::Known(y)) if x == y => InferredType::Known(x),
        (InferredType::Known(AttributeType::I64), InferredType::Known(AttributeType::F64))
        | (InferredType::Known(AttributeType::F64), InferredType::Known(AttributeType::I64)) => {
            InferredType::Known(AttributeType::F64)
        }
        (
            InferredType::Known(AttributeType::String),
            InferredType::Known(AttributeType::StringList),
        )
        | (
            InferredType::Known(AttributeType::StringList),
            InferredType::Known(AttributeType::String),
        ) => InferredType::Known(AttributeType::StringList),
        (InferredType::Known(_), InferredType::Known(_)) => InferredType::Conflict,
    }
}

/// Builds the 2-wave `attrs.bin` index from per-cluster document attributes.
pub fn build_attrs_index(
    clusters: &[AttrClusterInput<'_>],
    schema: &NamespaceSchema,
) -> Result<BuiltAttrsIndex> {
    let fields = select_filterable_fields(clusters, schema);
    let cluster_count = u32::try_from(clusters.len())
        .map_err(|_| FloeError::InvalidQuery("attrs cluster_count exceeds u32".to_string()))?;
    let field_count = u32::try_from(fields.len())
        .map_err(|_| FloeError::InvalidQuery("attrs field_count exceeds u32".to_string()))?;

    let mut buf = Vec::with_capacity(256 + clusters.len() * (32 + fields.len() * 32));
    CommonHeader::new(MAGIC_ATTRS, ATTRS_HEADER_LEN).write_to(&mut buf);
    buf.extend_from_slice(&cluster_count.to_le_bytes());
    let summary_len_pos = buf.len();
    buf.extend_from_slice(&0u64.to_le_bytes()); // summary_total_len placeholder
    buf.extend_from_slice(&field_count.to_le_bytes());

    for f in &fields {
        let name_bytes = f.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| {
            FloeError::InvalidQuery(format!("attrs field name '{}' exceeds u16 length", f.name))
        })?;
        buf.extend_from_slice(&name_len.to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.push(attr_type_to_u8(f.attr_type));
    }

    let dir_start = buf.len();
    for cluster in clusters {
        let dc = u32::try_from(cluster.attributes.len()).map_err(|_| {
            FloeError::InvalidQuery(format!(
                "cluster {} doc_count exceeds u32",
                cluster.cluster_id
            ))
        })?;
        AttrClusterDirEntry {
            cluster_id: cluster.cluster_id,
            doc_count: dc,
            cluster_block_offset: 0,
            cluster_block_len: 0,
        }
        .write_to(&mut buf);
    }

    // Build Wave-2 cluster blocks first in memory so we simultaneously collect Wave-1 summaries.
    let mut cluster_blocks: Vec<Vec<u8>> = Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let mut summaries = Vec::with_capacity(fields.len());
        let block_bytes = encode_cluster_block(cluster, &fields, &mut summaries)?;
        cluster_blocks.push(block_bytes);

        for summary in &summaries {
            write_field_summary(summary, &mut buf);
        }
    }

    let summary_crc_pos = buf.len();
    buf.extend_from_slice(&0u32.to_le_bytes()); // summary_crc32c placeholder
    let summary_total_len = buf.len() as u64;
    buf[summary_len_pos..summary_len_pos + 8].copy_from_slice(&summary_total_len.to_le_bytes());

    // Append Wave-2 cluster blocks and record exact offsets/lengths in Wave-1 directory.
    for (idx, block_bytes) in cluster_blocks.into_iter().enumerate() {
        let offset = buf.len() as u64;
        let len = u32::try_from(block_bytes.len()).map_err(|_| {
            FloeError::InvalidQuery("attrs cluster block exceeds u32 length".to_string())
        })?;
        buf.extend_from_slice(&block_bytes);

        let entry_pos = dir_start + idx * 20;
        buf[entry_pos + 8..entry_pos + 16].copy_from_slice(&offset.to_le_bytes());
        buf[entry_pos + 16..entry_pos + 20].copy_from_slice(&len.to_le_bytes());
    }

    // Compute Wave-1 summary_crc32c over [0 .. summary_crc_pos].
    let summary_crc = crc32c(&buf[..summary_crc_pos]);
    buf[summary_crc_pos..summary_crc_pos + 4].copy_from_slice(&summary_crc.to_le_bytes());

    // Compute file-level CRC32C footer.
    append_crc32c_footer(&mut buf);

    Ok(BuiltAttrsIndex {
        bytes: Bytes::from(buf),
        cluster_count,
        field_count,
        summary_len: summary_total_len,
    })
}

impl AttrClusterDirEntry {
    fn write_to(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.cluster_id.to_le_bytes());
        buf.extend_from_slice(&self.doc_count.to_le_bytes());
        buf.extend_from_slice(&self.cluster_block_offset.to_le_bytes());
        buf.extend_from_slice(&self.cluster_block_len.to_le_bytes());
    }
}

fn write_field_summary(summary: &ClusterFieldSummary, buf: &mut Vec<u8>) {
    match summary {
        ClusterFieldSummary::I64 {
            has_value,
            has_null,
            min_val,
            max_val,
        } => {
            let flags = u8::from(*has_value) | (u8::from(*has_null) << 1);
            buf.push(flags);
            buf.extend_from_slice(&min_val.to_le_bytes());
            buf.extend_from_slice(&max_val.to_le_bytes());
        }
        ClusterFieldSummary::F64 {
            has_value,
            has_null,
            has_nan,
            min_val,
            max_val,
        } => {
            let flags =
                u8::from(*has_value) | (u8::from(*has_null) << 1) | (u8::from(*has_nan) << 2);
            buf.push(flags);
            buf.extend_from_slice(&min_val.to_le_bytes());
            buf.extend_from_slice(&max_val.to_le_bytes());
        }
        ClusterFieldSummary::Bool {
            has_true,
            has_false,
            has_null,
        } => {
            let flags =
                u8::from(*has_true) | (u8::from(*has_false) << 1) | (u8::from(*has_null) << 2);
            buf.push(flags);
        }
        ClusterFieldSummary::String {
            has_non_null,
            has_null,
            bloom,
        } => {
            let flags = u8::from(*has_non_null) | (u8::from(*has_null) << 1);
            buf.push(flags);
            buf.extend_from_slice(&bloom.bits);
        }
    }
}

fn encode_cluster_block(
    cluster: &AttrClusterInput<'_>,
    fields: &[AttrFieldSchema],
    summaries_out: &mut Vec<ClusterFieldSummary>,
) -> Result<Vec<u8>> {
    let dc = cluster.attributes.len();
    let dc_u32 = dc as u32;

    let mut block = Vec::with_capacity(12 + fields.len() * 4 + dc * fields.len() * 8);
    block.extend_from_slice(&cluster.cluster_id.to_le_bytes());
    block.extend_from_slice(&dc_u32.to_le_bytes());
    block.extend_from_slice(&0u32.to_le_bytes()); // block_crc placeholder at [8..12]

    let offsets_pos = block.len();
    block.resize(offsets_pos + fields.len() * 4, 0u8);

    for (fidx, field) in fields.iter().enumerate() {
        let field_off = u32::try_from(block.len()).map_err(|_| {
            FloeError::InvalidQuery("attrs cluster block field offset exceeds u32".to_string())
        })?;
        block[offsets_pos + fidx * 4..offsets_pos + fidx * 4 + 4]
            .copy_from_slice(&field_off.to_le_bytes());

        let summary = encode_cluster_field(cluster.attributes, field, &mut block)?;
        summaries_out.push(summary);
    }

    let mut hasher = Crc32cHasher::new();
    hasher.update(&block);
    let crc = hasher.finalize();
    block[8..12].copy_from_slice(&crc.to_le_bytes());

    Ok(block)
}

fn encode_cluster_field(
    docs: &[BTreeMap<String, AttrValue>],
    field: &AttrFieldSchema,
    out: &mut Vec<u8>,
) -> Result<ClusterFieldSummary> {
    match field.attr_type {
        AttributeType::String | AttributeType::StringList => {
            let mut non_null = RoaringBitmap::new();
            let mut has_null = false;
            let mut bloom = StringBloom256::default();
            let mut per_value: BTreeMap<String, RoaringBitmap> = BTreeMap::new();

            for (slot, attrs) in docs.iter().enumerate() {
                let s_u32 = slot as u32;
                match attrs.get(&field.name) {
                    None | Some(AttrValue::Null) => {
                        has_null = true;
                    }
                    Some(AttrValue::String(val)) => {
                        non_null.insert(s_u32);
                        bloom.insert(val);
                        per_value.entry(val.clone()).or_default().insert(s_u32);
                    }
                    Some(AttrValue::StringList(list)) => {
                        non_null.insert(s_u32);
                        let mut uniq = BTreeSet::new();
                        for item in list {
                            uniq.insert(item.as_str());
                        }
                        for item in uniq {
                            bloom.insert(item);
                            per_value.entry(item.to_string()).or_default().insert(s_u32);
                        }
                    }
                    Some(_) => {
                        // Unexpected type in schemaless / mismatched document: treat as non-matching null.
                        has_null = true;
                    }
                }
            }

            let has_non_null = !non_null.is_empty();
            write_roaring(&non_null, out)?;
            let distinct_count = u32::try_from(per_value.len()).map_err(|_| {
                FloeError::InvalidQuery("distinct string values exceed u32".to_string())
            })?;
            out.extend_from_slice(&distinct_count.to_le_bytes());
            for (val, bm) in &per_value {
                let vb = val.as_bytes();
                let vlen = u32::try_from(vb.len()).map_err(|_| {
                    FloeError::InvalidQuery("string attribute value exceeds u32".to_string())
                })?;
                out.extend_from_slice(&vlen.to_le_bytes());
                out.extend_from_slice(vb);
                write_roaring(bm, out)?;
            }

            Ok(ClusterFieldSummary::String {
                has_non_null,
                has_null,
                bloom,
            })
        }
        AttributeType::Bool => {
            let mut non_null = RoaringBitmap::new();
            let mut true_bm = RoaringBitmap::new();
            let mut false_bm = RoaringBitmap::new();
            let mut has_null = false;

            for (slot, attrs) in docs.iter().enumerate() {
                let s_u32 = slot as u32;
                match attrs.get(&field.name) {
                    Some(AttrValue::Bool(true)) => {
                        non_null.insert(s_u32);
                        true_bm.insert(s_u32);
                    }
                    Some(AttrValue::Bool(false)) => {
                        non_null.insert(s_u32);
                        false_bm.insert(s_u32);
                    }
                    None | Some(AttrValue::Null) | Some(_) => {
                        has_null = true;
                    }
                }
            }

            write_roaring(&non_null, out)?;
            write_roaring(&true_bm, out)?;
            write_roaring(&false_bm, out)?;

            Ok(ClusterFieldSummary::Bool {
                has_true: !true_bm.is_empty(),
                has_false: !false_bm.is_empty(),
                has_null,
            })
        }
        AttributeType::I64 => {
            let mut present = RoaringBitmap::new();
            let mut values = vec![0i64; docs.len()];
            let mut has_value = false;
            let mut has_null = false;
            let mut min_val = i64::MAX;
            let mut max_val = i64::MIN;

            for (slot, attrs) in docs.iter().enumerate() {
                match attrs.get(&field.name) {
                    Some(AttrValue::Int(v)) => {
                        present.insert(slot as u32);
                        values[slot] = *v;
                        has_value = true;
                        if *v < min_val {
                            min_val = *v;
                        }
                        if *v > max_val {
                            max_val = *v;
                        }
                    }
                    _ => {
                        has_null = true;
                    }
                }
            }
            if !has_value {
                min_val = 0;
                max_val = 0;
            }

            write_roaring(&present, out)?;
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }

            Ok(ClusterFieldSummary::I64 {
                has_value,
                has_null,
                min_val,
                max_val,
            })
        }
        AttributeType::F64 => {
            let mut present = RoaringBitmap::new();
            let mut values = vec![0.0f64; docs.len()];
            let mut has_value = false;
            let mut has_null = false;
            let mut has_nan = false;
            let mut min_val = f64::INFINITY;
            let mut max_val = f64::NEG_INFINITY;

            for (slot, attrs) in docs.iter().enumerate() {
                let num_opt = match attrs.get(&field.name) {
                    Some(AttrValue::Float(v)) => Some(*v),
                    Some(AttrValue::Int(v)) => Some(*v as f64),
                    _ => None,
                };
                match num_opt {
                    Some(v) => {
                        present.insert(slot as u32);
                        values[slot] = v;
                        if v.is_nan() {
                            has_nan = true;
                        } else {
                            has_value = true;
                            if v < min_val {
                                min_val = v;
                            }
                            if v > max_val {
                                max_val = v;
                            }
                        }
                    }
                    None => {
                        has_null = true;
                    }
                }
            }
            if !has_value {
                min_val = 0.0;
                max_val = 0.0;
            }

            write_roaring(&present, out)?;
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }

            Ok(ClusterFieldSummary::F64 {
                has_value,
                has_null,
                has_nan,
                min_val,
                max_val,
            })
        }
    }
}

fn write_roaring(bm: &RoaringBitmap, out: &mut Vec<u8>) -> Result<()> {
    let size = bm.serialized_size();
    let len_u32 = u32::try_from(size)
        .map_err(|_| FloeError::InvalidQuery("roaring bitmap exceeds u32 size".to_string()))?;
    out.extend_from_slice(&len_u32.to_le_bytes());
    bm.serialize_into(out)
        .map_err(|e| FloeError::Storage(format!("failed to serialize RoaringBitmap: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::verify_attrs_file;
    use floe_core::{AttributeSchema, DistanceMetric};

    #[test]
    fn build_attrs_sparse_cluster_ids_preserves_layout_and_doc_counts() {
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "tag".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        let schema = NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::L2,
            attributes,
        };

        let c5_docs = vec![
            BTreeMap::from([("tag".to_string(), AttrValue::String("hit".into()))]),
            BTreeMap::from([("tag".to_string(), AttrValue::String("miss".into()))]),
        ];
        let c12_docs = vec![
            BTreeMap::from([("tag".to_string(), AttrValue::String("miss".into()))]),
            BTreeMap::from([("tag".to_string(), AttrValue::String("miss".into()))]),
            BTreeMap::from([("tag".to_string(), AttrValue::String("hit".into()))]),
        ];
        let inputs = vec![
            AttrClusterInput {
                cluster_id: 5,
                attributes: &c5_docs,
            },
            AttrClusterInput {
                cluster_id: 12,
                attributes: &c12_docs,
            },
        ];

        let built = build_attrs_index(&inputs, &schema).expect("build sparse attrs");
        let summary = verify_attrs_file("attrs.bin", &built.bytes).expect("verify attrs");
        assert_eq!(summary.cluster_count, 2);
        assert_eq!(summary.cluster_doc_count(5), Some(2));
        assert_eq!(summary.cluster_doc_count(12), Some(3));
        assert_eq!(summary.cluster_doc_count(0), None);
        assert_eq!(summary.total_doc_count(), 5);
    }
}
