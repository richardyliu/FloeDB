use std::collections::BTreeMap;

use bytes::Bytes;
use floe_core::codec::framing::FORMAT_VERSION_V2;
use floe_core::{
    cluster_bq_key, cluster_postings_key, AttrValue, DistanceMetric, DocId, FloeError, Result,
    WalSeq,
};
use rayon::prelude::*;
use ulid::Ulid;

use crate::bq::{padded_bits_for_dim, BqCodesFile, RabitqRotator, DEFAULT_ROTATION_SEED};
use crate::format::{
    CentroidsFile, ClusterBlock, ClusterDirectoryEntry, PostingsFile, QuantType, StorageLayout,
};
use crate::kmeans::{fit_kmeans, IvfBuildConfig, KMeansResult};

/// Live document snapshot supplied to [`build_ivf_index`].
#[derive(Debug, Clone, PartialEq)]
pub struct IndexDocument {
    pub doc_id: DocId,
    pub wal_seq: WalSeq,
    pub vector: Vec<f32>,
    pub attributes: BTreeMap<String, AttrValue>,
}

/// Serialized IVF index artifacts ready to write to object storage (monolithic layout).
#[derive(Debug, Clone)]
pub struct BuiltIvfIndex {
    pub cluster_count: u32,
    pub doc_count: u64,
    pub centroids_bytes: Bytes,
    pub postings_bytes: Bytes,
    pub bq_bytes: Option<Bytes>,
    pub centroids: CentroidsFile,
    pub blocks: Vec<ClusterBlock>,
}

/// An immutable sharded cluster object `(object_key, bytes)` ready for `put_if_not_exists`.
#[derive(Debug, Clone)]
pub struct ShardedObjectUpload {
    pub key: String,
    pub bytes: Bytes,
}

/// Serialized v2 cluster-sharded IVF index ready to write to object storage.
///
/// Only newly created / dirty cluster `.pst` and `.bq` objects are included in
/// `objects_to_upload`; clean reused clusters are referenced directly by `centroids`
/// with 0 bytes rewritten.
#[derive(Debug, Clone)]
pub struct BuiltShardedIvfIndex {
    pub cluster_count: u32,
    pub doc_count: u64,
    pub centroids_bytes: Bytes,
    pub centroids: CentroidsFile,
    pub blocks: Vec<ClusterBlock>,
    pub objects_to_upload: Vec<ShardedObjectUpload>,
    pub clusters_reused: u64,
    pub clusters_rewritten: u64,
}

/// Clusters `docs` with K-Means and encodes SoA `centroids.bin` + 64-byte-aligned `postings.bin`
/// (with `QuantType::None`).
pub fn build_ivf_index(
    docs: &[IndexDocument],
    vector_dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
) -> Result<BuiltIvfIndex> {
    build_ivf_index_with_bq(
        docs,
        vector_dim,
        metric,
        config,
        false,
        DEFAULT_ROTATION_SEED,
    )
}

/// Clusters `docs` with K-Means and encodes `centroids.bin`, 64-byte-aligned `postings.bin`,
/// and optionally 1-bit RaBitQ `bq_codes.bin` (with Randomized FWHT enabled).
pub fn build_ivf_index_with_bq(
    docs: &[IndexDocument],
    vector_dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<BuiltIvfIndex> {
    build_ivf_index_with_bq_options(
        docs,
        vector_dim,
        metric,
        config,
        enable_bq,
        rotation_seed,
        true,
    )
}

/// Clusters `docs` with K-Means and encodes `centroids.bin`, 64-byte-aligned `postings.bin`,
/// and optionally 1-bit RaBitQ `bq_codes.bin`, with explicit control over `bq_rotation_enabled`
/// (default `true` in [`build_ivf_index_with_bq`]).
pub fn build_ivf_index_with_bq_options(
    docs: &[IndexDocument],
    vector_dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
    enable_bq: bool,
    rotation_seed: u64,
    bq_rotation_enabled: bool,
) -> Result<BuiltIvfIndex> {
    let dim_u32 = validate_build_inputs(docs, vector_dim)?;

    if docs.is_empty() {
        let quant_type = if enable_bq {
            QuantType::Rabitq1Bit
        } else {
            QuantType::None
        };
        let bq_padded_bits = if enable_bq {
            padded_bits_for_dim(vector_dim)?
        } else {
            0
        };
        let centroids = CentroidsFile {
            format_version: FORMAT_VERSION_V2,
            cluster_count: 0,
            vector_dim: dim_u32,
            metric,
            quant_type,
            storage_layout: StorageLayout::Monolithic,
            bq_padded_bits,
            bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
            directory: Vec::new(),
            centroids: Vec::new(),
            key_table: Vec::new(),
        };
        let centroids_bytes = Bytes::from(centroids.encode()?);
        let encoded_postings = PostingsFile::encode_blocks(&[])?;
        let bq_bytes = if enable_bq {
            let encoded_bq =
                BqCodesFile::encode_blocks(dim_u32, bq_padded_bits, rotation_seed, &[])?;
            Some(Bytes::from(encoded_bq.bytes))
        } else {
            None
        };
        return Ok(BuiltIvfIndex {
            cluster_count: 0,
            doc_count: 0,
            centroids_bytes,
            postings_bytes: Bytes::from(encoded_postings.bytes),
            bq_bytes,
            centroids,
            blocks: Vec::new(),
        });
    }

    let (kmeans, blocks) = build_ordered_cluster_blocks(docs, vector_dim, dim_u32, metric, config)?;
    let encoded_postings = PostingsFile::encode_blocks(&blocks)?;

    let (bq_bytes, bq_ranges, bq_padded_bits) = if enable_bq {
        let rotator =
            RabitqRotator::new_with_rotation(vector_dim, rotation_seed, bq_rotation_enabled)?;
        let padded_bits = rotator.padded_bits();
        let bq_blocks: Vec<_> = blocks
            .par_iter()
            .enumerate()
            .map(|(cid, block)| {
                let centroid = &kmeans.centroids[cid * vector_dim..(cid + 1) * vector_dim];
                rotator.quantize_cluster(metric, centroid, &block.internal_ids, &block.vectors)
            })
            .collect();
        let encoded_bq =
            BqCodesFile::encode_blocks(dim_u32, padded_bits, rotation_seed, &bq_blocks)?;
        (
            Some(Bytes::from(encoded_bq.bytes)),
            Some(encoded_bq.ranges),
            padded_bits,
        )
    } else {
        (None, None, 0)
    };

    let directory: Vec<ClusterDirectoryEntry> = blocks
        .iter()
        .enumerate()
        .map(|(cid, block)| {
            let pr = encoded_postings.ranges[cid];
            let (bq_offset, bq_len) = match bq_ranges.as_ref() {
                Some(r) => (r[cid].offset, r[cid].len as u32),
                None => (0, 0),
            };
            ClusterDirectoryEntry {
                cluster_id: block.cluster_id,
                doc_count: block.doc_count() as u32,
                postings_offset: pr.offset,
                postings_len: pr.len,
                bq_offset,
                bq_len,
                attr_offset_idx: cid as u32,
                postings_key_off: 0,
                postings_key_len: 0,
                bq_key_len: 0,
                bq_key_off: 0,
            }
        })
        .collect();

    let centroids = CentroidsFile {
        format_version: FORMAT_VERSION_V2,
        cluster_count: kmeans.cluster_count,
        vector_dim: dim_u32,
        metric,
        quant_type: if enable_bq {
            QuantType::Rabitq1Bit
        } else {
            QuantType::None
        },
        storage_layout: StorageLayout::Monolithic,
        bq_padded_bits,
        bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
        directory,
        centroids: kmeans.centroids,
        key_table: Vec::new(),
    };
    let centroids_bytes = Bytes::from(centroids.encode()?);

    Ok(BuiltIvfIndex {
        cluster_count: kmeans.cluster_count,
        doc_count: docs.len() as u64,
        centroids_bytes,
        postings_bytes: Bytes::from(encoded_postings.bytes),
        bq_bytes,
        centroids,
        blocks,
    })
}

/// Clusters `docs` with K-Means and encodes a v2 cluster-sharded index:
/// per-cluster immutable `namespaces/{ns}/clusters/{ulid}.{pst,bq}` objects plus v2 `centroids.bin`.
pub fn build_sharded_ivf_index(
    ns: &str,
    docs: &[IndexDocument],
    vector_dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
    enable_bq: bool,
    rotation_seed: u64,
) -> Result<BuiltShardedIvfIndex> {
    build_sharded_ivf_index_with_options(
        ns,
        docs,
        vector_dim,
        metric,
        config,
        enable_bq,
        rotation_seed,
        true,
    )
}

/// Clusters `docs` with K-Means and encodes a v2 cluster-sharded index with explicit control over
/// `bq_rotation_enabled` (default `true` in [`build_sharded_ivf_index`]).
#[allow(clippy::too_many_arguments)]
pub fn build_sharded_ivf_index_with_options(
    ns: &str,
    docs: &[IndexDocument],
    vector_dim: usize,
    metric: DistanceMetric,
    config: IvfBuildConfig,
    enable_bq: bool,
    rotation_seed: u64,
    bq_rotation_enabled: bool,
) -> Result<BuiltShardedIvfIndex> {
    let dim_u32 = validate_build_inputs(docs, vector_dim)?;

    if docs.is_empty() {
        let quant_type = if enable_bq {
            QuantType::Rabitq1Bit
        } else {
            QuantType::None
        };
        let bq_padded_bits = if enable_bq {
            padded_bits_for_dim(vector_dim)?
        } else {
            0
        };
        let centroids = CentroidsFile {
            format_version: FORMAT_VERSION_V2,
            cluster_count: 0,
            vector_dim: dim_u32,
            metric,
            quant_type,
            storage_layout: StorageLayout::ClusterSharded,
            bq_padded_bits,
            bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
            directory: Vec::new(),
            centroids: Vec::new(),
            key_table: Vec::new(),
        };
        let centroids_bytes = Bytes::from(centroids.encode()?);
        return Ok(BuiltShardedIvfIndex {
            cluster_count: 0,
            doc_count: 0,
            centroids_bytes,
            centroids,
            blocks: Vec::new(),
            objects_to_upload: Vec::new(),
            clusters_reused: 0,
            clusters_rewritten: 0,
        });
    }

    let (kmeans, blocks) = build_ordered_cluster_blocks(docs, vector_dim, dim_u32, metric, config)?;
    let cluster_count = kmeans.cluster_count as usize;

    let rotator = if enable_bq {
        Some(RabitqRotator::new_with_rotation(
            vector_dim,
            rotation_seed,
            bq_rotation_enabled,
        )?)
    } else {
        None
    };
    let bq_padded_bits = rotator.as_ref().map_or(0, |r| r.padded_bits());

    let cluster_ulids: Vec<String> = (0..cluster_count)
        .map(|_| Ulid::generate().to_string())
        .collect();

    let encoded_clusters = blocks
        .par_iter()
        .enumerate()
        .map(|(cid, block)| {
            let cluster_ulid = &cluster_ulids[cid];
            let pst_key = cluster_postings_key(ns, cluster_ulid);
            let (pst_bytes, pst_range) = PostingsFile::encode_single_cluster_v2(block)?;
            let pst_upload = ShardedObjectUpload {
                key: pst_key.clone(),
                bytes: Bytes::from(pst_bytes),
            };

            let (bq_upload, bq_key_opt, bq_offset, bq_len) = if let Some(ref rot) = rotator {
                let centroid = &kmeans.centroids[cid * vector_dim..(cid + 1) * vector_dim];
                let bq_block =
                    rot.quantize_cluster(metric, centroid, &block.internal_ids, &block.vectors);
                let (bq_bytes, bq_range) = BqCodesFile::encode_single_cluster_v2(
                    dim_u32,
                    bq_padded_bits,
                    rotation_seed,
                    &bq_block,
                )?;
                let bk = cluster_bq_key(ns, cluster_ulid);
                let upload = ShardedObjectUpload {
                    key: bk.clone(),
                    bytes: Bytes::from(bq_bytes),
                };
                let bq_len_u32 = u32::try_from(bq_range.len).map_err(|_| {
                    FloeError::InvalidQuery("BQ cluster block length exceeds u32".to_string())
                })?;
                (Some(upload), Some(bk), bq_range.offset, bq_len_u32)
            } else {
                (None, None, 0, 0)
            };

            let entry = ClusterDirectoryEntry {
                cluster_id: block.cluster_id,
                doc_count: block.doc_count() as u32,
                postings_offset: pst_range.offset,
                postings_len: pst_range.len,
                bq_offset,
                bq_len,
                attr_offset_idx: cid as u32,
                postings_key_off: 0,
                postings_key_len: 0,
                bq_key_len: 0,
                bq_key_off: 0,
            };

            Ok((pst_upload, bq_upload, pst_key, bq_key_opt, entry))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut directory = Vec::with_capacity(cluster_count);
    let mut postings_keys = Vec::with_capacity(cluster_count);
    let mut bq_keys = Vec::with_capacity(cluster_count);
    let mut objects_to_upload = Vec::with_capacity(cluster_count * if enable_bq { 2 } else { 1 });

    for (pst_upload, bq_upload, pst_key, bq_key_opt, entry) in encoded_clusters {
        objects_to_upload.push(pst_upload);
        if let Some(upload) = bq_upload {
            objects_to_upload.push(upload);
        }
        postings_keys.push(Some(pst_key));
        bq_keys.push(bq_key_opt);
        directory.push(entry);
    }

    let key_table = CentroidsFile::build_key_table(&mut directory, &postings_keys, &bq_keys)?;
    let centroids = CentroidsFile {
        format_version: FORMAT_VERSION_V2,
        cluster_count: kmeans.cluster_count,
        vector_dim: dim_u32,
        metric,
        quant_type: if enable_bq {
            QuantType::Rabitq1Bit
        } else {
            QuantType::None
        },
        storage_layout: StorageLayout::ClusterSharded,
        bq_padded_bits,
        bq_rotation_seed: if enable_bq { rotation_seed } else { 0 },
        directory,
        centroids: kmeans.centroids,
        key_table,
    };
    let centroids_bytes = Bytes::from(centroids.encode()?);

    Ok(BuiltShardedIvfIndex {
        cluster_count: kmeans.cluster_count,
        doc_count: docs.len() as u64,
        centroids_bytes,
        centroids,
        blocks,
        objects_to_upload,
        clusters_reused: 0,
        clusters_rewritten: kmeans.cluster_count as u64,
    })
}

fn validate_build_inputs(docs: &[IndexDocument], vector_dim: usize) -> Result<u32> {
    if vector_dim == 0 {
        return Err(FloeError::InvalidQuery(
            "vector_dim must be greater than 0".to_string(),
        ));
    }

    for doc in docs {
        if doc.vector.len() != vector_dim {
            return Err(FloeError::InvalidQuery(format!(
                "document '{}' vector_dim {} != expected {vector_dim}",
                doc.doc_id,
                doc.vector.len()
            )));
        }
    }

    u32::try_from(vector_dim)
        .map_err(|_| FloeError::InvalidQuery("vector_dim exceeds u32".to_string()))
}

fn build_ordered_cluster_blocks(
    docs: &[IndexDocument],
    vector_dim: usize,
    dim_u32: u32,
    metric: DistanceMetric,
    config: IvfBuildConfig,
) -> Result<(KMeansResult, Vec<ClusterBlock>)> {
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.par_sort_by(|&a, &b| docs[a].doc_id.cmp(&docs[b].doc_id));

    let mut flat_vectors = vec![0.0f32; docs.len() * vector_dim];
    flat_vectors
        .par_chunks_exact_mut(vector_dim)
        .zip(order.par_iter())
        .for_each(|(dst, &orig_idx)| {
            dst.copy_from_slice(&docs[orig_idx].vector);
        });

    let kmeans = fit_kmeans(&flat_vectors, vector_dim, metric, config)?;
    drop(flat_vectors);

    let cluster_count = kmeans.cluster_count as usize;
    let mut offsets = vec![0usize; cluster_count + 1];
    let mut running = 0usize;
    for (cid, &sz) in kmeans.cluster_sizes.iter().enumerate() {
        offsets[cid] = running;
        running += sz as usize;
    }
    offsets[cluster_count] = running;

    let mut cursors = offsets[..cluster_count].to_vec();
    let mut member_internal_ids = vec![0u32; docs.len()];
    for (internal_id, &cid_u32) in kmeans.assignments.iter().enumerate() {
        let cid = cid_u32 as usize;
        member_internal_ids[cursors[cid]] = internal_id as u32;
        cursors[cid] += 1;
    }

    let blocks: Vec<ClusterBlock> = (0..cluster_count)
        .into_par_iter()
        .map(|cid| {
            let start = offsets[cid];
            let end = offsets[cid + 1];
            let cap = end - start;
            let mut internal_ids = Vec::with_capacity(cap);
            let mut wal_seqs = Vec::with_capacity(cap);
            let mut vectors = Vec::with_capacity(cap * vector_dim);
            let mut doc_ids = Vec::with_capacity(cap);
            let mut attributes = Vec::with_capacity(cap);

            for &internal_id in &member_internal_ids[start..end] {
                let orig_idx = order[internal_id as usize];
                let doc = &docs[orig_idx];
                internal_ids.push(internal_id);
                wal_seqs.push(doc.wal_seq);
                vectors.extend_from_slice(&doc.vector);
                doc_ids.push(doc.doc_id.clone());
                attributes.push(doc.attributes.clone());
            }

            ClusterBlock {
                cluster_id: cid as u32,
                vector_dim: dim_u32,
                flags: 0,
                internal_ids,
                wal_seqs,
                vectors,
                doc_ids,
                attributes,
            }
        })
        .collect();

    Ok((kmeans, blocks))
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use super::*;

    #[test]
    fn parallel_sharded_and_monolithic_builders_are_consistent() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xB1D_0001);
        let dim = 64usize;
        let n = 400usize;
        let docs: Vec<IndexDocument> = (0..n)
            .map(|i| {
                let mut attrs = BTreeMap::new();
                attrs.insert("idx".to_string(), AttrValue::Int(i as i64));
                IndexDocument {
                    doc_id: format!("doc-{:04}", (i * 37) % n),
                    wal_seq: (i as u64) + 1,
                    vector: (0..dim)
                        .map(|_| rng.random_range(-1.0f32..1.0f32))
                        .collect(),
                    attributes: attrs,
                }
            })
            .collect();

        let cfg = IvfBuildConfig {
            cluster_count: Some(16),
            max_iters: 10,
            seed: 99,
        };

        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::DotProduct,
        ] {
            let mono =
                build_ivf_index_with_bq(&docs, dim, metric, cfg, true, DEFAULT_ROTATION_SEED)
                    .unwrap();
            let sharded = build_sharded_ivf_index(
                "test_ns",
                &docs,
                dim,
                metric,
                cfg,
                true,
                DEFAULT_ROTATION_SEED,
            )
            .unwrap();

            assert_eq!(mono.cluster_count, 16);
            assert_eq!(sharded.cluster_count, 16);
            assert_eq!(mono.doc_count, n as u64);
            assert_eq!(sharded.doc_count, n as u64);
            assert_eq!(mono.blocks, sharded.blocks);
            assert_eq!(mono.centroids.centroids, sharded.centroids.centroids);
            assert_eq!(sharded.objects_to_upload.len(), 32);
            assert_eq!(sharded.clusters_rewritten, 16);
            assert_eq!(sharded.clusters_reused, 0);
        }
    }
}
