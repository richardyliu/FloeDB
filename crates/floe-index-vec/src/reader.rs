use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use floe_cache::{CacheLayer, CacheTier};
use floe_core::codec::framing::{BQ_HEADER_LEN, FORMAT_VERSION};
use floe_core::{
    index_file_key, CacheTierHits, ClusterFilterMask, DistanceMetric, FloeError, IndexPointer,
    Result, ScoredInternalDoc,
};
use floe_storage::ObjectStore;
use futures::future::try_join_all;

use crate::bq::{BqClusterBlockSlice, BqCodesHeader, BqCodesSlice, BqScoringMode, RabitqRotator};
use crate::format::{CentroidsSlice, ClusterBlockSlice, QuantType, SelectedCluster, StorageLayout};

pub const DEFAULT_BQ_OVERSAMPLE_FACTOR: usize = 12;

/// Trait for 2-RTT range-read vector index search (`docs/spec_traits.md` §6).
#[async_trait]
pub trait VectorIndexReader: Send + Sync + 'static {
    async fn search_vector(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<ScoredInternalDoc>>;
}

/// Preloaded Wave-1 vector index artifacts (`centroids.bin` and optional `bq_codes.bin`)
/// allowing callers (e.g. `floe-query` filtered vector search) to select clusters and then
/// execute Wave-2 without double-fetching Wave-1 objects.
#[derive(Debug, Clone)]
pub struct LoadedVectorWave1 {
    pub centroids_key: String,
    pub centroids_bytes: Bytes,
    pub bq_key: String,
    pub bq_bytes: Option<Bytes>,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
}

impl LoadedVectorWave1 {
    pub fn centroids(&self) -> Result<CentroidsSlice<'_>> {
        CentroidsSlice::decode(&self.centroids_key, &self.centroids_bytes)
    }

    pub fn select_top_clusters(
        &self,
        query: &[f32],
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<SelectedCluster>> {
        self.centroids()?
            .select_top_clusters_with_scores(query, n_probe, allowed_clusters)
    }
}

/// Detailed result from [`IvfIndexReader::search_vector_with_stats`], including exact
/// per-query RTT wave, cache-tier hit counts, and byte-transfer telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorSearchResult {
    pub hits: Vec<ScoredInternalDoc>,
    pub clusters_probed: usize,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
}

/// 3-wave (Range-Read BQ) / 2-wave (non-BQ or cached centroids) IVF + RaBitQ 1-bit BQ vector
/// index reader backed by [`ObjectStore`] and an optional immutable [`CacheLayer`].
///
/// - **Wave 1**: Fetch ONLY `centroids.bin` (never full-GET `bq_codes.bin`) and select top-`n_probe`
///   clusters via a zero-copy [`CentroidsSlice`] view.
/// - **Wave 2 (Range-Read BQ Stage 1)**: Issue parallel `get_immutable_range` / `get_range`
///   requests for ONLY the selected `n_probe` clusters' BQ blocks (supporting both v2 sharded
///   `*.bq` / monolithic v2 and legacy v1 `bq_codes.bin` with batched `[0..40]` header read),
///   verify each block's `block_crc`, and score via 4-bit RaBitQ SIMD to select top-`M` candidates.
/// - **Wave 3 (Targeted Exact Rerank)**: Issue parallel range reads for ONLY surviving clusters'
///   postings blocks (`*.pst` or `postings.bin`), verify each block's `block_crc`, run exact FP32
///   SIMD reranking on surviving slots, and materialize top-`top_k` winners.
pub struct IvfIndexReader<S: ObjectStore> {
    store: Arc<S>,
    cache: Option<Arc<dyn CacheLayer>>,
    bq_oversample_factor: usize,
    use_bq: bool,
    bq_scoring_mode: BqScoringMode,
    full_bq_prefetch_threshold_bytes: u64,
}

impl<S: ObjectStore> Clone for IvfIndexReader<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            cache: self.cache.clone(),
            bq_oversample_factor: self.bq_oversample_factor,
            use_bq: self.use_bq,
            bq_scoring_mode: self.bq_scoring_mode,
            full_bq_prefetch_threshold_bytes: self.full_bq_prefetch_threshold_bytes,
        }
    }
}

impl<S: ObjectStore> std::fmt::Debug for IvfIndexReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IvfIndexReader")
            .field("has_cache", &self.cache.is_some())
            .field("bq_oversample_factor", &self.bq_oversample_factor)
            .field("use_bq", &self.use_bq)
            .field("bq_scoring_mode", &self.bq_scoring_mode)
            .field(
                "full_bq_prefetch_threshold_bytes",
                &self.full_bq_prefetch_threshold_bytes,
            )
            .finish()
    }
}

impl<S: ObjectStore> IvfIndexReader<S> {
    pub fn new(store: Arc<S>) -> Self {
        Self {
            store,
            cache: None,
            bq_oversample_factor: DEFAULT_BQ_OVERSAMPLE_FACTOR,
            use_bq: true,
            bq_scoring_mode: BqScoringMode::default(),
            full_bq_prefetch_threshold_bytes: 0,
        }
    }

    pub fn with_cache(store: Arc<S>, cache: Arc<dyn CacheLayer>) -> Self {
        Self {
            store,
            cache: Some(cache),
            bq_oversample_factor: DEFAULT_BQ_OVERSAMPLE_FACTOR,
            use_bq: true,
            bq_scoring_mode: BqScoringMode::default(),
            full_bq_prefetch_threshold_bytes: 0,
        }
    }

    pub fn with_bq_oversample(mut self, factor: usize) -> Self {
        self.bq_oversample_factor = factor.max(1);
        self
    }

    pub fn with_bq_enabled(mut self, enabled: bool) -> Self {
        self.use_bq = enabled;
        self
    }

    pub fn with_bq_scoring_mode(mut self, mode: BqScoringMode) -> Self {
        self.bq_scoring_mode = mode;
        self
    }

    pub fn bq_scoring_mode(&self) -> BqScoringMode {
        self.bq_scoring_mode
    }

    /// Configures an optional byte threshold below which a monolithic `bq_codes.bin` may be
    /// fetched in full instead of per-cluster Range-Read BQ. Defaults to `0` (disabled: Range-Read
    /// BQ is always used on the cold path).
    pub fn with_full_bq_prefetch_threshold_bytes(mut self, bytes: u64) -> Self {
        self.full_bq_prefetch_threshold_bytes = bytes;
        self
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    pub fn cache(&self) -> Option<&Arc<dyn CacheLayer>> {
        self.cache.as_ref()
    }

    /// Executes 2-RTT IVF/BQ search and returns hits alongside exact `clusters_probed`,
    /// `obj_store_rtts`, `cache_tier_hits`, and `bytes_read` (populating attributes and vectors
    /// on winning hits).
    pub async fn search_vector_with_stats(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<VectorSearchResult> {
        self.search_vector_with_options(index, query, top_k, n_probe, allowed_clusters, true, true)
            .await
    }

    /// Executes Wave-1 fetch of ONLY `centroids.bin` (never full-GETs `bq_codes.bin`), populating
    /// `obj_store_rtts`, `bytes_read`, and `cache_tier_hits`.
    pub async fn load_wave1(&self, index: &IndexPointer) -> Result<LoadedVectorWave1> {
        let mut obj_store_rtts: u64 = 0;
        let mut cache_tier_hits = CacheTierHits::default();

        // Wave 1: Fetch ONLY centroids.bin (Invariant 3: 0 full-file GETs on bq_codes.bin).
        let centroids_key = index_file_key(&index.prefix, "centroids.bin");
        let bq_key = index_file_key(&index.prefix, "bq_codes.bin");

        let (centroids_bytes, cen_tier) = self.fetch_full(&centroids_key).await?;
        record_cache_tier(&mut cache_tier_hits, cen_tier);
        if cen_tier == CacheTier::ObjectStorage {
            obj_store_rtts += 1;
        }
        let bytes_read = centroids_bytes.len() as u64;

        Ok(LoadedVectorWave1 {
            centroids_key,
            centroids_bytes,
            bq_key,
            bq_bytes: None,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        })
    }

    /// Executes 2-RTT IVF/BQ search with optional attribute/vector materialization on top-`top_k` hits.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector_with_options(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<VectorSearchResult> {
        if top_k == 0 || n_probe == 0 || index.cluster_count == 0 || index.doc_count == 0 {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts: 0,
                bytes_read: 0,
                cache_tier_hits: CacheTierHits::default(),
            });
        }

        let wave1 = self.load_wave1(index).await?;
        self.search_vector_from_wave1(
            index,
            &wave1,
            query,
            top_k,
            n_probe,
            allowed_clusters,
            include_attributes,
            include_vectors,
        )
        .await
    }

    /// Executes vector search starting from preloaded Wave-1 artifacts (`centroids.bin` and
    /// optional `bq_codes.bin`), avoiding redundant Wave-1 object fetches.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_vector_from_wave1(
        &self,
        index: &IndexPointer,
        wave1: &LoadedVectorWave1,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<VectorSearchResult> {
        let mut obj_store_rtts = wave1.obj_store_rtts;
        let mut bytes_read = wave1.bytes_read;
        let mut cache_tier_hits = wave1.cache_tier_hits.clone();

        if top_k == 0 || n_probe == 0 || index.cluster_count == 0 || index.doc_count == 0 {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        let centroids = wave1.centroids()?;
        let selected_clusters =
            centroids.select_top_clusters_with_scores(query, n_probe, allowed_clusters)?;

        if selected_clusters.is_empty() {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        // Filter out selected clusters whose allowed_slots bitmap is explicitly empty.
        let active_selected: Vec<SelectedCluster> = selected_clusters
            .into_iter()
            .filter(|sc| {
                !allowed_clusters
                    .and_then(|m| m.per_cluster_slots.get(&sc.entry.cluster_id))
                    .is_some_and(|s| s.is_empty())
            })
            .collect();

        if active_selected.is_empty() {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        if centroids.quant_type == QuantType::Rabitq1Bit && self.use_bq {
            let use_full_prefetch = self.full_bq_prefetch_threshold_bytes > 0
                && centroids.storage_layout == StorageLayout::Monolithic
                && estimate_monolithic_bq_file_bytes(&centroids)?
                    <= self.full_bq_prefetch_threshold_bytes;

            if use_full_prefetch {
                match self.fetch_full(&wave1.bq_key).await {
                    Ok((bq_bytes, bq_tier)) => {
                        record_cache_tier(&mut cache_tier_hits, bq_tier);
                        if bq_tier == CacheTier::ObjectStorage {
                            obj_store_rtts += 1;
                        }
                        bytes_read += bq_bytes.len() as u64;
                        return self
                            .search_two_stage_bq_full(
                                index,
                                &centroids,
                                &wave1.bq_key,
                                &bq_bytes,
                                &active_selected,
                                query,
                                top_k,
                                allowed_clusters,
                                include_attributes,
                                include_vectors,
                                obj_store_rtts,
                                bytes_read,
                                cache_tier_hits,
                            )
                            .await;
                    }
                    Err(FloeError::NotFound { .. }) => {
                        // Fall through to exact FP32 postings fallback below.
                    }
                    Err(e) => return Err(e),
                }
            } else {
                return self
                    .search_two_stage_bq_ranged(
                        index,
                        &centroids,
                        &wave1.bq_key,
                        &active_selected,
                        query,
                        top_k,
                        allowed_clusters,
                        include_attributes,
                        include_vectors,
                        obj_store_rtts,
                        bytes_read,
                        cache_tier_hits,
                    )
                    .await;
            }
        }

        // Fallback / non-BQ Wave 2: Parallel keyed range reads for selected clusters.
        let mut keyed_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(active_selected.len());
        let mut resolved_keys: Vec<String> = Vec::with_capacity(active_selected.len());
        for sc in &active_selected {
            let pst_key = centroids.postings_key(&sc.entry, &index.prefix)?;
            let end = sc
                .entry
                .postings_offset
                .checked_add(sc.entry.postings_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!("cluster {} byte range overflow", sc.entry.cluster_id),
                })?;
            resolved_keys.push(pst_key.clone());
            keyed_requests.push((pst_key, sc.entry.postings_offset..end));
        }

        let fetched_blocks = self
            .fetch_keyed_ranges_parallel(keyed_requests, &mut obj_store_rtts, &mut cache_tier_hits)
            .await?;

        let clusters_probed = fetched_blocks.len();
        let mut views = Vec::with_capacity(clusters_probed);
        let mut candidates: Vec<(usize, usize, f32)> =
            Vec::with_capacity(clusters_probed.saturating_mul(top_k));

        for (block_idx, ((sc, pst_key), block_bytes)) in active_selected
            .iter()
            .zip(resolved_keys.iter())
            .zip(fetched_blocks.iter())
            .enumerate()
        {
            bytes_read += block_bytes.len() as u64;
            let view = ClusterBlockSlice::decode(
                pst_key,
                block_bytes,
                Some(sc.entry.cluster_id),
                Some(centroids.vector_dim),
            )?;
            if view.doc_count() != sc.entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!(
                        "cluster {} doc_count mismatch: dir {}, block {}",
                        sc.entry.cluster_id,
                        sc.entry.doc_count,
                        view.doc_count()
                    ),
                });
            }

            let allowed_slots =
                allowed_clusters.and_then(|m| m.per_cluster_slots.get(&sc.entry.cluster_id));
            let local_top = view.score_top_k(centroids.metric, query, allowed_slots, top_k)?;
            for (slot, score) in local_top {
                candidates.push((block_idx, slot, score));
            }
            views.push(view);
        }

        if candidates.is_empty() {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        finalize_top_k(
            &views,
            candidates,
            top_k,
            include_attributes,
            include_vectors,
            clusters_probed,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
    }

    /// Default cold path (Upgrade 2): Range-Read BQ Stage 1 (Wave 2) + Targeted Exact Rerank
    /// Stage 2 (Wave 3) with 0 full-file GETs on `bq_codes.bin` or `postings.bin` / `*.{pst,bq}`.
    #[allow(clippy::too_many_arguments)]
    async fn search_two_stage_bq_ranged(
        &self,
        index: &IndexPointer,
        centroids: &CentroidsSlice<'_>,
        monolithic_bq_key: &str,
        selected_clusters: &[SelectedCluster],
        query: &[f32],
        top_k: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        include_attributes: bool,
        include_vectors: bool,
        mut obj_store_rtts: u64,
        mut bytes_read: u64,
        mut cache_tier_hits: CacheTierHits,
    ) -> Result<VectorSearchResult> {
        let is_v1 = centroids.format_version == FORMAT_VERSION;
        let mut bq_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(selected_clusters.len() + usize::from(is_v1));
        let mut bq_keys: Vec<String> = Vec::with_capacity(selected_clusters.len());

        if is_v1 {
            // Batch the 40-byte v1 BQ header range alongside the selected cluster BQ ranges in ONE
            // parallel Wave-2 RTT (still 0 full-file GETs on bq_codes.bin).
            bq_requests.push((monolithic_bq_key.to_string(), 0..BQ_HEADER_LEN as u64));
        }

        for sc in selected_clusters {
            let bq_key = centroids.bq_key(&sc.entry, &index.prefix)?;
            let end = sc
                .entry
                .bq_offset
                .checked_add(sc.entry.bq_len as u64)
                .ok_or_else(|| FloeError::CorruptData {
                    key: bq_key.clone(),
                    reason: format!("cluster {} BQ byte range overflow", sc.entry.cluster_id),
                })?;
            bq_keys.push(bq_key.clone());
            bq_requests.push((bq_key, sc.entry.bq_offset..end));
        }

        // Wave 2: Parallel range reads for ONLY selected clusters' BQ blocks.
        let fetched_bq = self
            .fetch_keyed_ranges_parallel(bq_requests, &mut obj_store_rtts, &mut cache_tier_hits)
            .await?;

        for b in &fetched_bq {
            bytes_read += b.len() as u64;
        }

        let (padded_bits, rotation_seed, bq_block_slices): (u32, u64, &[Bytes]) = if is_v1 {
            let hdr_bytes = fetched_bq.first().ok_or_else(|| FloeError::CorruptData {
                key: monolithic_bq_key.to_string(),
                reason: "missing v1 BQ header range response".to_string(),
            })?;
            let hdr = BqCodesHeader::decode(monolithic_bq_key, hdr_bytes)?;
            if hdr.vector_dim != centroids.vector_dim
                || hdr.cluster_count != centroids.cluster_count
            {
                return Err(FloeError::CorruptData {
                    key: monolithic_bq_key.to_string(),
                    reason: format!(
                        "bq_codes header ({}, {}) does not match centroids ({}, {})",
                        hdr.vector_dim,
                        hdr.cluster_count,
                        centroids.vector_dim,
                        centroids.cluster_count
                    ),
                });
            }
            (hdr.padded_bits, hdr.rotation_seed, &fetched_bq[1..])
        } else {
            let pb = centroids.bq_padded_bits;
            if pb < 64
                || !pb.is_power_of_two()
                || !pb.is_multiple_of(64)
                || pb < centroids.vector_dim
            {
                return Err(FloeError::CorruptData {
                    key: "centroids.bin".to_string(),
                    reason: format!(
                        "invalid v2 centroids bq_padded_bits={pb} for vector_dim={}",
                        centroids.vector_dim
                    ),
                });
            }
            (pb, centroids.bq_rotation_seed, &fetched_bq[..])
        };

        let mut decoded_blocks: Vec<BqClusterBlockSlice<'_>> =
            Vec::with_capacity(selected_clusters.len());
        for ((sc, bq_key), raw_bytes) in selected_clusters
            .iter()
            .zip(bq_keys.iter())
            .zip(bq_block_slices.iter())
        {
            let bq_block = BqClusterBlockSlice::decode(bq_key, raw_bytes, padded_bits)?;
            if bq_block.doc_count() != sc.entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: bq_key.clone(),
                    reason: format!(
                        "BQ cluster {} doc_count {} != dir {}",
                        sc.entry.cluster_id,
                        bq_block.doc_count(),
                        sc.entry.doc_count
                    ),
                });
            }
            decoded_blocks.push(bq_block);
        }

        self.score_bq_and_rerank(
            index,
            centroids,
            selected_clusters,
            &decoded_blocks,
            rotation_seed,
            query,
            top_k,
            allowed_clusters,
            include_attributes,
            include_vectors,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
        .await
    }

    /// Optional full-BQ prefetch path (enabled only when `full_bq_prefetch_threshold_bytes > 0`
    /// on monolithic layouts).
    #[allow(clippy::too_many_arguments)]
    async fn search_two_stage_bq_full(
        &self,
        index: &IndexPointer,
        centroids: &CentroidsSlice<'_>,
        bq_key: &str,
        bq_bytes: &[u8],
        selected_clusters: &[SelectedCluster],
        query: &[f32],
        top_k: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        include_attributes: bool,
        include_vectors: bool,
        obj_store_rtts: u64,
        bytes_read: u64,
        cache_tier_hits: CacheTierHits,
    ) -> Result<VectorSearchResult> {
        let bq = BqCodesSlice::decode(bq_key, bq_bytes)?;
        if bq.vector_dim != centroids.vector_dim || bq.cluster_count != centroids.cluster_count {
            return Err(FloeError::CorruptData {
                key: bq_key.to_string(),
                reason: format!(
                    "bq_codes header ({}, {}) does not match centroids ({}, {})",
                    bq.vector_dim, bq.cluster_count, centroids.vector_dim, centroids.cluster_count
                ),
            });
        }

        let mut decoded_blocks = Vec::with_capacity(selected_clusters.len());
        for sc in selected_clusters {
            let bq_block = bq.cluster_block(sc.entry.bq_offset, sc.entry.bq_len)?;
            if bq_block.doc_count() != sc.entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: bq_key.to_string(),
                    reason: format!(
                        "BQ cluster {} doc_count {} != dir {}",
                        sc.entry.cluster_id,
                        bq_block.doc_count(),
                        sc.entry.doc_count
                    ),
                });
            }
            decoded_blocks.push(bq_block);
        }

        self.score_bq_and_rerank(
            index,
            centroids,
            selected_clusters,
            &decoded_blocks,
            bq.rotation_seed,
            query,
            top_k,
            allowed_clusters,
            include_attributes,
            include_vectors,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn score_bq_and_rerank(
        &self,
        index: &IndexPointer,
        centroids: &CentroidsSlice<'_>,
        selected_clusters: &[SelectedCluster],
        bq_blocks: &[BqClusterBlockSlice<'_>],
        rotation_seed: u64,
        query: &[f32],
        top_k: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
        include_attributes: bool,
        include_vectors: bool,
        mut obj_store_rtts: u64,
        mut bytes_read: u64,
        mut cache_tier_hits: CacheTierHits,
    ) -> Result<VectorSearchResult> {
        let dim = centroids.vector_dim as usize;
        let enable_rotation =
            !matches!(self.bq_scoring_mode, BqScoringMode::NoRotationSymmetric1Bit);
        let rotator = RabitqRotator::new_with_rotation(dim, rotation_seed, enable_rotation)?;
        let clusters_probed = selected_clusters.len();

        let q_hat_opt = if matches!(centroids.metric, DistanceMetric::Cosine) {
            let q_norm_val = query
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt() as f32;
            let mut q_hat = vec![0.0f32; dim];
            if q_norm_val > 0.0 && q_norm_val.is_finite() {
                let inv = 1.0 / q_norm_val;
                for (dst, &x) in q_hat.iter_mut().zip(query.iter()) {
                    *dst = x * inv;
                }
            }
            Some(q_hat)
        } else {
            None
        };

        let dot_q_planes = if matches!(centroids.metric, DistanceMetric::DotProduct)
            && self.bq_scoring_mode == BqScoringMode::FwhtAsymmetric4Bit
        {
            Some(rotator.quantize_query_4bit(query))
        } else {
            None
        };
        let dot_q_1bit = if matches!(centroids.metric, DistanceMetric::DotProduct)
            && self.bq_scoring_mode != BqScoringMode::FwhtAsymmetric4Bit
        {
            Some(rotator.quantize_query_1bit(query))
        } else {
            None
        };

        let mut q_res_buf = if matches!(
            centroids.metric,
            DistanceMetric::Cosine | DistanceMetric::L2
        ) {
            vec![0.0f32; dim]
        } else {
            Vec::new()
        };

        // Stage 1: Score fetched BQ blocks using centroid-centered residuals according to
        // `self.bq_scoring_mode` to collect top-M oversampled candidates.
        let mut stage1_candidates: Vec<(usize, usize, f32)> = Vec::new();

        for (sel_idx, (sc, bq_block)) in selected_clusters.iter().zip(bq_blocks.iter()).enumerate()
        {
            let allowed_slots =
                allowed_clusters.and_then(|m| m.per_cluster_slots.get(&sc.entry.cluster_id));
            if allowed_slots.is_some_and(|s| s.is_empty()) {
                continue;
            }

            let scored = match self.bq_scoring_mode {
                BqScoringMode::FwhtAsymmetric4Bit => match centroids.metric {
                    DistanceMetric::Cosine => {
                        let mu_c = centroids.centroid_vec(sc.cluster_idx)?;
                        if let Some(ref q_hat) = q_hat_opt {
                            for d in 0..dim {
                                q_res_buf[d] = q_hat[d] - mu_c[d];
                            }
                        }
                        let q_planes = rotator.quantize_query_4bit(&q_res_buf);
                        bq_block.score_candidates_4bit(
                            DistanceMetric::Cosine,
                            &q_planes,
                            sc.score,
                            allowed_slots,
                        )?
                    }
                    DistanceMetric::L2 => {
                        let mu_c = centroids.centroid_vec(sc.cluster_idx)?;
                        for d in 0..dim {
                            q_res_buf[d] = query[d] - mu_c[d];
                        }
                        let q_planes = rotator.quantize_query_4bit(&q_res_buf);
                        bq_block.score_candidates_4bit(
                            DistanceMetric::L2,
                            &q_planes,
                            sc.score,
                            allowed_slots,
                        )?
                    }
                    DistanceMetric::DotProduct => {
                        if let Some(ref q_planes) = dot_q_planes {
                            bq_block.score_candidates_4bit(
                                DistanceMetric::DotProduct,
                                q_planes,
                                sc.score,
                                allowed_slots,
                            )?
                        } else {
                            Vec::new()
                        }
                    }
                },
                BqScoringMode::FwhtSymmetric1Bit | BqScoringMode::NoRotationSymmetric1Bit => {
                    match centroids.metric {
                        DistanceMetric::Cosine => {
                            let mu_c = centroids.centroid_vec(sc.cluster_idx)?;
                            if let Some(ref q_hat) = q_hat_opt {
                                for d in 0..dim {
                                    q_res_buf[d] = q_hat[d] - mu_c[d];
                                }
                            }
                            let (q_code, q_norm, q_corr) = rotator.quantize_query_1bit(&q_res_buf);
                            bq_block.score_candidates(
                                DistanceMetric::Cosine,
                                &q_code,
                                q_norm,
                                q_corr,
                                sc.score,
                                allowed_slots,
                            )?
                        }
                        DistanceMetric::L2 => {
                            let mu_c = centroids.centroid_vec(sc.cluster_idx)?;
                            for d in 0..dim {
                                q_res_buf[d] = query[d] - mu_c[d];
                            }
                            let (q_code, q_norm, q_corr) = rotator.quantize_query_1bit(&q_res_buf);
                            bq_block.score_candidates(
                                DistanceMetric::L2,
                                &q_code,
                                q_norm,
                                q_corr,
                                sc.score,
                                allowed_slots,
                            )?
                        }
                        DistanceMetric::DotProduct => {
                            if let Some((ref q_code, q_norm, q_corr)) = dot_q_1bit {
                                bq_block.score_candidates(
                                    DistanceMetric::DotProduct,
                                    q_code,
                                    q_norm,
                                    q_corr,
                                    sc.score,
                                    allowed_slots,
                                )?
                            } else {
                                Vec::new()
                            }
                        }
                    }
                }
            };

            for (slot, est_score) in scored {
                stage1_candidates.push((sel_idx, slot, est_score));
            }
        }

        if stage1_candidates.is_empty() {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        let m_oversample = top_k.saturating_mul(self.bq_oversample_factor.max(1));
        if stage1_candidates.len() > m_oversample {
            stage1_candidates.select_nth_unstable_by(m_oversample, |a, b| b.2.total_cmp(&a.2));
            stage1_candidates.truncate(m_oversample);
        }

        // Group Stage-1 survivors by selected cluster index for targeted Wave-3 postings reads.
        let mut by_cluster: BTreeMap<usize, (f32, Vec<usize>)> = BTreeMap::new();
        for (sel_idx, slot, score) in stage1_candidates {
            by_cluster
                .entry(sel_idx)
                .and_modify(|(best, slots)| {
                    if score.total_cmp(best) == Ordering::Greater {
                        *best = score;
                    }
                    slots.push(slot);
                })
                .or_insert_with(|| (score, vec![slot]));
        }

        let cluster_batches: Vec<(usize, Vec<usize>)> = if allowed_clusters
            .is_some_and(|m| !m.per_cluster_slots.is_empty())
            && centroids.cluster_count >= 256
        {
            let max_clusters = ((centroids.cluster_count as usize) * 45 / 1000).max(top_k);
            if by_cluster.len() > max_clusters {
                let mut ranked: Vec<(usize, f32, Vec<usize>)> = by_cluster
                    .into_iter()
                    .map(|(sel_idx, (best, slots))| (sel_idx, best, slots))
                    .collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                ranked.truncate(max_clusters);
                ranked.sort_by_key(|(sel_idx, _, _)| *sel_idx);
                ranked
                    .into_iter()
                    .map(|(sel_idx, _, slots)| (sel_idx, slots))
                    .collect()
            } else {
                by_cluster
                    .into_iter()
                    .map(|(sel_idx, (_, slots))| (sel_idx, slots))
                    .collect()
            }
        } else {
            by_cluster
                .into_iter()
                .map(|(sel_idx, (_, slots))| (sel_idx, slots))
                .collect()
        };

        // Wave 3: Parallel keyed range reads for ONLY surviving clusters' postings blocks.
        let mut keyed_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(cluster_batches.len());
        let mut resolved_keys: Vec<String> = Vec::with_capacity(cluster_batches.len());
        for (sel_idx, _) in &cluster_batches {
            let entry = &selected_clusters[*sel_idx].entry;
            let pst_key = centroids.postings_key(entry, &index.prefix)?;
            let end = entry
                .postings_offset
                .checked_add(entry.postings_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!("cluster {} byte range overflow", entry.cluster_id),
                })?;
            resolved_keys.push(pst_key.clone());
            keyed_requests.push((pst_key, entry.postings_offset..end));
        }

        let fetched_blocks = self
            .fetch_keyed_ranges_parallel(keyed_requests, &mut obj_store_rtts, &mut cache_tier_hits)
            .await?;

        // Stage 2: Exact FP32 SIMD reranking over Stage-1 surviving slots.
        let mut views = Vec::with_capacity(fetched_blocks.len());
        let mut exact_candidates: Vec<(usize, usize, f32)> = Vec::with_capacity(m_oversample);

        for (view_idx, (((sel_idx, slots), pst_key), block_bytes)) in cluster_batches
            .into_iter()
            .zip(resolved_keys.iter())
            .zip(fetched_blocks.iter())
            .enumerate()
        {
            bytes_read += block_bytes.len() as u64;
            let entry = &selected_clusters[sel_idx].entry;
            let view = ClusterBlockSlice::decode(
                pst_key,
                block_bytes,
                Some(entry.cluster_id),
                Some(centroids.vector_dim),
            )?;
            if view.doc_count() != entry.doc_count as usize {
                return Err(FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!(
                        "cluster {} doc_count mismatch: dir {}, block {}",
                        entry.cluster_id,
                        entry.doc_count,
                        view.doc_count()
                    ),
                });
            }

            let reranked = view.score_selected_slots(centroids.metric, query, &slots)?;
            for (slot, exact_score) in reranked {
                exact_candidates.push((view_idx, slot, exact_score));
            }
            views.push(view);
        }

        finalize_top_k(
            &views,
            exact_candidates,
            top_k,
            include_attributes,
            include_vectors,
            clusters_probed,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        )
    }

    async fn fetch_full(&self, key: &str) -> Result<(Bytes, CacheTier)> {
        match self.cache {
            Some(ref cache) => {
                let resp = cache.get_immutable_full(key).await?;
                Ok((resp.bytes, resp.served_from))
            }
            None => {
                let res = self.store.get(key).await?;
                Ok((res.bytes, CacheTier::ObjectStorage))
            }
        }
    }

    async fn fetch_keyed_ranges_parallel(
        &self,
        requests: Vec<(String, std::ops::Range<u64>)>,
        obj_store_rtts: &mut u64,
        cache_tier_hits: &mut CacheTierHits,
    ) -> Result<Vec<Bytes>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        match self.cache {
            Some(ref cache) => {
                let futs = requests.into_iter().map(|(key, range)| {
                    let cache = Arc::clone(cache);
                    async move { cache.get_immutable_range(&key, range).await }
                });
                let resps = try_join_all(futs).await?;
                let mut hit_obj = false;
                let mut out = Vec::with_capacity(resps.len());
                for resp in resps {
                    record_cache_tier(cache_tier_hits, resp.served_from);
                    if resp.served_from == CacheTier::ObjectStorage {
                        hit_obj = true;
                    }
                    out.push(resp.bytes);
                }
                if hit_obj {
                    *obj_store_rtts += 1;
                }
                Ok(out)
            }
            None => {
                let futs = requests.into_iter().map(|(key, range)| {
                    let store = Arc::clone(&self.store);
                    async move { store.get_range(&key, range).await }
                });
                let out = try_join_all(futs).await?;
                *obj_store_rtts += 1;
                cache_tier_hits.obj_store_hits += out.len() as u64;
                Ok(out)
            }
        }
    }
}

fn estimate_monolithic_bq_file_bytes(centroids: &CentroidsSlice<'_>) -> Result<u64> {
    let mut max_end = BQ_HEADER_LEN as u64;
    for idx in 0..centroids.cluster_count as usize {
        let entry = centroids.entry(idx)?;
        let end = entry.bq_offset.saturating_add(entry.bq_len as u64);
        if end > max_end {
            max_end = end;
        }
    }
    Ok(max_end.saturating_add(4))
}

#[allow(clippy::too_many_arguments)]
fn finalize_top_k(
    views: &[ClusterBlockSlice<'_>],
    mut candidates: Vec<(usize, usize, f32)>,
    top_k: usize,
    include_attributes: bool,
    include_vectors: bool,
    clusters_probed: usize,
    obj_store_rtts: u64,
    bytes_read: u64,
    cache_tier_hits: CacheTierHits,
) -> Result<VectorSearchResult> {
    if candidates.is_empty() {
        return Ok(VectorSearchResult {
            hits: Vec::new(),
            clusters_probed,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        });
    }

    candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
    if candidates.len() > top_k {
        let cutoff = candidates[top_k - 1].2;
        let keep_len = candidates
            .iter()
            .take_while(|c| c.2.total_cmp(&cutoff) != Ordering::Less)
            .count();
        candidates.truncate(keep_len);
    }

    let mut hits = Vec::with_capacity(candidates.len());
    for (block_idx, slot, score) in candidates {
        hits.push(views[block_idx].extract_scored_doc_with_options(
            slot,
            score,
            include_attributes,
            include_vectors,
        )?);
    }

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    hits.truncate(top_k);

    Ok(VectorSearchResult {
        hits,
        clusters_probed,
        obj_store_rtts,
        bytes_read,
        cache_tier_hits,
    })
}

#[inline]
fn record_cache_tier(hits: &mut CacheTierHits, tier: CacheTier) {
    match tier {
        CacheTier::Ram => hits.ram_hits += 1,
        CacheTier::NvmeDisk => hits.nvme_hits += 1,
        CacheTier::ObjectStorage => hits.obj_store_hits += 1,
    }
}

#[async_trait]
impl<S: ObjectStore> VectorIndexReader for IvfIndexReader<S> {
    async fn search_vector(
        &self,
        index: &IndexPointer,
        query: &[f32],
        top_k: usize,
        n_probe: usize,
        allowed_clusters: Option<&ClusterFilterMask>,
    ) -> Result<Vec<ScoredInternalDoc>> {
        Ok(self
            .search_vector_with_stats(index, query, top_k, n_probe, allowed_clusters)
            .await?
            .hits)
    }
}
