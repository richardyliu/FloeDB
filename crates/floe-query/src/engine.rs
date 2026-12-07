use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use floe_cache::{CacheLayer, CacheTier};
use floe_core::{
    index_file_key, manifest_key, score_vector, validate_namespace_id, AttrValue, CacheTierHits,
    ClusterFilterMask, ConsistencyLevel, DocId, Document, ETag, FilterExpr, FloeError,
    FusionStrategy, IndexPointer, Manifest, NamespaceSchema, QueryExecutionStats, QueryHit,
    QueryRequest, QueryResponse, Result, TextQuery, WalFileMeta, WalOp, WalSegment, WalSeq,
};
use floe_filter::{dynamic_n_probe, FilterIndexReader};
use floe_index_fts::{
    extract_field_tokens, query_term_counts, score_bm25_document, Bm25CorpusStats, Bm25Dict,
    Bm25IndexReader,
};
use floe_index_vec::{
    BqScoringMode, CentroidsFile, CentroidsSlice, ClusterBlockSlice, IvfIndexReader,
    VectorSearchResult, DEFAULT_BQ_OVERSAMPLE_FACTOR,
};
use floe_storage::ObjectStore;
use floe_wal::{
    GroupCommitWalConfig, GroupCommitWalWriter, ManifestStore, ObjectStoreManifestStore, WalReader,
    WalWriter,
};
use futures::stream::{self, StreamExt, TryStreamExt};
use roaring::RoaringBitmap;

use crate::filter::eval_filter;

const MAX_CONCURRENT_RANGE_READS: usize = 64;
const DEFAULT_N_PROBE: usize = 16;
const DEFAULT_EVENTUAL_MANIFEST_TTL: Duration = Duration::from_secs(30);

#[async_trait]
pub trait QueryEngine: Send + Sync + 'static {
    async fn upsert(&self, ns: &str, docs: Vec<Document>) -> Result<WalSeq>;
    async fn delete(&self, ns: &str, ids: Vec<DocId>) -> Result<WalSeq>;
    async fn query(&self, req: QueryRequest) -> Result<QueryResponse>;
    async fn branch(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest>;
}

/// Strong-consistent Floe query engine backed by [`ObjectStore`], [`GroupCommitWalWriter`],
/// [`IvfIndexReader`], [`Bm25IndexReader`], [`FilterIndexReader`], and an optional 3-tier
/// immutable [`CacheLayer`].
pub struct FloeQueryEngine<S: ObjectStore> {
    store: Arc<S>,
    cache: Option<Arc<dyn CacheLayer>>,
    manifest_store: ObjectStoreManifestStore<S>,
    wal_writer: GroupCommitWalWriter<S>,
    wal_reader: WalReader<S>,
    vec_reader: IvfIndexReader<S>,
    fts_reader: Bm25IndexReader<S>,
    filter_reader: FilterIndexReader<S>,
    fusion_strategy: FusionStrategy,
    bq_oversample_factor: Option<usize>,
    default_n_probe: Option<usize>,
    eventual_manifest_cache: Arc<RwLock<HashMap<String, (Manifest, Instant)>>>,
    eventual_manifest_ttl: Duration,
}

impl<S: ObjectStore> Clone for FloeQueryEngine<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            cache: self.cache.clone(),
            manifest_store: self.manifest_store.clone(),
            wal_writer: self.wal_writer.clone(),
            wal_reader: self.wal_reader.clone(),
            vec_reader: self.vec_reader.clone(),
            fts_reader: self.fts_reader.clone(),
            filter_reader: self.filter_reader.clone(),
            fusion_strategy: self.fusion_strategy,
            bq_oversample_factor: self.bq_oversample_factor,
            default_n_probe: self.default_n_probe,
            eventual_manifest_cache: Arc::clone(&self.eventual_manifest_cache),
            eventual_manifest_ttl: self.eventual_manifest_ttl,
        }
    }
}

impl<S: ObjectStore> std::fmt::Debug for FloeQueryEngine<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FloeQueryEngine")
            .field("has_cache", &self.cache.is_some())
            .field("wal_writer", &self.wal_writer)
            .field("fusion_strategy", &self.fusion_strategy)
            .field("default_n_probe", &self.default_n_probe)
            .field("eventual_manifest_ttl", &self.eventual_manifest_ttl)
            .finish()
    }
}

struct WalTailState {
    wal_latest_seq: HashMap<DocId, WalSeq>,
    wal_live_docs: HashMap<DocId, Document>,
    wal_docs_scanned: usize,
    wal_bytes_read: u64,
    cache_tier_hits: CacheTierHits,
    hit_obj_store: bool,
}

impl<S: ObjectStore> FloeQueryEngine<S> {
    pub fn new(store: Arc<S>) -> Self {
        Self::with_wal_config(store, GroupCommitWalConfig::default())
    }

    pub fn with_wal_config(store: Arc<S>, wal_config: GroupCommitWalConfig) -> Self {
        let wal_writer = GroupCommitWalWriter::new(Arc::clone(&store), wal_config);
        Self::with_wal_writer(store, wal_writer)
    }

    pub fn with_wal_writer(store: Arc<S>, wal_writer: GroupCommitWalWriter<S>) -> Self {
        let manifest_store = wal_writer.manifest_store().clone();
        let wal_reader = WalReader::new(Arc::clone(&store));
        let vec_reader = IvfIndexReader::new(Arc::clone(&store));
        let fts_reader = Bm25IndexReader::new(Arc::clone(&store));
        let filter_reader = FilterIndexReader::new(Arc::clone(&store));
        Self {
            store,
            cache: None,
            manifest_store,
            wal_writer,
            wal_reader,
            vec_reader,
            fts_reader,
            filter_reader,
            fusion_strategy: FusionStrategy::default(),
            bq_oversample_factor: None,
            default_n_probe: None,
            eventual_manifest_cache: Arc::new(RwLock::new(HashMap::new())),
            eventual_manifest_ttl: DEFAULT_EVENTUAL_MANIFEST_TTL,
        }
    }

    pub fn with_cache(store: Arc<S>, cache: Arc<dyn CacheLayer>) -> Self {
        Self::with_cache_and_config(
            store,
            cache,
            GroupCommitWalConfig::default(),
            DEFAULT_EVENTUAL_MANIFEST_TTL,
        )
    }

    pub fn with_cache_and_config(
        store: Arc<S>,
        cache: Arc<dyn CacheLayer>,
        wal_config: GroupCommitWalConfig,
        eventual_manifest_ttl: Duration,
    ) -> Self {
        let wal_writer = GroupCommitWalWriter::new(Arc::clone(&store), wal_config);
        let manifest_store = wal_writer.manifest_store().clone();
        let wal_reader = WalReader::new(Arc::clone(&store));
        let vec_reader = IvfIndexReader::with_cache(Arc::clone(&store), Arc::clone(&cache));
        let fts_reader = Bm25IndexReader::with_cache(Arc::clone(&store), Arc::clone(&cache));
        let filter_reader = FilterIndexReader::with_cache(Arc::clone(&store), Arc::clone(&cache));
        Self {
            store,
            cache: Some(cache),
            manifest_store,
            wal_writer,
            wal_reader,
            vec_reader,
            fts_reader,
            filter_reader,
            fusion_strategy: FusionStrategy::default(),
            bq_oversample_factor: None,
            default_n_probe: None,
            eventual_manifest_cache: Arc::new(RwLock::new(HashMap::new())),
            eventual_manifest_ttl,
        }
    }

    pub fn with_fusion_strategy(mut self, strategy: FusionStrategy) -> Self {
        self.fusion_strategy = strategy;
        self
    }

    pub fn fusion_strategy(&self) -> FusionStrategy {
        self.fusion_strategy
    }

    pub fn with_default_n_probe(mut self, n_probe: usize) -> Self {
        self.default_n_probe = Some(n_probe);
        self
    }

    pub fn with_eventual_manifest_ttl(mut self, ttl: Duration) -> Self {
        self.eventual_manifest_ttl = ttl;
        self
    }

    pub fn with_bq_oversample(mut self, factor: usize) -> Self {
        self.bq_oversample_factor = Some(factor.max(1));
        self.vec_reader = self.vec_reader.with_bq_oversample(factor);
        self
    }

    pub fn with_bq_enabled(mut self, enabled: bool) -> Self {
        self.vec_reader = self.vec_reader.with_bq_enabled(enabled);
        self
    }

    pub fn with_bq_scoring_mode(mut self, mode: BqScoringMode) -> Self {
        self.vec_reader = self.vec_reader.with_bq_scoring_mode(mode);
        self
    }

    pub fn with_full_bq_prefetch_threshold_bytes(mut self, bytes: u64) -> Self {
        self.vec_reader = self.vec_reader.with_full_bq_prefetch_threshold_bytes(bytes);
        self
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    pub fn cache(&self) -> Option<&Arc<dyn CacheLayer>> {
        self.cache.as_ref()
    }

    pub fn manifest_store(&self) -> &ObjectStoreManifestStore<S> {
        &self.manifest_store
    }

    pub fn wal_writer(&self) -> &GroupCommitWalWriter<S> {
        &self.wal_writer
    }

    pub fn wal_reader(&self) -> &WalReader<S> {
        &self.wal_reader
    }

    pub fn vec_reader(&self) -> &IvfIndexReader<S> {
        &self.vec_reader
    }

    pub fn fts_reader(&self) -> &Bm25IndexReader<S> {
        &self.fts_reader
    }

    pub fn filter_reader(&self) -> &FilterIndexReader<S> {
        &self.filter_reader
    }

    /// Deletes ONLY `namespaces/{ns}/manifest.json`, leaving shared index/WAL objects intact
    /// for sibling branches until `gc_sweep`.
    pub async fn delete_branch(&self, ns: &str) -> Result<()> {
        self.wal_writer.delete_branch(ns).await?;
        self.invalidate_manifest_cache(ns);
        Ok(())
    }

    /// Loads the authoritative `Manifest` for `ns` directly from object storage.
    pub async fn namespace_stats(&self, ns: &str) -> Result<Manifest> {
        validate_namespace_id(ns)?;
        let (manifest, _) = self.manifest_store.load(ns).await?;
        Ok(manifest)
    }

    pub fn clear_manifest_cache(&self) {
        let mut guard = self
            .eventual_manifest_cache
            .write()
            .unwrap_or_else(|p| p.into_inner());
        guard.clear();
    }

    fn invalidate_manifest_cache(&self, ns: &str) {
        let mut guard = self
            .eventual_manifest_cache
            .write()
            .unwrap_or_else(|p| p.into_inner());
        guard.remove(ns);
    }

    pub async fn create_namespace(&self, ns: &str, schema: NamespaceSchema) -> Result<ETag> {
        self.wal_writer.create_namespace(ns, schema).await
    }

    pub fn register_default_schema(&self, ns: &str, schema: NamespaceSchema) -> Result<()> {
        self.wal_writer.register_default_schema(ns, schema)
    }

    fn resolve_n_probe(&self, req_n_probe: Option<usize>, cluster_count: u32) -> usize {
        req_n_probe
            .or(self.default_n_probe)
            .unwrap_or(DEFAULT_N_PROBE)
            .min(cluster_count as usize)
    }

    async fn load_manifest_direct(&self, ns: &str) -> Result<Option<(Manifest, u64)>> {
        let key = manifest_key(ns);
        match self.store.get(&key).await {
            Ok(res) => {
                let bytes_len = res.bytes.len() as u64;
                let manifest: Manifest =
                    serde_json::from_slice(&res.bytes).map_err(|e| FloeError::CorruptData {
                        key: key.clone(),
                        reason: format!("invalid manifest JSON: {e}"),
                    })?;
                if manifest.schema_version != 1 {
                    return Err(FloeError::CorruptData {
                        key,
                        reason: format!(
                            "unsupported manifest schema_version {}",
                            manifest.schema_version
                        ),
                    });
                }
                if manifest.namespace != ns {
                    return Err(FloeError::CorruptData {
                        key,
                        reason: format!(
                            "manifest namespace '{}' does not match requested '{ns}'",
                            manifest.namespace
                        ),
                    });
                }
                Ok(Some((manifest, bytes_len)))
            }
            Err(FloeError::NotFound { .. }) => Ok(None),
            Err(e) => Err(e),
        }
    }

    async fn load_manifest_for_query(
        &self,
        ns: &str,
        consistency: ConsistencyLevel,
    ) -> Result<(Option<Manifest>, u64, CacheTierHits, u64)> {
        if consistency == ConsistencyLevel::Eventual && !self.eventual_manifest_ttl.is_zero() {
            let cached = {
                let guard = self
                    .eventual_manifest_cache
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                guard.get(ns).and_then(|(m, ts)| {
                    if ts.elapsed() <= self.eventual_manifest_ttl {
                        Some(m.clone())
                    } else {
                        None
                    }
                })
            };
            if let Some(manifest) = cached {
                return Ok((
                    Some(manifest),
                    0,
                    CacheTierHits {
                        ram_hits: 1,
                        nvme_hits: 0,
                        obj_store_hits: 0,
                    },
                    0,
                ));
            }
        }

        // Strong consistency (or eventual cache miss): load directly from ObjectStore (never CacheLayer).
        match self.load_manifest_direct(ns).await? {
            Some((manifest, bytes_len)) => {
                {
                    let mut guard = self
                        .eventual_manifest_cache
                        .write()
                        .unwrap_or_else(|p| p.into_inner());
                    guard.insert(ns.to_string(), (manifest.clone(), Instant::now()));
                }
                Ok((
                    Some(manifest),
                    bytes_len,
                    CacheTierHits {
                        ram_hits: 0,
                        nvme_hits: 0,
                        obj_store_hits: 1,
                    },
                    1,
                ))
            }
            None => {
                self.invalidate_manifest_cache(ns);
                Ok((None, 0, CacheTierHits::default(), 1))
            }
        }
    }

    async fn fetch_wal_tail(&self, wal_metas: Vec<WalFileMeta>) -> Result<WalTailState> {
        if wal_metas.is_empty() {
            return Ok(WalTailState {
                wal_latest_seq: HashMap::new(),
                wal_live_docs: HashMap::new(),
                wal_docs_scanned: 0,
                wal_bytes_read: 0,
                cache_tier_hits: CacheTierHits::default(),
                hit_obj_store: false,
            });
        }

        let store = &self.store;
        let cache = self.cache.as_ref();
        let mut fetched: Vec<(WalSegment, u64, CacheTier)> =
            stream::iter(wal_metas.into_iter().map(|meta| async move {
                let (bytes, tier) = match cache {
                    Some(c) => {
                        let resp = c.get_immutable_full(&meta.key).await?;
                        (resp.bytes, resp.served_from)
                    }
                    None => {
                        let res = store.get(&meta.key).await?;
                        (res.bytes, CacheTier::ObjectStorage)
                    }
                };
                let seg_bytes = bytes.len() as u64;
                let seg = WalSegment::decode(&meta.key, &bytes)?;
                if seg.seq != meta.seq {
                    return Err(FloeError::CorruptData {
                        key: meta.key,
                        reason: format!(
                            "WAL seq mismatch: manifest metadata has {}, segment header has {}",
                            meta.seq, seg.seq
                        ),
                    });
                }
                Ok::<(WalSegment, u64, CacheTier), FloeError>((seg, seg_bytes, tier))
            }))
            .buffer_unordered(MAX_CONCURRENT_RANGE_READS)
            .try_collect()
            .await?;

        fetched.sort_by_key(|(seg, _, _)| seg.seq);

        let mut wal_latest_seq: HashMap<DocId, WalSeq> = HashMap::new();
        let mut wal_live_docs: HashMap<DocId, Document> = HashMap::new();
        let mut wal_docs_scanned: usize = 0;
        let mut wal_bytes_read: u64 = 0;
        let mut cache_tier_hits = CacheTierHits::default();

        for (seg, seg_bytes, tier) in fetched {
            wal_bytes_read += seg_bytes;
            record_cache_tier(&mut cache_tier_hits, tier);
            wal_docs_scanned += seg.ops.len();
            for op in seg.ops {
                match op {
                    WalOp::Upsert {
                        id,
                        vector,
                        attributes,
                    } => {
                        wal_latest_seq.insert(id.clone(), seg.seq);
                        wal_live_docs.insert(
                            id.clone(),
                            Document {
                                id,
                                vector,
                                attributes,
                            },
                        );
                    }
                    WalOp::DeleteTombstone { id } => {
                        wal_latest_seq.insert(id.clone(), seg.seq);
                        wal_live_docs.remove(&id);
                    }
                }
            }
        }

        let hit_obj_store = cache_tier_hits.obj_store_hits > 0;
        Ok(WalTailState {
            wal_latest_seq,
            wal_live_docs,
            wal_docs_scanned,
            wal_bytes_read,
            cache_tier_hits,
            hit_obj_store,
        })
    }

    async fn fetch_full_immutable(&self, key: &str) -> Result<(Bytes, CacheTier)> {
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

    async fn fetch_range_immutable(
        &self,
        key: &str,
        range: std::ops::Range<u64>,
    ) -> Result<(Bytes, CacheTier)> {
        match self.cache {
            Some(ref cache) => {
                let resp = cache.get_immutable_range(key, range).await?;
                Ok((resp.bytes, resp.served_from))
            }
            None => {
                let bytes = self.store.get_range(key, range).await?;
                Ok((bytes, CacheTier::ObjectStorage))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_indexed_vector_filtered(
        &self,
        ptr: &IndexPointer,
        qvec: &[f32],
        expr: &FilterExpr,
        req_n_probe: Option<usize>,
        oversampled_top_k: usize,
        need_attrs: bool,
        include_vectors: bool,
    ) -> Result<VectorSearchResult> {
        if oversampled_top_k == 0 || ptr.cluster_count == 0 || ptr.doc_count == 0 {
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts: 0,
                bytes_read: 0,
                cache_tier_hits: CacheTierHits::default(),
            });
        }

        let (wave1_res, summary_res) = tokio::join!(
            self.vec_reader.load_wave1(ptr),
            self.filter_reader.load_summary(ptr)
        );
        let wave1 = wave1_res?;
        let base_n_probe = self.resolve_n_probe(req_n_probe, ptr.cluster_count);

        let summary_load = match summary_res {
            Ok(s) => s,
            Err(FloeError::NotFound { .. }) => {
                // Backward compatibility fallback for legacy indexes without attrs.bin.
                let fallback_k = oversampled_top_k.saturating_mul(16).max(256);
                return self
                    .vec_reader
                    .search_vector_from_wave1(
                        ptr,
                        &wave1,
                        qvec,
                        fallback_k,
                        base_n_probe,
                        None,
                        true,
                        include_vectors,
                    )
                    .await;
            }
            Err(e) => return Err(e),
        };

        let mut total_bytes_read = summary_load.bytes_read;
        let mut filter_cache_hits = summary_load.cache_tier_hits.clone();

        let pruned_clusters = self
            .filter_reader
            .prune_clusters(&summary_load.summary, expr);
        if pruned_clusters.is_empty() {
            let mut combined_hits = wave1.cache_tier_hits.clone();
            merge_cache_hits(&mut combined_hits, &filter_cache_hits);
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts: wave1.obj_store_rtts.max(summary_load.obj_store_rtts),
                bytes_read: wave1.bytes_read + total_bytes_read,
                cache_tier_hits: combined_hits,
            });
        }

        let prune_mask = ClusterFilterMask {
            allowed_clusters: pruned_clusters,
            per_cluster_slots: BTreeMap::new(),
        };
        let cand_count = prune_mask.allowed_clusters.len() as usize;
        let ranked_candidates = wave1.select_top_clusters(qvec, cand_count, Some(&prune_mask))?;
        if ranked_candidates.is_empty() {
            let mut combined_hits = wave1.cache_tier_hits.clone();
            merge_cache_hits(&mut combined_hits, &filter_cache_hits);
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts: wave1.obj_store_rtts.max(summary_load.obj_store_rtts),
                bytes_read: wave1.bytes_read + total_bytes_read,
                cache_tier_hits: combined_hits,
            });
        }

        let max_eval_cap = if ranked_candidates.len() <= 128 {
            ranked_candidates.len()
        } else {
            (base_n_probe.saturating_mul(16))
                .max(64)
                .min(ranked_candidates.len())
        };
        let desired_docs = if req_n_probe.is_none() {
            oversampled_top_k.saturating_mul(4).max(32)
        } else {
            oversampled_top_k.saturating_mul(2).max(16)
        };

        let mut target_eval = if req_n_probe.is_none() {
            dynamic_n_probe(
                base_n_probe,
                ptr.cluster_count,
                ranked_candidates.len(),
                0,
                0,
                oversampled_top_k,
            )
            .max(base_n_probe.min(ranked_candidates.len()))
            .min(max_eval_cap)
        } else {
            base_n_probe.min(max_eval_cap)
        };

        let mut eval_cursor = 0usize;
        let mut filter_eval_rtts = 0u64;
        let mut combined_mask = ClusterFilterMask::default();
        let mut matched_docs = 0usize;

        while eval_cursor < max_eval_cap {
            let batch_end = target_eval.min(max_eval_cap);
            if batch_end <= eval_cursor {
                break;
            }
            let batch_cids: Vec<u32> = ranked_candidates[eval_cursor..batch_end]
                .iter()
                .map(|sc| sc.entry.cluster_id)
                .collect();

            let eval_res = self
                .filter_reader
                .eval_clusters(ptr, &summary_load.summary, &batch_cids, expr)
                .await?;
            filter_eval_rtts += eval_res.obj_store_rtts;
            total_bytes_read += eval_res.bytes_read;
            merge_cache_hits(&mut filter_cache_hits, &eval_res.cache_tier_hits);

            for sc in &ranked_candidates[eval_cursor..batch_end] {
                let cid = sc.entry.cluster_id;
                if eval_res.mask.allowed_clusters.contains(cid) {
                    combined_mask.allowed_clusters.insert(cid);
                    if let Some(slots) = eval_res.mask.per_cluster_slots.get(&cid) {
                        matched_docs += slots.len() as usize;
                        combined_mask.per_cluster_slots.insert(cid, slots.clone());
                    } else {
                        matched_docs += sc.entry.doc_count as usize;
                    }
                }
            }

            eval_cursor = batch_end;
            if matched_docs >= desired_docs || eval_cursor >= max_eval_cap {
                break;
            }
            let next_target = dynamic_n_probe(
                base_n_probe,
                ptr.cluster_count,
                ranked_candidates.len(),
                matched_docs,
                eval_cursor,
                oversampled_top_k,
            )
            .min(max_eval_cap);
            if next_target <= eval_cursor {
                break;
            }
            target_eval = next_target;
        }

        if combined_mask.allowed_clusters.is_empty() {
            let mut combined_hits = wave1.cache_tier_hits.clone();
            merge_cache_hits(&mut combined_hits, &filter_cache_hits);
            return Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts: wave1.obj_store_rtts.max(summary_load.obj_store_rtts)
                    + filter_eval_rtts,
                bytes_read: wave1.bytes_read + total_bytes_read,
                cache_tier_hits: combined_hits,
            });
        }

        // Cap Stage-2 BQ candidate slots ONLY when the number of surviving clusters exceeds the
        // < 5% postings.bin cluster budget (~3.5% cluster threshold leaves headroom for cluster
        // size variance); when all surviving clusters already fit, preserve generous BQ
        // oversampling (>= 16 by default) so Stage-2 reranking achieves >= 0.95 Recall@10.
        let vec_reader_eff = if ptr.cluster_count >= 128 {
            let surviving_clusters = combined_mask.allowed_clusters.len() as usize;
            let max_safe_clusters = ((ptr.cluster_count as usize) * 35 / 1000).max(1);
            let configured = self
                .bq_oversample_factor
                .unwrap_or(DEFAULT_BQ_OVERSAMPLE_FACTOR);
            if surviving_clusters <= max_safe_clusters {
                let target_oversample = self.bq_oversample_factor.unwrap_or(configured.max(16));
                self.vec_reader
                    .clone()
                    .with_bq_oversample(target_oversample)
            } else {
                let avg_docs_per_cluster =
                    (matched_docs as f64 / surviving_clusters.max(1) as f64).max(1.0);
                let max_safe_slots = ((max_safe_clusters as f64)
                    * (avg_docs_per_cluster * 0.65).max(1.0))
                .floor() as usize;
                let capped = (max_safe_slots.max(oversampled_top_k) / oversampled_top_k.max(1))
                    .clamp(2, configured);
                self.vec_reader.clone().with_bq_oversample(capped)
            }
        } else {
            self.vec_reader.clone()
        };

        let mut vec_result = vec_reader_eff
            .search_vector_from_wave1(
                ptr,
                &wave1,
                qvec,
                oversampled_top_k,
                eval_cursor,
                Some(&combined_mask),
                need_attrs,
                include_vectors,
            )
            .await?;

        let wave2_postings_rtts = vec_result
            .obj_store_rtts
            .saturating_sub(wave1.obj_store_rtts);
        vec_result.obj_store_rtts = wave1.obj_store_rtts.max(summary_load.obj_store_rtts)
            + filter_eval_rtts
            + wave2_postings_rtts;
        vec_result.bytes_read += total_bytes_read;
        merge_cache_hits(&mut vec_result.cache_tier_hits, &filter_cache_hits);
        Ok(vec_result)
    }

    async fn scan_indexed_clusters_for_filter_legacy(
        &self,
        ptr: &IndexPointer,
        expected_dim: usize,
    ) -> Result<(
        Vec<(DocId, WalSeq, Document)>,
        usize,
        u64,
        u64,
        CacheTierHits,
    )> {
        if ptr.cluster_count == 0 || ptr.doc_count == 0 {
            return Ok((Vec::new(), 0, 0, 0, CacheTierHits::default()));
        }

        let mut rtts: u64 = 0;
        let mut bytes_read: u64 = 0;
        let mut cache_tier_hits = CacheTierHits::default();

        let centroids_key = index_file_key(&ptr.prefix, "centroids.bin");
        let (centroids_bytes, cen_tier) = self.fetch_full_immutable(&centroids_key).await?;
        record_cache_tier(&mut cache_tier_hits, cen_tier);
        if cen_tier == CacheTier::ObjectStorage {
            rtts += 1;
        }
        bytes_read += centroids_bytes.len() as u64;

        let centroids = CentroidsFile::decode(&centroids_key, &centroids_bytes)?;
        let mut entry_keys = Vec::with_capacity(centroids.directory.len());
        for entry in &centroids.directory {
            if entry.doc_count > 0 && entry.postings_len > 0 {
                let pst_key = centroids.postings_key(entry, &ptr.prefix)?;
                entry_keys.push((*entry, pst_key));
            }
        }
        if entry_keys.is_empty() {
            return Ok((Vec::new(), 0, rtts, bytes_read, cache_tier_hits));
        }

        let store = &self.store;
        let cache = self.cache.as_ref();
        let blocks = stream::iter(entry_keys.into_iter().map(|(entry, pst_key)| async move {
            let end = entry
                .postings_offset
                .checked_add(entry.postings_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!("cluster {} byte range overflow", entry.cluster_id),
                })?;
            let (bytes, tier) = match cache {
                Some(c) => {
                    let resp = c
                        .get_immutable_range(&pst_key, entry.postings_offset..end)
                        .await?;
                    (resp.bytes, resp.served_from)
                }
                None => {
                    let bytes = store
                        .get_range(&pst_key, entry.postings_offset..end)
                        .await?;
                    (bytes, CacheTier::ObjectStorage)
                }
            };
            Ok::<_, FloeError>((entry, pst_key, bytes, tier))
        }))
        .buffer_unordered(MAX_CONCURRENT_RANGE_READS)
        .try_collect::<Vec<_>>()
        .await?;

        let mut wave_hit_obj_store = false;
        let clusters_probed = blocks.len();
        let mut docs = Vec::with_capacity(ptr.doc_count as usize);
        for (entry, pst_key, block_bytes, tier) in blocks {
            record_cache_tier(&mut cache_tier_hits, tier);
            if tier == CacheTier::ObjectStorage {
                wave_hit_obj_store = true;
            }
            bytes_read += block_bytes.len() as u64;
            let view = ClusterBlockSlice::decode(
                &pst_key,
                &block_bytes,
                Some(entry.cluster_id),
                Some(centroids.vector_dim),
            )?;
            let dim = view.vector_dim();
            if dim != expected_dim {
                return Err(FloeError::CorruptData {
                    key: pst_key,
                    reason: format!(
                        "cluster {} vector_dim {dim} != schema {expected_dim}",
                        entry.cluster_id
                    ),
                });
            }
            for slot in 0..view.doc_count() {
                let doc_id = view.doc_id(slot)?;
                let wal_seq = view.wal_seq(slot)?;
                let vector = view.vector(slot)?;
                let attributes = view.attributes(slot)?;
                docs.push((
                    doc_id.clone(),
                    wal_seq,
                    Document {
                        id: doc_id,
                        vector,
                        attributes,
                    },
                ));
            }
        }
        if wave_hit_obj_store {
            rtts += 1;
        }

        Ok((docs, clusters_probed, rtts, bytes_read, cache_tier_hits))
    }

    #[allow(clippy::too_many_arguments)]
    async fn scan_indexed_filtered_targeted(
        &self,
        ptr: &IndexPointer,
        filter: Option<&FilterExpr>,
        top_k: usize,
        include_attributes: bool,
        include_vectors: bool,
        expected_dim: usize,
        wal_latest_seq: &HashMap<DocId, WalSeq>,
    ) -> Result<(Vec<QueryHit>, usize, u64, u64, CacheTierHits)> {
        if ptr.cluster_count == 0 || ptr.doc_count == 0 || top_k == 0 {
            return Ok((Vec::new(), 0, 0, 0, CacheTierHits::default()));
        }

        let centroids_key = index_file_key(&ptr.prefix, "centroids.bin");
        let (cen_res, sum_opt_res) =
            tokio::join!(self.fetch_full_immutable(&centroids_key), async {
                match filter {
                    Some(_) => match self.filter_reader.load_summary(ptr).await {
                        Ok(s) => Ok(Some(s)),
                        Err(FloeError::NotFound { .. }) => Ok(None),
                        Err(e) => Err(e),
                    },
                    None => Ok(None),
                }
            });

        let (cen_bytes, cen_tier) = cen_res?;
        let sum_opt = sum_opt_res?;

        let mut rtts = 0u64;
        let mut bytes_read = cen_bytes.len() as u64;
        let mut cache_tier_hits = CacheTierHits::default();
        record_cache_tier(&mut cache_tier_hits, cen_tier);
        let mut wave1_obj = cen_tier == CacheTier::ObjectStorage;

        if let Some(ref s) = sum_opt {
            bytes_read += s.bytes_read;
            merge_cache_hits(&mut cache_tier_hits, &s.cache_tier_hits);
            if s.obj_store_rtts > 0 {
                wave1_obj = true;
            }
        }
        if wave1_obj {
            rtts += 1;
        }

        if filter.is_some() && sum_opt.is_none() {
            // Legacy index without attrs.bin
            let (idx_docs, clusters_probed, leg_rtts, leg_bytes, leg_hits) = self
                .scan_indexed_clusters_for_filter_legacy(ptr, expected_dim)
                .await?;
            let mut hits = Vec::new();
            for (doc_id, wal_seq, doc) in idx_docs {
                if let Some(&newer_seq) = wal_latest_seq.get(&doc_id) {
                    if newer_seq > wal_seq {
                        continue;
                    }
                }
                if !doc_matches_filter(filter, Some(&doc.attributes)) {
                    continue;
                }
                hits.push(QueryHit {
                    id: doc.id,
                    score: 0.0,
                    attributes: if include_attributes {
                        Some(doc.attributes)
                    } else {
                        None
                    },
                    vector: if include_vectors {
                        Some(doc.vector)
                    } else {
                        None
                    },
                });
            }
            return Ok((hits, clusters_probed, leg_rtts, leg_bytes, leg_hits));
        }

        let centroids = CentroidsSlice::decode(&centroids_key, &cen_bytes)?;
        let mut dir_by_cid = HashMap::with_capacity(centroids.cluster_count as usize);
        let mut candidate_cids = Vec::new();
        for idx in 0..centroids.cluster_count as usize {
            let entry = centroids.entry(idx)?;
            if entry.doc_count > 0 && entry.postings_len > 0 {
                dir_by_cid.insert(entry.cluster_id, entry);
                candidate_cids.push(entry.cluster_id);
            }
        }

        if let (Some(expr), Some(sum_load)) = (filter, sum_opt.as_ref()) {
            let pruned = self.filter_reader.prune_clusters(&sum_load.summary, expr);
            candidate_cids.retain(|cid| pruned.contains(*cid));
        }

        if candidate_cids.is_empty() {
            return Ok((Vec::new(), 0, rtts, bytes_read, cache_tier_hits));
        }

        let mut hits = Vec::new();
        let mut clusters_probed = 0usize;
        let batch_size = 16usize;

        for chunk in candidate_cids.chunks(batch_size) {
            if hits.len() >= top_k {
                break;
            }

            let per_cluster_slots: Option<BTreeMap<u32, RoaringBitmap>> =
                if let (Some(expr), Some(sum_load)) = (filter, sum_opt.as_ref()) {
                    let eval_res = self
                        .filter_reader
                        .eval_clusters(ptr, &sum_load.summary, chunk, expr)
                        .await?;
                    rtts += eval_res.obj_store_rtts;
                    bytes_read += eval_res.bytes_read;
                    merge_cache_hits(&mut cache_tier_hits, &eval_res.cache_tier_hits);

                    let mut map = BTreeMap::new();
                    for &cid in chunk {
                        if eval_res.mask.allowed_clusters.contains(cid) {
                            if let Some(bm) = eval_res.mask.per_cluster_slots.get(&cid) {
                                if !bm.is_empty() {
                                    map.insert(cid, bm.clone());
                                }
                            } else if let Some(entry) = dir_by_cid.get(&cid) {
                                let mut all = RoaringBitmap::new();
                                all.insert_range(0..entry.doc_count);
                                map.insert(cid, all);
                            }
                        }
                    }
                    Some(map)
                } else {
                    None
                };

            let to_fetch: Vec<u32> = match &per_cluster_slots {
                Some(map) => map.keys().copied().collect(),
                None => chunk.to_vec(),
            };
            if to_fetch.is_empty() {
                continue;
            }

            let mut fetch_entries = Vec::with_capacity(to_fetch.len());
            for cid in to_fetch {
                if let Some(entry) = dir_by_cid.get(&cid) {
                    let pst_key = centroids.postings_key(entry, &ptr.prefix)?;
                    fetch_entries.push((*entry, pst_key));
                }
            }

            let blocks = stream::iter(fetch_entries.into_iter().map(
                |(entry, pst_key)| async move {
                    let end = entry
                        .postings_offset
                        .checked_add(entry.postings_len)
                        .ok_or_else(|| FloeError::CorruptData {
                            key: pst_key.clone(),
                            reason: format!("cluster {} byte range overflow", entry.cluster_id),
                        })?;
                    let (bytes, tier) = self
                        .fetch_range_immutable(&pst_key, entry.postings_offset..end)
                        .await?;
                    Ok::<_, FloeError>((entry, pst_key, bytes, tier))
                },
            ))
            .buffer_unordered(MAX_CONCURRENT_RANGE_READS)
            .try_collect::<Vec<_>>()
            .await?;

            let mut wave_obj = false;
            clusters_probed += blocks.len();
            for (entry, pst_key, block_bytes, tier) in blocks {
                record_cache_tier(&mut cache_tier_hits, tier);
                if tier == CacheTier::ObjectStorage {
                    wave_obj = true;
                }
                bytes_read += block_bytes.len() as u64;

                let view = ClusterBlockSlice::decode(
                    &pst_key,
                    &block_bytes,
                    Some(entry.cluster_id),
                    Some(centroids.vector_dim),
                )?;
                let dim = view.vector_dim();
                if dim != expected_dim {
                    return Err(FloeError::CorruptData {
                        key: pst_key,
                        reason: format!(
                            "cluster {} vector_dim {dim} != schema {expected_dim}",
                            entry.cluster_id
                        ),
                    });
                }

                let need_attrs_decode = include_attributes || filter.is_some();
                let slots_iter: Vec<usize> = match per_cluster_slots
                    .as_ref()
                    .and_then(|m| m.get(&entry.cluster_id))
                {
                    Some(bm) => bm.iter().map(|s| s as usize).collect(),
                    None => (0..view.doc_count()).collect(),
                };

                for slot in slots_iter {
                    if slot >= view.doc_count() {
                        continue;
                    }
                    let doc_id = view.doc_id(slot)?;
                    let wal_seq = view.wal_seq(slot)?;
                    if let Some(&newer_seq) = wal_latest_seq.get(&doc_id) {
                        if newer_seq > wal_seq {
                            continue;
                        }
                    }
                    let attrs_opt = if need_attrs_decode {
                        Some(view.attributes(slot)?)
                    } else {
                        None
                    };
                    if !doc_matches_filter(filter, attrs_opt.as_ref()) {
                        continue;
                    }
                    let vector_opt = if include_vectors {
                        Some(view.vector(slot)?)
                    } else {
                        None
                    };
                    hits.push(QueryHit {
                        id: doc_id,
                        score: 0.0,
                        attributes: if include_attributes { attrs_opt } else { None },
                        vector: vector_opt,
                    });
                    if hits.len() >= top_k {
                        break;
                    }
                }
                if hits.len() >= top_k {
                    break;
                }
            }
            if wave_obj {
                rtts += 1;
            }
        }

        Ok((hits, clusters_probed, rtts, bytes_read, cache_tier_hits))
    }
}

#[inline]
fn record_cache_tier(hits: &mut CacheTierHits, tier: CacheTier) {
    match tier {
        CacheTier::Ram => hits.ram_hits += 1,
        CacheTier::NvmeDisk => hits.nvme_hits += 1,
        CacheTier::ObjectStorage => hits.obj_store_hits += 1,
    }
}

#[inline]
fn merge_cache_hits(dst: &mut CacheTierHits, src: &CacheTierHits) {
    dst.ram_hits += src.ram_hits;
    dst.nvme_hits += src.nvme_hits;
    dst.obj_store_hits += src.obj_store_hits;
}

fn unindexed_wal_metas(manifest: &Manifest, indexed_wal_seq: WalSeq) -> Vec<WalFileMeta> {
    let mut metas: Vec<_> = manifest
        .wal_files
        .iter()
        .filter(|m| m.seq > indexed_wal_seq)
        .cloned()
        .collect();
    metas.sort_by_key(|m| m.seq);
    metas
}

fn doc_matches_filter(
    filter: Option<&FilterExpr>,
    attrs: Option<&BTreeMap<String, AttrValue>>,
) -> bool {
    match filter {
        None => true,
        Some(expr) => match attrs {
            Some(map) => eval_filter(expr, map),
            None => {
                let empty = BTreeMap::new();
                eval_filter(expr, &empty)
            }
        },
    }
}

fn validate_text_query(tq: &TextQuery) -> Result<f32> {
    let boost = tq.boost.unwrap_or(1.0);
    if !boost.is_finite() || boost < 0.0 {
        return Err(FloeError::InvalidQuery(format!(
            "invalid text_query boost {boost}"
        )));
    }
    Ok(boost)
}

fn score_wal_docs_bm25(
    wal_live_docs: &HashMap<DocId, Document>,
    tq: &TextQuery,
    filter: Option<&FilterExpr>,
    dict: Option<&Bm25Dict>,
    include_attributes: bool,
    include_vectors: bool,
) -> Result<Vec<QueryHit>> {
    let boost = validate_text_query(tq)?;
    let qterms = query_term_counts(&tq.query);
    if qterms.is_empty() || wal_live_docs.is_empty() || boost == 0.0 {
        return Ok(Vec::new());
    }

    let mut wal_total_tokens: u64 = 0;
    let mut wal_dfs: BTreeMap<String, u32> = BTreeMap::new();
    for doc in wal_live_docs.values() {
        let tokens = extract_field_tokens(&doc.attributes, &tq.field);
        wal_total_tokens += tokens.len() as u64;
        for term in qterms.keys() {
            if tokens.iter().any(|t| t == term) {
                *wal_dfs.entry(term.clone()).or_insert(0) += 1;
            }
        }
    }

    let wal_count = wal_live_docs.len() as u64;
    let (stats, term_dfs) = match dict.and_then(|d| {
        if d.total_docs > 0 {
            d.lookup_field(&tq.field).map(|(_, fm)| (d, fm))
        } else {
            None
        }
    }) {
        Some((d, fm)) => {
            let total_docs = d.total_docs + wal_count;
            let avg_dl = ((d.total_docs as f64 * fm.avg_doc_len as f64 + wal_total_tokens as f64)
                / (total_docs as f64)) as f32;
            let mut field_avg_doc_lens = BTreeMap::new();
            field_avg_doc_lens.insert(tq.field.clone(), avg_dl);
            let stats = Bm25CorpusStats {
                total_docs,
                k1: d.k1,
                b: d.b,
                field_avg_doc_lens,
            };
            let mut dfs = BTreeMap::new();
            for term in qterms.keys() {
                let idx_df = d.lookup_term(&tq.field, term).map(|e| e.df).unwrap_or(0);
                let wal_df = wal_dfs.get(term).copied().unwrap_or(0);
                dfs.insert(term.clone(), idx_df.saturating_add(wal_df));
            }
            (stats, dfs)
        }
        None => {
            let avg_dl = (wal_total_tokens as f64 / wal_count as f64) as f32;
            let mut field_avg_doc_lens = BTreeMap::new();
            field_avg_doc_lens.insert(tq.field.clone(), avg_dl);
            let cfg = floe_index_fts::Bm25Config::default();
            let stats = Bm25CorpusStats {
                total_docs: wal_count,
                k1: cfg.k1,
                b: cfg.b,
                field_avg_doc_lens,
            };
            (stats, wal_dfs)
        }
    };

    let mut hits = Vec::new();
    for doc in wal_live_docs.values() {
        if !doc_matches_filter(filter, Some(&doc.attributes)) {
            continue;
        }
        let score = score_bm25_document(
            &doc.attributes,
            &tq.field,
            &qterms,
            boost,
            &stats,
            &term_dfs,
        );
        if score > 0.0 {
            hits.push(QueryHit {
                id: doc.id.clone(),
                score,
                attributes: if include_attributes {
                    Some(doc.attributes.clone())
                } else {
                    None
                },
                vector: if include_vectors {
                    Some(doc.vector.clone())
                } else {
                    None
                },
            });
        }
    }
    Ok(hits)
}

type PayloadEntry = (Option<BTreeMap<String, AttrValue>>, Option<Vec<f32>>);

fn fuse_ranked_lists(
    vec_hits: Vec<QueryHit>,
    fts_hits: Vec<QueryHit>,
    strategy: FusionStrategy,
    top_k: usize,
) -> Vec<QueryHit> {
    if top_k == 0 {
        return Vec::new();
    }

    let mut payloads: HashMap<DocId, PayloadEntry> = HashMap::new();
    let mut record_payload = |h: &QueryHit| {
        payloads
            .entry(h.id.clone())
            .and_modify(|(attrs, vec)| {
                if attrs.is_none() && h.attributes.is_some() {
                    *attrs = h.attributes.clone();
                }
                if vec.is_none() && h.vector.is_some() {
                    *vec = h.vector.clone();
                }
            })
            .or_insert_with(|| (h.attributes.clone(), h.vector.clone()));
    };

    let mut fused_scores: HashMap<DocId, f32> = HashMap::new();

    match strategy {
        FusionStrategy::Rrf { k } => {
            for (rank0, h) in vec_hits.iter().enumerate() {
                record_payload(h);
                let contrib = 1.0f32 / (k + (rank0 as f32) + 1.0);
                *fused_scores.entry(h.id.clone()).or_insert(0.0) += contrib;
            }
            for (rank0, h) in fts_hits.iter().enumerate() {
                record_payload(h);
                let contrib = 1.0f32 / (k + (rank0 as f32) + 1.0);
                *fused_scores.entry(h.id.clone()).or_insert(0.0) += contrib;
            }
        }
        FusionStrategy::Weighted {
            vector_weight,
            text_weight,
        } => {
            let vec_norm = min_max_normalize(&vec_hits);
            let fts_norm = min_max_normalize(&fts_hits);
            for h in &vec_hits {
                record_payload(h);
                let n = vec_norm.get(&h.id).copied().unwrap_or(0.0);
                *fused_scores.entry(h.id.clone()).or_insert(0.0) += vector_weight * n;
            }
            for h in &fts_hits {
                record_payload(h);
                let n = fts_norm.get(&h.id).copied().unwrap_or(0.0);
                *fused_scores.entry(h.id.clone()).or_insert(0.0) += text_weight * n;
            }
        }
    }

    let mut fused: Vec<QueryHit> = fused_scores
        .into_iter()
        .map(|(id, score)| {
            let (attributes, vector) = payloads.remove(&id).unwrap_or((None, None));
            QueryHit {
                id,
                score,
                attributes,
                vector,
            }
        })
        .collect();

    fused.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    fused.truncate(top_k);
    fused
}

fn min_max_normalize(hits: &[QueryHit]) -> HashMap<DocId, f32> {
    if hits.is_empty() {
        return HashMap::new();
    }
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;
    for h in hits {
        if h.score < min_s {
            min_s = h.score;
        }
        if h.score > max_s {
            max_s = h.score;
        }
    }
    let span = max_s - min_s;
    let mut out = HashMap::with_capacity(hits.len());
    for h in hits {
        let norm = if span <= 1e-12 {
            1.0
        } else {
            (h.score - min_s) / span
        };
        out.insert(h.id.clone(), norm);
    }
    out
}

#[async_trait]
impl<S: ObjectStore> QueryEngine for FloeQueryEngine<S> {
    async fn upsert(&self, ns: &str, docs: Vec<Document>) -> Result<WalSeq> {
        validate_namespace_id(ns)?;
        let ops = docs
            .into_iter()
            .map(|doc| WalOp::Upsert {
                id: doc.id,
                vector: doc.vector,
                attributes: doc.attributes,
            })
            .collect();
        let seq = self.wal_writer.append_batch(ns, ops).await?;
        self.invalidate_manifest_cache(ns);
        Ok(seq)
    }

    async fn delete(&self, ns: &str, ids: Vec<DocId>) -> Result<WalSeq> {
        validate_namespace_id(ns)?;
        let ops = ids
            .into_iter()
            .map(|id| WalOp::DeleteTombstone { id })
            .collect();
        let seq = self.wal_writer.append_batch(ns, ops).await?;
        self.invalidate_manifest_cache(ns);
        Ok(seq)
    }

    async fn query(&self, req: QueryRequest) -> Result<QueryResponse> {
        let start = Instant::now();
        validate_namespace_id(&req.namespace)?;
        if let Some(ref tq) = req.text_query {
            validate_text_query(tq)?;
        }

        let (maybe_manifest, mut bytes_read, mut cache_tier_hits, mut obj_store_rtts) = self
            .load_manifest_for_query(&req.namespace, req.consistency)
            .await?;

        let Some(manifest) = maybe_manifest else {
            return Ok(QueryResponse {
                hits: Vec::new(),
                stats: QueryExecutionStats {
                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                    cache_tier_hits,
                    obj_store_rtts,
                    bytes_read,
                    wal_docs_scanned: 0,
                    clusters_probed: 0,
                },
            });
        };

        if let Some(ref qvec) = req.vector {
            if qvec.len() != manifest.schema.vector_dim {
                return Err(FloeError::SchemaMismatch {
                    namespace: req.namespace.clone(),
                    reason: format!(
                        "query vector dimension mismatch: expected {}, got {}",
                        manifest.schema.vector_dim,
                        qvec.len()
                    ),
                });
            }
        }

        if req.top_k == 0 {
            return Ok(QueryResponse {
                hits: Vec::new(),
                stats: QueryExecutionStats {
                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                    cache_tier_hits,
                    obj_store_rtts,
                    bytes_read,
                    wal_docs_scanned: 0,
                    clusters_probed: 0,
                },
            });
        }

        let need_attrs = req.include_attributes || req.filter.is_some();

        match (&manifest.active_index, &req.vector, &req.text_query) {
            // Case 1: Active index + Combined Hybrid (Vector + BM25 + optional Filter).
            (Some(ptr), Some(qvec), Some(tq)) => {
                let wal_metas = match req.consistency {
                    ConsistencyLevel::Strong => unindexed_wal_metas(&manifest, ptr.indexed_wal_seq),
                    ConsistencyLevel::Eventual => Vec::new(),
                };
                let unindexed_wal_ops: usize = wal_metas.iter().map(|w| w.op_count as usize).sum();
                let max_index_docs = ptr.doc_count as usize;
                let max_live_docs = max_index_docs.saturating_add(unindexed_wal_ops);
                let effective_top_k = req.top_k.min(max_live_docs);
                let vec_branch_k = effective_top_k
                    .saturating_mul(4)
                    .max(64)
                    .min(max_live_docs.max(64));
                let vec_oversample = vec_branch_k
                    .saturating_add(unindexed_wal_ops.min(1000))
                    .min(max_index_docs);
                let fts_oversample = if req.filter.is_some() {
                    effective_top_k
                        .saturating_mul(16)
                        .max(256)
                        .saturating_add(unindexed_wal_ops.min(1000))
                        .min(max_index_docs)
                } else {
                    vec_oversample
                };
                let boost = validate_text_query(tq)?;

                let (vec_res, fts_res, wal_res) = tokio::join!(
                    async {
                        match req.filter.as_ref() {
                            Some(expr) => {
                                self.search_indexed_vector_filtered(
                                    ptr,
                                    qvec,
                                    expr,
                                    req.n_probe,
                                    vec_oversample,
                                    need_attrs,
                                    req.include_vectors,
                                )
                                .await
                            }
                            None => {
                                let n_probe = self.resolve_n_probe(req.n_probe, ptr.cluster_count);
                                self.vec_reader
                                    .search_vector_with_options(
                                        ptr,
                                        qvec,
                                        vec_oversample,
                                        n_probe,
                                        None,
                                        need_attrs,
                                        req.include_vectors,
                                    )
                                    .await
                            }
                        }
                    },
                    async {
                        match self
                            .fts_reader
                            .search_bm25_with_dict(
                                ptr,
                                &tq.field,
                                &tq.query,
                                boost,
                                fts_oversample,
                                need_attrs,
                                req.include_vectors,
                            )
                            .await
                        {
                            Ok((r, d)) => Ok((r, d)),
                            Err(FloeError::NotFound { .. }) => Ok((
                                floe_index_fts::FtsSearchResult {
                                    hits: Vec::new(),
                                    obj_store_rtts: 0,
                                    bytes_read: 0,
                                    cache_tier_hits: CacheTierHits::default(),
                                    blocks_decoded: 0,
                                    blocks_pruned: 0,
                                },
                                None,
                            )),
                            Err(e) => Err(e),
                        }
                    },
                    self.fetch_wal_tail(wal_metas)
                );

                let vec_result = vec_res?;
                let (fts_result, dict_opt) = fts_res?;
                let wal_state = wal_res?;

                let wal_rtts = u64::from(wal_state.hit_obj_store);
                obj_store_rtts += vec_result
                    .obj_store_rtts
                    .max(fts_result.obj_store_rtts)
                    .max(wal_rtts);
                bytes_read +=
                    vec_result.bytes_read + fts_result.bytes_read + wal_state.wal_bytes_read;
                merge_cache_hits(&mut cache_tier_hits, &vec_result.cache_tier_hits);
                merge_cache_hits(&mut cache_tier_hits, &fts_result.cache_tier_hits);
                merge_cache_hits(&mut cache_tier_hits, &wal_state.cache_tier_hits);

                // Build merged vector ranked list (index + WAL tail).
                let mut vec_hits = Vec::with_capacity(vec_result.hits.len());
                for hit in vec_result.hits {
                    if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&hit.doc_id) {
                        if wal_seq > hit.wal_seq {
                            continue;
                        }
                    }
                    if !doc_matches_filter(req.filter.as_ref(), hit.attributes.as_ref()) {
                        continue;
                    }
                    vec_hits.push(QueryHit {
                        id: hit.doc_id,
                        score: hit.score,
                        attributes: if req.include_attributes {
                            hit.attributes
                        } else {
                            None
                        },
                        vector: if req.include_vectors {
                            hit.vector
                        } else {
                            None
                        },
                    });
                }
                for doc in wal_state.wal_live_docs.values() {
                    if !doc_matches_filter(req.filter.as_ref(), Some(&doc.attributes)) {
                        continue;
                    }
                    if doc.vector.len() != manifest.schema.vector_dim {
                        return Err(FloeError::CorruptData {
                            key: manifest_key(&req.namespace),
                            reason: format!(
                                "document '{}' vector dimension {} does not match schema {}",
                                doc.id,
                                doc.vector.len(),
                                manifest.schema.vector_dim
                            ),
                        });
                    }
                    let score = score_vector(manifest.schema.metric, qvec, &doc.vector);
                    vec_hits.push(QueryHit {
                        id: doc.id.clone(),
                        score,
                        attributes: if req.include_attributes {
                            Some(doc.attributes.clone())
                        } else {
                            None
                        },
                        vector: if req.include_vectors {
                            Some(doc.vector.clone())
                        } else {
                            None
                        },
                    });
                }
                vec_hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                vec_hits.truncate(vec_branch_k);

                // Build merged BM25 ranked list (index + WAL tail).
                let mut fts_hits = Vec::with_capacity(fts_result.hits.len());
                for hit in fts_result.hits {
                    if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&hit.doc_id) {
                        if wal_seq > hit.wal_seq {
                            continue;
                        }
                    }
                    if !doc_matches_filter(req.filter.as_ref(), hit.attributes.as_ref()) {
                        continue;
                    }
                    fts_hits.push(QueryHit {
                        id: hit.doc_id,
                        score: hit.score,
                        attributes: if req.include_attributes {
                            hit.attributes
                        } else {
                            None
                        },
                        vector: if req.include_vectors {
                            hit.vector
                        } else {
                            None
                        },
                    });
                }
                let wal_fts_hits = score_wal_docs_bm25(
                    &wal_state.wal_live_docs,
                    tq,
                    req.filter.as_ref(),
                    dict_opt.as_ref(),
                    req.include_attributes,
                    req.include_vectors,
                )?;
                fts_hits.extend(wal_fts_hits);
                fts_hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                fts_hits.truncate(vec_branch_k);

                let hits = fuse_ranked_lists(vec_hits, fts_hits, self.fusion_strategy, req.top_k);

                Ok(QueryResponse {
                    hits,
                    stats: QueryExecutionStats {
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        cache_tier_hits,
                        obj_store_rtts,
                        bytes_read,
                        wal_docs_scanned: wal_state.wal_docs_scanned,
                        clusters_probed: vec_result.clusters_probed,
                    },
                })
            }

            // Case 2: Active index + Vector search (pure or filtered, text_query: None).
            (Some(ptr), Some(qvec), None) => {
                let wal_metas = match req.consistency {
                    ConsistencyLevel::Strong => unindexed_wal_metas(&manifest, ptr.indexed_wal_seq),
                    ConsistencyLevel::Eventual => Vec::new(),
                };
                let unindexed_wal_ops: usize = wal_metas.iter().map(|w| w.op_count as usize).sum();
                let max_index_docs = ptr.doc_count as usize;
                let oversampled_top_k = req
                    .top_k
                    .min(max_index_docs)
                    .saturating_add(unindexed_wal_ops.min(1000))
                    .min(max_index_docs);

                let (vec_res, wal_res) = tokio::join!(
                    async {
                        match req.filter.as_ref() {
                            Some(expr) => {
                                self.search_indexed_vector_filtered(
                                    ptr,
                                    qvec,
                                    expr,
                                    req.n_probe,
                                    oversampled_top_k,
                                    need_attrs,
                                    req.include_vectors,
                                )
                                .await
                            }
                            None => {
                                let n_probe = self.resolve_n_probe(req.n_probe, ptr.cluster_count);
                                self.vec_reader
                                    .search_vector_with_options(
                                        ptr,
                                        qvec,
                                        oversampled_top_k,
                                        n_probe,
                                        None,
                                        need_attrs,
                                        req.include_vectors,
                                    )
                                    .await
                            }
                        }
                    },
                    self.fetch_wal_tail(wal_metas)
                );
                let vec_result = vec_res?;
                let wal_state = wal_res?;

                let wal_rtts = u64::from(wal_state.hit_obj_store);
                obj_store_rtts += vec_result.obj_store_rtts.max(wal_rtts);
                bytes_read += vec_result.bytes_read + wal_state.wal_bytes_read;
                merge_cache_hits(&mut cache_tier_hits, &vec_result.cache_tier_hits);
                merge_cache_hits(&mut cache_tier_hits, &wal_state.cache_tier_hits);

                let mut hits = Vec::with_capacity(
                    vec_result
                        .hits
                        .len()
                        .saturating_add(wal_state.wal_live_docs.len())
                        .min(req.top_k),
                );
                for hit in vec_result.hits {
                    if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&hit.doc_id) {
                        if wal_seq > hit.wal_seq {
                            continue;
                        }
                    }
                    if !doc_matches_filter(req.filter.as_ref(), hit.attributes.as_ref()) {
                        continue;
                    }
                    hits.push(QueryHit {
                        id: hit.doc_id,
                        score: hit.score,
                        attributes: if req.include_attributes {
                            hit.attributes
                        } else {
                            None
                        },
                        vector: if req.include_vectors {
                            hit.vector
                        } else {
                            None
                        },
                    });
                }

                for doc in wal_state.wal_live_docs.into_values() {
                    if !doc_matches_filter(req.filter.as_ref(), Some(&doc.attributes)) {
                        continue;
                    }
                    if doc.vector.len() != manifest.schema.vector_dim {
                        return Err(FloeError::CorruptData {
                            key: manifest_key(&req.namespace),
                            reason: format!(
                                "document '{}' vector dimension {} does not match schema {}",
                                doc.id,
                                doc.vector.len(),
                                manifest.schema.vector_dim
                            ),
                        });
                    }
                    let score = score_vector(manifest.schema.metric, qvec, &doc.vector);
                    hits.push(QueryHit {
                        id: doc.id,
                        score,
                        attributes: if req.include_attributes {
                            Some(doc.attributes)
                        } else {
                            None
                        },
                        vector: if req.include_vectors {
                            Some(doc.vector)
                        } else {
                            None
                        },
                    });
                }

                hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                hits.truncate(req.top_k);

                Ok(QueryResponse {
                    hits,
                    stats: QueryExecutionStats {
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        cache_tier_hits,
                        obj_store_rtts,
                        bytes_read,
                        wal_docs_scanned: wal_state.wal_docs_scanned,
                        clusters_probed: vec_result.clusters_probed,
                    },
                })
            }

            // Case 3: Active index + Pure or Filtered BM25 (vector: None, text_query: Some).
            (Some(ptr), None, Some(tq)) => {
                let wal_metas = match req.consistency {
                    ConsistencyLevel::Strong => unindexed_wal_metas(&manifest, ptr.indexed_wal_seq),
                    ConsistencyLevel::Eventual => Vec::new(),
                };
                let unindexed_wal_ops: usize = wal_metas.iter().map(|w| w.op_count as usize).sum();
                let max_index_docs = ptr.doc_count as usize;
                let fts_oversample = if req.filter.is_some() {
                    req.top_k
                        .min(max_index_docs)
                        .saturating_mul(16)
                        .max(256)
                        .saturating_add(unindexed_wal_ops.min(1000))
                        .min(max_index_docs)
                } else {
                    req.top_k
                        .min(max_index_docs)
                        .saturating_add(unindexed_wal_ops.min(1000))
                        .min(max_index_docs)
                };
                let boost = validate_text_query(tq)?;

                let (fts_res, wal_res) = tokio::join!(
                    async {
                        match self
                            .fts_reader
                            .search_bm25_with_dict(
                                ptr,
                                &tq.field,
                                &tq.query,
                                boost,
                                fts_oversample,
                                need_attrs,
                                req.include_vectors,
                            )
                            .await
                        {
                            Ok((r, d)) => Ok((r, d)),
                            Err(FloeError::NotFound { .. }) => Ok((
                                floe_index_fts::FtsSearchResult {
                                    hits: Vec::new(),
                                    obj_store_rtts: 0,
                                    bytes_read: 0,
                                    cache_tier_hits: CacheTierHits::default(),
                                    blocks_decoded: 0,
                                    blocks_pruned: 0,
                                },
                                None,
                            )),
                            Err(e) => Err(e),
                        }
                    },
                    self.fetch_wal_tail(wal_metas)
                );

                let (fts_result, dict_opt) = fts_res?;
                let wal_state = wal_res?;

                let wal_rtts = u64::from(wal_state.hit_obj_store);
                obj_store_rtts += fts_result.obj_store_rtts.max(wal_rtts);
                bytes_read += fts_result.bytes_read + wal_state.wal_bytes_read;
                merge_cache_hits(&mut cache_tier_hits, &fts_result.cache_tier_hits);
                merge_cache_hits(&mut cache_tier_hits, &wal_state.cache_tier_hits);

                let mut hits = Vec::with_capacity(
                    fts_result
                        .hits
                        .len()
                        .saturating_add(wal_state.wal_live_docs.len())
                        .min(req.top_k),
                );
                for hit in fts_result.hits {
                    if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&hit.doc_id) {
                        if wal_seq > hit.wal_seq {
                            continue;
                        }
                    }
                    if !doc_matches_filter(req.filter.as_ref(), hit.attributes.as_ref()) {
                        continue;
                    }
                    hits.push(QueryHit {
                        id: hit.doc_id,
                        score: hit.score,
                        attributes: if req.include_attributes {
                            hit.attributes
                        } else {
                            None
                        },
                        vector: if req.include_vectors {
                            hit.vector
                        } else {
                            None
                        },
                    });
                }

                let wal_hits = score_wal_docs_bm25(
                    &wal_state.wal_live_docs,
                    tq,
                    req.filter.as_ref(),
                    dict_opt.as_ref(),
                    req.include_attributes,
                    req.include_vectors,
                )?;
                hits.extend(wal_hits);

                hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                hits.truncate(req.top_k);

                Ok(QueryResponse {
                    hits,
                    stats: QueryExecutionStats {
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        cache_tier_hits,
                        obj_store_rtts,
                        bytes_read,
                        wal_docs_scanned: wal_state.wal_docs_scanned,
                        clusters_probed: 0,
                    },
                })
            }

            // Case 4: Active index + Pure Filtered Scan (vector: None, text_query: None).
            (Some(ptr), None, None) => {
                let wal_metas = match req.consistency {
                    ConsistencyLevel::Strong => unindexed_wal_metas(&manifest, ptr.indexed_wal_seq),
                    ConsistencyLevel::Eventual => Vec::new(),
                };
                let wal_state = self.fetch_wal_tail(wal_metas).await?;
                let wal_rtts = u64::from(wal_state.hit_obj_store);

                let (mut hits, clusters_probed, idx_rtts, idx_bytes, idx_tier_hits) = self
                    .scan_indexed_filtered_targeted(
                        ptr,
                        req.filter.as_ref(),
                        req.top_k,
                        req.include_attributes,
                        req.include_vectors,
                        manifest.schema.vector_dim,
                        &wal_state.wal_latest_seq,
                    )
                    .await?;

                obj_store_rtts += idx_rtts + wal_rtts;
                bytes_read += idx_bytes + wal_state.wal_bytes_read;
                merge_cache_hits(&mut cache_tier_hits, &idx_tier_hits);
                merge_cache_hits(&mut cache_tier_hits, &wal_state.cache_tier_hits);

                for doc in wal_state.wal_live_docs.into_values() {
                    if !doc_matches_filter(req.filter.as_ref(), Some(&doc.attributes)) {
                        continue;
                    }
                    hits.push(QueryHit {
                        id: doc.id,
                        score: 0.0,
                        attributes: if req.include_attributes {
                            Some(doc.attributes)
                        } else {
                            None
                        },
                        vector: if req.include_vectors {
                            Some(doc.vector)
                        } else {
                            None
                        },
                    });
                }

                hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                hits.truncate(req.top_k);

                Ok(QueryResponse {
                    hits,
                    stats: QueryExecutionStats {
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        cache_tier_hits,
                        obj_store_rtts,
                        bytes_read,
                        wal_docs_scanned: wal_state.wal_docs_scanned,
                        clusters_probed,
                    },
                })
            }

            // Case 5: No active index yet -> Brute-force WAL scan (vector, BM25, filter, hybrid).
            (None, _, _) => {
                let wal_metas = unindexed_wal_metas(&manifest, manifest.indexed_wal_seq);
                let wal_state = self.fetch_wal_tail(wal_metas).await?;
                if wal_state.hit_obj_store {
                    obj_store_rtts += 1;
                }
                bytes_read += wal_state.wal_bytes_read;
                merge_cache_hits(&mut cache_tier_hits, &wal_state.cache_tier_hits);

                let mut hits = match (&req.vector, &req.text_query) {
                    (Some(qvec), Some(tq)) => {
                        let mut vec_hits = Vec::with_capacity(wal_state.wal_live_docs.len());
                        for doc in wal_state.wal_live_docs.values() {
                            if !doc_matches_filter(req.filter.as_ref(), Some(&doc.attributes)) {
                                continue;
                            }
                            if doc.vector.len() != manifest.schema.vector_dim {
                                return Err(FloeError::CorruptData {
                                    key: manifest_key(&req.namespace),
                                    reason: format!(
                                        "document '{}' vector dimension {} does not match schema {}",
                                        doc.id,
                                        doc.vector.len(),
                                        manifest.schema.vector_dim
                                    ),
                                });
                            }
                            let score = score_vector(manifest.schema.metric, qvec, &doc.vector);
                            vec_hits.push(QueryHit {
                                id: doc.id.clone(),
                                score,
                                attributes: if req.include_attributes {
                                    Some(doc.attributes.clone())
                                } else {
                                    None
                                },
                                vector: if req.include_vectors {
                                    Some(doc.vector.clone())
                                } else {
                                    None
                                },
                            });
                        }
                        vec_hits.sort_by(|a, b| {
                            b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
                        });

                        let mut fts_hits = score_wal_docs_bm25(
                            &wal_state.wal_live_docs,
                            tq,
                            req.filter.as_ref(),
                            None,
                            req.include_attributes,
                            req.include_vectors,
                        )?;
                        fts_hits.sort_by(|a, b| {
                            b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
                        });

                        fuse_ranked_lists(vec_hits, fts_hits, self.fusion_strategy, req.top_k)
                    }
                    (None, Some(tq)) => score_wal_docs_bm25(
                        &wal_state.wal_live_docs,
                        tq,
                        req.filter.as_ref(),
                        None,
                        req.include_attributes,
                        req.include_vectors,
                    )?,
                    (Some(qvec), None) => {
                        let mut vec_hits =
                            Vec::with_capacity(wal_state.wal_live_docs.len().min(req.top_k));
                        for doc in wal_state.wal_live_docs.into_values() {
                            if !doc_matches_filter(req.filter.as_ref(), Some(&doc.attributes)) {
                                continue;
                            }
                            if doc.vector.len() != manifest.schema.vector_dim {
                                return Err(FloeError::CorruptData {
                                    key: manifest_key(&req.namespace),
                                    reason: format!(
                                        "document '{}' vector dimension {} does not match schema {}",
                                        doc.id,
                                        doc.vector.len(),
                                        manifest.schema.vector_dim
                                    ),
                                });
                            }
                            let score = score_vector(manifest.schema.metric, qvec, &doc.vector);
                            vec_hits.push(QueryHit {
                                id: doc.id,
                                score,
                                attributes: if req.include_attributes {
                                    Some(doc.attributes)
                                } else {
                                    None
                                },
                                vector: if req.include_vectors {
                                    Some(doc.vector)
                                } else {
                                    None
                                },
                            });
                        }
                        vec_hits
                    }
                    (None, None) => {
                        let mut scan_hits =
                            Vec::with_capacity(wal_state.wal_live_docs.len().min(req.top_k));
                        for doc in wal_state.wal_live_docs.into_values() {
                            if !doc_matches_filter(req.filter.as_ref(), Some(&doc.attributes)) {
                                continue;
                            }
                            scan_hits.push(QueryHit {
                                id: doc.id,
                                score: 0.0,
                                attributes: if req.include_attributes {
                                    Some(doc.attributes)
                                } else {
                                    None
                                },
                                vector: if req.include_vectors {
                                    Some(doc.vector)
                                } else {
                                    None
                                },
                            });
                        }
                        scan_hits
                    }
                };

                // Descending score, deterministic ascending doc_id tie-break, zero-panic total_cmp.
                hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                hits.truncate(req.top_k);

                Ok(QueryResponse {
                    hits,
                    stats: QueryExecutionStats {
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        cache_tier_hits,
                        obj_store_rtts,
                        bytes_read,
                        wal_docs_scanned: wal_state.wal_docs_scanned,
                        clusters_probed: 0,
                    },
                })
            }
        }
    }

    async fn branch(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest> {
        let manifest = self.wal_writer.branch_namespace(src_ns, dst_ns).await?;
        self.invalidate_manifest_cache(dst_ns);
        Ok(manifest)
    }
}
