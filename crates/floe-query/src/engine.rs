use std::collections::{BTreeMap, HashMap, HashSet};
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
use floe_filter::FilterIndexReader;
use floe_index_fts::reader::{FtsCandidateLoc, FtsLocatorResult};
use floe_index_fts::{
    extract_field_tokens, query_term_counts, score_bm25_document, Bm25CorpusStats, Bm25Dict,
    Bm25IndexReader,
};
use floe_index_vec::reader::{VectorCandidateLoc, VectorLocatorResult};
use floe_index_vec::{
    BqScoringMode, CentroidsFile, CentroidsSlice, ClusterBlockSlice, IvfIndexReader,
    LoadedVectorWave1, VectorSearchResult, DEFAULT_BQ_OVERSAMPLE_FACTOR,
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

pub const DEFAULT_RRF_VECTOR_WEIGHT: f32 = 0.75;
pub const DEFAULT_RRF_BM25_WEIGHT: f32 = 0.25;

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
    rrf_weights: Option<(f32, f32)>,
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
            rrf_weights: self.rrf_weights,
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
            .field("rrf_weights", &self.rrf_weights)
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

enum FilteredVectorPrep<S: ObjectStore> {
    LegacyNoAttrs {
        wave1: LoadedVectorWave1,
        base_n_probe: usize,
    },
    Empty {
        obj_store_rtts: u64,
        bytes_read: u64,
        cache_tier_hits: CacheTierHits,
    },
    Planned {
        wave1: LoadedVectorWave1,
        summary_rtts: u64,
        filter_eval_rtts: u64,
        total_bytes_read: u64,
        filter_cache_hits: CacheTierHits,
        combined_mask: ClusterFilterMask,
        eval_cursor: usize,
        vec_reader_eff: IvfIndexReader<S>,
    },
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
            rrf_weights: None,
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
        let mut fts_reader = Bm25IndexReader::with_cache(Arc::clone(&store), Arc::clone(&cache));
        if let Some(pc) = vec_reader.parsed_cache() {
            fts_reader = fts_reader.with_shared_parsed_cache(Arc::clone(pc));
        }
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
            rrf_weights: None,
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

    pub fn with_rrf_weights(mut self, vector_weight: f32, bm25_weight: f32) -> Self {
        let vw = if vector_weight.is_finite() && vector_weight >= 0.0 {
            vector_weight
        } else {
            0.0
        };
        let bw = if bm25_weight.is_finite() && bm25_weight >= 0.0 {
            bm25_weight
        } else {
            0.0
        };
        self.rrf_weights = Some((vw, bw));
        self
    }

    pub fn with_unweighted_rrf(mut self) -> Self {
        self.rrf_weights = None;
        self
    }

    pub fn rrf_weights(&self) -> Option<(f32, f32)> {
        self.rrf_weights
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

    async fn prepare_filtered_vector_search(
        &self,
        ptr: &IndexPointer,
        qvec: &[f32],
        expr: &FilterExpr,
        req_n_probe: Option<usize>,
        oversampled_top_k: usize,
    ) -> Result<FilteredVectorPrep<S>> {
        let (wave1_res, summary_res) = tokio::join!(
            self.vec_reader.load_wave1(ptr),
            self.filter_reader.load_summary(ptr)
        );
        let wave1 = wave1_res?;
        let base_n_probe = self.resolve_n_probe(req_n_probe, ptr.cluster_count);

        let summary_load = match summary_res {
            Ok(s) => s,
            Err(FloeError::NotFound { .. }) => {
                return Ok(FilteredVectorPrep::LegacyNoAttrs {
                    wave1,
                    base_n_probe,
                });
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
            return Ok(FilteredVectorPrep::Empty {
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
            return Ok(FilteredVectorPrep::Empty {
                obj_store_rtts: wave1.obj_store_rtts.max(summary_load.obj_store_rtts),
                bytes_read: wave1.bytes_read + total_bytes_read,
                cache_tier_hits: combined_hits,
            });
        }

        let plan = crate::filter::plan_filtered_clusters(
            &self.filter_reader,
            ptr,
            &summary_load.summary,
            &ranked_candidates,
            expr,
            base_n_probe,
            req_n_probe.is_some(),
            oversampled_top_k,
        )
        .await?;
        let filter_eval_rtts = plan.filter_eval_rtts;
        total_bytes_read += plan.bytes_read;
        merge_cache_hits(&mut filter_cache_hits, &plan.cache_tier_hits);
        let combined_mask = plan.mask;
        let eval_cursor = plan.eval_cursor;
        let matched_docs = plan.matched_docs;

        if combined_mask.allowed_clusters.is_empty() {
            let mut combined_hits = wave1.cache_tier_hits.clone();
            merge_cache_hits(&mut combined_hits, &filter_cache_hits);
            return Ok(FilteredVectorPrep::Empty {
                obj_store_rtts: wave1.obj_store_rtts.max(summary_load.obj_store_rtts)
                    + filter_eval_rtts,
                bytes_read: wave1.bytes_read + total_bytes_read,
                cache_tier_hits: combined_hits,
            });
        }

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

        Ok(FilteredVectorPrep::Planned {
            wave1,
            summary_rtts: summary_load.obj_store_rtts,
            filter_eval_rtts,
            total_bytes_read,
            filter_cache_hits,
            combined_mask,
            eval_cursor,
            vec_reader_eff,
        })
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

        match self
            .prepare_filtered_vector_search(ptr, qvec, expr, req_n_probe, oversampled_top_k)
            .await?
        {
            FilteredVectorPrep::LegacyNoAttrs {
                wave1,
                base_n_probe,
            } => {
                let fallback_k = oversampled_top_k.saturating_mul(16).max(256);
                self.vec_reader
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
                    .await
            }
            FilteredVectorPrep::Empty {
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            } => Ok(VectorSearchResult {
                hits: Vec::new(),
                clusters_probed: 0,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            }),
            FilteredVectorPrep::Planned {
                wave1,
                summary_rtts,
                filter_eval_rtts,
                total_bytes_read,
                filter_cache_hits,
                combined_mask,
                eval_cursor,
                vec_reader_eff,
            } => {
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
                vec_result.obj_store_rtts =
                    wave1.obj_store_rtts.max(summary_rtts) + filter_eval_rtts + wave2_postings_rtts;
                vec_result.bytes_read += total_bytes_read;
                merge_cache_hits(&mut vec_result.cache_tier_hits, &filter_cache_hits);
                Ok(vec_result)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn search_indexed_vector_filtered_locators(
        &self,
        ptr: &IndexPointer,
        qvec: &[f32],
        expr: &FilterExpr,
        req_n_probe: Option<usize>,
        oversampled_top_k: usize,
        stage1_candidate_cap: Option<usize>,
    ) -> Result<(VectorLocatorResult, bool)> {
        if oversampled_top_k == 0 || ptr.cluster_count == 0 || ptr.doc_count == 0 {
            return Ok((
                VectorLocatorResult {
                    hits: Vec::new(),
                    clusters_probed: 0,
                    obj_store_rtts: 0,
                    bytes_read: 0,
                    cache_tier_hits: CacheTierHits::default(),
                },
                false,
            ));
        }

        match self
            .prepare_filtered_vector_search(ptr, qvec, expr, req_n_probe, oversampled_top_k)
            .await?
        {
            FilteredVectorPrep::LegacyNoAttrs {
                wave1,
                base_n_probe,
            } => {
                let fallback_k = oversampled_top_k.saturating_mul(16).max(256);
                let res = self
                    .vec_reader
                    .search_vector_locators_from_wave1(
                        ptr,
                        &wave1,
                        qvec,
                        fallback_k,
                        base_n_probe,
                        None,
                        stage1_candidate_cap,
                    )
                    .await?;
                Ok((res, true))
            }
            FilteredVectorPrep::Empty {
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            } => Ok((
                VectorLocatorResult {
                    hits: Vec::new(),
                    clusters_probed: 0,
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                },
                false,
            )),
            FilteredVectorPrep::Planned {
                wave1,
                summary_rtts,
                filter_eval_rtts,
                total_bytes_read,
                filter_cache_hits,
                combined_mask,
                eval_cursor,
                vec_reader_eff,
            } => {
                let mut vec_result = vec_reader_eff
                    .search_vector_locators_from_wave1(
                        ptr,
                        &wave1,
                        qvec,
                        oversampled_top_k,
                        eval_cursor,
                        Some(&combined_mask),
                        stage1_candidate_cap,
                    )
                    .await?;

                let wave2_postings_rtts = vec_result
                    .obj_store_rtts
                    .saturating_sub(wave1.obj_store_rtts);
                vec_result.obj_store_rtts =
                    wave1.obj_store_rtts.max(summary_rtts) + filter_eval_rtts + wave2_postings_rtts;
                vec_result.bytes_read += total_bytes_read;
                merge_cache_hits(&mut vec_result.cache_tier_hits, &filter_cache_hits);
                Ok((vec_result, false))
            }
        }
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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum HybridDocKey {
    Indexed { cluster_id: u32, local_slot: u32 },
    Wal(DocId),
}

fn fuse_hybrid_keys(
    vec_ranked: &[(HybridDocKey, f32)],
    fts_ranked: &[(HybridDocKey, f32)],
    strategy: FusionStrategy,
    rrf_weights: Option<(f32, f32)>,
) -> Vec<(HybridDocKey, f32)> {
    let mut fused_scores: HashMap<HybridDocKey, f32> =
        HashMap::with_capacity(vec_ranked.len() + fts_ranked.len());

    match strategy {
        FusionStrategy::Rrf { k } => {
            let (vec_w, bm25_w) = rrf_weights.unwrap_or((1.0, 1.0));
            for (rank0, (key, _)) in vec_ranked.iter().enumerate() {
                let contrib = vec_w / (k + (rank0 as f32) + 1.0);
                *fused_scores.entry(key.clone()).or_insert(0.0) += contrib;
            }
            for (rank0, (key, _)) in fts_ranked.iter().enumerate() {
                let contrib = bm25_w / (k + (rank0 as f32) + 1.0);
                *fused_scores.entry(key.clone()).or_insert(0.0) += contrib;
            }
        }
        FusionStrategy::Weighted {
            vector_weight,
            text_weight,
        } => {
            let vec_norm = min_max_normalize_keys(vec_ranked);
            let fts_norm = min_max_normalize_keys(fts_ranked);
            for (key, _) in vec_ranked {
                let n = vec_norm.get(key).copied().unwrap_or(0.0);
                *fused_scores.entry(key.clone()).or_insert(0.0) += vector_weight * n;
            }
            for (key, _) in fts_ranked {
                let n = fts_norm.get(key).copied().unwrap_or(0.0);
                *fused_scores.entry(key.clone()).or_insert(0.0) += text_weight * n;
            }
        }
    }

    let mut out: Vec<(HybridDocKey, f32)> = fused_scores.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

fn min_max_normalize_keys(hits: &[(HybridDocKey, f32)]) -> HashMap<HybridDocKey, f32> {
    if hits.is_empty() {
        return HashMap::new();
    }
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;
    for (_, s) in hits {
        if *s < min_s {
            min_s = *s;
        }
        if *s > max_s {
            max_s = *s;
        }
    }
    let span = max_s - min_s;
    let mut out = HashMap::with_capacity(hits.len());
    for (key, s) in hits {
        let norm = if span <= 1e-12 {
            1.0
        } else {
            (*s - min_s) / span
        };
        out.insert(key.clone(), norm);
    }
    out
}

fn fuse_ranked_lists(
    vec_hits: Vec<QueryHit>,
    fts_hits: Vec<QueryHit>,
    strategy: FusionStrategy,
    rrf_weights: Option<(f32, f32)>,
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
            let (vec_w, bm25_w) = rrf_weights.unwrap_or((1.0, 1.0));
            for (rank0, h) in vec_hits.iter().enumerate() {
                record_payload(h);
                let contrib = vec_w / (k + (rank0 as f32) + 1.0);
                *fused_scores.entry(h.id.clone()).or_insert(0.0) += contrib;
            }
            for (rank0, h) in fts_hits.iter().enumerate() {
                record_payload(h);
                let contrib = bm25_w / (k + (rank0 as f32) + 1.0);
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
                    .saturating_mul(2)
                    .max(20)
                    .min(max_live_docs.max(20));
                let vec_oversample = vec_branch_k
                    .saturating_add(unindexed_wal_ops.min(1000))
                    .min(max_index_docs);
                let stage1_candidate_cap =
                    Some(effective_top_k.saturating_mul(12).max(vec_oversample));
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
                                self.search_indexed_vector_filtered_locators(
                                    ptr,
                                    qvec,
                                    expr,
                                    req.n_probe,
                                    vec_oversample,
                                    stage1_candidate_cap,
                                )
                                .await
                            }
                            None => {
                                let n_probe = self.resolve_n_probe(req.n_probe, ptr.cluster_count);
                                let res = self
                                    .vec_reader
                                    .search_vector_locators_with_options(
                                        ptr,
                                        qvec,
                                        vec_oversample,
                                        n_probe,
                                        None,
                                        stage1_candidate_cap,
                                    )
                                    .await?;
                                Ok((res, false))
                            }
                        }
                    },
                    async {
                        match self
                            .fts_reader
                            .search_bm25_locators_arc(
                                ptr,
                                &tq.field,
                                &tq.query,
                                boost,
                                fts_oversample,
                            )
                            .await
                        {
                            Ok((r, d)) => Ok((r, d)),
                            Err(FloeError::NotFound { .. }) => Ok((
                                FtsLocatorResult {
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

                let (vec_result, vec_used_legacy_no_attrs) = vec_res?;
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

                let mut all_vec_by_loc: HashMap<(u32, u32), &VectorCandidateLoc> =
                    HashMap::with_capacity(vec_result.hits.len());
                for loc in &vec_result.hits {
                    all_vec_by_loc.insert((loc.cluster_id, loc.local_slot), loc);
                }

                let mut fts_by_loc: HashMap<(u32, u32), FtsCandidateLoc> =
                    HashMap::with_capacity(fts_result.hits.len());
                for &loc in &fts_result.hits {
                    fts_by_loc.insert((loc.cluster_id, loc.local_slot), loc);
                }

                let hits = if wal_state.wal_latest_seq.is_empty() && req.filter.is_none() {
                    // Fast path: 0 WAL shadows and 0 filters -> fuse purely on (cluster_id, local_slot)
                    // BEFORE fetching any .pst payloads for BM25 hits, then materialize strictly
                    // for winning top_k docs!
                    let vec_ranked: Vec<(HybridDocKey, f32)> = vec_result
                        .hits
                        .iter()
                        .take(vec_branch_k)
                        .map(|h| {
                            (
                                HybridDocKey::Indexed {
                                    cluster_id: h.cluster_id,
                                    local_slot: h.local_slot,
                                },
                                h.score,
                            )
                        })
                        .collect();

                    let fts_ranked: Vec<(HybridDocKey, f32)> = fts_result
                        .hits
                        .iter()
                        .take(vec_branch_k)
                        .map(|h| {
                            (
                                HybridDocKey::Indexed {
                                    cluster_id: h.cluster_id,
                                    local_slot: h.local_slot,
                                },
                                h.score,
                            )
                        })
                        .collect();

                    let mut fused = fuse_hybrid_keys(
                        &vec_ranked,
                        &fts_ranked,
                        self.fusion_strategy,
                        self.rrf_weights,
                    );
                    if fused.len() > req.top_k {
                        let cutoff = fused[req.top_k - 1].1;
                        let keep_len = fused
                            .iter()
                            .take_while(|(_, s)| s.total_cmp(&cutoff) != std::cmp::Ordering::Less)
                            .count();
                        fused.truncate(keep_len);
                    }

                    let mut to_materialize: Vec<FtsCandidateLoc> = Vec::new();
                    for (key, fused_score) in &fused {
                        if let HybridDocKey::Indexed {
                            cluster_id,
                            local_slot,
                        } = *key
                        {
                            let vec_opt = all_vec_by_loc.get(&(cluster_id, local_slot)).copied();
                            let need_mat =
                                vec_opt.is_none() || req.include_attributes || req.include_vectors;
                            if need_mat {
                                if let Some(&floc) = fts_by_loc.get(&(cluster_id, local_slot)) {
                                    to_materialize.push(FtsCandidateLoc {
                                        score: *fused_score,
                                        ..floc
                                    });
                                } else if let Some(vloc) = vec_opt {
                                    to_materialize.push(FtsCandidateLoc {
                                        bm25_internal_id: vloc.internal_id,
                                        cluster_id: vloc.cluster_id,
                                        local_slot: vloc.local_slot,
                                        wal_seq: vloc.wal_seq,
                                        score: *fused_score,
                                    });
                                }
                            }
                        }
                    }

                    let mut mat_map: HashMap<(u32, u32), floe_core::ScoredInternalDoc> =
                        HashMap::with_capacity(to_materialize.len());
                    if !to_materialize.is_empty() {
                        let (docs, mat_rtts, mat_bytes, mat_hits) = self
                            .fts_reader
                            .materialize_locators(
                                ptr,
                                &to_materialize,
                                req.include_attributes,
                                req.include_vectors,
                            )
                            .await?;
                        obj_store_rtts += mat_rtts;
                        bytes_read += mat_bytes;
                        merge_cache_hits(&mut cache_tier_hits, &mat_hits);
                        for (loc, doc) in to_materialize.into_iter().zip(docs) {
                            mat_map.insert((loc.cluster_id, loc.local_slot), doc);
                        }
                    }

                    let mut out = Vec::with_capacity(fused.len());
                    for (key, fused_score) in fused {
                        if let HybridDocKey::Indexed {
                            cluster_id,
                            local_slot,
                        } = key
                        {
                            if let Some(doc) = mat_map.remove(&(cluster_id, local_slot)) {
                                out.push(QueryHit {
                                    id: doc.doc_id,
                                    score: fused_score,
                                    attributes: if req.include_attributes {
                                        doc.attributes
                                    } else {
                                        None
                                    },
                                    vector: if req.include_vectors {
                                        doc.vector
                                    } else {
                                        None
                                    },
                                });
                            } else if let Some(vloc) = all_vec_by_loc.get(&(cluster_id, local_slot))
                            {
                                out.push(QueryHit {
                                    id: vloc.doc_id.clone(),
                                    score: fused_score,
                                    attributes: None,
                                    vector: None,
                                });
                            }
                        }
                    }
                    out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                    out.truncate(req.top_k);
                    out
                } else {
                    // Strong WAL-shadow / Filtered path: pre-verify any unverified BM25 locators
                    // (and unfiltered legacy vector locators) before RRF rank assignment so
                    // WAL-deleted/updated or filter-rejected docs never steal ranks and flip winners.
                    let mut to_pre_mat: Vec<FtsCandidateLoc> = Vec::new();
                    let mut seen_pre_mat: HashSet<(u32, u32)> = HashSet::new();

                    if vec_used_legacy_no_attrs {
                        for loc in &vec_result.hits {
                            if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&loc.doc_id) {
                                if wal_seq > loc.wal_seq {
                                    continue;
                                }
                            }
                            if seen_pre_mat.insert((loc.cluster_id, loc.local_slot)) {
                                to_pre_mat.push(FtsCandidateLoc {
                                    bm25_internal_id: loc.internal_id,
                                    cluster_id: loc.cluster_id,
                                    local_slot: loc.local_slot,
                                    wal_seq: loc.wal_seq,
                                    score: loc.score,
                                });
                            }
                        }
                    }

                    for &loc in &fts_result.hits {
                        if let Some(vloc) = all_vec_by_loc.get(&(loc.cluster_id, loc.local_slot)) {
                            if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&vloc.doc_id) {
                                if wal_seq > vloc.wal_seq {
                                    continue;
                                }
                            }
                            if !vec_used_legacy_no_attrs {
                                continue;
                            }
                        }
                        if seen_pre_mat.insert((loc.cluster_id, loc.local_slot)) {
                            to_pre_mat.push(loc);
                        }
                    }

                    let mut pre_mat_map: HashMap<(u32, u32), floe_core::ScoredInternalDoc> =
                        HashMap::with_capacity(to_pre_mat.len());
                    if !to_pre_mat.is_empty() {
                        let (docs, mat_rtts, mat_bytes, mat_hits) = self
                            .fts_reader
                            .materialize_locators(ptr, &to_pre_mat, need_attrs, req.include_vectors)
                            .await?;
                        obj_store_rtts += mat_rtts;
                        bytes_read += mat_bytes;
                        merge_cache_hits(&mut cache_tier_hits, &mat_hits);
                        for (loc, doc) in to_pre_mat.into_iter().zip(docs) {
                            pre_mat_map.insert((loc.cluster_id, loc.local_slot), doc);
                        }
                    }

                    let mut vec_candidates: Vec<(HybridDocKey, f32)> =
                        Vec::with_capacity(vec_result.hits.len() + wal_state.wal_live_docs.len());
                    for loc in &vec_result.hits {
                        if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&loc.doc_id) {
                            if wal_seq > loc.wal_seq {
                                continue;
                            }
                        }
                        if vec_used_legacy_no_attrs {
                            let Some(doc) = pre_mat_map.get(&(loc.cluster_id, loc.local_slot))
                            else {
                                continue;
                            };
                            if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&doc.doc_id) {
                                if wal_seq > doc.wal_seq {
                                    continue;
                                }
                            }
                            if !doc_matches_filter(req.filter.as_ref(), doc.attributes.as_ref()) {
                                continue;
                            }
                        }
                        vec_candidates.push((
                            HybridDocKey::Indexed {
                                cluster_id: loc.cluster_id,
                                local_slot: loc.local_slot,
                            },
                            loc.score,
                        ));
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
                        vec_candidates.push((HybridDocKey::Wal(doc.id.clone()), score));
                    }
                    vec_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
                    if req.filter.is_none() {
                        vec_candidates.truncate(vec_branch_k);
                    }

                    let mut fts_candidates: Vec<(HybridDocKey, f32)> =
                        Vec::with_capacity(fts_result.hits.len() + wal_state.wal_live_docs.len());
                    for loc in &fts_result.hits {
                        if let Some(vloc) = all_vec_by_loc.get(&(loc.cluster_id, loc.local_slot)) {
                            if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&vloc.doc_id) {
                                if wal_seq > vloc.wal_seq {
                                    continue;
                                }
                            }
                            if vec_used_legacy_no_attrs {
                                let Some(doc) = pre_mat_map.get(&(loc.cluster_id, loc.local_slot))
                                else {
                                    continue;
                                };
                                if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&doc.doc_id) {
                                    if wal_seq > doc.wal_seq {
                                        continue;
                                    }
                                }
                                if !doc_matches_filter(req.filter.as_ref(), doc.attributes.as_ref())
                                {
                                    continue;
                                }
                            }
                        } else if let Some(doc) = pre_mat_map.get(&(loc.cluster_id, loc.local_slot))
                        {
                            if let Some(&wal_seq) = wal_state.wal_latest_seq.get(&doc.doc_id) {
                                if wal_seq > doc.wal_seq {
                                    continue;
                                }
                            }
                            if !doc_matches_filter(req.filter.as_ref(), doc.attributes.as_ref()) {
                                continue;
                            }
                        } else {
                            continue;
                        }
                        fts_candidates.push((
                            HybridDocKey::Indexed {
                                cluster_id: loc.cluster_id,
                                local_slot: loc.local_slot,
                            },
                            loc.score,
                        ));
                    }
                    let wal_fts_hits = score_wal_docs_bm25(
                        &wal_state.wal_live_docs,
                        tq,
                        req.filter.as_ref(),
                        dict_opt.as_deref(),
                        false,
                        false,
                    )?;
                    for wh in wal_fts_hits {
                        fts_candidates.push((HybridDocKey::Wal(wh.id), wh.score));
                    }
                    fts_candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
                    if req.filter.is_none() {
                        fts_candidates.truncate(
                            vec_branch_k
                                .saturating_add(wal_state.wal_latest_seq.len())
                                .min(fts_candidates.len()),
                        );
                    }

                    let fused = fuse_hybrid_keys(
                        &vec_candidates,
                        &fts_candidates,
                        self.fusion_strategy,
                        self.rrf_weights,
                    );

                    let batch_size = req.top_k.clamp(8, fused.len().max(8));
                    let mut winners: Vec<QueryHit> = Vec::with_capacity(req.top_k.min(fused.len()));
                    let mut cursor = 0usize;
                    let mut cutoff_score: Option<f32> = None;

                    while cursor < fused.len() {
                        if let Some(cut) = cutoff_score {
                            if fused[cursor].1.total_cmp(&cut) == std::cmp::Ordering::Less {
                                break;
                            }
                        } else if winners.len() >= req.top_k {
                            cutoff_score = Some(winners[req.top_k - 1].score);
                            if fused[cursor].1.total_cmp(&winners[req.top_k - 1].score)
                                == std::cmp::Ordering::Less
                            {
                                break;
                            }
                        }

                        let end = cursor.saturating_add(batch_size).min(fused.len());
                        let batch = &fused[cursor..end];
                        cursor = end;

                        let mut to_materialize: Vec<FtsCandidateLoc> = Vec::new();
                        for (key, fused_score) in batch {
                            if let HybridDocKey::Indexed {
                                cluster_id,
                                local_slot,
                            } = *key
                            {
                                if pre_mat_map.contains_key(&(cluster_id, local_slot)) {
                                    continue;
                                }
                                let vec_opt =
                                    all_vec_by_loc.get(&(cluster_id, local_slot)).copied();
                                let can_skip_mat =
                                    vec_opt.is_some() && !need_attrs && !req.include_vectors;
                                if !can_skip_mat {
                                    if let Some(&floc) = fts_by_loc.get(&(cluster_id, local_slot)) {
                                        to_materialize.push(FtsCandidateLoc {
                                            score: *fused_score,
                                            ..floc
                                        });
                                    } else if let Some(vloc) = vec_opt {
                                        to_materialize.push(FtsCandidateLoc {
                                            bm25_internal_id: vloc.internal_id,
                                            cluster_id: vloc.cluster_id,
                                            local_slot: vloc.local_slot,
                                            wal_seq: vloc.wal_seq,
                                            score: *fused_score,
                                        });
                                    }
                                }
                            }
                        }

                        let mut mat_map: HashMap<(u32, u32), floe_core::ScoredInternalDoc> =
                            HashMap::with_capacity(to_materialize.len());
                        if !to_materialize.is_empty() {
                            let (docs, mat_rtts, mat_bytes, mat_hits) = self
                                .fts_reader
                                .materialize_locators(
                                    ptr,
                                    &to_materialize,
                                    need_attrs,
                                    req.include_vectors,
                                )
                                .await?;
                            obj_store_rtts += mat_rtts;
                            bytes_read += mat_bytes;
                            merge_cache_hits(&mut cache_tier_hits, &mat_hits);
                            for (loc, doc) in to_materialize.into_iter().zip(docs) {
                                mat_map.insert((loc.cluster_id, loc.local_slot), doc);
                            }
                        }

                        for (key, fused_score) in batch {
                            match key {
                                HybridDocKey::Wal(doc_id) => {
                                    if let Some(doc) = wal_state.wal_live_docs.get(doc_id) {
                                        winners.push(QueryHit {
                                            id: doc.id.clone(),
                                            score: *fused_score,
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
                                }
                                HybridDocKey::Indexed {
                                    cluster_id,
                                    local_slot,
                                } => {
                                    if let Some(doc) = pre_mat_map
                                        .remove(&(*cluster_id, *local_slot))
                                        .or_else(|| mat_map.remove(&(*cluster_id, *local_slot)))
                                    {
                                        if let Some(&wal_seq) =
                                            wal_state.wal_latest_seq.get(&doc.doc_id)
                                        {
                                            if wal_seq > doc.wal_seq {
                                                continue;
                                            }
                                        }
                                        if !doc_matches_filter(
                                            req.filter.as_ref(),
                                            doc.attributes.as_ref(),
                                        ) {
                                            continue;
                                        }
                                        winners.push(QueryHit {
                                            id: doc.doc_id,
                                            score: *fused_score,
                                            attributes: if req.include_attributes {
                                                doc.attributes
                                            } else {
                                                None
                                            },
                                            vector: if req.include_vectors {
                                                doc.vector
                                            } else {
                                                None
                                            },
                                        });
                                    } else if let Some(vloc) =
                                        all_vec_by_loc.get(&(*cluster_id, *local_slot))
                                    {
                                        if let Some(&wal_seq) =
                                            wal_state.wal_latest_seq.get(&vloc.doc_id)
                                        {
                                            if wal_seq > vloc.wal_seq {
                                                continue;
                                            }
                                        }
                                        winners.push(QueryHit {
                                            id: vloc.doc_id.clone(),
                                            score: *fused_score,
                                            attributes: None,
                                            vector: None,
                                        });
                                    }
                                }
                            }
                        }

                        if winners.len() >= req.top_k && cutoff_score.is_none() {
                            winners.sort_by(|a, b| {
                                b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
                            });
                            cutoff_score = Some(winners[req.top_k - 1].score);
                        }
                    }

                    winners
                        .sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
                    winners.truncate(req.top_k);
                    winners
                };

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
                            .search_bm25_with_dict_arc(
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
                    dict_opt.as_deref(),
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

                        fuse_ranked_lists(
                            vec_hits,
                            fts_hits,
                            self.fusion_strategy,
                            self.rrf_weights,
                            req.top_k,
                        )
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

#[cfg(test)]
mod tests {
    use floe_core::{AttributeSchema, AttributeType, DistanceMetric};
    use floe_index_vec::IvfBuildConfig;
    use floe_indexer::{BackgroundIndexer, Indexer, IndexerConfig};
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore};

    use super::*;

    #[tokio::test]
    async fn weighted_rrf_builder_and_deferred_payload_fetch() {
        assert!((DEFAULT_RRF_VECTOR_WEIGHT - 0.75).abs() < 1e-6);
        assert!((DEFAULT_RRF_BM25_WEIGHT - 0.25).abs() < 1e-6);

        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let base_engine = FloeQueryEngine::new(Arc::clone(&store));
        assert_eq!(base_engine.rrf_weights(), None);

        let weighted_engine = base_engine
            .clone()
            .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 })
            .with_rrf_weights(DEFAULT_RRF_VECTOR_WEIGHT, DEFAULT_RRF_BM25_WEIGHT);
        assert_eq!(weighted_engine.rrf_weights(), Some((0.75, 0.25)));
        assert_eq!(
            weighted_engine.clone().with_unweighted_rrf().rrf_weights(),
            None
        );

        let mut attrs_schema = BTreeMap::new();
        attrs_schema.insert(
            "body".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        base_engine
            .create_namespace(
                "ns_rrf_defer",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: attrs_schema,
                },
            )
            .await
            .expect("create ns");

        // Create 64 docs across 16 clusters:
        // doc-00 is strong in vector; doc-31 is strong in BM25; others are noise with "rust" term
        // so BM25 ranks 20 candidates across many clusters, while top_k = 1 only materializes 1!
        let mut docs = Vec::with_capacity(64);
        for i in 0..64 {
            let mut attrs = BTreeMap::new();
            let body = if i == 0 {
                "rust needle exact".to_string()
            } else if i == 31 {
                "rust rust rust rust".to_string()
            } else if i < 20 {
                format!("rust background {i}")
            } else {
                format!("other item {i}")
            };
            attrs.insert("body".to_string(), AttrValue::String(body));
            let v = if i == 0 {
                vec![1.0, 0.0, 0.0, 0.0]
            } else if i == 31 {
                vec![0.0, 1.0, 0.0, 0.0]
            } else {
                let angle = (i as f32) * 0.25;
                vec![angle.sin() * 0.2, angle.cos(), 0.3, (i as f32) * 0.01]
            };
            docs.push(Document {
                id: format!("doc-{i:02}"),
                vector: v,
                attributes: attrs,
            });
        }
        base_engine
            .upsert("ns_rrf_defer", docs)
            .await
            .expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(16),
                    max_iters: 10,
                    seed: 42,
                },
                enable_bq: true,
                ..Default::default()
            },
        );
        indexer
            .index_namespace("ns_rrf_defer")
            .await
            .expect("index")
            .expect("ptr");

        // Weighted RRF with top_k = 1 (0.75 vec vs 0.25 bm25):
        // doc-00 is vec rank #0 (0.75/61) + also matches "rust" -> beats doc-31 (bm25 rank #0, 0.25/61)!
        store.reset_metrics();
        let resp = weighted_engine
            .query(QueryRequest {
                namespace: "ns_rrf_defer".to_string(),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: Some(TextQuery {
                    field: "body".into(),
                    query: "rust".into(),
                    boost: Some(1.0),
                }),
                filter: None,
                top_k: 1,
                n_probe: Some(2),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("weighted query");
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].id, "doc-00");
        assert!(resp.hits[0].attributes.is_none());
        assert!(resp.hits[0].vector.is_none());

        // Compare unweighted RRF vs weighted RRF on a doc where vec rank #0 vs bm25 rank #0 compete:
        let req_compete = QueryRequest {
            namespace: "ns_rrf_defer".to_string(),
            vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
            text_query: Some(TextQuery {
                field: "body".into(),
                query: "rust".into(),
                boost: Some(1.0),
            }),
            filter: None,
            top_k: 2,
            n_probe: Some(2),
            consistency: ConsistencyLevel::Strong,
            include_attributes: true,
            include_vectors: false,
        };
        let r_weighted = weighted_engine
            .query(req_compete.clone())
            .await
            .expect("weighted");
        let r_unweighted = base_engine
            .clone()
            .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 })
            .query(req_compete)
            .await
            .expect("unweighted");
        assert_eq!(r_weighted.hits.len(), 2);
        assert_eq!(r_unweighted.hits.len(), 2);
        assert_eq!(r_weighted.hits[0].id, "doc-00");
        assert!(r_weighted.hits[0].attributes.is_some());
        // Verify exact weighted RRF vs unweighted RRF score difference on rank 0 winner.
        assert!(r_weighted.hits[0].score < r_unweighted.hits[0].score);
    }

    #[tokio::test]
    async fn hybrid_wal_tombstone_and_filter_do_not_distort_rrf_ranks() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let base_engine = FloeQueryEngine::new(Arc::clone(&store))
            .with_fusion_strategy(FusionStrategy::Rrf { k: 60.0 });

        let mut attrs_schema = BTreeMap::new();
        attrs_schema.insert(
            "body".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        attrs_schema.insert(
            "tag".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        base_engine
            .create_namespace(
                "ns_rrf_wal_filter",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: attrs_schema,
                },
            )
            .await
            .expect("create ns");

        // Construct deterministic rank geometry:
        // - f000: vec rank 0 ([1,0,0,0]), live BM25 rank 10 ("alpha pad0 pad1 pad2"), tag="keep"
        // - f010: vec rank 8, live BM25 rank 0 ("alpha alpha alpha alpha"), tag="keep"
        // - f_drop: vec rank 0.5 ([0.999, 0.04, 0, 0]) and high BM25 ("alpha alpha alpha alpha alpha alpha"), tag="drop"
        //   (filtered out when FilterExpr(tag == "keep") is applied)
        // - v01..v34: near [1,0,0,0] with body="noise" so del-* and b01..b09 stay strictly outside vec_result.hits
        // - b01..b09: far vector [-1,0,0,0], body="alpha alpha", tag="keep" -> occupy live BM25 ranks 1..9
        // - del-00..del-14: far vector [-1,0,0,0], body="alpha alpha alpha alpha alpha", tag="keep"
        //   -> deleted via WAL so they are outside vec_result.hits and MUST NOT steal BM25 ranks 0..14!
        let mut docs = Vec::new();
        let make_doc = |id: String, v: Vec<f32>, body: &str, tag: &str| {
            let mut attrs = BTreeMap::new();
            attrs.insert("body".to_string(), AttrValue::String(body.to_string()));
            attrs.insert("tag".to_string(), AttrValue::String(tag.to_string()));
            Document {
                id,
                vector: v,
                attributes: attrs,
            }
        };

        docs.push(make_doc(
            "f000".to_string(),
            vec![1.0, 0.0, 0.0, 0.0],
            "alpha pad0 pad1 pad2",
            "keep",
        ));
        docs.push(make_doc(
            "f_drop".to_string(),
            vec![1.0, 0.005, 0.0, 0.0],
            "alpha alpha alpha alpha alpha alpha",
            "drop",
        ));
        for i in 1..=34usize {
            if i == 8 {
                // Place f010 at vec rank 8 (behind f000 and v01..v07 both when f_drop is filtered
                // out under tag == "keep" and when f_drop is deleted via WAL).
                docs.push(make_doc(
                    "f010".to_string(),
                    vec![1.0, 0.09, 0.0, 0.0],
                    "alpha alpha alpha alpha",
                    "keep",
                ));
            } else {
                let y = if i < 8 {
                    (i as f32) * 0.01
                } else {
                    ((i + 2) as f32) * 0.01
                };
                docs.push(make_doc(
                    format!("v{i:02}"),
                    vec![1.0, y, 0.0, 0.0],
                    "noise",
                    "keep",
                ));
            }
        }
        for i in 1..=9usize {
            docs.push(make_doc(
                format!("b{i:02}"),
                vec![-1.0, 0.0, (i as f32) * 0.01, 0.0],
                "alpha alpha",
                "keep",
            ));
        }
        for i in 0..15usize {
            docs.push(make_doc(
                format!("del-{i:02}"),
                vec![-1.0, (i as f32) * 0.01, 0.0, 0.0],
                "alpha alpha alpha alpha alpha",
                "keep",
            ));
        }

        base_engine
            .upsert("ns_rrf_wal_filter", docs)
            .await
            .expect("upsert");

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(8),
                    max_iters: 10,
                    seed: 7,
                },
                enable_bq: true,
                ..Default::default()
            },
        );
        indexer
            .index_namespace("ns_rrf_wal_filter")
            .await
            .expect("index")
            .expect("ptr");

        // Delete del-00..del-14 AND f_drop? Keep f_drop in index so part (b) tests FilterExpr!
        let del_ids: Vec<String> = (0..15).map(|i| format!("del-{i:02}")).collect();
        base_engine
            .delete("ns_rrf_wal_filter", del_ids)
            .await
            .expect("wal delete");

        // (a) Unfiltered unweighted RRF with 15 WAL-deleted higher-scoring BM25 hits:
        // Use FilterExpr tag == "keep" OR check unfiltered? Wait: if f_drop is unfiltered it wins,
        // so let's delete f_drop after or filter! Actually let's check part (b) with FilterExpr first,
        // OR even better: delete f_drop after (b)? No: in (a) without filter, f_drop has higher vec & BM25.
        // Instead, let's test (b) first while f_drop exists with tag="drop", then delete f_drop and test (a)
        // unfiltered! Wait: let's check both orders cleanly!

        // Wait: in part (b), with weighted RRF (0.75 / 0.25) + FilterExpr(tag == "keep") + WAL deletes:
        // f000 has vec rank 0 (0.75/61) + BM25 rank 10 (0.25/71) = 0.01581595
        // f010 has vec rank 8 (0.75/69) + BM25 rank 0 (0.25/61) = 0.01496792
        // Wait: what if we want a rank-0 live matching winner scoring 1.0/61.0 = 0.01639344 in (b)?
        // Notice in (b), if we query with a FilterExpr that matches ONLY docs where f010 is rank 0 in BOTH
        // OR if we also check (a) with f_drop excluded! Wait: let's design both (a) and (b) cleanly!
        let weighted_engine = base_engine
            .clone()
            .with_rrf_weights(DEFAULT_RRF_VECTOR_WEIGHT, DEFAULT_RRF_BM25_WEIGHT);

        // Delete f_drop too? Wait: if we test (b) BEFORE deleting f_drop:
        // With FilterExpr tag == "keep", f_drop (tag="drop") MUST NOT steal vec rank 1 or BM25 rank 0!
        // Under tag == "keep", exact oracle scores for weighted RRF:
        // - f000: vec rank 0 (0.75/61) + live BM25 rank 10 (0.25/71) = 0.75/61.0 + 0.25/71.0
        // - f010: vec rank 8 (0.75/69) + live BM25 rank 0  (0.25/61) = 0.75/69.0 + 0.25/61.0
        store.reset_metrics();
        let resp_b = weighted_engine
            .query(QueryRequest {
                namespace: "ns_rrf_wal_filter".to_string(),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: Some(TextQuery {
                    field: "body".into(),
                    query: "alpha".into(),
                    boost: Some(1.0),
                }),
                filter: Some(FilterExpr::Eq(
                    "tag".to_string(),
                    AttrValue::String("keep".to_string()),
                )),
                top_k: 2,
                n_probe: Some(8),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("weighted filtered query");
        assert!(store.snapshot().get_range_count > 0);
        assert_eq!(resp_b.hits.len(), 2);
        assert_eq!(resp_b.hits[0].id, "f000");
        assert_eq!(resp_b.hits[1].id, "f010");
        let expected_b0 = 0.75f32 / 61.0 + 0.25f32 / 71.0;
        let expected_b1 = 0.75f32 / 69.0 + 0.25f32 / 61.0;
        assert!(
            (resp_b.hits[0].score - expected_b0).abs() < 1e-6,
            "weighted filtered rank distortion: got {}, expected {expected_b0}",
            resp_b.hits[0].score
        );
        assert!(
            (resp_b.hits[1].score - expected_b1).abs() < 1e-6,
            "weighted filtered rank distortion: got {}, expected {expected_b1}",
            resp_b.hits[1].score
        );

        // Now delete f_drop as well (16th WAL delete outside or inside) so (a) tests pure unfiltered
        // unweighted RRF where f010 MUST beat f000 with exact oracle RRF scores!
        base_engine
            .delete("ns_rrf_wal_filter", vec!["f_drop".to_string()])
            .await
            .expect("delete f_drop");

        store.reset_metrics();
        let resp_a = base_engine
            .query(QueryRequest {
                namespace: "ns_rrf_wal_filter".to_string(),
                vector: Some(vec![1.0, 0.0, 0.0, 0.0]),
                text_query: Some(TextQuery {
                    field: "body".into(),
                    query: "alpha".into(),
                    boost: Some(1.0),
                }),
                filter: None,
                top_k: 2,
                n_probe: Some(8),
                consistency: ConsistencyLevel::Strong,
                include_attributes: false,
                include_vectors: false,
            })
            .await
            .expect("unweighted wal-delete query");
        assert!(store.snapshot().get_range_count > 0);
        assert_eq!(resp_a.hits.len(), 2);
        assert_eq!(
            resp_a.hits[0].id, "f010",
            "WAL-deleted BM25 hits must not steal ranks and flip f000 above f010"
        );
        assert_eq!(resp_a.hits[1].id, "f000");
        let expected_a0 = 1.0f32 / 69.0 + 1.0f32 / 61.0;
        let expected_a1 = 1.0f32 / 61.0 + 1.0f32 / 71.0;
        assert!(
            (resp_a.hits[0].score - expected_a0).abs() < 1e-6,
            "unweighted WAL-delete rank distortion: got {}, expected {expected_a0}",
            resp_a.hits[0].score
        );
        assert!(
            (resp_a.hits[1].score - expected_a1).abs() < 1e-6,
            "unweighted WAL-delete rank distortion: got {}, expected {expected_a1}",
            resp_a.hits[1].score
        );
    }
}
