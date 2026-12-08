use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use floe_cache::{CacheLayer, CacheTier};
use floe_core::codec::framing::FORMAT_VERSION_V2;
use floe_core::{
    index_file_key, CacheTierHits, FloeError, IndexPointer, Result, ScoredInternalDoc, WalSeq,
};
use floe_index_vec::reader::{ParsedBlockCache, ParsedCentroids, ParsedClusterBlock};
use floe_index_vec::{CentroidsSlice, ClusterBlockSlice};
use floe_storage::ObjectStore;
use futures::future::try_join_all;

use crate::format::{
    decode_bm25_block, decode_doc_lens_slice, scan_term_block_headers, Bm25BlockMeta, Bm25Dict,
    DecodedBm25Block, DocLocatorEntry,
};
use crate::scoring::{bm25_idf, bm25_term_score, query_term_counts};

const DEFAULT_DICT_CACHE_MAX_ENTRIES: usize = 64;

/// Async trait for BM25 full-text search (`docs/spec_traits.md` §6).
#[async_trait]
pub trait FtsIndexReader: Send + Sync + 'static {
    async fn search_bm25(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        top_k: usize,
    ) -> Result<Vec<ScoredInternalDoc>>;
}

/// Detailed BM25 search output including RTT, byte-transfer, cache-tier, and Block-Max WAND
/// pruning telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct FtsSearchResult {
    pub hits: Vec<ScoredInternalDoc>,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
    pub blocks_decoded: usize,
    pub blocks_pruned: usize,
}

/// Lightweight locator-only BM25 candidate returned before `.pst` payload materialization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FtsCandidateLoc {
    pub bm25_internal_id: u32,
    pub cluster_id: u32,
    pub local_slot: u32,
    pub wal_seq: WalSeq,
    pub score: f32,
}

/// Detailed locator-only BM25 search output (0 `centroids.bin` reads and 0 `.pst` reads).
#[derive(Debug, Clone, PartialEq)]
pub struct FtsLocatorResult {
    pub hits: Vec<FtsCandidateLoc>,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
    pub blocks_decoded: usize,
    pub blocks_pruned: usize,
}

struct CachedDictEntry {
    source_ptr: usize,
    source_len: usize,
    dict: Arc<Bm25Dict>,
}

struct DictCacheState {
    max_entries: usize,
    entries: HashMap<String, CachedDictEntry>,
    lru_order: VecDeque<String>,
}

impl DictCacheState {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
        }
    }

    fn get(&mut self, key: &str, source_ptr: usize, source_len: usize) -> Option<Arc<Bm25Dict>> {
        let entry = self.entries.get(key)?;
        if entry.source_ptr != source_ptr || entry.source_len != source_len {
            return None;
        }
        let out = Arc::clone(&entry.dict);
        if let Some(pos) = self.lru_order.iter().position(|k| k == key) {
            self.lru_order.remove(pos);
            self.lru_order.push_back(key.to_string());
        }
        Some(out)
    }

    fn insert(&mut self, key: String, source_ptr: usize, source_len: usize, dict: Arc<Bm25Dict>) {
        if self.max_entries == 0 {
            return;
        }
        if let Some(pos) = self.lru_order.iter().position(|k| k == &key) {
            self.lru_order.remove(pos);
        }
        self.entries.insert(
            key.clone(),
            CachedDictEntry {
                source_ptr,
                source_len,
                dict,
            },
        );
        self.lru_order.push_back(key);
        while self.entries.len() > self.max_entries {
            if let Some(victim) = self.lru_order.pop_front() {
                self.entries.remove(&victim);
            } else {
                break;
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.lru_order.clear();
    }
}

struct Bm25DictCache {
    inner: Mutex<DictCacheState>,
}

impl Default for Bm25DictCache {
    fn default() -> Self {
        Self {
            inner: Mutex::new(DictCacheState::new(DEFAULT_DICT_CACHE_MAX_ENTRIES)),
        }
    }
}

impl Bm25DictCache {
    fn get(&self, key: &str, source_ptr: usize, source_len: usize) -> Option<Arc<Bm25Dict>> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(key, source_ptr, source_len)
    }

    fn insert(&self, key: String, source_ptr: usize, source_len: usize, dict: Arc<Bm25Dict>) {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(key, source_ptr, source_len, dict);
    }

    fn clear(&self) {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
}

enum FtsCentroidsRef<'a> {
    Slice(CentroidsSlice<'a>),
    Parsed(Arc<ParsedCentroids>),
}

impl<'a> FtsCentroidsRef<'a> {
    fn format_version(&self) -> u32 {
        match self {
            Self::Slice(s) => s.format_version,
            Self::Parsed(p) => p.format_version,
        }
    }

    fn cluster_count(&self) -> u32 {
        match self {
            Self::Slice(s) => s.cluster_count,
            Self::Parsed(p) => p.cluster_count,
        }
    }

    fn vector_dim(&self) -> u32 {
        match self {
            Self::Slice(s) => s.vector_dim,
            Self::Parsed(p) => p.vector_dim,
        }
    }

    fn entry(&self, cluster_idx: usize) -> Result<floe_index_vec::ClusterDirectoryEntry> {
        match self {
            Self::Slice(s) => s.entry(cluster_idx),
            Self::Parsed(p) => p.entry(cluster_idx),
        }
    }

    fn postings_key(
        &self,
        entry: &floe_index_vec::ClusterDirectoryEntry,
        index_prefix: &str,
    ) -> Result<String> {
        match self {
            Self::Slice(s) => s.postings_key(entry, index_prefix),
            Self::Parsed(p) => p.postings_key(entry, index_prefix),
        }
    }
}

enum FtsClusterBlockRef<'a> {
    Slice(ClusterBlockSlice<'a>),
    Parsed(Arc<ParsedClusterBlock>),
}

impl<'a> FtsClusterBlockRef<'a> {
    fn wal_seq(&self, slot: usize) -> Result<WalSeq> {
        match self {
            Self::Slice(s) => s.wal_seq(slot),
            Self::Parsed(p) => p.wal_seq(slot),
        }
    }

    fn internal_id(&self, slot: usize) -> Result<u32> {
        match self {
            Self::Slice(s) => s.internal_id(slot),
            Self::Parsed(p) => p.internal_id(slot),
        }
    }

    fn extract_scored_doc_with_options(
        &self,
        slot: usize,
        score: f32,
        include_attributes: bool,
        include_vector: bool,
    ) -> Result<ScoredInternalDoc> {
        match self {
            Self::Slice(s) => {
                s.extract_scored_doc_with_options(slot, score, include_attributes, include_vector)
            }
            Self::Parsed(p) => {
                p.extract_scored_doc_with_options(slot, score, include_attributes, include_vector)
            }
        }
    }
}

/// Range-read BM25 index reader implementing Block-Max WAND early termination and selective
/// `doc_locator` -> `postings.bin` cluster resolution (never downloading full `postings.bin`).
pub struct Bm25IndexReader<S: ObjectStore> {
    store: Arc<S>,
    cache: Option<Arc<dyn CacheLayer>>,
    dict_cache: Option<Arc<Bm25DictCache>>,
    parsed_cache: Option<Arc<ParsedBlockCache>>,
}

impl<S: ObjectStore> Clone for Bm25IndexReader<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            cache: self.cache.clone(),
            dict_cache: self.dict_cache.clone(),
            parsed_cache: self.parsed_cache.clone(),
        }
    }
}

impl<S: ObjectStore> std::fmt::Debug for Bm25IndexReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bm25IndexReader")
            .field("has_cache", &self.cache.is_some())
            .finish()
    }
}

impl<S: ObjectStore> Bm25IndexReader<S> {
    pub fn new(store: Arc<S>) -> Self {
        Self {
            store,
            cache: None,
            dict_cache: None,
            parsed_cache: None,
        }
    }

    pub fn with_cache(store: Arc<S>, cache: Arc<dyn CacheLayer>) -> Self {
        Self {
            store,
            cache: Some(cache),
            dict_cache: Some(Arc::new(Bm25DictCache::default())),
            parsed_cache: Some(Arc::new(ParsedBlockCache::default())),
        }
    }

    pub fn with_shared_parsed_cache(mut self, parsed_cache: Arc<ParsedBlockCache>) -> Self {
        if self.cache.is_some() {
            self.parsed_cache = Some(parsed_cache);
        }
        self
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    pub fn cache(&self) -> Option<&Arc<dyn CacheLayer>> {
        self.cache.as_ref()
    }

    fn check_ram_cache_active(&self) -> bool {
        let Some(ref cache) = self.cache else {
            return false;
        };
        let active = cache.cache_stats().ram_bytes_used > 0;
        if !active {
            if let Some(ref dc) = self.dict_cache {
                dc.clear();
            }
            if let Some(ref pc) = self.parsed_cache {
                pc.clear();
            }
        }
        active
    }

    async fn load_dict_arc(
        &self,
        index: &IndexPointer,
    ) -> Result<(Arc<Bm25Dict>, u64, u64, CacheTierHits)> {
        let dict_key = index_file_key(&index.prefix, "bm25_dict.bin");
        let (bytes, tier) = self.fetch_full(&dict_key).await?;
        let mut cache_hits = CacheTierHits::default();
        record_cache_tier(&mut cache_hits, tier);
        let rtts = u64::from(tier == CacheTier::ObjectStorage);
        let bytes_read = bytes.len() as u64;

        let ptr = bytes.as_ptr() as usize;
        let len = bytes.len();
        let ram_active = self.check_ram_cache_active();

        if tier == CacheTier::Ram && ram_active {
            if let Some(ref dc) = self.dict_cache {
                if let Some(cached) = dc.get(&dict_key, ptr, len) {
                    return Ok((cached, rtts, bytes_read, cache_hits));
                }
            }
        }

        let dict = Arc::new(Bm25Dict::decode(&dict_key, &bytes)?);
        if ram_active {
            if let Some(ref dc) = self.dict_cache {
                dc.insert(dict_key, ptr, len, Arc::clone(&dict));
            }
        }
        Ok((dict, rtts, bytes_read, cache_hits))
    }

    /// Loads and verifies `bm25_dict.bin` for `index`.
    pub async fn load_dict(
        &self,
        index: &IndexPointer,
    ) -> Result<(Bm25Dict, u64, u64, CacheTierHits)> {
        let (dict, rtts, bytes_read, hits) = self.load_dict_arc(index).await?;
        Ok(((*dict).clone(), rtts, bytes_read, hits))
    }

    fn decode_or_get_centroids<'a>(
        &self,
        key: &'a str,
        bytes: &'a Bytes,
        tier: CacheTier,
    ) -> Result<FtsCentroidsRef<'a>> {
        let Some(ref pc) = self.parsed_cache else {
            return Ok(FtsCentroidsRef::Slice(CentroidsSlice::decode(key, bytes)?));
        };
        let ptr = bytes.as_ptr() as usize;
        let len = bytes.len();
        let ram_active = self.check_ram_cache_active();
        if tier == CacheTier::Ram && ram_active {
            if let Some(cached) = pc.get_centroids(key, ptr, len) {
                return Ok(FtsCentroidsRef::Parsed(cached));
            }
        }
        let parsed = Arc::new(ParsedCentroids::decode(key, bytes)?);
        if ram_active {
            pc.insert_centroids(key, ptr, len, Arc::clone(&parsed));
        }
        Ok(FtsCentroidsRef::Parsed(parsed))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_or_get_cluster_block<'a>(
        &self,
        key: &'a str,
        start: u64,
        end: u64,
        bytes: &'a Bytes,
        tier: CacheTier,
        expected_cluster_id: Option<u32>,
        expected_vector_dim: Option<u32>,
    ) -> Result<FtsClusterBlockRef<'a>> {
        let Some(ref pc) = self.parsed_cache else {
            return Ok(FtsClusterBlockRef::Slice(ClusterBlockSlice::decode(
                key,
                bytes,
                expected_cluster_id,
                expected_vector_dim,
            )?));
        };
        let ptr = bytes.as_ptr() as usize;
        let len = bytes.len();
        let ram_active = self.check_ram_cache_active();
        if tier == CacheTier::Ram && ram_active {
            if let Some(cached) = pc.get_cluster(key, start, end, ptr, len) {
                let cid_ok = expected_cluster_id.is_none_or(|c| c == cached.cluster_id);
                let dim_ok = expected_vector_dim.is_none_or(|d| d == cached.vector_dim);
                if cid_ok && dim_ok {
                    return Ok(FtsClusterBlockRef::Parsed(cached));
                }
            }
        }
        let parsed = Arc::new(ParsedClusterBlock::decode(
            key,
            bytes,
            expected_cluster_id,
            expected_vector_dim,
        )?);
        if ram_active {
            pc.insert_cluster(key, start, end, ptr, len, Arc::clone(&parsed));
        }
        Ok(FtsClusterBlockRef::Parsed(parsed))
    }

    /// Executes Block-Max WAND BM25 search with configurable payload materialization and
    /// full execution telemetry.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_bm25_with_options(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        boost: f32,
        top_k: usize,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<FtsSearchResult> {
        let (res, _) = self
            .search_bm25_with_dict_arc(
                index,
                field,
                query_text,
                boost,
                top_k,
                include_attributes,
                include_vectors,
            )
            .await?;
        Ok(res)
    }

    /// Executes Block-Max WAND BM25 search and also returns the decoded [`Bm25Dict`].
    #[allow(clippy::too_many_arguments)]
    pub async fn search_bm25_with_dict(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        boost: f32,
        top_k: usize,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<(FtsSearchResult, Option<Bm25Dict>)> {
        let (res, dict_opt) = self
            .search_bm25_with_dict_arc(
                index,
                field,
                query_text,
                boost,
                top_k,
                include_attributes,
                include_vectors,
            )
            .await?;
        Ok((res, dict_opt.map(|d| (*d).clone())))
    }

    /// Executes Block-Max WAND BM25 search returning a shared `Arc<Bm25Dict>` without cloning.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_bm25_with_dict_arc(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        boost: f32,
        top_k: usize,
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<(FtsSearchResult, Option<Arc<Bm25Dict>>)> {
        let (
            dict_opt,
            winners,
            mut obj_store_rtts,
            mut bytes_read,
            mut cache_tier_hits,
            blocks_decoded,
            blocks_pruned,
        ) = self
            .run_wand_stage(index, field, query_text, boost, top_k)
            .await?;
        let Some(dict) = dict_opt else {
            return Ok((
                FtsSearchResult {
                    hits: Vec::new(),
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                    blocks_decoded,
                    blocks_pruned,
                },
                None,
            ));
        };
        if winners.is_empty() {
            return Ok((
                FtsSearchResult {
                    hits: Vec::new(),
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                    blocks_decoded,
                    blocks_pruned,
                },
                Some(dict),
            ));
        }

        // Wave 3: Fetch centroids.bin + ONLY the winning top_k 16-byte doc_locator entries in parallel.
        let bm25_postings_key = index_file_key(&index.prefix, "bm25_postings.bin");
        let centroids_key = index_file_key(&index.prefix, "centroids.bin");
        let locator_ranges: Vec<std::ops::Range<u64>> = winners
            .iter()
            .map(|w| dict.doc_locator_range(&bm25_postings_key, w.doc_id))
            .collect::<Result<Vec<_>>>()?;

        let (cen_res, loc_res) = futures::join!(
            self.fetch_full(&centroids_key),
            self.fetch_ranges_parallel_raw(&bm25_postings_key, locator_ranges)
        );
        let (cen_bytes, cen_tier) = cen_res?;
        let loc_bytes_list = loc_res?;

        let mut wave3_obj = cen_tier == CacheTier::ObjectStorage;
        record_cache_tier(&mut cache_tier_hits, cen_tier);
        bytes_read += cen_bytes.len() as u64;
        for (bytes, tier) in &loc_bytes_list {
            record_cache_tier(&mut cache_tier_hits, *tier);
            if *tier == CacheTier::ObjectStorage {
                wave3_obj = true;
            }
            bytes_read += bytes.len() as u64;
        }
        if wave3_obj {
            obj_store_rtts += 1;
        }

        let mut locators = Vec::with_capacity(winners.len());
        for (winner, (loc_bytes, _)) in winners.iter().zip(loc_bytes_list.iter()) {
            let loc = DocLocatorEntry::decode(&bm25_postings_key, loc_bytes)?;
            locators.push(FtsCandidateLoc {
                bm25_internal_id: winner.doc_id,
                cluster_id: loc.cluster_id,
                local_slot: loc.local_slot,
                wal_seq: loc.wal_seq,
                score: winner.score,
            });
        }

        let (hits, mat_rtts, mat_bytes, mat_tier_hits) = self
            .materialize_locators_with_centroids(
                index,
                &centroids_key,
                &cen_bytes,
                cen_tier,
                &locators,
                include_attributes,
                include_vectors,
            )
            .await?;
        obj_store_rtts += mat_rtts;
        bytes_read += mat_bytes;
        merge_cache_hits(&mut cache_tier_hits, &mat_tier_hits);

        Ok((
            FtsSearchResult {
                hits,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
                blocks_decoded,
                blocks_pruned,
            },
            Some(dict),
        ))
    }

    /// Executes Wave 1 (`bm25_dict.bin`), Wave 2 (Block-Max WAND), and Wave 3 (`doc_locator`
    /// 16-byte range reads ONLY) with 0 `centroids.bin` reads and 0 `.pst` reads.
    pub async fn search_bm25_locators(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        boost: f32,
        top_k: usize,
    ) -> Result<(FtsLocatorResult, Option<Bm25Dict>)> {
        let (res, dict_opt) = self
            .search_bm25_locators_arc(index, field, query_text, boost, top_k)
            .await?;
        Ok((res, dict_opt.map(|d| (*d).clone())))
    }

    /// Same as [`Self::search_bm25_locators`], returning `Option<Arc<Bm25Dict>>` without cloning.
    pub async fn search_bm25_locators_arc(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        boost: f32,
        top_k: usize,
    ) -> Result<(FtsLocatorResult, Option<Arc<Bm25Dict>>)> {
        let (
            dict_opt,
            winners,
            mut obj_store_rtts,
            mut bytes_read,
            mut cache_tier_hits,
            blocks_decoded,
            blocks_pruned,
        ) = self
            .run_wand_stage(index, field, query_text, boost, top_k)
            .await?;
        let Some(dict) = dict_opt else {
            return Ok((
                FtsLocatorResult {
                    hits: Vec::new(),
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                    blocks_decoded,
                    blocks_pruned,
                },
                None,
            ));
        };
        if winners.is_empty() {
            return Ok((
                FtsLocatorResult {
                    hits: Vec::new(),
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                    blocks_decoded,
                    blocks_pruned,
                },
                Some(dict),
            ));
        }

        // Wave 3: Fetch ONLY the winning top_k 16-byte doc_locator entries (0 centroids, 0 .pst).
        let bm25_postings_key = index_file_key(&index.prefix, "bm25_postings.bin");
        let locator_ranges: Vec<std::ops::Range<u64>> = winners
            .iter()
            .map(|w| dict.doc_locator_range(&bm25_postings_key, w.doc_id))
            .collect::<Result<Vec<_>>>()?;

        let loc_bytes_list = self
            .fetch_ranges_parallel_raw(&bm25_postings_key, locator_ranges)
            .await?;

        let mut wave3_obj = false;
        for (bytes, tier) in &loc_bytes_list {
            record_cache_tier(&mut cache_tier_hits, *tier);
            if *tier == CacheTier::ObjectStorage {
                wave3_obj = true;
            }
            bytes_read += bytes.len() as u64;
        }
        if wave3_obj {
            obj_store_rtts += 1;
        }

        let mut hits = Vec::with_capacity(winners.len());
        for (winner, (loc_bytes, _)) in winners.iter().zip(loc_bytes_list.iter()) {
            let loc = DocLocatorEntry::decode(&bm25_postings_key, loc_bytes)?;
            hits.push(FtsCandidateLoc {
                bm25_internal_id: winner.doc_id,
                cluster_id: loc.cluster_id,
                local_slot: loc.local_slot,
                wal_seq: loc.wal_seq,
                score: winner.score,
            });
        }

        Ok((
            FtsLocatorResult {
                hits,
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
                blocks_decoded,
                blocks_pruned,
            },
            Some(dict),
        ))
    }

    /// Fetches `centroids.bin` + `.pst` ranges strictly for the requested `locators`.
    pub async fn materialize_locators(
        &self,
        index: &IndexPointer,
        locators: &[FtsCandidateLoc],
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<(Vec<ScoredInternalDoc>, u64, u64, CacheTierHits)> {
        if locators.is_empty() {
            return Ok((Vec::new(), 0, 0, CacheTierHits::default()));
        }

        let centroids_key = index_file_key(&index.prefix, "centroids.bin");
        let (cen_bytes, cen_tier) = self.fetch_full(&centroids_key).await?;
        let mut obj_store_rtts = u64::from(cen_tier == CacheTier::ObjectStorage);
        let mut bytes_read = cen_bytes.len() as u64;
        let mut cache_tier_hits = CacheTierHits::default();
        record_cache_tier(&mut cache_tier_hits, cen_tier);

        let (docs, mat_rtts, mat_bytes, mat_hits) = self
            .materialize_locators_with_centroids(
                index,
                &centroids_key,
                &cen_bytes,
                cen_tier,
                locators,
                include_attributes,
                include_vectors,
            )
            .await?;
        obj_store_rtts += mat_rtts;
        bytes_read += mat_bytes;
        merge_cache_hits(&mut cache_tier_hits, &mat_hits);
        Ok((docs, obj_store_rtts, bytes_read, cache_tier_hits))
    }

    #[allow(clippy::too_many_arguments)]
    async fn materialize_locators_with_centroids(
        &self,
        index: &IndexPointer,
        centroids_key: &str,
        cen_bytes: &Bytes,
        cen_tier: CacheTier,
        locators: &[FtsCandidateLoc],
        include_attributes: bool,
        include_vectors: bool,
    ) -> Result<(Vec<ScoredInternalDoc>, u64, u64, CacheTierHits)> {
        let mut obj_store_rtts = 0u64;
        let mut bytes_read = 0u64;
        let mut cache_tier_hits = CacheTierHits::default();

        if locators.is_empty() {
            return Ok((Vec::new(), obj_store_rtts, bytes_read, cache_tier_hits));
        }

        let centroids = self.decode_or_get_centroids(centroids_key, cen_bytes, cen_tier)?;
        let mut cluster_id_to_idx: HashMap<u32, usize> =
            HashMap::with_capacity(centroids.cluster_count() as usize);
        for cidx in 0..centroids.cluster_count() as usize {
            let entry = centroids.entry(cidx)?;
            cluster_id_to_idx.insert(entry.cluster_id, cidx);
        }

        let mut by_cluster: BTreeMap<u32, Vec<(usize, FtsCandidateLoc)>> = BTreeMap::new();
        for (rank, &loc) in locators.iter().enumerate() {
            by_cluster
                .entry(loc.cluster_id)
                .or_default()
                .push((rank, loc));
        }

        let mut cluster_targets: Vec<(u32, String, std::ops::Range<u64>)> =
            Vec::with_capacity(by_cluster.len());
        let mut postings_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(by_cluster.len());
        for &cid in by_cluster.keys() {
            let cidx = *cluster_id_to_idx
                .get(&cid)
                .ok_or_else(|| FloeError::CorruptData {
                    key: centroids_key.to_string(),
                    reason: format!("doc_locator references missing cluster_id {cid}"),
                })?;
            let dir_entry = centroids.entry(cidx)?;
            let pst_key = centroids.postings_key(&dir_entry, &index.prefix)?;
            let end = dir_entry
                .postings_offset
                .checked_add(dir_entry.postings_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!("cluster {cid} postings byte range overflow"),
                })?;
            let range = dir_entry.postings_offset..end;
            cluster_targets.push((cid, pst_key.clone(), range.clone()));
            postings_requests.push((pst_key, range));
        }

        let fetched_clusters = self
            .fetch_keyed_ranges_parallel_with_tiers(
                postings_requests,
                &mut obj_store_rtts,
                &mut cache_tier_hits,
            )
            .await?;

        let is_v2 = centroids.format_version() >= FORMAT_VERSION_V2;
        let expected_dim = Some(centroids.vector_dim());
        let mut ranked_hits: Vec<(usize, ScoredInternalDoc)> = Vec::with_capacity(locators.len());

        for ((cid, pst_key, range), (block_bytes, tier)) in
            cluster_targets.into_iter().zip(fetched_clusters.iter())
        {
            bytes_read += block_bytes.len() as u64;
            let view = self.decode_or_get_cluster_block(
                &pst_key,
                range.start,
                range.end,
                block_bytes,
                *tier,
                Some(cid),
                expected_dim,
            )?;
            if let Some(items) = by_cluster.get(&cid) {
                for &(rank, loc) in items {
                    let slot = loc.local_slot as usize;
                    if is_v2 {
                        let actual_wal_seq = view.wal_seq(slot)?;
                        if actual_wal_seq != loc.wal_seq {
                            return Err(FloeError::CorruptData {
                                key: pst_key.clone(),
                                reason: format!(
                                    "doc_locator mismatch at cluster {cid} slot {slot}: expected wal_seq {}, got {actual_wal_seq}",
                                    loc.wal_seq
                                ),
                            });
                        }
                    } else {
                        let actual_internal_id = view.internal_id(slot)?;
                        if actual_internal_id != loc.bm25_internal_id {
                            return Err(FloeError::CorruptData {
                                key: pst_key.clone(),
                                reason: format!(
                                    "doc_locator mismatch at cluster {cid} slot {slot}: expected internal_id {}, got {actual_internal_id}",
                                    loc.bm25_internal_id
                                ),
                            });
                        }
                    }
                    let mut doc = view.extract_scored_doc_with_options(
                        slot,
                        loc.score,
                        include_attributes,
                        include_vectors,
                    )?;
                    doc.wal_seq = loc.wal_seq.max(doc.wal_seq);
                    ranked_hits.push((rank, doc));
                }
            }
        }

        ranked_hits.sort_by_key(|(rank, _)| *rank);
        let hits = ranked_hits.into_iter().map(|(_, d)| d).collect();
        Ok((hits, obj_store_rtts, bytes_read, cache_tier_hits))
    }

    #[allow(clippy::type_complexity)]
    async fn run_wand_stage(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        boost: f32,
        top_k: usize,
    ) -> Result<(
        Option<Arc<Bm25Dict>>,
        Vec<MinDocScore>,
        u64,
        u64,
        CacheTierHits,
        usize,
        usize,
    )> {
        if top_k == 0 || index.doc_count == 0 || boost == 0.0 {
            return Ok((None, Vec::new(), 0, 0, CacheTierHits::default(), 0, 0));
        }

        let qterms = query_term_counts(query_text);
        if qterms.is_empty() {
            return Ok((None, Vec::new(), 0, 0, CacheTierHits::default(), 0, 0));
        }

        // Wave 1: Fetch and verify bm25_dict.bin (cached in RAM on hot hits).
        let (dict, mut obj_store_rtts, mut bytes_read, mut cache_tier_hits) =
            self.load_dict_arc(index).await?;

        if dict.total_docs == 0 {
            return Ok((
                Some(dict),
                Vec::new(),
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
                0,
                0,
            ));
        }

        let Some((field_idx, field_meta)) = dict.lookup_field(field) else {
            return Ok((
                Some(dict),
                Vec::new(),
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
                0,
                0,
            ));
        };

        let mut matched_terms = Vec::new();
        for (term, qtf) in qterms {
            if let Some(entry) = dict.lookup_term(field, &term) {
                if entry.df > 0 && entry.postings_len > 0 {
                    matched_terms.push((entry.clone(), qtf));
                }
            }
        }

        if matched_terms.is_empty() {
            return Ok((
                Some(dict),
                Vec::new(),
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
                0,
                0,
            ));
        }

        // Wave 2: Parallel get_range for queried field's doc_lens + matched term posting lists.
        let bm25_postings_key = index_file_key(&index.prefix, "bm25_postings.bin");
        let doc_lens_range = dict.field_doc_lens_range(&bm25_postings_key, field_idx)?;

        let mut ranges = Vec::with_capacity(1 + matched_terms.len());
        ranges.push(doc_lens_range);
        for (entry, _) in &matched_terms {
            let end = entry
                .postings_offset
                .checked_add(entry.postings_len as u64)
                .ok_or_else(|| FloeError::CorruptData {
                    key: bm25_postings_key.clone(),
                    reason: "bm25 postings byte range overflow".to_string(),
                })?;
            ranges.push(entry.postings_offset..end);
        }

        let fetched_wave2 = self
            .fetch_ranges_parallel(
                &bm25_postings_key,
                ranges,
                &mut obj_store_rtts,
                &mut cache_tier_hits,
            )
            .await?;

        for b in &fetched_wave2 {
            bytes_read += b.len() as u64;
        }

        let doc_lens =
            decode_doc_lens_slice(&bm25_postings_key, &fetched_wave2[0], dict.total_docs)?;
        let term_slices = &fetched_wave2[1..];

        let mut cursors = Vec::with_capacity(matched_terms.len());
        for ((entry, qtf), slice) in matched_terms.iter().zip(term_slices.iter()) {
            let eff_boost = (boost as f64) * (*qtf as f64);
            let cursor = TermCursor::new(
                &bm25_postings_key,
                slice,
                entry.df,
                dict.total_docs,
                entry.max_term_score,
                eff_boost,
            )?;
            cursors.push(cursor);
        }

        let (winners, blocks_decoded, blocks_pruned) = run_block_max_wand(
            &mut cursors,
            &doc_lens,
            dict.k1,
            dict.b,
            field_meta.avg_doc_len,
            top_k,
        )?;

        Ok((
            Some(dict),
            winners,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
            blocks_decoded,
            blocks_pruned,
        ))
    }

    async fn fetch_full(&self, key: &str) -> Result<(Bytes, CacheTier)> {
        if let Some(ref cache) = self.cache {
            let res = cache.get_immutable_full(key).await?;
            Ok((res.bytes, res.served_from))
        } else {
            let res = self.store.get(key).await?;
            Ok((res.bytes, CacheTier::ObjectStorage))
        }
    }

    async fn fetch_ranges_parallel_raw(
        &self,
        key: &str,
        ranges: Vec<std::ops::Range<u64>>,
    ) -> Result<Vec<(Bytes, CacheTier)>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        try_join_all(ranges.into_iter().map(|range| async move {
            if let Some(ref cache) = self.cache {
                let res = cache.get_immutable_range(key, range).await?;
                Ok((res.bytes, res.served_from))
            } else {
                let bytes = self.store.get_range(key, range).await?;
                Ok((bytes, CacheTier::ObjectStorage))
            }
        }))
        .await
    }

    async fn fetch_ranges_parallel(
        &self,
        key: &str,
        ranges: Vec<std::ops::Range<u64>>,
        obj_store_rtts: &mut u64,
        cache_tier_hits: &mut CacheTierHits,
    ) -> Result<Vec<Bytes>> {
        let fetched = self.fetch_ranges_parallel_raw(key, ranges).await?;
        let mut any_obj = false;
        let mut out = Vec::with_capacity(fetched.len());
        for (bytes, tier) in fetched {
            record_cache_tier(cache_tier_hits, tier);
            if tier == CacheTier::ObjectStorage {
                any_obj = true;
            }
            out.push(bytes);
        }
        if any_obj {
            *obj_store_rtts += 1;
        }
        Ok(out)
    }

    async fn fetch_keyed_ranges_parallel_with_tiers(
        &self,
        requests: Vec<(String, std::ops::Range<u64>)>,
        obj_store_rtts: &mut u64,
        cache_tier_hits: &mut CacheTierHits,
    ) -> Result<Vec<(Bytes, CacheTier)>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let fetched: Vec<(Bytes, CacheTier)> =
            try_join_all(requests.into_iter().map(|(key, range)| async move {
                if let Some(ref cache) = self.cache {
                    let res = cache.get_immutable_range(&key, range).await?;
                    Ok::<_, FloeError>((res.bytes, res.served_from))
                } else {
                    let bytes = self.store.get_range(&key, range).await?;
                    Ok::<_, FloeError>((bytes, CacheTier::ObjectStorage))
                }
            }))
            .await?;

        let mut any_obj = false;
        for (_, tier) in &fetched {
            record_cache_tier(cache_tier_hits, *tier);
            if *tier == CacheTier::ObjectStorage {
                any_obj = true;
            }
        }
        if any_obj {
            *obj_store_rtts += 1;
        }
        Ok(fetched)
    }
}

#[async_trait]
impl<S: ObjectStore> FtsIndexReader for Bm25IndexReader<S> {
    async fn search_bm25(
        &self,
        index: &IndexPointer,
        field: &str,
        query_text: &str,
        top_k: usize,
    ) -> Result<Vec<ScoredInternalDoc>> {
        let res = self
            .search_bm25_with_options(index, field, query_text, 1.0, top_k, true, false)
            .await?;
        Ok(res.hits)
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

#[derive(Debug, Clone, Copy, PartialEq)]
struct MinDocScore {
    doc_id: u32,
    score: f32,
}

impl MinDocScore {
    #[inline]
    fn better_than(&self, other: &Self) -> bool {
        match self.score.total_cmp(&other.score) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => self.doc_id < other.doc_id,
        }
    }
}

impl Eq for MinDocScore {}

impl Ord for MinDocScore {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for BinaryHeap min-heap (worst element on top).
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc_id.cmp(&other.doc_id))
    }
}

impl PartialOrd for MinDocScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct TermCursor<'a> {
    key: &'a str,
    raw_bytes: &'a [u8],
    blocks: Vec<Bm25BlockMeta>,
    decoded: Vec<Option<DecodedBm25Block>>,
    idf: f64,
    eff_boost: f64,
    max_term_score: f64,
    cur_block: usize,
    cur_pos: usize,
    cur_doc_id: u32,
    exhausted: bool,
}

impl<'a> TermCursor<'a> {
    fn new(
        key: &'a str,
        raw_bytes: &'a [u8],
        df: u32,
        total_docs: u64,
        dict_max_term_score: f32,
        eff_boost: f64,
    ) -> Result<Self> {
        let blocks = scan_term_block_headers(key, raw_bytes, Some(df))?;
        let block_count = blocks.len();
        let mut cursor = Self {
            key,
            raw_bytes,
            blocks,
            decoded: vec![None; block_count],
            idf: bm25_idf(total_docs, df),
            eff_boost,
            max_term_score: (dict_max_term_score as f64) * eff_boost,
            cur_block: 0,
            cur_pos: 0,
            cur_doc_id: u32::MAX,
            exhausted: block_count == 0,
        };
        if !cursor.exhausted {
            cursor.ensure_block_decoded(0)?;
            if let Some(first_doc) = cursor.decoded[0].as_ref().and_then(|b| b.doc_ids.first()) {
                cursor.cur_doc_id = *first_doc;
            } else {
                cursor.exhausted = true;
            }
        }
        Ok(cursor)
    }

    fn ensure_block_decoded(&mut self, block_idx: usize) -> Result<()> {
        if self.decoded[block_idx].is_none() {
            let meta = &self.blocks[block_idx];
            let slice = &self.raw_bytes[meta.offset..meta.offset + meta.len];
            let block = decode_bm25_block(self.key, slice)?;
            self.decoded[block_idx] = Some(block);
        }
        Ok(())
    }

    fn shallow_block_for(&self, target: u32) -> Option<usize> {
        if self.exhausted || self.cur_block >= self.blocks.len() {
            return None;
        }
        let rel = self.blocks[self.cur_block..].partition_point(|m| m.block_max_doc_id < target);
        let idx = self.cur_block + rel;
        if idx < self.blocks.len() {
            Some(idx)
        } else {
            None
        }
    }

    fn seek(&mut self, target: u32) -> Result<()> {
        if self.exhausted || self.cur_doc_id >= target {
            return Ok(());
        }
        let Some(b_idx) = self.shallow_block_for(target) else {
            self.exhausted = true;
            self.cur_doc_id = u32::MAX;
            return Ok(());
        };
        if b_idx > self.cur_block {
            self.cur_block = b_idx;
            self.cur_pos = 0;
        }
        self.ensure_block_decoded(self.cur_block)?;
        if let Some(ref block) = self.decoded[self.cur_block] {
            let rel = block.doc_ids[self.cur_pos..].partition_point(|&d| d < target);
            self.cur_pos += rel;
            if self.cur_pos < block.doc_ids.len() {
                self.cur_doc_id = block.doc_ids[self.cur_pos];
                return Ok(());
            }
        }
        self.exhausted = true;
        self.cur_doc_id = u32::MAX;
        Ok(())
    }

    fn advance_one(&mut self) -> Result<()> {
        if self.exhausted {
            return Ok(());
        }
        let cur_len = self.decoded[self.cur_block]
            .as_ref()
            .map(|b| b.doc_ids.len())
            .unwrap_or(0);
        if self.cur_pos + 1 < cur_len {
            self.cur_pos += 1;
            if let Some(ref block) = self.decoded[self.cur_block] {
                self.cur_doc_id = block.doc_ids[self.cur_pos];
            }
            return Ok(());
        }
        if self.cur_block + 1 < self.blocks.len() {
            self.cur_block += 1;
            self.cur_pos = 0;
            self.ensure_block_decoded(self.cur_block)?;
            if let Some(ref block) = self.decoded[self.cur_block] {
                self.cur_doc_id = block.doc_ids[0];
                return Ok(());
            }
        }
        self.exhausted = true;
        self.cur_doc_id = u32::MAX;
        Ok(())
    }

    /// Advances to the next block with `block_max_score * eff_boost >= min_score` without
    /// decoding skipped blocks (used when this is the sole active term or in block-max skip).
    fn advance_skipping_blocks_below(&mut self, min_score: f64) -> Result<()> {
        if self.exhausted {
            return Ok(());
        }
        let cur_len = self.decoded[self.cur_block]
            .as_ref()
            .map(|b| b.doc_ids.len())
            .unwrap_or(0);
        if self.cur_pos + 1 < cur_len {
            self.cur_pos += 1;
            if let Some(ref block) = self.decoded[self.cur_block] {
                self.cur_doc_id = block.doc_ids[self.cur_pos];
            }
            return Ok(());
        }
        let mut next_b = self.cur_block + 1;
        while next_b < self.blocks.len() {
            let ub = (self.blocks[next_b].block_max_score as f64) * self.eff_boost;
            if ub >= min_score {
                self.cur_block = next_b;
                self.cur_pos = 0;
                self.ensure_block_decoded(self.cur_block)?;
                if let Some(ref block) = self.decoded[self.cur_block] {
                    self.cur_doc_id = block.doc_ids[0];
                    return Ok(());
                }
                break;
            }
            next_b += 1;
        }
        self.exhausted = true;
        self.cur_doc_id = u32::MAX;
        Ok(())
    }

    #[inline]
    fn cur_tf(&self) -> u16 {
        self.decoded[self.cur_block]
            .as_ref()
            .and_then(|b| b.tfs.get(self.cur_pos))
            .copied()
            .unwrap_or(0)
    }

    fn decoded_count(&self) -> usize {
        self.decoded.iter().filter(|d| d.is_some()).count()
    }

    fn total_blocks(&self) -> usize {
        self.blocks.len()
    }
}

fn run_block_max_wand(
    cursors: &mut [TermCursor<'_>],
    doc_lens: &[u32],
    k1: f32,
    b: f32,
    avg_dl: f32,
    top_k: usize,
) -> Result<(Vec<MinDocScore>, usize, usize)> {
    let heap_cap = top_k.min(doc_lens.len()).saturating_add(1);
    let mut heap: BinaryHeap<MinDocScore> = BinaryHeap::with_capacity(heap_cap);
    let mut active: Vec<usize> = (0..cursors.len()).collect();

    loop {
        active.retain(|&idx| !cursors[idx].exhausted);
        if active.is_empty() {
            break;
        }
        active.sort_by_key(|&idx| cursors[idx].cur_doc_id);

        let threshold = if heap.len() < top_k {
            0.0f64
        } else {
            heap.peek().map(|h| h.score as f64).unwrap_or(0.0)
        };

        let mut upper_bound = 0.0f64;
        let mut pivot_pos: Option<usize> = None;
        for (pos, &cidx) in active.iter().enumerate() {
            upper_bound += cursors[cidx].max_term_score;
            let hits_threshold = if threshold == 0.0 {
                upper_bound > 0.0
            } else {
                upper_bound >= threshold
            };
            if hits_threshold {
                pivot_pos = Some(pos);
                break;
            }
        }

        let Some(mut pivot) = pivot_pos else {
            break;
        };

        let pivot_doc = cursors[active[pivot]].cur_doc_id;
        while pivot + 1 < active.len() && cursors[active[pivot + 1]].cur_doc_id == pivot_doc {
            pivot += 1;
        }

        // Compute shallow Block-Max upper bound at pivot_doc without decoding blocks.
        let mut block_ub = 0.0f64;
        let mut min_block_end_plus_1 = if pivot + 1 < active.len() {
            cursors[active[pivot + 1]].cur_doc_id
        } else {
            u32::MAX
        };

        for &cidx in &active[..=pivot] {
            if let Some(b_idx) = cursors[cidx].shallow_block_for(pivot_doc) {
                let meta = &cursors[cidx].blocks[b_idx];
                block_ub += (meta.block_max_score as f64) * cursors[cidx].eff_boost;
                let end_plus_1 = meta.block_max_doc_id.saturating_add(1);
                if end_plus_1 < min_block_end_plus_1 {
                    min_block_end_plus_1 = end_plus_1;
                }
            }
        }

        let block_can_beat = if threshold == 0.0 {
            block_ub > 0.0
        } else {
            block_ub >= threshold
        };

        if !block_can_beat {
            let next_target = min_block_end_plus_1.max(pivot_doc.saturating_add(1));
            for &cidx in &active[..=pivot] {
                if cursors[cidx].cur_doc_id < next_target {
                    cursors[cidx].seek(next_target)?;
                }
            }
            continue;
        }

        if cursors[active[0]].cur_doc_id == pivot_doc {
            let dl = doc_lens.get(pivot_doc as usize).copied().unwrap_or(0);
            let mut score_f64 = 0.0f64;
            for &cidx in &active[..=pivot] {
                let tf = cursors[cidx].cur_tf() as u32;
                score_f64 += bm25_term_score(
                    cursors[cidx].idf,
                    tf,
                    k1,
                    b,
                    dl,
                    avg_dl,
                    cursors[cidx].eff_boost,
                );
            }
            let score_f32 = score_f64 as f32;
            if score_f32 > 0.0 {
                let cand = MinDocScore {
                    doc_id: pivot_doc,
                    score: score_f32,
                };
                if heap.len() < top_k {
                    heap.push(cand);
                } else if let Some(min_top) = heap.peek() {
                    if cand.better_than(min_top) {
                        heap.pop();
                        heap.push(cand);
                    }
                }
            }
            if active.len() == 1 {
                let new_threshold = if heap.len() < top_k {
                    0.0f64
                } else {
                    heap.peek().map(|h| h.score as f64).unwrap_or(0.0)
                };
                cursors[active[0]].advance_skipping_blocks_below(new_threshold)?;
            } else {
                for &cidx in &active[..=pivot] {
                    cursors[cidx].advance_one()?;
                }
            }
        } else {
            for &cidx in &active[..pivot] {
                if cursors[cidx].cur_doc_id < pivot_doc {
                    cursors[cidx].seek(pivot_doc)?;
                }
            }
        }
    }

    let total_blocks: usize = cursors.iter().map(TermCursor::total_blocks).sum();
    let blocks_decoded: usize = cursors.iter().map(TermCursor::decoded_count).sum();
    let blocks_pruned = total_blocks.saturating_sub(blocks_decoded);

    let mut winners: Vec<MinDocScore> = heap.into_iter().collect();
    winners.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });

    Ok((winners, blocks_decoded, blocks_pruned))
}

#[cfg(test)]
mod tests {
    use floe_cache::{TieredCacheConfig, TieredCacheObjectStore};
    use floe_core::{AttrValue, AttributeSchema, AttributeType, DistanceMetric, NamespaceSchema};
    use floe_index_vec::{
        build_sharded_ivf_index, IndexDocument, IvfBuildConfig, DEFAULT_ROTATION_SEED,
    };
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore};
    use tempfile::tempdir;

    use super::*;
    use crate::builder::{build_bm25_index, FtsDocRecord};
    use crate::scoring::Bm25Config;

    #[tokio::test]
    async fn search_bm25_locators_reads_zero_centroids_or_pst_and_materialize_matches_exact() {
        let dir = tempdir().expect("tempdir");
        let mut attrs_schema = BTreeMap::new();
        attrs_schema.insert(
            "body".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        let schema = NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes: attrs_schema,
        };

        let docs: Vec<IndexDocument> = (0..64)
            .map(|i| {
                let mut attrs = BTreeMap::new();
                let body = if i == 7 || i == 23 || i == 45 {
                    format!("floe rust vector storage needle {i}")
                } else {
                    format!("background text item {i}")
                };
                attrs.insert("body".to_string(), AttrValue::String(body));
                IndexDocument {
                    doc_id: format!("doc-{i:03}"),
                    wal_seq: (i as u64) + 1,
                    vector: vec![
                        (i % 4 == 0) as u8 as f32,
                        (i % 4 == 1) as u8 as f32,
                        (i % 4 == 2) as u8 as f32,
                        (i % 4 == 3) as u8 as f32,
                    ],
                    attributes: attrs,
                }
            })
            .collect();

        let sharded = build_sharded_ivf_index(
            "fts_loc_ns",
            &docs,
            4,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(8),
                max_iters: 10,
                seed: 77,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .expect("build sharded");

        let mut fts_records = Vec::with_capacity(docs.len());
        let mut bm25_id = 0u32;
        for block in &sharded.blocks {
            for slot in 0..block.doc_count() {
                fts_records.push(FtsDocRecord {
                    internal_id: bm25_id,
                    cluster_id: block.cluster_id,
                    local_slot: slot as u32,
                    wal_seq: block.wal_seqs[slot],
                    attributes: &block.attributes[slot],
                });
                bm25_id += 1;
            }
        }
        let built_bm25 =
            build_bm25_index(&fts_records, &schema, Bm25Config::default()).expect("build bm25");

        let backing = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/fts_loc_ns/indexes/idx1";
        backing
            .put_if_not_exists(
                &index_file_key(prefix, "centroids.bin"),
                sharded.centroids_bytes.clone(),
            )
            .await
            .expect("put centroids");
        for obj in &sharded.objects_to_upload {
            backing
                .put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .expect("put cluster obj");
        }
        backing
            .put_if_not_exists(
                &index_file_key(prefix, "bm25_dict.bin"),
                built_bm25.dict_bytes.clone(),
            )
            .await
            .expect("put dict");
        backing
            .put_if_not_exists(
                &index_file_key(prefix, "bm25_postings.bin"),
                built_bm25.postings_bytes.clone(),
            )
            .await
            .expect("put bm25 postings");

        let cache = Arc::new(
            TieredCacheObjectStore::new(
                Arc::clone(&backing),
                TieredCacheConfig::default().with_nvme_dir(dir.path()),
            )
            .expect("cache"),
        );
        let reader = Bm25IndexReader::with_cache(Arc::clone(&backing), cache.clone());
        let ptr = IndexPointer {
            index_id: "idx1".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 64,
            doc_count: sharded.doc_count,
            cluster_count: sharded.cluster_count,
        };

        // 1. Cold locator search: 1 GET (bm25_dict.bin ONLY) + get_range on bm25_postings.bin ONLY.
        //    0 centroids.bin reads and 0 .pst reads!
        backing.reset_metrics();
        let (loc_res, dict_opt) = reader
            .search_bm25_locators(&ptr, "body", "needle rust", 1.0, 2)
            .await
            .expect("locators");
        assert!(dict_opt.is_some());
        assert_eq!(loc_res.hits.len(), 2);
        let snap_loc = backing.snapshot();
        assert_eq!(snap_loc.get_count, 1); // bm25_dict.bin ONLY (no centroids.bin!)
        assert_eq!(snap_loc.get_range_count, 5); // doc_lens + 2 terms + 2 doc_locators (no .pst!)

        // 2. Materialize ONLY the top-1 winner.
        let (mat_docs, _, _, _) = reader
            .materialize_locators(&ptr, &loc_res.hits[..1], true, false)
            .await
            .expect("materialize");
        assert_eq!(mat_docs.len(), 1);

        let full = reader
            .search_bm25_with_options(&ptr, "body", "needle rust", 1.0, 2, true, false)
            .await
            .expect("full");
        assert_eq!(mat_docs[0], full.hits[0]);

        // 3. Hot RAM hit uses cached Bm25Dict & ParsedCentroids/ParsedClusterBlock with 0 store calls.
        backing.reset_metrics();
        let (hot_loc, _) = reader
            .search_bm25_locators(&ptr, "body", "needle rust", 1.0, 2)
            .await
            .expect("hot locators");
        assert_eq!(hot_loc.hits, loc_res.hits);
        assert_eq!(hot_loc.obj_store_rtts, 0);
        assert_eq!(backing.snapshot().get_count, 0);
        assert_eq!(backing.snapshot().get_range_count, 0);

        // 4. Evicting RAM clears dict_cache and parsed_cache cleanly.
        cache.evict_ram().await;
        assert!(!reader.check_ram_cache_active());
    }
}
