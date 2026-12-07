use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use floe_cache::{CacheLayer, CacheTier};
use floe_core::codec::framing::FORMAT_VERSION_V2;
use floe_core::{
    index_file_key, CacheTierHits, FloeError, IndexPointer, Result, ScoredInternalDoc,
};
use floe_index_vec::{CentroidsSlice, ClusterBlockSlice};
use floe_storage::ObjectStore;
use futures::future::try_join_all;

use crate::format::{
    decode_bm25_block, decode_doc_lens_slice, scan_term_block_headers, Bm25BlockMeta, Bm25Dict,
    DecodedBm25Block, DocLocatorEntry,
};
use crate::scoring::{bm25_idf, bm25_term_score, query_term_counts};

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

/// Range-read BM25 index reader implementing Block-Max WAND early termination and selective
/// `doc_locator` -> `postings.bin` cluster resolution (never downloading full `postings.bin`).
pub struct Bm25IndexReader<S: ObjectStore> {
    store: Arc<S>,
    cache: Option<Arc<dyn CacheLayer>>,
}

impl<S: ObjectStore> Clone for Bm25IndexReader<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            cache: self.cache.clone(),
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
        Self { store, cache: None }
    }

    pub fn with_cache(store: Arc<S>, cache: Arc<dyn CacheLayer>) -> Self {
        Self {
            store,
            cache: Some(cache),
        }
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    pub fn cache(&self) -> Option<&Arc<dyn CacheLayer>> {
        self.cache.as_ref()
    }

    /// Loads and verifies `bm25_dict.bin` for `index`.
    pub async fn load_dict(
        &self,
        index: &IndexPointer,
    ) -> Result<(Bm25Dict, u64, u64, CacheTierHits)> {
        let dict_key = index_file_key(&index.prefix, "bm25_dict.bin");
        let (bytes, tier) = self.fetch_full(&dict_key).await?;
        let mut cache_hits = CacheTierHits::default();
        record_cache_tier(&mut cache_hits, tier);
        let rtts = u64::from(tier == CacheTier::ObjectStorage);
        let bytes_read = bytes.len() as u64;
        let dict = Bm25Dict::decode(&dict_key, &bytes)?;
        Ok((dict, rtts, bytes_read, cache_hits))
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
            .search_bm25_with_dict(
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

    /// Executes Block-Max WAND BM25 search and also returns the decoded [`Bm25Dict`] (if the
    /// index has docs) so callers like `floe-query` can score WAL documents with exact corpus stats
    /// without re-fetching `bm25_dict.bin`.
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
        if top_k == 0 || index.doc_count == 0 || boost == 0.0 {
            return Ok((
                FtsSearchResult {
                    hits: Vec::new(),
                    obj_store_rtts: 0,
                    bytes_read: 0,
                    cache_tier_hits: CacheTierHits::default(),
                    blocks_decoded: 0,
                    blocks_pruned: 0,
                },
                None,
            ));
        }

        let qterms = query_term_counts(query_text);
        if qterms.is_empty() {
            return Ok((
                FtsSearchResult {
                    hits: Vec::new(),
                    obj_store_rtts: 0,
                    bytes_read: 0,
                    cache_tier_hits: CacheTierHits::default(),
                    blocks_decoded: 0,
                    blocks_pruned: 0,
                },
                None,
            ));
        }

        // Wave 1: Fetch and verify bm25_dict.bin.
        let (dict, mut obj_store_rtts, mut bytes_read, mut cache_tier_hits) =
            self.load_dict(index).await?;

        if dict.total_docs == 0 {
            return Ok((
                FtsSearchResult {
                    hits: Vec::new(),
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                    blocks_decoded: 0,
                    blocks_pruned: 0,
                },
                Some(dict),
            ));
        }

        let Some((field_idx, field_meta)) = dict.lookup_field(field) else {
            return Ok((
                FtsSearchResult {
                    hits: Vec::new(),
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                    blocks_decoded: 0,
                    blocks_pruned: 0,
                },
                Some(dict),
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
                FtsSearchResult {
                    hits: Vec::new(),
                    obj_store_rtts,
                    bytes_read,
                    cache_tier_hits,
                    blocks_decoded: 0,
                    blocks_pruned: 0,
                },
                Some(dict),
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

        let centroids = CentroidsSlice::decode(&centroids_key, &cen_bytes)?;
        let mut cluster_id_to_idx: HashMap<u32, usize> =
            HashMap::with_capacity(centroids.cluster_count as usize);
        for cidx in 0..centroids.cluster_count as usize {
            let entry = centroids.entry(cidx)?;
            cluster_id_to_idx.insert(entry.cluster_id, cidx);
        }

        // Group winning docs by cluster_id so each winning cluster in postings.bin is fetched once.
        let mut by_cluster: BTreeMap<u32, Vec<(usize, u32, DocLocatorEntry, f32)>> =
            BTreeMap::new();
        for (rank, (winner, (loc_bytes, _))) in
            winners.iter().zip(loc_bytes_list.iter()).enumerate()
        {
            let loc = DocLocatorEntry::decode(&bm25_postings_key, loc_bytes)?;
            by_cluster.entry(loc.cluster_id).or_default().push((
                rank,
                winner.doc_id,
                loc,
                winner.score,
            ));
        }

        let mut cluster_targets: Vec<(u32, String)> = Vec::with_capacity(by_cluster.len());
        let mut postings_requests: Vec<(String, std::ops::Range<u64>)> =
            Vec::with_capacity(by_cluster.len());
        for &cid in by_cluster.keys() {
            let cidx = *cluster_id_to_idx
                .get(&cid)
                .ok_or_else(|| FloeError::CorruptData {
                    key: centroids_key.clone(),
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
            cluster_targets.push((cid, pst_key.clone()));
            postings_requests.push((pst_key, dir_entry.postings_offset..end));
        }

        // Wave 4: Fetch ONLY winning cluster blocks in parallel across distinct postings keys.
        let fetched_clusters = self
            .fetch_keyed_ranges_parallel(
                postings_requests,
                &mut obj_store_rtts,
                &mut cache_tier_hits,
            )
            .await?;

        let is_v2 = centroids.format_version >= FORMAT_VERSION_V2;
        let mut ranked_hits: Vec<(usize, ScoredInternalDoc)> = Vec::with_capacity(winners.len());
        for ((cid, pst_key), block_bytes) in
            cluster_targets.into_iter().zip(fetched_clusters.iter())
        {
            bytes_read += block_bytes.len() as u64;
            let view = ClusterBlockSlice::decode(
                &pst_key,
                block_bytes,
                Some(cid),
                Some(centroids.vector_dim),
            )?;
            if let Some(items) = by_cluster.get(&cid) {
                for &(rank, internal_id, loc, score) in items {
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
                        if actual_internal_id != internal_id {
                            return Err(FloeError::CorruptData {
                                key: pst_key.clone(),
                                reason: format!(
                                    "doc_locator mismatch at cluster {cid} slot {slot}: expected internal_id {internal_id}, got {actual_internal_id}"
                                ),
                            });
                        }
                    }
                    let mut doc = view.extract_scored_doc_with_options(
                        slot,
                        score,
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

    async fn fetch_keyed_ranges_parallel(
        &self,
        requests: Vec<(String, std::ops::Range<u64>)>,
        obj_store_rtts: &mut u64,
        cache_tier_hits: &mut CacheTierHits,
    ) -> Result<Vec<Bytes>> {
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
