use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use floe_cache::{CacheLayer, CacheTier};
use floe_core::{
    index_file_key, AttrValue, AttributeType, CacheTierHits, ClusterFilterMask, FilterExpr,
    IndexPointer, Result,
};
use floe_storage::ObjectStore;
use futures::future::try_join_all;
use roaring::RoaringBitmap;

use crate::format::{
    AttrClusterBlockSlice, AttrClusterDirEntry, ClusterFieldSummary, DecodedClusterField,
    LoadedAttrSummary,
};

const INITIAL_SUMMARY_READ_BYTES: u64 = 65_536;

/// Output of Wave-1 `attrs.bin` summary loading.
#[derive(Debug, Clone)]
pub struct SummaryLoadResult {
    pub summary: LoadedAttrSummary,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
}

/// Output of Wave-2 `attrs.bin` per-cluster filter evaluation.
#[derive(Debug, Clone)]
pub struct FilterEvalResult {
    pub mask: ClusterFilterMask,
    pub obj_store_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
}

/// Two-wave cluster-aware metadata filter reader backed by [`ObjectStore`] and optional
/// immutable [`CacheLayer`].
pub struct FilterIndexReader<S: ObjectStore> {
    store: Arc<S>,
    cache: Option<Arc<dyn CacheLayer>>,
}

impl<S: ObjectStore> Clone for FilterIndexReader<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            cache: self.cache.clone(),
        }
    }
}

impl<S: ObjectStore> std::fmt::Debug for FilterIndexReader<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FilterIndexReader")
            .field("has_cache", &self.cache.is_some())
            .finish()
    }
}

impl<S: ObjectStore> FilterIndexReader<S> {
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

    /// Wave 1: Fetches and CRC32C-verifies the `attrs.bin` summary directory (`0..summary_total_len`).
    pub async fn load_summary(&self, index: &IndexPointer) -> Result<SummaryLoadResult> {
        let key = index_file_key(&index.prefix, "attrs.bin");
        let mut obj_store_rtts = 0u64;
        let mut bytes_read = 0u64;
        let mut cache_tier_hits = CacheTierHits::default();

        // Small indexes fit entirely under 64KB; fetch_full avoids an out-of-range error.
        let initial_buf = if index.doc_count <= 500 && index.cluster_count <= 32 {
            let (bytes, tier) = self.fetch_full(&key).await?;
            record_cache_tier(&mut cache_tier_hits, tier);
            if tier == CacheTier::ObjectStorage {
                obj_store_rtts += 1;
            }
            bytes_read += bytes.len() as u64;
            bytes
        } else {
            match self.fetch_range(&key, 0..INITIAL_SUMMARY_READ_BYTES).await {
                Ok((bytes, tier)) => {
                    record_cache_tier(&mut cache_tier_hits, tier);
                    if tier == CacheTier::ObjectStorage {
                        obj_store_rtts += 1;
                    }
                    bytes_read += bytes.len() as u64;
                    bytes
                }
                Err(floe_core::FloeError::Storage(_)) => {
                    // File is smaller than INITIAL_SUMMARY_READ_BYTES; read full file in 1 RTT.
                    let (bytes, tier) = self.fetch_full(&key).await?;
                    record_cache_tier(&mut cache_tier_hits, tier);
                    if tier == CacheTier::ObjectStorage {
                        obj_store_rtts += 1;
                    }
                    bytes_read += bytes.len() as u64;
                    bytes
                }
                Err(e) => return Err(e),
            }
        };

        let summary_total_len = LoadedAttrSummary::peek_summary_total_len(&key, &initial_buf)?;
        let summary_bytes = if (initial_buf.len() as u64) >= summary_total_len {
            initial_buf
        } else {
            let (rest, tier) = self
                .fetch_range(&key, initial_buf.len() as u64..summary_total_len)
                .await?;
            record_cache_tier(&mut cache_tier_hits, tier);
            if tier == CacheTier::ObjectStorage {
                obj_store_rtts += 1;
            }
            bytes_read += rest.len() as u64;
            let mut combined = BytesMut::with_capacity(summary_total_len as usize);
            combined.extend_from_slice(&initial_buf);
            combined.extend_from_slice(&rest);
            combined.freeze()
        };

        let summary = LoadedAttrSummary::decode(&key, &summary_bytes)?;
        Ok(SummaryLoadResult {
            summary,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        })
    }

    /// Wave-1 conservative cluster pruning: returns the `RoaringBitmap` of `cluster_id`s
    /// that may contain at least one document matching `expr` (zero false negatives).
    pub fn prune_clusters(&self, summary: &LoadedAttrSummary, expr: &FilterExpr) -> RoaringBitmap {
        let mut allowed = RoaringBitmap::new();
        for (cidx, dir) in summary.directory.iter().enumerate() {
            if dir.doc_count == 0 {
                continue;
            }
            if eval_wave1_cluster(summary, cidx, expr) != Wave1Status::None {
                allowed.insert(dir.cluster_id);
            }
        }
        allowed
    }

    /// Wave 2: Parallel `get_range` for ONLY the requested `cluster_ids` from `attrs.bin`,
    /// CRC32C-verifying each cluster block and evaluating exact per-cluster RoaringBitmap /
    /// columnar numeric masks.
    pub async fn eval_clusters(
        &self,
        index: &IndexPointer,
        summary: &LoadedAttrSummary,
        cluster_ids: &[u32],
        expr: &FilterExpr,
    ) -> Result<FilterEvalResult> {
        let mut obj_store_rtts = 0u64;
        let mut bytes_read = 0u64;
        let mut cache_tier_hits = CacheTierHits::default();

        if cluster_ids.is_empty() {
            return Ok(FilterEvalResult {
                mask: ClusterFilterMask::default(),
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        let dir_by_cid: HashMap<u32, AttrClusterDirEntry> = summary
            .directory
            .iter()
            .copied()
            .map(|e| (e.cluster_id, e))
            .collect();

        let key = index_file_key(&index.prefix, "attrs.bin");
        let mut entries = Vec::with_capacity(cluster_ids.len());
        let mut ranges = Vec::with_capacity(cluster_ids.len());

        for &cid in cluster_ids {
            if let Some(&entry) = dir_by_cid.get(&cid) {
                if entry.doc_count == 0 || entry.cluster_block_len == 0 {
                    continue;
                }
                let end = entry
                    .cluster_block_offset
                    .checked_add(entry.cluster_block_len as u64)
                    .ok_or_else(|| floe_core::FloeError::CorruptData {
                        key: key.clone(),
                        reason: format!("attrs cluster {cid} byte range overflow"),
                    })?;
                entries.push(entry);
                ranges.push(entry.cluster_block_offset..end);
            }
        }

        if entries.is_empty() {
            return Ok(FilterEvalResult {
                mask: ClusterFilterMask::default(),
                obj_store_rtts,
                bytes_read,
                cache_tier_hits,
            });
        }

        let fetched = try_join_all(ranges.into_iter().map(|range| {
            let key = key.clone();
            async move { self.fetch_range(&key, range).await }
        }))
        .await?;

        let mut any_obj = false;
        let mut mask = ClusterFilterMask::default();

        for (entry, (block_bytes, tier)) in entries.into_iter().zip(fetched) {
            record_cache_tier(&mut cache_tier_hits, tier);
            if tier == CacheTier::ObjectStorage {
                any_obj = true;
            }
            bytes_read += block_bytes.len() as u64;

            let view = AttrClusterBlockSlice::decode(
                &key,
                &block_bytes,
                &summary.fields,
                Some(entry.cluster_id),
                Some(entry.doc_count),
            )?;
            let mut field_cache: HashMap<usize, DecodedClusterField> = HashMap::new();
            let eval = eval_wave2_cluster(&view, summary, expr, &mut field_cache)?;
            match eval {
                Wave2Mask::Exact(bm) | Wave2Mask::UpperBound(bm) => {
                    if !bm.is_empty() {
                        mask.allowed_clusters.insert(entry.cluster_id);
                        mask.per_cluster_slots.insert(entry.cluster_id, bm);
                    }
                }
                Wave2Mask::Unknown => {
                    mask.allowed_clusters.insert(entry.cluster_id);
                }
            }
        }

        if any_obj {
            obj_store_rtts += 1;
        }

        Ok(FilterEvalResult {
            mask,
            obj_store_rtts,
            bytes_read,
            cache_tier_hits,
        })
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

    async fn fetch_range(
        &self,
        key: &str,
        range: std::ops::Range<u64>,
    ) -> Result<(Bytes, CacheTier)> {
        if let Some(ref cache) = self.cache {
            let res = cache.get_immutable_range(key, range).await?;
            Ok((res.bytes, res.served_from))
        } else {
            let bytes = self.store.get_range(key, range).await?;
            Ok((bytes, CacheTier::ObjectStorage))
        }
    }
}

/// Cardinality- and selectivity-aware `n_probe` estimate produced from Wave-1 cluster pruning
/// and Wave-2 Roaring Bitmap match cardinalities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectivityEstimate {
    pub s_hat: f64,
    pub target_n_probe: usize,
    pub k_cap: usize,
}

/// Estimates local filter selectivity `s_hat` and target `n_probe` from Wave-1 cluster pruning
/// and Wave-2 Roaring Bitmap match counts.
///
/// - `s_wave1 = (candidate_clusters / max(cluster_count, 1)).clamp(1e-6, 1.0)`
/// - When `probed_docs_so_far > 0`: `s_hat = (matched_docs_so_far / probed_docs_so_far).clamp(1e-4, 1.0)`
/// - Otherwise: `s_hat = s_wave1`
/// - `k_cap = min(candidate_clusters, max(cluster_count / 4, 64, base_n_probe * 4))`
/// - Smooth cardinality-aware expansion:
///   - `s_hat < 0.25`: `min(ceil(base * s_hat^(-0.58)), k_cap)`
///   - `0.25 <= s_hat < 0.75`: `min(ceil(base * s_hat^(-0.50)), k_cap)`
///   - `s_hat >= 0.75` (or `candidate_clusters <= base`): `min(base, candidate_clusters)`
pub fn estimate_selectivity_n_probe(
    base_n_probe: usize,
    cluster_count: u32,
    candidate_clusters: usize,
    matched_docs_so_far: usize,
    probed_docs_so_far: usize,
    top_k: usize,
) -> SelectivityEstimate {
    if cluster_count == 0 || candidate_clusters == 0 || top_k == 0 {
        return SelectivityEstimate {
            s_hat: 0.0,
            target_n_probe: 0,
            k_cap: 0,
        };
    }

    const ALPHA_LOW: f64 = 0.58;
    const ALPHA_MID: f64 = 0.50;

    let base_eff = base_n_probe.max(1);
    let base = base_eff.min(candidate_clusters);
    let s_wave1 = (candidate_clusters as f64 / cluster_count.max(1) as f64).clamp(1e-6, 1.0);
    let s_hat = if probed_docs_so_far > 0 {
        (matched_docs_so_far as f64 / probed_docs_so_far as f64).clamp(1e-4, 1.0)
    } else {
        s_wave1
    };

    let k_cap = candidate_clusters.min(
        (cluster_count as usize / 4)
            .max(64)
            .max(base_eff.saturating_mul(4)),
    );

    let target_n_probe = if candidate_clusters <= base || s_hat >= 0.75 {
        base
    } else {
        let exponent = if s_hat < 0.25 { -ALPHA_LOW } else { -ALPHA_MID };
        let scaled = ((base as f64) * s_hat.powf(exponent)).ceil();
        let capped = scaled.min(k_cap as f64) as usize;
        capped.clamp(base, k_cap.max(base))
    };

    SelectivityEstimate {
        s_hat,
        target_n_probe,
        k_cap,
    }
}

/// Dynamically computes the target `n_probe` under filter selectivity so filtered vector
/// search maintains high recall (`>= 0.92`) without scanning the entire index.
pub fn dynamic_n_probe(
    base_n_probe: usize,
    cluster_count: u32,
    candidate_clusters: usize,
    matched_docs_so_far: usize,
    probed_clusters: usize,
    top_k: usize,
) -> usize {
    let est_probed_docs = if probed_clusters > 0 {
        let per_cluster_est = top_k.saturating_mul(4).max(32);
        probed_clusters.saturating_mul(per_cluster_est)
    } else {
        0
    };
    estimate_selectivity_n_probe(
        base_n_probe,
        cluster_count,
        candidate_clusters,
        matched_docs_so_far,
        est_probed_docs,
        top_k,
    )
    .target_n_probe
}

#[inline]
fn record_cache_tier(hits: &mut CacheTierHits, tier: CacheTier) {
    match tier {
        CacheTier::Ram => hits.ram_hits += 1,
        CacheTier::NvmeDisk => hits.nvme_hits += 1,
        CacheTier::ObjectStorage => hits.obj_store_hits += 1,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wave1Status {
    None,
    SomeMay,
    All,
}

impl Wave1Status {
    fn invert(self) -> Self {
        match self {
            Self::None => Self::All,
            Self::All => Self::None,
            Self::SomeMay => Self::SomeMay,
        }
    }
}

fn eval_wave1_cluster(
    summary: &LoadedAttrSummary,
    cluster_idx: usize,
    expr: &FilterExpr,
) -> Wave1Status {
    match expr {
        FilterExpr::Eq(field, target) => eval_wave1_eq(summary, cluster_idx, field, target),
        FilterExpr::Ne(field, target) => {
            eval_wave1_eq(summary, cluster_idx, field, target).invert()
        }
        FilterExpr::In(field, targets) => {
            if targets.is_empty() {
                return Wave1Status::None;
            }
            let mut any_all = false;
            let mut all_none = true;
            for t in targets {
                match eval_wave1_eq(summary, cluster_idx, field, t) {
                    Wave1Status::All => {
                        any_all = true;
                        all_none = false;
                    }
                    Wave1Status::SomeMay => {
                        all_none = false;
                    }
                    Wave1Status::None => {}
                }
            }
            if any_all {
                Wave1Status::All
            } else if all_none {
                Wave1Status::None
            } else {
                Wave1Status::SomeMay
            }
        }
        FilterExpr::Lt(field, target) => {
            eval_wave1_cmp(summary, cluster_idx, field, target, CmpOp::Lt)
        }
        FilterExpr::Lte(field, target) => {
            eval_wave1_cmp(summary, cluster_idx, field, target, CmpOp::Lte)
        }
        FilterExpr::Gt(field, target) => {
            eval_wave1_cmp(summary, cluster_idx, field, target, CmpOp::Gt)
        }
        FilterExpr::Gte(field, target) => {
            eval_wave1_cmp(summary, cluster_idx, field, target, CmpOp::Gte)
        }
        FilterExpr::And(children) => {
            let mut all_match = true;
            for c in children {
                match eval_wave1_cluster(summary, cluster_idx, c) {
                    Wave1Status::None => return Wave1Status::None,
                    Wave1Status::SomeMay => all_match = false,
                    Wave1Status::All => {}
                }
            }
            if all_match {
                Wave1Status::All
            } else {
                Wave1Status::SomeMay
            }
        }
        FilterExpr::Or(children) => {
            let mut any_some = false;
            for c in children {
                match eval_wave1_cluster(summary, cluster_idx, c) {
                    Wave1Status::All => return Wave1Status::All,
                    Wave1Status::SomeMay => any_some = true,
                    Wave1Status::None => {}
                }
            }
            if any_some {
                Wave1Status::SomeMay
            } else {
                Wave1Status::None
            }
        }
        FilterExpr::Not(inner) => eval_wave1_cluster(summary, cluster_idx, inner).invert(),
    }
}

fn eval_wave1_eq(
    summary: &LoadedAttrSummary,
    cluster_idx: usize,
    field: &str,
    target: &AttrValue,
) -> Wave1Status {
    let Some((fidx, _)) = summary.field_index(field) else {
        return Wave1Status::SomeMay;
    };
    let field_sum = summary.cluster_summary(cluster_idx, fidx);

    if matches!(target, AttrValue::Null) {
        return match field_sum {
            ClusterFieldSummary::I64 {
                has_value,
                has_null,
                ..
            } => {
                if !has_value {
                    Wave1Status::All
                } else if !has_null {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
            ClusterFieldSummary::F64 {
                has_value,
                has_null,
                has_nan,
                ..
            } => {
                if !has_value && !has_nan {
                    Wave1Status::All
                } else if !has_null {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
            ClusterFieldSummary::Bool {
                has_true,
                has_false,
                has_null,
            } => {
                if !has_true && !has_false {
                    Wave1Status::All
                } else if !has_null {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
            ClusterFieldSummary::String {
                has_non_null,
                has_null,
                ..
            } => {
                if !has_non_null {
                    Wave1Status::All
                } else if !has_null {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
        };
    }

    match field_sum {
        ClusterFieldSummary::I64 {
            has_value,
            has_null,
            min_val,
            max_val,
        } => {
            if !*has_value {
                return Wave1Status::None;
            }
            match target {
                AttrValue::Int(t) => {
                    if *t < *min_val || *t > *max_val {
                        Wave1Status::None
                    } else if !*has_null && *min_val == *t && *max_val == *t {
                        Wave1Status::All
                    } else {
                        Wave1Status::SomeMay
                    }
                }
                AttrValue::Float(f) => {
                    if f.is_nan() || *f < (*min_val as f64) || *f > (*max_val as f64) {
                        Wave1Status::None
                    } else {
                        Wave1Status::SomeMay
                    }
                }
                _ => Wave1Status::None,
            }
        }
        ClusterFieldSummary::F64 {
            has_value,
            has_null,
            has_nan,
            min_val,
            max_val,
        } => {
            let f = match target {
                AttrValue::Float(f) => *f,
                AttrValue::Int(i) => *i as f64,
                _ => return Wave1Status::None,
            };
            if !*has_value || f.is_nan() || f < *min_val || f > *max_val {
                Wave1Status::None
            } else if !*has_null && !*has_nan && *min_val == f && *max_val == f {
                Wave1Status::All
            } else {
                Wave1Status::SomeMay
            }
        }
        ClusterFieldSummary::Bool {
            has_true,
            has_false,
            has_null,
        } => match target {
            AttrValue::Bool(true) => {
                if !*has_true {
                    Wave1Status::None
                } else if !*has_false && !*has_null {
                    Wave1Status::All
                } else {
                    Wave1Status::SomeMay
                }
            }
            AttrValue::Bool(false) => {
                if !*has_false {
                    Wave1Status::None
                } else if !*has_true && !*has_null {
                    Wave1Status::All
                } else {
                    Wave1Status::SomeMay
                }
            }
            _ => Wave1Status::None,
        },
        ClusterFieldSummary::String {
            has_non_null,
            bloom,
            ..
        } => match target {
            AttrValue::String(s) => {
                if !*has_non_null || !bloom.might_contain(s) {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
            AttrValue::StringList(_) => {
                if !*has_non_null {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
            _ => Wave1Status::None,
        },
    }
}

#[derive(Debug, Clone, Copy)]
enum CmpOp {
    Lt,
    Lte,
    Gt,
    Gte,
}

fn eval_wave1_cmp(
    summary: &LoadedAttrSummary,
    cluster_idx: usize,
    field: &str,
    target: &AttrValue,
    op: CmpOp,
) -> Wave1Status {
    let Some((fidx, _)) = summary.field_index(field) else {
        return Wave1Status::SomeMay;
    };
    let field_sum = summary.cluster_summary(cluster_idx, fidx);

    match field_sum {
        ClusterFieldSummary::I64 {
            has_value,
            has_null,
            min_val,
            max_val,
        } => {
            if !*has_value {
                return Wave1Status::None;
            }
            match target {
                AttrValue::Int(t) => match op {
                    CmpOp::Lt => {
                        if *min_val >= *t {
                            Wave1Status::None
                        } else if !*has_null && *max_val < *t {
                            Wave1Status::All
                        } else {
                            Wave1Status::SomeMay
                        }
                    }
                    CmpOp::Lte => {
                        if *min_val > *t {
                            Wave1Status::None
                        } else if !*has_null && *max_val <= *t {
                            Wave1Status::All
                        } else {
                            Wave1Status::SomeMay
                        }
                    }
                    CmpOp::Gt => {
                        if *max_val <= *t {
                            Wave1Status::None
                        } else if !*has_null && *min_val > *t {
                            Wave1Status::All
                        } else {
                            Wave1Status::SomeMay
                        }
                    }
                    CmpOp::Gte => {
                        if *max_val < *t {
                            Wave1Status::None
                        } else if !*has_null && *min_val >= *t {
                            Wave1Status::All
                        } else {
                            Wave1Status::SomeMay
                        }
                    }
                },
                AttrValue::Float(f) => {
                    if f.is_nan() {
                        return Wave1Status::None;
                    }
                    let min_f = *min_val as f64;
                    let max_f = *max_val as f64;
                    match op {
                        CmpOp::Lt => {
                            if min_f >= *f {
                                Wave1Status::None
                            } else if !*has_null && max_f < *f {
                                Wave1Status::All
                            } else {
                                Wave1Status::SomeMay
                            }
                        }
                        CmpOp::Lte => {
                            if min_f > *f {
                                Wave1Status::None
                            } else if !*has_null && max_f <= *f {
                                Wave1Status::All
                            } else {
                                Wave1Status::SomeMay
                            }
                        }
                        CmpOp::Gt => {
                            if max_f <= *f {
                                Wave1Status::None
                            } else if !*has_null && min_f > *f {
                                Wave1Status::All
                            } else {
                                Wave1Status::SomeMay
                            }
                        }
                        CmpOp::Gte => {
                            if max_f < *f {
                                Wave1Status::None
                            } else if !*has_null && min_f >= *f {
                                Wave1Status::All
                            } else {
                                Wave1Status::SomeMay
                            }
                        }
                    }
                }
                _ => Wave1Status::None,
            }
        }
        ClusterFieldSummary::F64 {
            has_value,
            has_null,
            has_nan,
            min_val,
            max_val,
        } => {
            let f = match target {
                AttrValue::Float(f) => *f,
                AttrValue::Int(i) => *i as f64,
                _ => return Wave1Status::None,
            };
            if !*has_value || f.is_nan() {
                return Wave1Status::None;
            }
            let no_missing = !*has_null && !*has_nan;
            match op {
                CmpOp::Lt => {
                    if *min_val >= f {
                        Wave1Status::None
                    } else if no_missing && *max_val < f {
                        Wave1Status::All
                    } else {
                        Wave1Status::SomeMay
                    }
                }
                CmpOp::Lte => {
                    if *min_val > f {
                        Wave1Status::None
                    } else if no_missing && *max_val <= f {
                        Wave1Status::All
                    } else {
                        Wave1Status::SomeMay
                    }
                }
                CmpOp::Gt => {
                    if *max_val <= f {
                        Wave1Status::None
                    } else if no_missing && *min_val > f {
                        Wave1Status::All
                    } else {
                        Wave1Status::SomeMay
                    }
                }
                CmpOp::Gte => {
                    if *max_val < f {
                        Wave1Status::None
                    } else if no_missing && *min_val >= f {
                        Wave1Status::All
                    } else {
                        Wave1Status::SomeMay
                    }
                }
            }
        }
        ClusterFieldSummary::String { has_non_null, .. } => match target {
            AttrValue::String(_) => {
                if !*has_non_null {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
            _ => Wave1Status::None,
        },
        ClusterFieldSummary::Bool {
            has_true,
            has_false,
            ..
        } => match target {
            AttrValue::Bool(_) => {
                if !*has_true && !*has_false {
                    Wave1Status::None
                } else {
                    Wave1Status::SomeMay
                }
            }
            _ => Wave1Status::None,
        },
    }
}

enum Wave2Mask {
    Exact(RoaringBitmap),
    UpperBound(RoaringBitmap),
    Unknown,
}

fn all_slots_bitmap(doc_count: u32) -> RoaringBitmap {
    let mut bm = RoaringBitmap::new();
    bm.insert_range(0..doc_count);
    bm
}

fn eval_wave2_cluster(
    view: &AttrClusterBlockSlice<'_>,
    summary: &LoadedAttrSummary,
    expr: &FilterExpr,
    cache: &mut HashMap<usize, DecodedClusterField>,
) -> Result<Wave2Mask> {
    match expr {
        FilterExpr::Eq(field, target) => eval_wave2_eq(view, summary, field, target, cache),
        FilterExpr::Ne(field, target) => {
            match eval_wave2_eq(view, summary, field, target, cache)? {
                Wave2Mask::Exact(bm) => Ok(Wave2Mask::Exact(all_slots_bitmap(view.doc_count) - bm)),
                Wave2Mask::UpperBound(_) | Wave2Mask::Unknown => Ok(Wave2Mask::Unknown),
            }
        }
        FilterExpr::In(field, targets) => {
            let mut acc = RoaringBitmap::new();
            let mut has_imprecise = false;
            for t in targets {
                match eval_wave2_eq(view, summary, field, t, cache)? {
                    Wave2Mask::Exact(bm) => acc |= bm,
                    Wave2Mask::UpperBound(bm) => {
                        has_imprecise = true;
                        acc |= bm;
                    }
                    Wave2Mask::Unknown => return Ok(Wave2Mask::Unknown),
                }
            }
            if has_imprecise {
                Ok(Wave2Mask::UpperBound(acc))
            } else {
                Ok(Wave2Mask::Exact(acc))
            }
        }
        FilterExpr::Lt(field, target) => {
            eval_wave2_cmp(view, summary, field, target, CmpOp::Lt, cache)
        }
        FilterExpr::Lte(field, target) => {
            eval_wave2_cmp(view, summary, field, target, CmpOp::Lte, cache)
        }
        FilterExpr::Gt(field, target) => {
            eval_wave2_cmp(view, summary, field, target, CmpOp::Gt, cache)
        }
        FilterExpr::Gte(field, target) => {
            eval_wave2_cmp(view, summary, field, target, CmpOp::Gte, cache)
        }
        FilterExpr::And(children) => {
            let mut acc: Option<RoaringBitmap> = None;
            let mut has_imprecise = false;
            for c in children {
                match eval_wave2_cluster(view, summary, c, cache)? {
                    Wave2Mask::Exact(bm) => {
                        if bm.is_empty() {
                            return Ok(Wave2Mask::Exact(RoaringBitmap::new()));
                        }
                        acc = Some(match acc {
                            Some(prev) => prev & bm,
                            None => bm,
                        });
                    }
                    Wave2Mask::UpperBound(bm) => {
                        if bm.is_empty() {
                            return Ok(Wave2Mask::Exact(RoaringBitmap::new()));
                        }
                        has_imprecise = true;
                        acc = Some(match acc {
                            Some(prev) => prev & bm,
                            None => bm,
                        });
                    }
                    Wave2Mask::Unknown => {
                        has_imprecise = true;
                    }
                }
                if let Some(ref cur) = acc {
                    if cur.is_empty() {
                        return Ok(Wave2Mask::Exact(RoaringBitmap::new()));
                    }
                }
            }
            Ok(match acc {
                Some(bm) if has_imprecise => Wave2Mask::UpperBound(bm),
                Some(bm) => Wave2Mask::Exact(bm),
                None => Wave2Mask::Unknown,
            })
        }
        FilterExpr::Or(children) => {
            let mut acc = RoaringBitmap::new();
            let mut has_imprecise = false;
            for c in children {
                match eval_wave2_cluster(view, summary, c, cache)? {
                    Wave2Mask::Exact(bm) => acc |= bm,
                    Wave2Mask::UpperBound(bm) => {
                        has_imprecise = true;
                        acc |= bm;
                    }
                    Wave2Mask::Unknown => return Ok(Wave2Mask::Unknown),
                }
            }
            if has_imprecise {
                Ok(Wave2Mask::UpperBound(acc))
            } else {
                Ok(Wave2Mask::Exact(acc))
            }
        }
        FilterExpr::Not(inner) => match eval_wave2_cluster(view, summary, inner, cache)? {
            Wave2Mask::Exact(bm) => Ok(Wave2Mask::Exact(all_slots_bitmap(view.doc_count) - bm)),
            Wave2Mask::UpperBound(_) | Wave2Mask::Unknown => Ok(Wave2Mask::Unknown),
        },
    }
}

fn get_or_decode_field<'a>(
    view: &AttrClusterBlockSlice<'_>,
    fidx: usize,
    cache: &'a mut HashMap<usize, DecodedClusterField>,
) -> Result<&'a DecodedClusterField> {
    match cache.entry(fidx) {
        std::collections::hash_map::Entry::Occupied(e) => Ok(e.into_mut()),
        std::collections::hash_map::Entry::Vacant(e) => {
            let decoded = view.decode_field(fidx)?;
            Ok(e.insert(decoded))
        }
    }
}

fn eval_wave2_eq(
    view: &AttrClusterBlockSlice<'_>,
    summary: &LoadedAttrSummary,
    field: &str,
    target: &AttrValue,
    cache: &mut HashMap<usize, DecodedClusterField>,
) -> Result<Wave2Mask> {
    let Some((fidx, attr_type)) = summary.field_index(field) else {
        return Ok(Wave2Mask::Unknown);
    };
    let decoded = get_or_decode_field(view, fidx, cache)?;

    if matches!(target, AttrValue::Null) {
        let non_null = match decoded {
            DecodedClusterField::String { non_null, .. } => non_null,
            DecodedClusterField::Bool { non_null, .. } => non_null,
            DecodedClusterField::I64 { present, .. } => present,
            DecodedClusterField::F64 { present, .. } => present,
        };
        return Ok(Wave2Mask::Exact(
            all_slots_bitmap(view.doc_count) - non_null,
        ));
    }

    match (decoded, target) {
        (DecodedClusterField::String { values, .. }, AttrValue::String(s)) => {
            if let Ok(idx) = values.binary_search_by(|(v, _)| v.as_str().cmp(s.as_str())) {
                Ok(Wave2Mask::Exact(values[idx].1.clone()))
            } else {
                Ok(Wave2Mask::Exact(RoaringBitmap::new()))
            }
        }
        (DecodedClusterField::String { .. }, AttrValue::StringList(_)) => {
            if attr_type == AttributeType::StringList {
                // Full-list equality on StringList cannot be decided solely from inverted element bitmaps.
                Ok(Wave2Mask::Unknown)
            } else {
                Ok(Wave2Mask::Exact(RoaringBitmap::new()))
            }
        }
        (
            DecodedClusterField::Bool {
                true_bm, false_bm, ..
            },
            AttrValue::Bool(b),
        ) => Ok(Wave2Mask::Exact(if *b {
            true_bm.clone()
        } else {
            false_bm.clone()
        })),
        (DecodedClusterField::I64 { present, values }, AttrValue::Int(t)) => {
            let mut bm = RoaringBitmap::new();
            for slot in present.iter() {
                let val = *values.get(slot as usize).ok_or_else(|| {
                    floe_core::FloeError::CorruptData {
                        key: "attrs.bin".to_string(),
                        reason: format!("i64 slot {slot} out of bounds"),
                    }
                })?;
                if val == *t {
                    bm.insert(slot);
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (DecodedClusterField::I64 { present, values }, AttrValue::Float(f)) => {
            let mut bm = RoaringBitmap::new();
            if !f.is_nan() {
                for slot in present.iter() {
                    let val = *values.get(slot as usize).ok_or_else(|| {
                        floe_core::FloeError::CorruptData {
                            key: "attrs.bin".to_string(),
                            reason: format!("i64 slot {slot} out of bounds"),
                        }
                    })?;
                    if (val as f64) == *f {
                        bm.insert(slot);
                    }
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (DecodedClusterField::F64 { present, values }, AttrValue::Float(f)) => {
            let mut bm = RoaringBitmap::new();
            if !f.is_nan() {
                for slot in present.iter() {
                    let val = *values.get(slot as usize).ok_or_else(|| {
                        floe_core::FloeError::CorruptData {
                            key: "attrs.bin".to_string(),
                            reason: format!("f64 slot {slot} out of bounds"),
                        }
                    })?;
                    if val == *f {
                        bm.insert(slot);
                    }
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (DecodedClusterField::F64 { present, values }, AttrValue::Int(t)) => {
            let tf = *t as f64;
            let mut bm = RoaringBitmap::new();
            for slot in present.iter() {
                let val = *values.get(slot as usize).ok_or_else(|| {
                    floe_core::FloeError::CorruptData {
                        key: "attrs.bin".to_string(),
                        reason: format!("f64 slot {slot} out of bounds"),
                    }
                })?;
                if val == tf {
                    bm.insert(slot);
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        _ => Ok(Wave2Mask::Exact(RoaringBitmap::new())),
    }
}

fn eval_wave2_cmp(
    view: &AttrClusterBlockSlice<'_>,
    summary: &LoadedAttrSummary,
    field: &str,
    target: &AttrValue,
    op: CmpOp,
    cache: &mut HashMap<usize, DecodedClusterField>,
) -> Result<Wave2Mask> {
    let Some((fidx, attr_type)) = summary.field_index(field) else {
        return Ok(Wave2Mask::Unknown);
    };
    let decoded = get_or_decode_field(view, fidx, cache)?;

    let matches_ord = |ord: Option<Ordering>| -> bool {
        match op {
            CmpOp::Lt => ord == Some(Ordering::Less),
            CmpOp::Lte => matches!(ord, Some(Ordering::Less | Ordering::Equal)),
            CmpOp::Gt => ord == Some(Ordering::Greater),
            CmpOp::Gte => matches!(ord, Some(Ordering::Greater | Ordering::Equal)),
        }
    };

    match (decoded, target) {
        (DecodedClusterField::I64 { present, values }, AttrValue::Int(t)) => {
            let mut bm = RoaringBitmap::new();
            for slot in present.iter() {
                let val = *values.get(slot as usize).ok_or_else(|| {
                    floe_core::FloeError::CorruptData {
                        key: "attrs.bin".to_string(),
                        reason: format!("i64 slot {slot} out of bounds"),
                    }
                })?;
                if matches_ord(Some(val.cmp(t))) {
                    bm.insert(slot);
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (DecodedClusterField::I64 { present, values }, AttrValue::Float(f)) => {
            let mut bm = RoaringBitmap::new();
            if !f.is_nan() {
                for slot in present.iter() {
                    let val = *values.get(slot as usize).ok_or_else(|| {
                        floe_core::FloeError::CorruptData {
                            key: "attrs.bin".to_string(),
                            reason: format!("i64 slot {slot} out of bounds"),
                        }
                    })?;
                    if matches_ord((val as f64).partial_cmp(f)) {
                        bm.insert(slot);
                    }
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (DecodedClusterField::F64 { present, values }, AttrValue::Float(f)) => {
            let mut bm = RoaringBitmap::new();
            if !f.is_nan() {
                for slot in present.iter() {
                    let v = *values.get(slot as usize).ok_or_else(|| {
                        floe_core::FloeError::CorruptData {
                            key: "attrs.bin".to_string(),
                            reason: format!("f64 slot {slot} out of bounds"),
                        }
                    })?;
                    if !v.is_nan() && matches_ord(v.partial_cmp(f)) {
                        bm.insert(slot);
                    }
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (DecodedClusterField::F64 { present, values }, AttrValue::Int(t)) => {
            let tf = *t as f64;
            let mut bm = RoaringBitmap::new();
            for slot in present.iter() {
                let v = *values.get(slot as usize).ok_or_else(|| {
                    floe_core::FloeError::CorruptData {
                        key: "attrs.bin".to_string(),
                        reason: format!("f64 slot {slot} out of bounds"),
                    }
                })?;
                if !v.is_nan() && matches_ord(v.partial_cmp(&tf)) {
                    bm.insert(slot);
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (DecodedClusterField::String { values, .. }, AttrValue::String(t)) => {
            if attr_type == AttributeType::StringList {
                // `compare_attr` returns None on StringList, unless docs stored String in StringList.
                return Ok(Wave2Mask::Unknown);
            }
            let mut bm = RoaringBitmap::new();
            for (val, val_bm) in values {
                if matches_ord(Some(val.as_str().cmp(t.as_str()))) {
                    bm |= val_bm;
                }
            }
            Ok(Wave2Mask::Exact(bm))
        }
        (
            DecodedClusterField::Bool {
                true_bm, false_bm, ..
            },
            AttrValue::Bool(t),
        ) => {
            let mut bm = RoaringBitmap::new();
            if !true_bm.is_empty() && matches_ord(Some(true.cmp(t))) {
                bm |= true_bm;
            }
            if !false_bm.is_empty() && matches_ord(Some(false.cmp(t))) {
                bm |= false_bm;
            }
            Ok(Wave2Mask::Exact(bm))
        }
        _ => Ok(Wave2Mask::Exact(RoaringBitmap::new())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_selectivity_n_probe_uniform_sweep() {
        // 200k docs, K = 1024 (~195 docs/cluster), base_n_probe = 16, top_k = 10
        let probed_docs_16 = 16 * 195; // 3120

        // Uniform 50%: ~1560 matched -> s_hat ≈ 0.50 -> target_n_probe = 23
        let est_50 = estimate_selectivity_n_probe(16, 1024, 1024, 1560, probed_docs_16, 10);
        assert_eq!(est_50.k_cap, 256);
        assert!((est_50.s_hat - 0.50).abs() < 1e-6);
        assert_eq!(est_50.target_n_probe, 23);

        // Uniform 10%: ~312 matched -> s_hat ≈ 0.10 -> target_n_probe = 61
        let est_10 = estimate_selectivity_n_probe(16, 1024, 1024, 312, probed_docs_16, 10);
        assert_eq!(est_10.k_cap, 256);
        assert!((est_10.s_hat - 0.10).abs() < 1e-6);
        assert_eq!(est_10.target_n_probe, 61);

        // Uniform 1%: ~31 matched, ~840 candidate clusters -> s_hat ≈ 0.01 -> target_n_probe = 233
        let est_1 = estimate_selectivity_n_probe(16, 1024, 840, 31, probed_docs_16, 10);
        assert_eq!(est_1.k_cap, 256);
        assert!((est_1.s_hat - (31.0 / 3120.0)).abs() < 1e-6);
        assert!((230..=240).contains(&est_1.target_n_probe));

        // Exact 1% (s_hat = 0.01): ceil(16 * 0.01^-0.58) = 232
        let est_exact_1 = estimate_selectivity_n_probe(16, 1024, 840, 10, 1000, 10);
        assert_eq!(est_exact_1.target_n_probe, 232);

        // Uniform 0.1%: ~3 matched, ~177 candidate clusters -> capped at k_cap = 177
        let est_01 = estimate_selectivity_n_probe(16, 1024, 177, 3, probed_docs_16, 10);
        assert_eq!(est_01.k_cap, 177);
        assert_eq!(est_01.target_n_probe, 177);

        // Uniform 0.1% with unpruned/large candidate pool -> capped at k_cap = 256
        let est_01_cap = estimate_selectivity_n_probe(16, 1024, 500, 3, probed_docs_16, 10);
        assert_eq!(est_01_cap.k_cap, 256);
        assert_eq!(est_01_cap.target_n_probe, 256);
    }

    #[test]
    fn estimate_selectivity_n_probe_clustered_and_edge_cases() {
        // Clustered 0.1%: Wave 1 prunes to 1 cluster -> target = 1, k_cap = 1
        let c_01 = estimate_selectivity_n_probe(16, 1024, 1, 200, 200, 10);
        assert_eq!(c_01.s_hat, 1.0);
        assert_eq!(c_01.target_n_probe, 1);
        assert_eq!(c_01.k_cap, 1);

        // Clustered 1%: Wave 1 prunes to 10 clusters -> target = 10, k_cap = 10
        let c_1 = estimate_selectivity_n_probe(16, 1024, 10, 1950, 1950, 10);
        assert_eq!(c_1.s_hat, 1.0);
        assert_eq!(c_1.target_n_probe, 10);
        assert_eq!(c_1.k_cap, 10);

        // Clustered 10%: Wave 1 prunes to 102 clusters, all docs match -> s_hat = 1.0 -> base = 16
        let c_10 = estimate_selectivity_n_probe(16, 1024, 102, 3120, 3120, 10);
        assert_eq!(c_10.s_hat, 1.0);
        assert_eq!(c_10.target_n_probe, 16);
        assert_eq!(c_10.k_cap, 102);

        // Clustered 50%: Wave 1 prunes to 512 clusters, all docs match -> s_hat = 1.0 -> base = 16
        let c_50 = estimate_selectivity_n_probe(16, 1024, 512, 3120, 3120, 10);
        assert_eq!(c_50.s_hat, 1.0);
        assert_eq!(c_50.target_n_probe, 16);
        assert_eq!(c_50.k_cap, 256);

        // Zero matched docs in Batch 1 clamps s_hat to 1e-4 and expands to k_cap
        let zero_match = estimate_selectivity_n_probe(16, 1024, 1024, 0, 3120, 10);
        assert!((zero_match.s_hat - 1e-4).abs() < 1e-10);
        assert_eq!(zero_match.target_n_probe, 256);

        // Degenerate zero inputs
        assert_eq!(
            estimate_selectivity_n_probe(16, 0, 10, 0, 0, 10).target_n_probe,
            0
        );
        assert_eq!(
            estimate_selectivity_n_probe(16, 1024, 0, 0, 0, 10).target_n_probe,
            0
        );
        assert_eq!(
            estimate_selectivity_n_probe(16, 1024, 100, 0, 0, 0).target_n_probe,
            0
        );
        // base_n_probe == 0 safely clamps base to 1
        let zero_base = estimate_selectivity_n_probe(0, 1024, 1024, 1000, 1000, 10);
        assert_eq!(zero_base.target_n_probe, 1);
        assert_eq!(zero_base.k_cap, 256);
    }
}
