pub use floe_filter::eval_filter;

use floe_core::{CacheTierHits, ClusterFilterMask, FilterExpr, IndexPointer, Result};
use floe_filter::reader::estimate_selectivity_n_probe;
use floe_filter::{FilterIndexReader, LoadedAttrSummary};
use floe_index_vec::SelectedCluster;
use floe_storage::ObjectStore;

/// Output of selectivity-aware two-step Wave-2 filter planning for indexed vector search.
#[derive(Debug, Clone)]
pub(crate) struct FilteredClusterPlan {
    pub mask: ClusterFilterMask,
    pub eval_cursor: usize,
    pub matched_docs: usize,
    #[allow(dead_code)] // Inspected in unit tests and diagnostic telemetry.
    pub s_hat: f64,
    pub filter_eval_rtts: u64,
    pub bytes_read: u64,
    pub cache_tier_hits: CacheTierHits,
}

#[inline]
fn merge_cache_hits(dst: &mut CacheTierHits, src: &CacheTierHits) {
    dst.ram_hits += src.ram_hits;
    dst.nvme_hits += src.nvme_hits;
    dst.obj_store_hits += src.obj_store_hits;
}

/// Evaluates Wave-2 Roaring Bitmap / columnar attribute filters in bounded parallel waves:
///
/// 1. **Wave 2 Batch 1:** Evaluates `initial = min(base_n_probe, ranked_candidates.len())` clusters.
/// 2. **Selectivity Estimation:** If `!explicit_n_probe`, estimates local selectivity `s_hat` via
///    [`estimate_selectivity_n_probe`] and issues at most ONE parallel expansion wave over
///    `[eval_cursor..est.target_n_probe]`.
/// 3. **Sparse Follow-Up:** If `matched_docs < oversampled_top_k * 2` and `eval_cursor < est.k_cap`,
///    issues at most ONE follow-up wave up to `est.k_cap` so high-selectivity uniform filters gather
///    sufficient candidates while preserving bounded reads (`full_postings_gets == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn plan_filtered_clusters<S: ObjectStore>(
    filter_reader: &FilterIndexReader<S>,
    ptr: &IndexPointer,
    summary: &LoadedAttrSummary,
    ranked_candidates: &[SelectedCluster],
    expr: &FilterExpr,
    base_n_probe: usize,
    explicit_n_probe: bool,
    oversampled_top_k: usize,
) -> Result<FilteredClusterPlan> {
    let mut mask = ClusterFilterMask::default();
    let mut matched_docs = 0usize;
    let mut probed_docs = 0usize;
    let mut filter_eval_rtts = 0u64;
    let mut bytes_read = 0u64;
    let mut cache_tier_hits = CacheTierHits::default();

    if ranked_candidates.is_empty() || base_n_probe == 0 || oversampled_top_k == 0 {
        return Ok(FilteredClusterPlan {
            mask,
            eval_cursor: 0,
            matched_docs: 0,
            s_hat: 0.0,
            filter_eval_rtts: 0,
            bytes_read: 0,
            cache_tier_hits,
        });
    }

    let initial = base_n_probe.min(ranked_candidates.len());
    eval_wave_range(
        filter_reader,
        ptr,
        summary,
        &ranked_candidates[..initial],
        expr,
        &mut mask,
        &mut matched_docs,
        &mut probed_docs,
        &mut filter_eval_rtts,
        &mut bytes_read,
        &mut cache_tier_hits,
    )
    .await?;
    let mut eval_cursor = initial;

    if explicit_n_probe {
        let s_hat = if probed_docs > 0 {
            (matched_docs as f64 / probed_docs as f64).clamp(1e-4, 1.0)
        } else {
            0.0
        };
        return Ok(FilteredClusterPlan {
            mask,
            eval_cursor,
            matched_docs,
            s_hat,
            filter_eval_rtts,
            bytes_read,
            cache_tier_hits,
        });
    }

    let est = estimate_selectivity_n_probe(
        base_n_probe,
        ptr.cluster_count,
        ranked_candidates.len(),
        matched_docs,
        probed_docs,
        oversampled_top_k,
    );
    let mut s_hat = est.s_hat;

    if est.target_n_probe > eval_cursor {
        eval_wave_range(
            filter_reader,
            ptr,
            summary,
            &ranked_candidates[eval_cursor..est.target_n_probe],
            expr,
            &mut mask,
            &mut matched_docs,
            &mut probed_docs,
            &mut filter_eval_rtts,
            &mut bytes_read,
            &mut cache_tier_hits,
        )
        .await?;
        eval_cursor = est.target_n_probe;
        if probed_docs > 0 {
            s_hat = (matched_docs as f64 / probed_docs as f64).clamp(1e-4, 1.0);
        }
    }

    let min_desired_docs = oversampled_top_k.saturating_mul(2);
    if matched_docs < min_desired_docs && eval_cursor < est.k_cap {
        eval_wave_range(
            filter_reader,
            ptr,
            summary,
            &ranked_candidates[eval_cursor..est.k_cap],
            expr,
            &mut mask,
            &mut matched_docs,
            &mut probed_docs,
            &mut filter_eval_rtts,
            &mut bytes_read,
            &mut cache_tier_hits,
        )
        .await?;
        eval_cursor = est.k_cap;
        if probed_docs > 0 {
            s_hat = (matched_docs as f64 / probed_docs as f64).clamp(1e-4, 1.0);
        }
    }

    Ok(FilteredClusterPlan {
        mask,
        eval_cursor,
        matched_docs,
        s_hat,
        filter_eval_rtts,
        bytes_read,
        cache_tier_hits,
    })
}

#[allow(clippy::too_many_arguments)]
async fn eval_wave_range<S: ObjectStore>(
    filter_reader: &FilterIndexReader<S>,
    ptr: &IndexPointer,
    summary: &LoadedAttrSummary,
    slice: &[SelectedCluster],
    expr: &FilterExpr,
    mask: &mut ClusterFilterMask,
    matched_docs: &mut usize,
    probed_docs: &mut usize,
    filter_eval_rtts: &mut u64,
    bytes_read: &mut u64,
    cache_tier_hits: &mut CacheTierHits,
) -> Result<()> {
    if slice.is_empty() {
        return Ok(());
    }
    let batch_cids: Vec<u32> = slice.iter().map(|sc| sc.entry.cluster_id).collect();
    let eval_res = filter_reader
        .eval_clusters(ptr, summary, &batch_cids, expr)
        .await?;

    *filter_eval_rtts += eval_res.obj_store_rtts;
    *bytes_read += eval_res.bytes_read;
    merge_cache_hits(cache_tier_hits, &eval_res.cache_tier_hits);

    for sc in slice {
        let cid = sc.entry.cluster_id;
        let doc_count = summary.cluster_doc_count(cid).unwrap_or(sc.entry.doc_count) as usize;
        *probed_docs += doc_count;
        if eval_res.mask.allowed_clusters.contains(cid) && !mask.allowed_clusters.contains(cid) {
            mask.allowed_clusters.insert(cid);
            if let Some(slots) = eval_res.mask.per_cluster_slots.get(&cid) {
                *matched_docs += slots.len() as usize;
                mask.per_cluster_slots.insert(cid, slots.clone());
            } else {
                *matched_docs += doc_count;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use floe_core::{
        index_file_key, AttrValue, AttributeSchema, AttributeType, DistanceMetric, NamespaceSchema,
    };
    use floe_filter::{build_attrs_index, AttrClusterInput};
    use floe_index_vec::ClusterDirectoryEntry;
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, ObjectStore};

    use super::*;

    type ClusterAttrs = (u32, Vec<BTreeMap<String, AttrValue>>);

    fn build_uniform_or_clustered_candidates(
        cluster_count: u32,
        docs_per_cluster: usize,
        hit_every_n_docs: Option<usize>,
        clustered_hit_clusters: Option<u32>,
    ) -> (Vec<ClusterAttrs>, Vec<SelectedCluster>) {
        let mut clusters = Vec::with_capacity(cluster_count as usize);
        let mut ranked = Vec::with_capacity(cluster_count as usize);
        let mut global_idx = 0usize;

        for cid in 0..cluster_count {
            let mut docs = Vec::with_capacity(docs_per_cluster);
            for _ in 0..docs_per_cluster {
                let is_hit = if let Some(max_cid) = clustered_hit_clusters {
                    cid < max_cid
                } else if let Some(stride) = hit_every_n_docs {
                    global_idx.is_multiple_of(stride)
                } else {
                    false
                };
                docs.push(BTreeMap::from([(
                    "sel".to_string(),
                    AttrValue::String(if is_hit { "hit" } else { "miss" }.to_string()),
                )]));
                global_idx += 1;
            }
            clusters.push((cid, docs));
            ranked.push(SelectedCluster {
                cluster_idx: cid as usize,
                entry: ClusterDirectoryEntry {
                    cluster_id: cid,
                    doc_count: docs_per_cluster as u32,
                    postings_offset: 0,
                    postings_len: 64,
                    bq_offset: 0,
                    bq_len: 32,
                    attr_offset_idx: cid,
                    postings_key_off: 0,
                    postings_key_len: 0,
                    bq_key_off: 0,
                    bq_key_len: 0,
                },
                score: -(cid as f32),
            });
        }
        (clusters, ranked)
    }

    async fn setup_attrs_reader(
        clusters: &[(u32, Vec<BTreeMap<String, AttrValue>>)],
        extra_non_filterable: bool,
    ) -> (
        Arc<InstrumentedObjectStore<InMemoryObjectStore>>,
        FilterIndexReader<InstrumentedObjectStore<InMemoryObjectStore>>,
        IndexPointer,
        LoadedAttrSummary,
    ) {
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "sel".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        if extra_non_filterable {
            attributes.insert(
                "raw".to_string(),
                AttributeSchema {
                    attr_type: AttributeType::String,
                    filterable: false,
                    fts: false,
                },
            );
        }
        let schema = NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::L2,
            attributes,
        };
        let inputs: Vec<AttrClusterInput<'_>> = clusters
            .iter()
            .map(|(cid, docs)| AttrClusterInput {
                cluster_id: *cid,
                attributes: docs,
            })
            .collect();
        let built = build_attrs_index(&inputs, &schema).expect("build attrs");
        let total_docs: u64 = clusters.iter().map(|(_, d)| d.len() as u64).sum();
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let prefix = "namespaces/flt_plan/indexes/01PLAN00000000000000000000";
        store
            .put_if_not_exists(&index_file_key(prefix, "attrs.bin"), built.bytes)
            .await
            .expect("put attrs");

        let ptr = IndexPointer {
            index_id: "01PLAN00000000000000000000".to_string(),
            prefix: prefix.to_string(),
            indexed_wal_seq: 1,
            doc_count: total_docs,
            cluster_count: clusters.len() as u32,
        };
        let reader = FilterIndexReader::new(Arc::clone(&store));
        let summary = reader
            .load_summary(&ptr)
            .await
            .expect("load summary")
            .summary;
        (store, reader, ptr, summary)
    }

    #[tokio::test]
    async fn plan_filtered_clusters_expands_smoothly_across_uniform_selectivities() {
        let expr = FilterExpr::Eq("sel".to_string(), AttrValue::String("hit".to_string()));

        // Uniform 50% on 1024 clusters x 40 docs -> Batch 1 (16) + 1 expansion wave -> 23 clusters
        let (clusters_50, ranked_50) =
            build_uniform_or_clustered_candidates(1024, 40, Some(2), None);
        let (store_50, reader_50, ptr_50, sum_50) = setup_attrs_reader(&clusters_50, false).await;
        store_50.reset_metrics();
        let plan_50 = plan_filtered_clusters(
            &reader_50, &ptr_50, &sum_50, &ranked_50, &expr, 16, false, 10,
        )
        .await
        .expect("plan 50%");
        assert_eq!(plan_50.eval_cursor, 23);
        assert_eq!(plan_50.filter_eval_rtts, 2); // Batch 1 + 1 expansion wave
        assert!((plan_50.s_hat - 0.50).abs() < 1e-6);
        assert_eq!(plan_50.matched_docs, 23 * 20);
        assert_eq!(store_50.snapshot().get_count, 0);

        // Uniform 10% on 1024 clusters x 40 docs -> expands to 61 clusters
        let (clusters_10, ranked_10) =
            build_uniform_or_clustered_candidates(1024, 40, Some(10), None);
        let (store_10, reader_10, ptr_10, sum_10) = setup_attrs_reader(&clusters_10, false).await;
        store_10.reset_metrics();
        let plan_10 = plan_filtered_clusters(
            &reader_10, &ptr_10, &sum_10, &ranked_10, &expr, 16, false, 10,
        )
        .await
        .expect("plan 10%");
        assert_eq!(plan_10.eval_cursor, 61);
        assert_eq!(plan_10.filter_eval_rtts, 2);
        assert!((plan_10.s_hat - 0.10).abs() < 1e-6);
        assert_eq!(plan_10.matched_docs, 61 * 4);

        // Uniform 1% on 1024 clusters x 100 docs -> expands to 232 clusters
        let (clusters_1, ranked_1) =
            build_uniform_or_clustered_candidates(1024, 100, Some(100), None);
        let (_store_1, reader_1, ptr_1, sum_1) = setup_attrs_reader(&clusters_1, false).await;
        let plan_1 =
            plan_filtered_clusters(&reader_1, &ptr_1, &sum_1, &ranked_1, &expr, 16, false, 10)
                .await
                .expect("plan 1%");
        assert_eq!(plan_1.eval_cursor, 232);
        assert_eq!(plan_1.filter_eval_rtts, 2);
        assert!((plan_1.s_hat - 0.01).abs() < 1e-6);
        assert_eq!(plan_1.matched_docs, 232);

        // Uniform 0.1%: 1024 clusters x 100 docs, 1 hit per 1000 docs -> Wave 1 prunes to ~103
        // candidate clusters -> capped at k_cap == pruned.len()
        let (clusters_01, ranked_01) =
            build_uniform_or_clustered_candidates(1024, 100, Some(1000), None);
        let (_store_01, reader_01, ptr_01, sum_01) = setup_attrs_reader(&clusters_01, false).await;
        let pruned_01 = reader_01.prune_clusters(&sum_01, &expr);
        let cand_01: Vec<SelectedCluster> = ranked_01
            .into_iter()
            .filter(|sc| pruned_01.contains(sc.entry.cluster_id))
            .collect();
        let plan_01 =
            plan_filtered_clusters(&reader_01, &ptr_01, &sum_01, &cand_01, &expr, 16, false, 10)
                .await
                .expect("plan 0.1%");
        assert_eq!(plan_01.eval_cursor, cand_01.len());
        assert!(plan_01.matched_docs >= 100);
        assert!(plan_01.filter_eval_rtts <= 2);
    }

    #[tokio::test]
    async fn plan_filtered_clusters_clustered_01_and_explicit_n_probe() {
        let expr = FilterExpr::Eq("sel".to_string(), AttrValue::String("hit".to_string()));
        let (clusters, ranked) = build_uniform_or_clustered_candidates(1024, 200, None, Some(1));
        let (store, reader, ptr, sum) = setup_attrs_reader(&clusters, false).await;

        let pruned = reader.prune_clusters(&sum, &expr);
        assert_eq!(pruned.len(), 1);
        let cands: Vec<SelectedCluster> = ranked
            .iter()
            .filter(|sc| pruned.contains(sc.entry.cluster_id))
            .cloned()
            .collect();

        store.reset_metrics();
        let plan_c01 = plan_filtered_clusters(&reader, &ptr, &sum, &cands, &expr, 16, false, 10)
            .await
            .expect("plan clustered 0.1%");
        assert_eq!(plan_c01.eval_cursor, 1);
        assert_eq!(plan_c01.matched_docs, 200);
        assert_eq!(plan_c01.s_hat, 1.0);
        assert_eq!(plan_c01.filter_eval_rtts, 1);

        // explicit_n_probe = true strictly caps at base_n_probe without expansion
        let (clusters_u10, ranked_u10) =
            build_uniform_or_clustered_candidates(256, 20, Some(10), None);
        let (_s2, r2, p2, sum2) = setup_attrs_reader(&clusters_u10, false).await;
        let plan_explicit =
            plan_filtered_clusters(&r2, &p2, &sum2, &ranked_u10, &expr, 8, true, 10)
                .await
                .expect("plan explicit");
        assert_eq!(plan_explicit.eval_cursor, 8);
        assert_eq!(plan_explicit.filter_eval_rtts, 1);

        // Non-filterable field falls back to Wave2Mask::Unknown (counts cluster doc_count)
        let unknown_expr = FilterExpr::Eq("raw".to_string(), AttrValue::String("x".to_string()));
        let plan_unknown =
            plan_filtered_clusters(&r2, &p2, &sum2, &ranked_u10, &unknown_expr, 8, false, 10)
                .await
                .expect("plan unknown");
        assert_eq!(plan_unknown.eval_cursor, 8);
        assert_eq!(plan_unknown.matched_docs, 160);
        assert_eq!(plan_unknown.s_hat, 1.0);
        assert!(plan_unknown.mask.per_cluster_slots.is_empty());
    }
}
