use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use floe_core::codec::framing::extract_centroids_cluster_keys;
use floe_core::{
    index_file_key, validate_namespace_id, FloeError, IndexMeta, Manifest, Result, WalSegment,
};
use floe_storage::ObjectStore;
use rand::RngExt;

use crate::manifest::{ManifestStore, ObjectStoreManifestStore};

/// Configuration for [`gc_sweep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GcConfig {
    pub retention_ttl: Duration,
    pub max_cas_retries: usize,
}

impl Default for GcConfig {
    fn default() -> Self {
        Self {
            retention_ttl: Duration::from_secs(300),
            max_cas_retries: 32,
        }
    }
}

/// Summary counters returned by [`gc_sweep`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GcReport {
    pub manifests_scanned: usize,
    pub manifests_updated: usize,
    pub deleted_wal_objects: usize,
    pub deleted_index_objects: usize,
    pub deleted_locator_map_objects: usize,
    pub deleted_cluster_objects: usize,
    pub protected_objects: usize,
}

/// Performs safe reference-counted garbage collection across all namespace/branch manifests.
///
/// Safety guarantees (Invariant 2 & Invariant 8):
/// - Never deletes any WAL, index, or v2 cluster object (`.pst`/`.bq`) referenced by any active
///   namespace, non-expired retained snapshot, or CoW child branch.
/// - Honors `config.retention_ttl` on `retained_indexes`, `retained_wals`, and uncommitted
///   orphan WALs/indexes/clusters so in-flight writes and queries never lose objects.
/// - Re-scans manifests and active `centroids.bin` cluster references immediately before deleting
///   unreferenced objects to catch branches or compactions committed concurrently during the sweep.
pub async fn gc_sweep<S: ObjectStore>(store: &Arc<S>, config: GcConfig) -> Result<GcReport> {
    let manifest_store = ObjectStoreManifestStore::new(Arc::clone(store));
    let sweep_now_ms = now_ms();
    let retention_ttl_ms = u64::try_from(config.retention_ttl.as_millis()).unwrap_or(u64::MAX);

    let all_keys = store.list_prefix("namespaces/").await?;
    let mut manifest_namespaces = Vec::new();
    let mut wal_keys = Vec::new();
    let mut index_dirs: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();
    let mut cluster_keys: Vec<(String, String)> = Vec::new();

    for key in all_keys {
        match parse_namespace_key(&key) {
            Some(NamespaceKey::Manifest { ns }) => {
                manifest_namespaces.push(ns.to_string());
            }
            Some(NamespaceKey::Wal) => {
                wal_keys.push(key);
            }
            Some(NamespaceKey::IndexFile { ns, ulid }) => {
                let prefix = format!("namespaces/{ns}/indexes/{ulid}");
                let ulid_owned = ulid.to_string();
                index_dirs
                    .entry(prefix)
                    .or_insert_with(|| (ulid_owned, Vec::new()))
                    .1
                    .push(key);
            }
            Some(NamespaceKey::ClusterFile { ns, ulid }) => {
                let _ = ns;
                let ulid_owned = ulid.to_string();
                cluster_keys.push((key, ulid_owned));
            }
            None => {}
        }
    }

    let mut loaded_manifests = Vec::with_capacity(manifest_namespaces.len());
    for ns in &manifest_namespaces {
        match manifest_store.load(ns).await {
            Ok(pair) => loaded_manifests.push(pair),
            Err(FloeError::NotFound { .. }) => {}
            Err(e) => return Err(e),
        }
    }

    let mut report = GcReport {
        manifests_scanned: loaded_manifests.len(),
        ..Default::default()
    };

    let mut active_prefixes = HashSet::new();
    let mut active_wals = HashSet::new();

    for (manifest, _) in &loaded_manifests {
        collect_manifest_refs(
            manifest,
            retention_ttl_ms,
            sweep_now_ms,
            &mut active_prefixes,
            &mut active_wals,
        );
    }

    // Prune expired retained_indexes and retained_wals from manifests via CAS.
    for (initial_manifest, initial_etag) in loaded_manifests {
        if !has_expired_retentions(&initial_manifest, retention_ttl_ms, sweep_now_ms) {
            continue;
        }

        let ns = initial_manifest.namespace.clone();
        let mut cur_manifest = initial_manifest;
        let mut cur_etag = initial_etag;

        for attempt in 0..=config.max_cas_retries {
            if !has_expired_retentions(&cur_manifest, retention_ttl_ms, sweep_now_ms) {
                break;
            }

            let mut next_manifest = cur_manifest.clone();
            next_manifest.generation = cur_manifest.generation.saturating_add(1);
            next_manifest
                .retained_indexes
                .retain(|r| !is_expired(r.retired_at_ms, retention_ttl_ms, sweep_now_ms));
            next_manifest
                .retained_wals
                .retain(|r| !is_expired(r.retired_at_ms, retention_ttl_ms, sweep_now_ms));

            match manifest_store.commit_cas(&next_manifest, &cur_etag).await {
                Ok(_) => {
                    report.manifests_updated += 1;
                    break;
                }
                Err(err @ FloeError::PreconditionFailed { .. }) => {
                    if attempt == config.max_cas_retries {
                        return Err(err);
                    }
                    backoff_sleep(attempt).await;
                    match manifest_store.load(&ns).await {
                        Ok((reloaded, new_etag)) => {
                            collect_manifest_refs(
                                &reloaded,
                                retention_ttl_ms,
                                sweep_now_ms,
                                &mut active_prefixes,
                                &mut active_wals,
                            );
                            cur_manifest = reloaded;
                            cur_etag = new_etag;
                        }
                        Err(FloeError::NotFound { .. }) => break,
                        Err(e) => return Err(e),
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    // Collect v2 cluster object references from all active and non-expired retained snapshots.
    let mut prefix_cluster_cache: HashMap<String, Option<Vec<String>>> = HashMap::new();
    let mut active_clusters: HashSet<String> = HashSet::new();
    let mut all_centroids_ok = if cluster_keys.is_empty() {
        true
    } else {
        collect_cluster_refs_for_prefixes(
            store,
            &active_prefixes,
            &mut prefix_cluster_cache,
            &mut active_clusters,
        )
        .await?
    };

    // Re-scan manifests before deleting any unreferenced objects to catch concurrent branches
    // or compactions committed since the initial scan (Invariant 8).
    // If any listed manifest disappears mid-scan (`NotFound`), retry the full re-scan; if churn
    // persists on the final retry, abort deletions for this sweep rather than risking data loss.
    let has_candidates = wal_keys.iter().any(|k| !active_wals.contains(k))
        || index_dirs.keys().any(|p| !active_prefixes.contains(p))
        || cluster_keys
            .iter()
            .any(|(k, _)| !active_clusters.contains(k));

    const MAX_RESCAN_RETRIES: usize = 3;
    if has_candidates {
        let mut rescan_clean = false;
        for retry in 0..=MAX_RESCAN_RETRIES {
            let fresh_keys = store.list_prefix("namespaces/").await?;
            let mut saw_not_found = false;
            for key in fresh_keys {
                if let Some(NamespaceKey::Manifest { ns }) = parse_namespace_key(&key) {
                    match manifest_store.load(ns).await {
                        Ok((manifest, _)) => {
                            collect_manifest_refs(
                                &manifest,
                                retention_ttl_ms,
                                sweep_now_ms,
                                &mut active_prefixes,
                                &mut active_wals,
                            );
                        }
                        Err(FloeError::NotFound { .. }) => {
                            saw_not_found = true;
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            if !cluster_keys.is_empty() {
                let centroids_ok = collect_cluster_refs_for_prefixes(
                    store,
                    &active_prefixes,
                    &mut prefix_cluster_cache,
                    &mut active_clusters,
                )
                .await?;
                all_centroids_ok &= centroids_ok;
            }
            if !saw_not_found {
                rescan_clean = true;
                break;
            }
            if retry < MAX_RESCAN_RETRIES {
                backoff_sleep(retry).await;
            }
        }

        if !rescan_clean {
            report.protected_objects += wal_keys.len()
                + index_dirs
                    .values()
                    .map(|(_, keys)| keys.len())
                    .sum::<usize>()
                + cluster_keys.len();
            return Ok(report);
        }
    }

    // Reconcile WAL objects.
    for wal_key in wal_keys {
        if active_wals.contains(&wal_key) {
            report.protected_objects += 1;
            continue;
        }

        if !config.retention_ttl.is_zero() {
            match store.get(&wal_key).await {
                Ok(res) => match WalSegment::decode(&wal_key, &res.bytes) {
                    Ok(seg) => {
                        if !is_expired(seg.created_at_ms, retention_ttl_ms, sweep_now_ms) {
                            report.protected_objects += 1;
                            continue;
                        }
                    }
                    Err(FloeError::CorruptData { .. }) => {
                        report.protected_objects += 1;
                        continue;
                    }
                    Err(e) => return Err(e),
                },
                Err(FloeError::NotFound { .. }) => continue,
                Err(e) => return Err(e),
            }
        }

        store.delete(&wal_key).await?;
        report.deleted_wal_objects += 1;
    }

    // Reconcile index directories.
    for (prefix, (ulid_str, keys)) in index_dirs {
        if active_prefixes.contains(&prefix) {
            report.protected_objects += keys.len();
            continue;
        }

        let meta_key = index_file_key(&prefix, "index_meta.json");
        if !config.retention_ttl.is_zero() {
            let mut created_at_ms = None;
            if keys.iter().any(|k| k == &meta_key) {
                match store.get(&meta_key).await {
                    Ok(res) => {
                        if let Ok(meta) = serde_json::from_slice::<IndexMeta>(&res.bytes) {
                            created_at_ms = Some(meta.created_at_ms);
                        }
                    }
                    Err(FloeError::NotFound { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
            if created_at_ms.is_none() {
                created_at_ms = ulid::Ulid::from_string(&ulid_str)
                    .ok()
                    .map(|u| u.timestamp_ms());
            }

            match created_at_ms {
                Some(ts) if is_expired(ts, retention_ttl_ms, sweep_now_ms) => {}
                _ => {
                    report.protected_objects += keys.len();
                    continue;
                }
            }
        }

        // Delete index data files first and index_meta.json last so age metadata persists
        // if the sweep is interrupted mid-directory.
        let locator_map_key = index_file_key(&prefix, "doc_locator_map.bin");
        let mut has_meta = false;
        for key in &keys {
            if key == &meta_key {
                has_meta = true;
                continue;
            }
            store.delete(key).await?;
            report.deleted_index_objects += 1;
            if key == &locator_map_key {
                report.deleted_locator_map_objects += 1;
            }
        }
        if has_meta {
            store.delete(&meta_key).await?;
            report.deleted_index_objects += 1;
        }
    }

    // Reconcile v2 cluster objects (`.pst` and `.bq`).
    if !all_centroids_ok {
        report.protected_objects += cluster_keys.len();
    } else {
        for (cluster_key, ulid_str) in cluster_keys {
            if active_clusters.contains(&cluster_key) {
                report.protected_objects += 1;
                continue;
            }

            if !config.retention_ttl.is_zero() {
                let created_at_ms = ulid::Ulid::from_string(&ulid_str)
                    .ok()
                    .map(|u| u.timestamp_ms());
                match created_at_ms {
                    Some(ts) if is_expired(ts, retention_ttl_ms, sweep_now_ms) => {}
                    _ => {
                        report.protected_objects += 1;
                        continue;
                    }
                }
            }

            store.delete(&cluster_key).await?;
            report.deleted_cluster_objects += 1;
        }
    }

    Ok(report)
}

enum NamespaceKey<'a> {
    Manifest { ns: &'a str },
    Wal,
    IndexFile { ns: &'a str, ulid: &'a str },
    ClusterFile { ns: &'a str, ulid: &'a str },
}

fn parse_namespace_key(key: &str) -> Option<NamespaceKey<'_>> {
    let rest = key.strip_prefix("namespaces/")?;
    let mut parts = rest.split('/');
    let ns = parts.next()?;
    if validate_namespace_id(ns).is_err() {
        return None;
    }
    let category = parts.next()?;
    match category {
        "manifest.json" => {
            if parts.next().is_none() {
                Some(NamespaceKey::Manifest { ns })
            } else {
                None
            }
        }
        "wal" => {
            let file = parts.next()?;
            if parts.next().is_none() && !file.is_empty() && file.ends_with(".wal") {
                Some(NamespaceKey::Wal)
            } else {
                None
            }
        }
        "indexes" => {
            let ulid = parts.next()?;
            let file = parts.next()?;
            if !ulid.is_empty() && !file.is_empty() {
                Some(NamespaceKey::IndexFile { ns, ulid })
            } else {
                None
            }
        }
        "clusters" => {
            let file = parts.next()?;
            if parts.next().is_some() {
                return None;
            }
            let ulid = file
                .strip_suffix(".pst")
                .or_else(|| file.strip_suffix(".bq"))?;
            if !ulid.is_empty() {
                Some(NamespaceKey::ClusterFile { ns, ulid })
            } else {
                None
            }
        }
        _ => None,
    }
}

async fn collect_cluster_refs_for_prefixes<S: ObjectStore>(
    store: &Arc<S>,
    prefixes: &HashSet<String>,
    cache: &mut HashMap<String, Option<Vec<String>>>,
    active_clusters: &mut HashSet<String>,
) -> Result<bool> {
    let mut all_ok = true;
    for prefix in prefixes {
        if let Some(cached) = cache.get(prefix) {
            match cached {
                Some(keys) => active_clusters.extend(keys.iter().cloned()),
                None => all_ok = false,
            }
            continue;
        }

        let cen_key = index_file_key(prefix, "centroids.bin");
        match store.get(&cen_key).await {
            Ok(res) => match extract_centroids_cluster_keys(&cen_key, &res.bytes) {
                Ok(keys) => {
                    active_clusters.extend(keys.iter().cloned());
                    cache.insert(prefix.clone(), Some(keys));
                }
                Err(FloeError::CorruptData { .. }) => {
                    cache.insert(prefix.clone(), None);
                    all_ok = false;
                }
                Err(e) => return Err(e),
            },
            Err(FloeError::NotFound { .. }) => {
                cache.insert(prefix.clone(), None);
                all_ok = false;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(all_ok)
}

fn is_expired(ts_ms: u64, retention_ttl_ms: u64, now_ms: u64) -> bool {
    ts_ms.saturating_add(retention_ttl_ms) <= now_ms
}

fn has_expired_retentions(manifest: &Manifest, retention_ttl_ms: u64, now_ms: u64) -> bool {
    manifest
        .retained_indexes
        .iter()
        .any(|r| is_expired(r.retired_at_ms, retention_ttl_ms, now_ms))
        || manifest
            .retained_wals
            .iter()
            .any(|r| is_expired(r.retired_at_ms, retention_ttl_ms, now_ms))
}

fn collect_manifest_refs(
    manifest: &Manifest,
    retention_ttl_ms: u64,
    now_ms: u64,
    active_prefixes: &mut HashSet<String>,
    active_wals: &mut HashSet<String>,
) {
    if let Some(ref active) = manifest.active_index {
        active_prefixes.insert(active.prefix.clone());
    }
    for ret in &manifest.retained_indexes {
        if !is_expired(ret.retired_at_ms, retention_ttl_ms, now_ms) {
            active_prefixes.insert(ret.prefix.clone());
        }
    }
    for wal in &manifest.wal_files {
        active_wals.insert(wal.key.clone());
    }
    for ret in &manifest.retained_wals {
        if !is_expired(ret.retired_at_ms, retention_ttl_ms, now_ms) {
            active_wals.insert(ret.key.clone());
        }
    }
}

async fn backoff_sleep(attempt: usize) {
    let shift = attempt.min(8) as u32;
    let exp_ms = 1u64.saturating_mul(1u64 << shift).min(64);
    let jitter_ms = rand::rng().random_range(0..=exp_ms);
    let delay = Duration::from_millis((exp_ms + jitter_ms) / 2);
    if !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::time::Duration;

    use bytes::Bytes;
    use floe_core::{
        index_file_key, index_prefix, DistanceMetric, FloeError, IndexMeta, IndexPointer,
        NamespaceSchema, RetainedIndex,
    };
    use floe_storage::{InMemoryObjectStore, InstrumentedObjectStore, ObjectStore};
    use ulid::Ulid;

    use super::*;
    use crate::writer::{GroupCommitWalWriter, WalWriter};

    async fn put_snapshot_with_locator_map<S: ObjectStore>(
        store: &Arc<S>,
        ns: &str,
        index_id: &str,
        ts_ms: u64,
    ) -> IndexPointer {
        let prefix = index_prefix(ns, index_id);
        let meta = IndexMeta {
            index_id: index_id.to_string(),
            schema_version: 2,
            indexed_wal_seq: 1,
            doc_count: 10,
            cluster_count: 2,
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            quantization: "rabitq_1bit".to_string(),
            created_at_ms: ts_ms,
            storage_layout: Some("cluster_sharded".to_string()),
        };
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "index_meta.json"),
                Bytes::from(serde_json::to_vec(&meta).unwrap()),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "centroids.bin"),
                Bytes::from_static(b"dummy-centroids"),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(&prefix, "doc_locator_map.bin"),
                Bytes::from_static(b"dummy-locator-map"),
            )
            .await
            .unwrap();
        IndexPointer {
            index_id: index_id.to_string(),
            prefix,
            indexed_wal_seq: 1,
            doc_count: 10,
            cluster_count: 2,
        }
    }

    #[tokio::test]
    async fn gc_sweep_protects_and_reclaims_doc_locator_map_theorem3() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        writer
            .create_namespace(
                "ns_loc",
                NamespaceSchema {
                    vector_dim: 4,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let now = now_ms();
        let old_ts = now.saturating_sub(30_000);

        let snap_branch = put_snapshot_with_locator_map(
            &store,
            "ns_loc",
            &Ulid::from_parts(old_ts, 1).to_string(),
            old_ts,
        )
        .await;
        let snap_fresh_ret = put_snapshot_with_locator_map(
            &store,
            "ns_loc",
            &Ulid::from_parts(now, 2).to_string(),
            now,
        )
        .await;
        let snap_expired = put_snapshot_with_locator_map(
            &store,
            "ns_loc",
            &Ulid::from_parts(old_ts, 3).to_string(),
            old_ts,
        )
        .await;
        let snap_active = put_snapshot_with_locator_map(
            &store,
            "ns_loc",
            &Ulid::from_parts(now, 4).to_string(),
            now,
        )
        .await;

        // Branch while snap_branch is active so child_loc pins snap_branch/doc_locator_map.bin.
        let (mut m, etag) = writer.manifest_store().load("ns_loc").await.unwrap();
        m.generation += 1;
        m.active_index = Some(snap_branch.clone());
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();
        writer
            .branch_namespace("ns_loc", "child_loc")
            .await
            .unwrap();

        // Advance ns_loc to snap_active, retiring snap_branch (old_ts), snap_fresh_ret (now), snap_expired (old_ts).
        let (mut m, etag) = writer.manifest_store().load("ns_loc").await.unwrap();
        m.generation += 1;
        m.active_index = Some(snap_active.clone());
        m.retained_indexes = vec![
            RetainedIndex {
                prefix: snap_branch.prefix.clone(),
                retired_at_ms: old_ts,
            },
            RetainedIndex {
                prefix: snap_fresh_ret.prefix.clone(),
                retired_at_ms: now,
            },
            RetainedIndex {
                prefix: snap_expired.prefix.clone(),
                retired_at_ms: old_ts,
            },
        ];
        writer.manifest_store().commit_cas(&m, &etag).await.unwrap();

        // Sweep 1 (TTL = 5s): ONLY snap_expired is deleted; active, fresh retained, and branch-pinned survive!
        let r1 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::from_secs(5),
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(r1.deleted_index_objects, 3);
        assert_eq!(r1.deleted_locator_map_objects, 1);

        assert!(matches!(
            store
                .get(&index_file_key(&snap_expired.prefix, "doc_locator_map.bin"))
                .await,
            Err(FloeError::NotFound { .. })
        ));
        assert!(store
            .get(&index_file_key(&snap_active.prefix, "doc_locator_map.bin"))
            .await
            .is_ok());
        assert!(store
            .get(&index_file_key(
                &snap_fresh_ret.prefix,
                "doc_locator_map.bin"
            ))
            .await
            .is_ok());
        assert!(store
            .get(&index_file_key(&snap_branch.prefix, "doc_locator_map.bin"))
            .await
            .is_ok());

        // Delete branch and sweep with TTL = 0 -> snap_fresh_ret and snap_branch reclaimed; snap_active stays!
        writer.delete_branch("child_loc").await.unwrap();
        let r2 = gc_sweep(
            &store,
            GcConfig {
                retention_ttl: Duration::ZERO,
                max_cas_retries: 16,
            },
        )
        .await
        .unwrap();
        assert_eq!(r2.deleted_index_objects, 6);
        assert_eq!(r2.deleted_locator_map_objects, 2);
        assert!(store
            .get(&index_file_key(&snap_active.prefix, "doc_locator_map.bin"))
            .await
            .is_ok());
        assert_eq!(store.immutability_violations(), 0);
    }
}
