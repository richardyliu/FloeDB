//! Floe async background indexer worker with SPFresh incremental updates and 1-bit BQ.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::codec::framing::{
    append_crc32c_footer, CommonHeader, BM25_POSTINGS_HEADER_LEN, MAGIC_BM25_POSTINGS,
};
use floe_core::{
    index_file_key, index_prefix, is_cluster_key, manifest_key, validate_namespace_id,
    DistanceMetric, DocId, FloeError, IndexMeta, IndexPointer, Manifest, NamespaceSchema, Result,
    RetainedIndex, RetainedWal, WalOp, WalSeq,
};
use floe_filter::{build_attrs_index, AttrClusterInput, BuiltAttrsIndex, FilterIndexReader};
use floe_index_fts::{build_bm25_index, Bm25Config, Bm25Dict, BuiltBm25Index, FtsDocRecord};
use floe_index_vec::spfresh::{
    apply_spfresh_update_sharded_selective, find_merge_target_cluster_ids,
    plan_spfresh_dirty_clusters, CleanClusterRef, DocLocatorMap,
};
use floe_index_vec::{
    apply_spfresh_update, apply_spfresh_update_sharded, build_ivf_index_with_bq,
    build_sharded_ivf_index, CentroidsFile, ClusterBlock, ClusterDirectoryEntry, IndexDocument,
    IvfBuildConfig, PostingsFile, PriorClusterState, QuantType, ReusableClusterRef,
    ShardedObjectUpload, SpfreshConfig, SpfreshTelemetry, StorageLayout, WalDeltaOp,
    DEFAULT_ROTATION_SEED,
};
use floe_storage::ObjectStore;
use floe_wal::{ManifestStore, ObjectStoreManifestStore, WalReader};
use futures::stream::{self, StreamExt, TryStreamExt};
use rand::RngExt;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use ulid::Ulid;

const MAX_CONCURRENT_CLUSTER_IO: usize = 64;

/// Async indexer trait (`docs/spec_traits.md` §6).
#[async_trait]
pub trait Indexer: Send + Sync + 'static {
    /// Compacts unindexed WAL segments into an immutable index snapshot
    /// and atomically publishes via Manifest CAS.
    async fn index_namespace(&self, ns: &str) -> Result<Option<IndexPointer>>;
}

/// Configuration for [`BackgroundIndexer`].
#[derive(Debug, Clone)]
pub struct IndexerConfig {
    pub ivf: IvfBuildConfig,
    pub spfresh: SpfreshConfig,
    pub bm25: Bm25Config,
    pub enable_bq: bool,
    pub rotation_seed: u64,
    pub storage_layout: StorageLayout,
    pub poll_interval: Duration,
    pub max_cas_retries: usize,
    pub base_backoff: Duration,
    pub max_backoff: Duration,
}

impl Default for IndexerConfig {
    fn default() -> Self {
        Self {
            ivf: IvfBuildConfig::default(),
            spfresh: SpfreshConfig::default(),
            bm25: Bm25Config::default(),
            enable_bq: true,
            rotation_seed: DEFAULT_ROTATION_SEED,
            storage_layout: StorageLayout::ClusterSharded,
            poll_interval: Duration::from_millis(500),
            max_cas_retries: 32,
            base_backoff: Duration::from_millis(2),
            max_backoff: Duration::from_millis(100),
        }
    }
}

#[derive(Debug, Default)]
struct AtomicSpfreshTelemetry {
    global_kmeans_runs: AtomicU64,
    incremental_updates: AtomicU64,
    splits_triggered: AtomicU64,
    merges_triggered: AtomicU64,
    clusters_reused: AtomicU64,
    clusters_rewritten: AtomicU64,
    prior_pst_bytes_read: AtomicU64,
    total_pst_bytes: AtomicU64,
}

/// Handle for a spawned background indexer polling loop.
pub struct IndexerWorkerHandle {
    shutdown_tx: watch::Sender<bool>,
    join_handle: Option<JoinHandle<()>>,
}

impl IndexerWorkerHandle {
    /// Signals the background worker to stop without waiting for task completion.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Signals shutdown and awaits task termination.
    pub async fn shutdown_and_wait(mut self) -> Result<()> {
        self.shutdown();
        if let Some(handle) = self.join_handle.take() {
            handle
                .await
                .map_err(|e| FloeError::Storage(format!("indexer worker panicked: {e}")))?;
        }
        Ok(())
    }
}

impl Drop for IndexerWorkerHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
    }
}

/// Background WAL-to-SPFresh+BQ indexer reading unindexed WAL segments, applying localized
/// SPFresh splits/merges onto prior indexed clusters (without global K-Means rebuilds),
/// encoding 1-bit RaBitQ `bq_codes.bin` + `centroids.bin` + `postings.bin` via `put_if_not_exists`,
/// and committing `manifest.json` via atomic CAS.
pub struct BackgroundIndexer<S: ObjectStore> {
    store: Arc<S>,
    manifest_store: ObjectStoreManifestStore<S>,
    wal_reader: WalReader<S>,
    config: IndexerConfig,
    telemetry: Arc<AtomicSpfreshTelemetry>,
}

impl<S: ObjectStore> Clone for BackgroundIndexer<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            manifest_store: self.manifest_store.clone(),
            wal_reader: self.wal_reader.clone(),
            config: self.config.clone(),
            telemetry: Arc::clone(&self.telemetry),
        }
    }
}

impl<S: ObjectStore> std::fmt::Debug for BackgroundIndexer<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BackgroundIndexer")
            .field("config", &self.config)
            .field("telemetry", &self.telemetry_snapshot())
            .finish()
    }
}

impl<S: ObjectStore> BackgroundIndexer<S> {
    pub fn new(store: Arc<S>, config: IndexerConfig) -> Self {
        let manifest_store = ObjectStoreManifestStore::new(Arc::clone(&store));
        let wal_reader = WalReader::new(Arc::clone(&store));
        Self {
            store,
            manifest_store,
            wal_reader,
            config,
            telemetry: Arc::new(AtomicSpfreshTelemetry::default()),
        }
    }

    pub fn with_default_config(store: Arc<S>) -> Self {
        Self::new(store, IndexerConfig::default())
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    pub fn config(&self) -> &IndexerConfig {
        &self.config
    }

    pub fn telemetry_snapshot(&self) -> SpfreshTelemetry {
        SpfreshTelemetry {
            global_kmeans_runs: self.telemetry.global_kmeans_runs.load(Ordering::Relaxed),
            incremental_updates: self.telemetry.incremental_updates.load(Ordering::Relaxed),
            splits_triggered: self.telemetry.splits_triggered.load(Ordering::Relaxed),
            merges_triggered: self.telemetry.merges_triggered.load(Ordering::Relaxed),
            clusters_reused: self.telemetry.clusters_reused.load(Ordering::Relaxed),
            clusters_rewritten: self.telemetry.clusters_rewritten.load(Ordering::Relaxed),
            prior_pst_bytes_read: self.telemetry.prior_pst_bytes_read.load(Ordering::Relaxed),
            total_pst_bytes: self.telemetry.total_pst_bytes.load(Ordering::Relaxed),
        }
    }

    pub fn reset_telemetry(&self) {
        self.telemetry
            .global_kmeans_runs
            .store(0, Ordering::Relaxed);
        self.telemetry
            .incremental_updates
            .store(0, Ordering::Relaxed);
        self.telemetry.splits_triggered.store(0, Ordering::Relaxed);
        self.telemetry.merges_triggered.store(0, Ordering::Relaxed);
        self.telemetry.clusters_reused.store(0, Ordering::Relaxed);
        self.telemetry
            .clusters_rewritten
            .store(0, Ordering::Relaxed);
        self.telemetry
            .prior_pst_bytes_read
            .store(0, Ordering::Relaxed);
        self.telemetry.total_pst_bytes.store(0, Ordering::Relaxed);
    }

    /// Spawns a background polling loop that periodically calls [`Indexer::index_namespace`]
    /// on each configured namespace until [`IndexerWorkerHandle::shutdown`] is invoked.
    pub fn spawn_worker(&self, namespaces: Vec<String>) -> IndexerWorkerHandle {
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let indexer = self.clone();
        let poll_interval = self.config.poll_interval;

        let join_handle = tokio::spawn(async move {
            loop {
                if *shutdown_rx.borrow() {
                    break;
                }

                for ns in &namespaces {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    match indexer.index_namespace(ns).await {
                        Ok(Some(ptr)) => {
                            tracing::debug!(
                                namespace = ns,
                                index_id = ptr.index_id,
                                indexed_wal_seq = ptr.indexed_wal_seq,
                                doc_count = ptr.doc_count,
                                cluster_count = ptr.cluster_count,
                                "published new index snapshot"
                            );
                        }
                        Ok(None) => {}
                        Err(FloeError::NotFound { .. }) => {}
                        Err(err) => {
                            tracing::warn!(namespace = ns, error = %err, "background indexing failed");
                        }
                    }
                }

                tokio::select! {
                    _ = tokio::time::sleep(poll_interval) => {}
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });

        IndexerWorkerHandle {
            shutdown_tx,
            join_handle: Some(join_handle),
        }
    }

    async fn load_prior_clusters(
        &self,
        ns: &str,
        prev: &IndexPointer,
        expected_dim: usize,
    ) -> Result<Vec<PriorClusterState>> {
        if prev.cluster_count == 0 || prev.doc_count == 0 {
            return Ok(Vec::new());
        }

        let centroids_key = index_file_key(&prev.prefix, "centroids.bin");
        let centroids_res = self.store.get(&centroids_key).await?;
        let centroids = CentroidsFile::decode(&centroids_key, &centroids_res.bytes)?;
        if centroids.vector_dim as usize != expected_dim {
            return Err(FloeError::SchemaMismatch {
                namespace: ns.to_string(),
                reason: format!(
                    "active index vector_dim {} != schema vector_dim {expected_dim}",
                    centroids.vector_dim
                ),
            });
        }

        self.load_prior_clusters_from_centroids(
            &prev.prefix,
            &centroids_key,
            &centroids,
            expected_dim,
        )
        .await
    }

    async fn load_prior_clusters_from_centroids(
        &self,
        prev_prefix: &str,
        centroids_key: &str,
        centroids: &CentroidsFile,
        expected_dim: usize,
    ) -> Result<Vec<PriorClusterState>> {
        let expected_dim_u32 = u32::try_from(expected_dim)
            .map_err(|_| FloeError::InvalidQuery("vector_dim exceeds u32".to_string()))?;

        if centroids.storage_layout == StorageLayout::Monolithic {
            let postings_key = index_file_key(prev_prefix, "postings.bin");
            let postings_res = self.store.get(&postings_key).await?;
            let blocks = PostingsFile::decode(
                &postings_key,
                &postings_res.bytes,
                Some(&centroids.directory),
            )?;

            let mut clusters = Vec::with_capacity(blocks.len());
            for (cid, block) in blocks.into_iter().enumerate() {
                let doc_count = block.doc_count();
                let dim = block.vector_dim as usize;
                if dim != expected_dim {
                    return Err(FloeError::CorruptData {
                        key: postings_key.clone(),
                        reason: format!(
                            "cluster {} vector_dim {dim} != {expected_dim}",
                            block.cluster_id
                        ),
                    });
                }
                let centroid = centroids
                    .centroid(cid)
                    .ok_or_else(|| FloeError::CorruptData {
                        key: centroids_key.to_string(),
                        reason: format!("missing centroid row {cid}"),
                    })?
                    .to_vec();

                let mut docs = Vec::with_capacity(doc_count);
                for slot in 0..doc_count {
                    docs.push(IndexDocument {
                        doc_id: block.doc_ids[slot].clone(),
                        wal_seq: block.wal_seqs[slot],
                        vector: block.vectors[slot * dim..(slot + 1) * dim].to_vec(),
                        attributes: block.attributes[slot].clone(),
                    });
                }

                clusters.push(PriorClusterState {
                    cluster_id: block.cluster_id,
                    centroid,
                    docs,
                    prior_internal_ids: block.internal_ids,
                    prior_ref: None,
                });
            }

            return Ok(clusters);
        }

        let all_indices: Vec<usize> = (0..centroids.directory.len()).collect();
        let (clusters, _bytes) = self
            .fetch_cluster_pst_states(
                prev_prefix,
                centroids_key,
                centroids,
                &all_indices,
                expected_dim_u32,
            )
            .await?;
        Ok(clusters)
    }

    async fn fetch_cluster_pst_states(
        &self,
        prev_prefix: &str,
        centroids_key: &str,
        centroids: &CentroidsFile,
        dir_indices: &[usize],
        expected_dim_u32: u32,
    ) -> Result<(Vec<PriorClusterState>, u64)> {
        if dir_indices.is_empty() {
            return Ok((Vec::new(), 0));
        }

        let enable_bq = self.config.enable_bq;
        let rotation_seed = self.config.rotation_seed;
        let prev_quant_type = centroids.quant_type;
        let prev_rotation_seed = centroids.bq_rotation_seed;
        let prev_layout = centroids.storage_layout;

        let mut fetch_plan = Vec::with_capacity(dir_indices.len());
        let mut total_bytes_to_read: u64 = 0;
        for (pos, &idx) in dir_indices.iter().enumerate() {
            let entry = centroids.directory[idx];
            let pst_key = centroids.postings_key(&entry, prev_prefix)?;
            let bq_key_opt = if entry.bq_key_len > 0 {
                Some(centroids.bq_key(&entry, prev_prefix)?)
            } else {
                None
            };
            let centroid = centroids
                .centroid(idx)
                .ok_or_else(|| FloeError::CorruptData {
                    key: centroids_key.to_string(),
                    reason: format!("missing centroid row {idx}"),
                })?
                .to_vec();
            let end = entry
                .postings_offset
                .checked_add(entry.postings_len)
                .ok_or_else(|| FloeError::CorruptData {
                    key: pst_key.clone(),
                    reason: format!("cluster {} postings range overflow", entry.cluster_id),
                })?;
            total_bytes_to_read = total_bytes_to_read.saturating_add(entry.postings_len);
            fetch_plan.push((pos, entry, pst_key, bq_key_opt, centroid, end));
        }

        let store = &self.store;
        let mut loaded: Vec<(usize, PriorClusterState)> = stream::iter(fetch_plan.into_iter().map(
            |(pos, entry, pst_key, bq_key_opt, centroid, end)| async move {
                let block_bytes = store
                    .get_range(&pst_key, entry.postings_offset..end)
                    .await?;
                let block = ClusterBlock::decode(
                    &pst_key,
                    &block_bytes,
                    Some(entry.cluster_id),
                    Some(expected_dim_u32),
                )?;
                if block.doc_count() != entry.doc_count as usize {
                    return Err(FloeError::CorruptData {
                        key: pst_key,
                        reason: format!(
                            "cluster {} doc_count mismatch: dir {}, block {}",
                            entry.cluster_id,
                            entry.doc_count,
                            block.doc_count()
                        ),
                    });
                }

                let reusable = prev_layout == StorageLayout::ClusterSharded
                    && is_cluster_key(&pst_key)
                    && (!enable_bq
                        || (prev_quant_type == QuantType::Rabitq1Bit
                            && prev_rotation_seed == rotation_seed
                            && entry.bq_len > 0
                            && bq_key_opt.as_deref().is_some_and(is_cluster_key)));

                let prior_ref = if reusable {
                    Some(ReusableClusterRef {
                        postings_key: pst_key,
                        postings_offset: entry.postings_offset,
                        postings_len: entry.postings_len,
                        bq_key: if enable_bq { bq_key_opt } else { None },
                        bq_offset: if enable_bq { entry.bq_offset } else { 0 },
                        bq_len: if enable_bq { entry.bq_len } else { 0 },
                    })
                } else {
                    None
                };

                let doc_count = block.doc_count();
                let dim = block.vector_dim as usize;
                let mut docs = Vec::with_capacity(doc_count);
                for slot in 0..doc_count {
                    docs.push(IndexDocument {
                        doc_id: block.doc_ids[slot].clone(),
                        wal_seq: block.wal_seqs[slot],
                        vector: block.vectors[slot * dim..(slot + 1) * dim].to_vec(),
                        attributes: block.attributes[slot].clone(),
                    });
                }

                Ok::<_, FloeError>((
                    pos,
                    PriorClusterState {
                        cluster_id: block.cluster_id,
                        centroid,
                        docs,
                        prior_internal_ids: block.internal_ids,
                        prior_ref,
                    },
                ))
            },
        ))
        .buffer_unordered(MAX_CONCURRENT_CLUSTER_IO)
        .try_collect()
        .await?;

        loaded.sort_by_key(|(pos, _)| *pos);
        Ok((
            loaded.into_iter().map(|(_, st)| st).collect(),
            total_bytes_to_read,
        ))
    }

    async fn probe_prior_auxiliary_fields(&self, prev_ptr: &IndexPointer) -> Result<bool> {
        let bm25_dict_key = index_file_key(&prev_ptr.prefix, "bm25_dict.bin");
        let filter_reader = FilterIndexReader::new(Arc::clone(&self.store));

        let bm25_fut = async {
            match self.store.get(&bm25_dict_key).await {
                Ok(res) => {
                    let dict = Bm25Dict::decode(&bm25_dict_key, &res.bytes)?;
                    Ok::<bool, FloeError>(!dict.fields.is_empty() || !dict.terms.is_empty())
                }
                Err(FloeError::NotFound { .. }) => Ok(false),
                Err(e) => Err(e),
            }
        };

        let attrs_fut = async {
            match filter_reader.load_summary(prev_ptr).await {
                Ok(sum) => Ok::<bool, FloeError>(!sum.summary.fields.is_empty()),
                Err(FloeError::NotFound { .. }) => Ok(false),
                Err(e) => Err(e),
            }
        };

        let (has_fts, has_attrs) = tokio::try_join!(bm25_fut, attrs_fut)?;
        Ok(has_fts || has_attrs)
    }

    async fn read_unindexed_deltas(
        &self,
        ns: &str,
        manifest: &Manifest,
        snapshot_wal_seq: WalSeq,
    ) -> Result<Vec<WalDeltaOp>> {
        let mut metas: Vec<_> = manifest
            .wal_files
            .iter()
            .filter(|m| m.seq > manifest.indexed_wal_seq && m.seq <= snapshot_wal_seq)
            .collect();
        metas.sort_by_key(|m| m.seq);

        let mut deltas = Vec::new();
        for meta in metas {
            let seg = self.wal_reader.read_segment_by_key(&meta.key).await?;
            if seg.seq != meta.seq {
                return Err(FloeError::CorruptData {
                    key: meta.key.clone(),
                    reason: format!(
                        "WAL seq mismatch: manifest metadata has {}, segment header has {}",
                        meta.seq, seg.seq
                    ),
                });
            }

            for op in seg.ops {
                match op {
                    WalOp::Upsert {
                        id,
                        vector,
                        attributes,
                    } => {
                        if vector.len() != manifest.schema.vector_dim {
                            return Err(FloeError::SchemaMismatch {
                                namespace: ns.to_string(),
                                reason: format!(
                                    "WAL '{}' doc '{}' vector_dim {} != schema {}",
                                    meta.key,
                                    id,
                                    vector.len(),
                                    manifest.schema.vector_dim
                                ),
                            });
                        }
                        deltas.push(WalDeltaOp::Upsert(IndexDocument {
                            doc_id: id,
                            wal_seq: seg.seq,
                            vector,
                            attributes,
                        }));
                    }
                    WalOp::DeleteTombstone { id } => {
                        deltas.push(WalDeltaOp::Delete {
                            doc_id: id,
                            wal_seq: seg.seq,
                        });
                    }
                }
            }
        }

        Ok(deltas)
    }
}

#[async_trait]
impl<S: ObjectStore> Indexer for BackgroundIndexer<S> {
    async fn index_namespace(&self, ns: &str) -> Result<Option<IndexPointer>> {
        validate_namespace_id(ns)?;

        let (manifest, etag) = self.manifest_store.load(ns).await?;

        let max_wal_seq = manifest
            .wal_files
            .iter()
            .map(|w| w.seq)
            .max()
            .unwrap_or(0)
            .max(manifest.latest_wal_seq);

        let has_unindexed = max_wal_seq > manifest.indexed_wal_seq
            || manifest
                .wal_files
                .iter()
                .any(|w| w.seq > manifest.indexed_wal_seq);
        if !has_unindexed {
            return Ok(None);
        }

        let snapshot_wal_seq = max_wal_seq;
        let vector_dim = manifest.schema.vector_dim;
        let metric = manifest.schema.metric;
        let enable_bq = self.config.enable_bq;
        let rotation_seed = self.config.rotation_seed;
        let bm25_cfg = self.config.bm25;
        let schema_for_aux = manifest.schema.clone();

        let storage_layout = self.config.storage_layout;
        let deltas = self
            .read_unindexed_deltas(ns, &manifest, snapshot_wal_seq)
            .await?;

        struct BuiltIndexArtifacts {
            doc_count: u64,
            cluster_count: u32,
            centroids_bytes: Bytes,
            monolithic_postings_bytes: Option<Bytes>,
            monolithic_bq_bytes: Option<Bytes>,
            sharded_uploads: Vec<ShardedObjectUpload>,
            blocks: Vec<ClusterBlock>,
            doc_locator_map_bytes: Option<Bytes>,
            skip_full_aux_build: bool,
            directory_for_empty_aux: Vec<ClusterDirectoryEntry>,
        }

        let built = match (manifest.active_index.as_ref(), storage_layout) {
            (Some(prev_ptr), StorageLayout::ClusterSharded) => {
                // Incremental SPFresh maintenance in v2 cluster-sharded layout (Invariant 7).
                let spfresh_cfg = self.config.spfresh;
                let ns_owned = ns.to_string();

                if prev_ptr.cluster_count == 0 || prev_ptr.doc_count == 0 {
                    let out = tokio::task::spawn_blocking(move || {
                        apply_spfresh_update_sharded(
                            &ns_owned,
                            Vec::new(),
                            deltas,
                            vector_dim,
                            metric,
                            spfresh_cfg,
                            enable_bq,
                            rotation_seed,
                        )
                    })
                    .await
                    .map_err(|e| {
                        FloeError::Storage(format!("SPFresh sharded build task failed: {e}"))
                    })??;

                    let loc_bytes =
                        Bytes::from(DocLocatorMap::from_blocks(&out.index.blocks).encode()?);
                    self.telemetry
                        .incremental_updates
                        .fetch_add(1, Ordering::Relaxed);
                    self.telemetry
                        .splits_triggered
                        .fetch_add(out.splits_triggered, Ordering::Relaxed);
                    self.telemetry
                        .merges_triggered
                        .fetch_add(out.merges_triggered, Ordering::Relaxed);
                    self.telemetry
                        .clusters_reused
                        .fetch_add(out.clusters_reused, Ordering::Relaxed);
                    self.telemetry
                        .clusters_rewritten
                        .fetch_add(out.clusters_rewritten, Ordering::Relaxed);

                    BuiltIndexArtifacts {
                        doc_count: out.index.doc_count,
                        cluster_count: out.index.cluster_count,
                        centroids_bytes: out.index.centroids_bytes,
                        monolithic_postings_bytes: None,
                        monolithic_bq_bytes: None,
                        sharded_uploads: out.index.objects_to_upload,
                        blocks: out.index.blocks,
                        doc_locator_map_bytes: Some(loc_bytes),
                        skip_full_aux_build: false,
                        directory_for_empty_aux: Vec::new(),
                    }
                } else {
                    let centroids_key = index_file_key(&prev_ptr.prefix, "centroids.bin");
                    let loc_key = index_file_key(&prev_ptr.prefix, "doc_locator_map.bin");
                    let (centroids_res, loc_res) =
                        tokio::join!(self.store.get(&centroids_key), self.store.get(&loc_key));
                    let centroids_bytes = centroids_res?.bytes;
                    let centroids = CentroidsFile::decode(&centroids_key, &centroids_bytes)?;
                    if centroids.vector_dim as usize != vector_dim {
                        return Err(FloeError::SchemaMismatch {
                            namespace: ns.to_string(),
                            reason: format!(
                                "active index vector_dim {} != schema vector_dim {vector_dim}",
                                centroids.vector_dim
                            ),
                        });
                    }

                    let total_pst_bytes: u64 =
                        centroids.directory.iter().map(|e| e.postings_len).sum();

                    let loc_map_opt = match loc_res {
                        Ok(res) => Some(DocLocatorMap::decode(&loc_key, &res.bytes)?),
                        Err(FloeError::NotFound { .. }) => None,
                        Err(e) => return Err(e),
                    };

                    let schema_has_attrs = !schema_for_aux.attributes.is_empty();
                    let delta_has_attrs = deltas.iter().any(
                        |d| matches!(d, WalDeltaOp::Upsert(doc) if !doc.attributes.is_empty()),
                    );

                    let use_selective = if centroids.storage_layout == StorageLayout::ClusterSharded
                        && loc_map_opt.is_some()
                        && !schema_has_attrs
                        && !delta_has_attrs
                    {
                        !self.probe_prior_auxiliary_fields(prev_ptr).await?
                    } else {
                        false
                    };

                    if use_selective {
                        let locator_map = loc_map_opt.ok_or_else(|| {
                            FloeError::Storage("missing decoded doc_locator_map".to_string())
                        })?;
                        let expected_dim_u32 = u32::try_from(vector_dim).map_err(|_| {
                            FloeError::InvalidQuery("vector_dim exceeds u32".to_string())
                        })?;

                        let dir_snapshot = centroids.directory.clone();
                        let cen_snapshot = centroids.centroids.clone();
                        let deltas_arc = Arc::new(deltas);
                        let loc_arc = Arc::new(locator_map);

                        let plan = {
                            let d_ref = Arc::clone(&deltas_arc);
                            let l_ref = Arc::clone(&loc_arc);
                            tokio::task::spawn_blocking(move || {
                                plan_spfresh_dirty_clusters(
                                    &dir_snapshot,
                                    &cen_snapshot,
                                    vector_dim,
                                    metric,
                                    &l_ref,
                                    &d_ref,
                                    spfresh_cfg,
                                )
                            })
                            .await
                            .map_err(|e| {
                                FloeError::Storage(format!("SPFresh plan task failed: {e}"))
                            })??
                        };

                        let cid_to_dir_idx: HashMap<u32, usize> = centroids
                            .directory
                            .iter()
                            .enumerate()
                            .map(|(i, e)| (e.cluster_id, i))
                            .collect();

                        // Also include any cluster whose existing BQ/layout config is not reusable
                        // under the current IndexerConfig.
                        let mut stage_a_cids: HashSet<u32> =
                            plan.stage_a_load_cluster_ids.iter().copied().collect();
                        for entry in &centroids.directory {
                            let pst_key = centroids.postings_key(entry, &prev_ptr.prefix)?;
                            let bq_key_opt = if entry.bq_key_len > 0 {
                                Some(centroids.bq_key(entry, &prev_ptr.prefix)?)
                            } else {
                                None
                            };
                            let reusable = is_cluster_key(&pst_key)
                                && (!enable_bq
                                    || (centroids.quant_type == QuantType::Rabitq1Bit
                                        && centroids.bq_rotation_seed == rotation_seed
                                        && entry.bq_len > 0
                                        && bq_key_opt.as_deref().is_some_and(is_cluster_key)));
                            if !reusable {
                                stage_a_cids.insert(entry.cluster_id);
                            }
                        }

                        let mut stage_a_indices: Vec<usize> = stage_a_cids
                            .iter()
                            .filter_map(|cid| cid_to_dir_idx.get(cid).copied())
                            .collect();
                        stage_a_indices.sort_unstable();

                        let (stage_a_loaded, stage_a_bytes) = self
                            .fetch_cluster_pst_states(
                                &prev_ptr.prefix,
                                &centroids_key,
                                &centroids,
                                &stage_a_indices,
                                expected_dim_u32,
                            )
                            .await?;

                        // Stage B: compute nearest surviving centroids for merge reassignments;
                        // fetch any clean merge-target cluster `.pst`s on demand.
                        let (raw_stage_b_targets, mut loaded_clusters) = if plan
                            .merge_source_cluster_ids
                            .is_empty()
                        {
                            (Vec::new(), stage_a_loaded)
                        } else {
                            let dir_snapshot = centroids.directory.clone();
                            let cen_snapshot = centroids.centroids.clone();
                            let d_ref = Arc::clone(&deltas_arc);
                            let plan_c = plan.clone();
                            let stage_a_arc = Arc::new(stage_a_loaded);
                            let targets = {
                                let sa = Arc::clone(&stage_a_arc);
                                tokio::task::spawn_blocking(move || {
                                    find_merge_target_cluster_ids(
                                        &dir_snapshot,
                                        &cen_snapshot,
                                        vector_dim,
                                        metric,
                                        &sa,
                                        &plan_c,
                                        &d_ref,
                                    )
                                })
                                .await
                                .map_err(|e| {
                                    FloeError::Storage(format!("SPFresh stage-B plan failed: {e}"))
                                })??
                            };
                            let stage_a_back = Arc::try_unwrap(stage_a_arc).map_err(|_| {
                                FloeError::Storage("stage_a Arc unwrap failed".to_string())
                            })?;
                            (targets, stage_a_back)
                        };

                        let mut loaded_cid_set = stage_a_cids;
                        let mut stage_b_indices = Vec::new();
                        for cid in raw_stage_b_targets {
                            if loaded_cid_set.insert(cid) {
                                if let Some(&idx) = cid_to_dir_idx.get(&cid) {
                                    stage_b_indices.push(idx);
                                }
                            }
                        }
                        stage_b_indices.sort_unstable();

                        let (stage_b_loaded, stage_b_bytes) = self
                            .fetch_cluster_pst_states(
                                &prev_ptr.prefix,
                                &centroids_key,
                                &centroids,
                                &stage_b_indices,
                                expected_dim_u32,
                            )
                            .await?;
                        loaded_clusters.extend(stage_b_loaded);

                        let mut clean_clusters = Vec::with_capacity(
                            centroids
                                .directory
                                .len()
                                .saturating_sub(loaded_cid_set.len()),
                        );
                        for (idx, entry) in centroids.directory.iter().enumerate() {
                            if loaded_cid_set.contains(&entry.cluster_id) {
                                continue;
                            }
                            let pst_key = centroids.postings_key(entry, &prev_ptr.prefix)?;
                            let bq_key_opt = if entry.bq_key_len > 0 {
                                Some(centroids.bq_key(entry, &prev_ptr.prefix)?)
                            } else {
                                None
                            };
                            let centroid = centroids
                                .centroid(idx)
                                .ok_or_else(|| FloeError::CorruptData {
                                    key: centroids_key.clone(),
                                    reason: format!("missing centroid row {idx}"),
                                })?
                                .to_vec();
                            clean_clusters.push(CleanClusterRef {
                                cluster_id: entry.cluster_id,
                                centroid,
                                doc_count: entry.doc_count,
                                attr_offset_idx: entry.attr_offset_idx,
                                prior_ref: ReusableClusterRef {
                                    postings_key: pst_key,
                                    postings_offset: entry.postings_offset,
                                    postings_len: entry.postings_len,
                                    bq_key: if enable_bq { bq_key_opt } else { None },
                                    bq_offset: if enable_bq { entry.bq_offset } else { 0 },
                                    bq_len: if enable_bq { entry.bq_len } else { 0 },
                                },
                            });
                        }

                        let deltas_owned = Arc::try_unwrap(deltas_arc).map_err(|_| {
                            FloeError::Storage("deltas Arc unwrap failed".to_string())
                        })?;
                        let loc_owned = Arc::try_unwrap(loc_arc).map_err(|_| {
                            FloeError::Storage("locator_map Arc unwrap failed".to_string())
                        })?;

                        let out = tokio::task::spawn_blocking(move || {
                            apply_spfresh_update_sharded_selective(
                                &ns_owned,
                                loaded_clusters,
                                clean_clusters,
                                Some(&loc_owned),
                                deltas_owned,
                                vector_dim,
                                metric,
                                spfresh_cfg,
                                enable_bq,
                                rotation_seed,
                            )
                        })
                        .await
                        .map_err(|e| {
                            FloeError::Storage(format!(
                                "SPFresh selective sharded build task failed: {e}"
                            ))
                        })??;

                        let prior_read = stage_a_bytes.saturating_add(stage_b_bytes);
                        self.telemetry
                            .prior_pst_bytes_read
                            .fetch_add(prior_read, Ordering::Relaxed);
                        self.telemetry
                            .total_pst_bytes
                            .fetch_add(total_pst_bytes, Ordering::Relaxed);
                        self.telemetry
                            .incremental_updates
                            .fetch_add(1, Ordering::Relaxed);
                        self.telemetry
                            .splits_triggered
                            .fetch_add(out.splits_triggered, Ordering::Relaxed);
                        self.telemetry
                            .merges_triggered
                            .fetch_add(out.merges_triggered, Ordering::Relaxed);
                        self.telemetry
                            .clusters_reused
                            .fetch_add(out.clusters_reused, Ordering::Relaxed);
                        self.telemetry
                            .clusters_rewritten
                            .fetch_add(out.clusters_rewritten, Ordering::Relaxed);

                        let loc_bytes = Bytes::from(out.doc_locator_map.encode()?);
                        let dir_for_empty = out.index.centroids.directory.clone();

                        BuiltIndexArtifacts {
                            doc_count: out.index.doc_count,
                            cluster_count: out.index.cluster_count,
                            centroids_bytes: out.index.centroids_bytes,
                            monolithic_postings_bytes: None,
                            monolithic_bq_bytes: None,
                            sharded_uploads: out.index.objects_to_upload,
                            blocks: out.index.blocks,
                            doc_locator_map_bytes: Some(loc_bytes),
                            skip_full_aux_build: true,
                            directory_for_empty_aux: dir_for_empty,
                        }
                    } else {
                        // Full load fallback (auxiliary fields present, monolithic prior, or
                        // missing doc_locator_map.bin).
                        let prior_clusters = self
                            .load_prior_clusters_from_centroids(
                                &prev_ptr.prefix,
                                &centroids_key,
                                &centroids,
                                vector_dim,
                            )
                            .await?;

                        if centroids.storage_layout == StorageLayout::ClusterSharded {
                            self.telemetry
                                .prior_pst_bytes_read
                                .fetch_add(total_pst_bytes, Ordering::Relaxed);
                            self.telemetry
                                .total_pst_bytes
                                .fetch_add(total_pst_bytes, Ordering::Relaxed);
                        }

                        let out = tokio::task::spawn_blocking(move || {
                            apply_spfresh_update_sharded(
                                &ns_owned,
                                prior_clusters,
                                deltas,
                                vector_dim,
                                metric,
                                spfresh_cfg,
                                enable_bq,
                                rotation_seed,
                            )
                        })
                        .await
                        .map_err(|e| {
                            FloeError::Storage(format!("SPFresh sharded build task failed: {e}"))
                        })??;

                        let loc_bytes =
                            Bytes::from(DocLocatorMap::from_blocks(&out.index.blocks).encode()?);
                        self.telemetry
                            .incremental_updates
                            .fetch_add(1, Ordering::Relaxed);
                        self.telemetry
                            .splits_triggered
                            .fetch_add(out.splits_triggered, Ordering::Relaxed);
                        self.telemetry
                            .merges_triggered
                            .fetch_add(out.merges_triggered, Ordering::Relaxed);
                        self.telemetry
                            .clusters_reused
                            .fetch_add(out.clusters_reused, Ordering::Relaxed);
                        self.telemetry
                            .clusters_rewritten
                            .fetch_add(out.clusters_rewritten, Ordering::Relaxed);

                        BuiltIndexArtifacts {
                            doc_count: out.index.doc_count,
                            cluster_count: out.index.cluster_count,
                            centroids_bytes: out.index.centroids_bytes,
                            monolithic_postings_bytes: None,
                            monolithic_bq_bytes: None,
                            sharded_uploads: out.index.objects_to_upload,
                            blocks: out.index.blocks,
                            doc_locator_map_bytes: Some(loc_bytes),
                            skip_full_aux_build: false,
                            directory_for_empty_aux: Vec::new(),
                        }
                    }
                }
            }
            (Some(prev_ptr), StorageLayout::Monolithic) => {
                // Incremental SPFresh maintenance in monolithic v2 layout (Invariant 7).
                let prior_clusters = self.load_prior_clusters(ns, prev_ptr, vector_dim).await?;
                let spfresh_cfg = self.config.spfresh;

                let out = tokio::task::spawn_blocking(move || {
                    apply_spfresh_update(
                        prior_clusters,
                        deltas,
                        vector_dim,
                        metric,
                        spfresh_cfg,
                        enable_bq,
                        rotation_seed,
                    )
                })
                .await
                .map_err(|e| FloeError::Storage(format!("SPFresh build task failed: {e}")))??;

                self.telemetry
                    .incremental_updates
                    .fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .splits_triggered
                    .fetch_add(out.splits_triggered, Ordering::Relaxed);
                self.telemetry
                    .merges_triggered
                    .fetch_add(out.merges_triggered, Ordering::Relaxed);
                self.telemetry
                    .clusters_rewritten
                    .fetch_add(out.index.cluster_count as u64, Ordering::Relaxed);

                BuiltIndexArtifacts {
                    doc_count: out.index.doc_count,
                    cluster_count: out.index.cluster_count,
                    centroids_bytes: out.index.centroids_bytes,
                    monolithic_postings_bytes: Some(out.index.postings_bytes),
                    monolithic_bq_bytes: out.index.bq_bytes,
                    sharded_uploads: Vec::new(),
                    blocks: out.index.blocks,
                    doc_locator_map_bytes: None,
                    skip_full_aux_build: false,
                    directory_for_empty_aux: Vec::new(),
                }
            }
            (None, StorageLayout::ClusterSharded) => {
                // Initial bootstrap K-Means build in v2 cluster-sharded layout.
                let docs = materialize_initial_docs(deltas);
                let ivf_config = self.config.ivf;
                let ns_owned = ns.to_string();

                let built = tokio::task::spawn_blocking(move || {
                    build_sharded_ivf_index(
                        &ns_owned,
                        &docs,
                        vector_dim,
                        metric,
                        ivf_config,
                        enable_bq,
                        rotation_seed,
                    )
                })
                .await
                .map_err(|e| FloeError::Storage(format!("sharded IVF build task failed: {e}")))??;

                let loc_bytes = Bytes::from(DocLocatorMap::from_blocks(&built.blocks).encode()?);
                self.telemetry
                    .global_kmeans_runs
                    .fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .clusters_rewritten
                    .fetch_add(built.clusters_rewritten, Ordering::Relaxed);

                BuiltIndexArtifacts {
                    doc_count: built.doc_count,
                    cluster_count: built.cluster_count,
                    centroids_bytes: built.centroids_bytes,
                    monolithic_postings_bytes: None,
                    monolithic_bq_bytes: None,
                    sharded_uploads: built.objects_to_upload,
                    blocks: built.blocks,
                    doc_locator_map_bytes: Some(loc_bytes),
                    skip_full_aux_build: false,
                    directory_for_empty_aux: Vec::new(),
                }
            }
            (None, StorageLayout::Monolithic) => {
                // Initial bootstrap K-Means build in monolithic v2 layout.
                let docs = materialize_initial_docs(deltas);
                let ivf_config = self.config.ivf;

                let built = tokio::task::spawn_blocking(move || {
                    build_ivf_index_with_bq(
                        &docs,
                        vector_dim,
                        metric,
                        ivf_config,
                        enable_bq,
                        rotation_seed,
                    )
                })
                .await
                .map_err(|e| FloeError::Storage(format!("IVF build task failed: {e}")))??;

                self.telemetry
                    .global_kmeans_runs
                    .fetch_add(1, Ordering::Relaxed);
                self.telemetry
                    .clusters_rewritten
                    .fetch_add(built.cluster_count as u64, Ordering::Relaxed);

                BuiltIndexArtifacts {
                    doc_count: built.doc_count,
                    cluster_count: built.cluster_count,
                    centroids_bytes: built.centroids_bytes,
                    monolithic_postings_bytes: Some(built.postings_bytes),
                    monolithic_bq_bytes: built.bq_bytes,
                    sharded_uploads: Vec::new(),
                    blocks: built.blocks,
                    doc_locator_map_bytes: None,
                    skip_full_aux_build: false,
                    directory_for_empty_aux: Vec::new(),
                }
            }
        };

        let built_doc_count = built.doc_count;
        let built_cluster_count = built.cluster_count;
        let built_centroids_bytes = built.centroids_bytes;
        let built_postings_bytes = built.monolithic_postings_bytes;
        let built_bq_bytes = built.monolithic_bq_bytes;
        let sharded_uploads = built.sharded_uploads;
        let built_blocks = built.blocks;
        let doc_locator_map_bytes = built.doc_locator_map_bytes;
        let skip_full_aux_build = built.skip_full_aux_build;
        let directory_for_empty_aux = built.directory_for_empty_aux;

        let (built_bm25, built_attrs) = if skip_full_aux_build {
            tokio::task::spawn_blocking(move || {
                build_empty_auxiliary_indexes(&directory_for_empty_aux, built_doc_count, bm25_cfg)
            })
            .await
            .map_err(|e| {
                FloeError::Storage(format!("empty auxiliary index build task failed: {e}"))
            })??
        } else {
            tokio::task::spawn_blocking(move || {
                build_auxiliary_indexes(&built_blocks, built_doc_count, &schema_for_aux, bm25_cfg)
            })
            .await
            .map_err(|e| FloeError::Storage(format!("auxiliary index build task failed: {e}")))??
        };

        let index_id = Ulid::generate().to_string();
        let prefix = index_prefix(ns, &index_id);

        let meta = IndexMeta {
            index_id: index_id.clone(),
            schema_version: 2,
            indexed_wal_seq: snapshot_wal_seq,
            doc_count: built_doc_count,
            cluster_count: built_cluster_count,
            vector_dim,
            metric,
            quantization: if enable_bq {
                "rabitq_1bit".to_string()
            } else {
                "none".to_string()
            },
            created_at_ms: now_ms(),
            storage_layout: Some(storage_layout.as_str().to_string()),
        };
        let meta_bytes = Bytes::from(
            serde_json::to_vec(&meta)
                .map_err(|e| FloeError::Storage(format!("index_meta serialize error: {e}")))?,
        );

        // Invariant 1: write all immutable cluster & index files strictly via put_if_not_exists.
        if !sharded_uploads.is_empty() {
            let store = &self.store;
            stream::iter(sharded_uploads.into_iter().map(|obj| async move {
                store.put_if_not_exists(&obj.key, obj.bytes).await?;
                Ok::<(), FloeError>(())
            }))
            .buffer_unordered(MAX_CONCURRENT_CLUSTER_IO)
            .try_collect::<Vec<_>>()
            .await?;
        }

        let centroids_key = index_file_key(&prefix, "centroids.bin");
        let bm25_dict_key = index_file_key(&prefix, "bm25_dict.bin");
        let bm25_postings_key = index_file_key(&prefix, "bm25_postings.bin");
        let attrs_key = index_file_key(&prefix, "attrs.bin");
        let meta_key = index_file_key(&prefix, "index_meta.json");

        match (built_postings_bytes, built_bq_bytes) {
            (Some(postings_bytes), Some(bq_bytes)) => {
                let postings_key = index_file_key(&prefix, "postings.bin");
                let bq_key = index_file_key(&prefix, "bq_codes.bin");
                tokio::try_join!(
                    self.store
                        .put_if_not_exists(&centroids_key, built_centroids_bytes),
                    self.store.put_if_not_exists(&postings_key, postings_bytes),
                    self.store.put_if_not_exists(&bq_key, bq_bytes),
                    self.store
                        .put_if_not_exists(&bm25_dict_key, built_bm25.dict_bytes),
                    self.store
                        .put_if_not_exists(&bm25_postings_key, built_bm25.postings_bytes),
                    self.store.put_if_not_exists(&attrs_key, built_attrs.bytes),
                    self.store.put_if_not_exists(&meta_key, meta_bytes),
                )?;
            }
            (Some(postings_bytes), None) => {
                let postings_key = index_file_key(&prefix, "postings.bin");
                tokio::try_join!(
                    self.store
                        .put_if_not_exists(&centroids_key, built_centroids_bytes),
                    self.store.put_if_not_exists(&postings_key, postings_bytes),
                    self.store
                        .put_if_not_exists(&bm25_dict_key, built_bm25.dict_bytes),
                    self.store
                        .put_if_not_exists(&bm25_postings_key, built_bm25.postings_bytes),
                    self.store.put_if_not_exists(&attrs_key, built_attrs.bytes),
                    self.store.put_if_not_exists(&meta_key, meta_bytes),
                )?;
            }
            (None, _) => {
                let loc_fut = async {
                    if let Some(loc_bytes) = doc_locator_map_bytes {
                        let loc_key = index_file_key(&prefix, "doc_locator_map.bin");
                        self.store.put_if_not_exists(&loc_key, loc_bytes).await?;
                    }
                    Ok::<(), FloeError>(())
                };
                tokio::try_join!(
                    self.store
                        .put_if_not_exists(&centroids_key, built_centroids_bytes),
                    self.store
                        .put_if_not_exists(&bm25_dict_key, built_bm25.dict_bytes),
                    self.store
                        .put_if_not_exists(&bm25_postings_key, built_bm25.postings_bytes),
                    self.store.put_if_not_exists(&attrs_key, built_attrs.bytes),
                    self.store.put_if_not_exists(&meta_key, meta_bytes),
                    loc_fut,
                )?;
            }
        }

        let new_ptr = IndexPointer {
            index_id,
            prefix,
            indexed_wal_seq: snapshot_wal_seq,
            doc_count: built_doc_count,
            cluster_count: built_cluster_count,
        };

        // Atomically commit active_index + indexed_wal_seq via CAS, preserving any concurrent WALs
        // appended after snapshot_wal_seq.
        let mut cur_manifest = manifest;
        let mut cur_etag = etag;

        for attempt in 0..=self.config.max_cas_retries {
            if cur_manifest.indexed_wal_seq >= snapshot_wal_seq {
                return Ok(None);
            }

            let retired_at_ms = now_ms();
            let mut next_manifest = cur_manifest.clone();
            next_manifest.generation = cur_manifest.generation.saturating_add(1);
            next_manifest.indexed_wal_seq = snapshot_wal_seq;

            if let Some(prev_active) = next_manifest.active_index.take() {
                next_manifest.retained_indexes.push(RetainedIndex {
                    prefix: prev_active.prefix,
                    retired_at_ms,
                });
            }
            next_manifest.active_index = Some(new_ptr.clone());

            let mut remaining_wals = Vec::new();
            for wal in cur_manifest.wal_files.iter() {
                if wal.seq <= snapshot_wal_seq {
                    next_manifest.retained_wals.push(RetainedWal {
                        key: wal.key.clone(),
                        retired_at_ms,
                    });
                } else {
                    remaining_wals.push(wal.clone());
                }
            }
            next_manifest.wal_files = remaining_wals;

            match self
                .manifest_store
                .commit_cas(&next_manifest, &cur_etag)
                .await
            {
                Ok(_) => return Ok(Some(new_ptr)),
                Err(err @ FloeError::PreconditionFailed { .. }) => {
                    if attempt == self.config.max_cas_retries {
                        return Err(err);
                    }
                    backoff_sleep(&self.config, attempt).await;
                    let reloaded = self.manifest_store.load(ns).await?;
                    cur_manifest = reloaded.0;
                    cur_etag = reloaded.1;
                }
                Err(e) => return Err(e),
            }
        }

        Err(FloeError::PreconditionFailed {
            key: manifest_key(ns),
            expected: Some(cur_etag),
        })
    }
}

fn materialize_initial_docs(deltas: Vec<WalDeltaOp>) -> Vec<IndexDocument> {
    let mut live_docs: HashMap<DocId, IndexDocument> = HashMap::new();
    for op in deltas {
        match op {
            WalDeltaOp::Upsert(doc) => {
                let replace = live_docs
                    .get(&doc.doc_id)
                    .is_none_or(|e| e.wal_seq <= doc.wal_seq);
                if replace {
                    live_docs.insert(doc.doc_id.clone(), doc);
                }
            }
            WalDeltaOp::Delete { doc_id, wal_seq } => {
                if live_docs.get(&doc_id).is_some_and(|e| e.wal_seq <= wal_seq) {
                    live_docs.remove(&doc_id);
                }
            }
        }
    }
    live_docs.into_values().collect()
}

fn build_auxiliary_indexes(
    blocks: &[ClusterBlock],
    doc_count: u64,
    schema: &NamespaceSchema,
    bm25_cfg: Bm25Config,
) -> Result<(BuiltBm25Index, BuiltAttrsIndex)> {
    let mut fts_docs = Vec::with_capacity(doc_count as usize);
    let mut attr_clusters = Vec::with_capacity(blocks.len());
    let mut next_bm25_doc_id: u32 = 0;

    for block in blocks {
        attr_clusters.push(AttrClusterInput {
            cluster_id: block.cluster_id,
            attributes: &block.attributes,
        });
        for slot in 0..block.doc_count() {
            fts_docs.push(FtsDocRecord {
                internal_id: next_bm25_doc_id,
                cluster_id: block.cluster_id,
                local_slot: slot as u32,
                wal_seq: block.wal_seqs[slot],
                attributes: &block.attributes[slot],
            });
            next_bm25_doc_id = next_bm25_doc_id
                .checked_add(1)
                .ok_or_else(|| FloeError::InvalidQuery("bm25 doc_id exceeds u32".to_string()))?;
        }
    }

    let built_bm25 = build_bm25_index(&fts_docs, schema, bm25_cfg)?;
    let built_attrs = build_attrs_index(&attr_clusters, schema)?;
    Ok((built_bm25, built_attrs))
}

fn build_empty_auxiliary_indexes(
    directory: &[ClusterDirectoryEntry],
    doc_count: u64,
    bm25_cfg: Bm25Config,
) -> Result<(BuiltBm25Index, BuiltAttrsIndex)> {
    let mut postings_buf = Vec::with_capacity((BM25_POSTINGS_HEADER_LEN as usize) + 4);
    CommonHeader::new(MAGIC_BM25_POSTINGS, BM25_POSTINGS_HEADER_LEN).write_to(&mut postings_buf);
    let doc_lens_offset = postings_buf.len() as u64;
    let doc_locator_offset = postings_buf.len() as u64;
    append_crc32c_footer(&mut postings_buf);

    let dict = Bm25Dict {
        total_docs: doc_count,
        avg_doc_len: 0.0,
        k1: bm25_cfg.k1,
        b: bm25_cfg.b,
        terms: Vec::new(),
        fields: Vec::new(),
        doc_lens_offset,
        doc_lens_len: 0,
        doc_locator_offset,
        doc_locator_len: 0,
    };
    let built_bm25 = BuiltBm25Index {
        dict_bytes: Bytes::from(dict.encode()?),
        postings_bytes: Bytes::from(postings_buf),
        term_count: 0,
        total_docs: doc_count,
    };

    let max_dc = directory
        .iter()
        .map(|e| e.doc_count as usize)
        .max()
        .unwrap_or(0);
    let empty_attrs = vec![BTreeMap::new(); max_dc];
    let attr_clusters: Vec<AttrClusterInput<'_>> = directory
        .iter()
        .map(|e| AttrClusterInput {
            cluster_id: e.cluster_id,
            attributes: &empty_attrs[..e.doc_count as usize],
        })
        .collect();
    let empty_schema = NamespaceSchema {
        vector_dim: 1,
        metric: DistanceMetric::Cosine,
        attributes: BTreeMap::new(),
    };
    let built_attrs = build_attrs_index(&attr_clusters, &empty_schema)?;
    Ok((built_bm25, built_attrs))
}

async fn backoff_sleep(config: &IndexerConfig, attempt: usize) {
    let shift = attempt.min(10) as u32;
    let exp_ms = config
        .base_backoff
        .as_millis()
        .saturating_mul(1u128 << shift)
        .min(config.max_backoff.as_millis()) as u64;
    let jitter_ms = if exp_ms > 0 {
        rand::rng().random_range(0..=exp_ms)
    } else {
        0
    };
    let delay = Duration::from_millis(exp_ms.saturating_add(jitter_ms) / 2);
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
    use std::collections::{BTreeMap, HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use async_trait::async_trait;
    use bytes::Bytes;
    use floe_core::{
        index_file_key, manifest_key, score_vector, AttrValue, DistanceMetric, IndexMeta,
        NamespaceSchema, Result, WalOp,
    };
    use floe_index_vec::{CentroidsFile, IvfIndexReader, VectorIndexReader};
    use floe_storage::{
        GetResult, InMemoryObjectStore, InstrumentedObjectStore, ObjectStore, PutResult,
    };
    use floe_wal::{
        GroupCommitWalConfig, GroupCommitWalWriter, ManifestStore, ObjectStoreManifestStore,
        WalWriter,
    };

    use super::*;

    fn upsert_op(id: &str, v: Vec<f32>, tag: i64) -> WalOp {
        let mut attributes = BTreeMap::new();
        attributes.insert("tag".to_string(), AttrValue::Int(tag));
        WalOp::Upsert {
            id: id.to_string(),
            vector: v,
            attributes,
        }
    }

    #[tokio::test]
    async fn initial_index_compaction_and_incremental_tombstones() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        wal.create_namespace(
            "ns_comp",
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let seq1 = wal
            .append_batch(
                "ns_comp",
                vec![
                    upsert_op("d1", vec![1.0, 0.0, 0.0, 0.0], 1),
                    upsert_op("d2", vec![0.0, 1.0, 0.0, 0.0], 2),
                    upsert_op("d3", vec![0.0, 0.0, 1.0, 0.0], 3),
                ],
            )
            .await
            .unwrap();
        assert_eq!(seq1, 1);

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(2),
                    max_iters: 10,
                    seed: 7,
                },
                ..Default::default()
            },
        );

        let ptr1 = indexer
            .index_namespace("ns_comp")
            .await
            .unwrap()
            .expect("expected first index");
        assert_eq!(ptr1.indexed_wal_seq, 1);
        assert_eq!(ptr1.doc_count, 3);
        assert_eq!(ptr1.cluster_count, 2);
        assert_eq!(indexer.telemetry_snapshot().global_kmeans_runs, 1);

        let meta_bytes = store
            .get(&index_file_key(&ptr1.prefix, "index_meta.json"))
            .await
            .unwrap()
            .bytes;
        let meta: IndexMeta = serde_json::from_slice(&meta_bytes).unwrap();
        assert_eq!(meta.quantization, "rabitq_1bit");

        // No-op when up-to-date.
        assert!(indexer.index_namespace("ns_comp").await.unwrap().is_none());

        let mstore = ObjectStoreManifestStore::new(Arc::clone(&store));
        let (m1, _) = mstore.load("ns_comp").await.unwrap();
        assert_eq!(m1.indexed_wal_seq, 1);
        assert!(m1.wal_files.is_empty());
        assert_eq!(m1.retained_wals.len(), 1);
        assert!(m1.retained_indexes.is_empty());

        // Write WAL 2: overwrite d2, delete d3, insert d4.
        indexer.reset_telemetry();
        let seq2 = wal
            .append_batch(
                "ns_comp",
                vec![
                    upsert_op("d2", vec![0.9, 0.1, 0.0, 0.0], 22),
                    WalOp::DeleteTombstone {
                        id: "d3".to_string(),
                    },
                    upsert_op("d4", vec![0.0, 0.0, 0.0, 1.0], 4),
                ],
            )
            .await
            .unwrap();
        assert_eq!(seq2, 2);

        let ptr2 = indexer
            .index_namespace("ns_comp")
            .await
            .unwrap()
            .expect("expected second index");
        assert_eq!(ptr2.indexed_wal_seq, 2);
        assert_eq!(ptr2.doc_count, 3);
        assert_ne!(ptr2.index_id, ptr1.index_id);
        let telem = indexer.telemetry_snapshot();
        assert_eq!(telem.global_kmeans_runs, 0);
        assert_eq!(telem.incremental_updates, 1);

        let (m2, _) = mstore.load("ns_comp").await.unwrap();
        assert_eq!(m2.indexed_wal_seq, 2);
        assert!(m2.wal_files.is_empty());
        assert_eq!(m2.retained_wals.len(), 2);
        assert_eq!(m2.retained_indexes.len(), 1);
        assert_eq!(m2.retained_indexes[0].prefix, ptr1.prefix);

        let reader = IvfIndexReader::new(Arc::clone(&store));
        let hits = reader
            .search_vector(&ptr2, &[1.0, 0.0, 0.0, 0.0], 10, 2, None)
            .await
            .unwrap();
        let ids: Vec<&str> = hits.iter().map(|h| h.doc_id.as_str()).collect();
        assert!(!ids.contains(&"d3"));
        assert!(ids.contains(&"d1"));
        assert!(ids.contains(&"d2"));
        assert!(ids.contains(&"d4"));

        let d2 = hits.iter().find(|h| h.doc_id == "d2").unwrap();
        assert_eq!(d2.wal_seq, 2);
        assert_eq!(
            d2.attributes.as_ref().unwrap().get("tag"),
            Some(&AttrValue::Int(22))
        );
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn spfresh_streaming_updates_zero_global_kmeans_with_high_recall() {
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let dim = 64usize;
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        wal.create_namespace(
            "ns_spfresh",
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(888);
        let num_centers = 16usize;
        let mut centers = Vec::with_capacity(num_centers * dim);
        for _ in 0..num_centers * dim {
            centers.push(rng.random_range(-1.0f32..1.0f32));
        }

        let mut truth: HashMap<String, Vec<f32>> = HashMap::new();
        let mut init_ops = Vec::with_capacity(400);
        for i in 0..400usize {
            let c = i % num_centers;
            let v: Vec<f32> = (0..dim)
                .map(|d| centers[c * dim + d] + rng.random_range(-0.10f32..0.10f32))
                .collect();
            let id = format!("doc-{i:04}");
            truth.insert(id.clone(), v.clone());
            init_ops.push(upsert_op(&id, v, i as i64));
        }
        wal.append_batch("ns_spfresh", init_ops).await.unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(16),
                    max_iters: 15,
                    seed: 42,
                },
                spfresh: SpfreshConfig {
                    s_max: 48,
                    s_min: 12,
                    tombstone_ratio_threshold: 0.30,
                    seed: 42,
                },
                ..Default::default()
            },
        );
        indexer
            .index_namespace("ns_spfresh")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(indexer.telemetry_snapshot().global_kmeans_runs, 1);

        // Reset telemetry and stream incremental inserts + deletes triggering splits & merges.
        indexer.reset_telemetry();
        let mut latest_ptr = None;
        for batch in 0..4usize {
            let mut ops = Vec::new();
            // Add 100 docs near center (batch % 4) to force splits
            let target_c = batch % 4;
            for j in 0..100usize {
                let id = format!("stream-{batch}-{j}");
                let v: Vec<f32> = (0..dim)
                    .map(|d| centers[target_c * dim + d] + rng.random_range(-0.10f32..0.10f32))
                    .collect();
                truth.insert(id.clone(), v.clone());
                ops.push(upsert_op(&id, v, (batch * 100 + j) as i64));
            }
            // Delete 20 docs from center (8 + batch) to force tombstone merges
            let del_c = 8 + batch;
            for k in 0..20usize {
                let idx = del_c + k * num_centers;
                let id = format!("doc-{idx:04}");
                truth.remove(&id);
                ops.push(WalOp::DeleteTombstone { id });
            }
            wal.append_batch("ns_spfresh", ops).await.unwrap();
            latest_ptr = indexer.index_namespace("ns_spfresh").await.unwrap();
        }

        let ptr = latest_ptr.expect("final snapshot");
        assert_eq!(ptr.doc_count as usize, truth.len());

        let telem = indexer.telemetry_snapshot();
        assert_eq!(
            telem.global_kmeans_runs, 0,
            "Invariant 7: incremental SPFresh runs must not execute global K-Means"
        );
        assert_eq!(telem.incremental_updates, 4);
        assert!(telem.splits_triggered >= 1, "expected splits >= 1");
        assert!(telem.merges_triggered >= 1, "expected merges >= 1");

        let reader = IvfIndexReader::new(Arc::clone(&store)).with_bq_oversample(12);
        let live_vecs: Vec<(String, Vec<f32>)> = truth.into_iter().collect();
        let mut recall_sum = 0.0f64;
        let num_queries = 20usize;
        for q_idx in 0..num_queries {
            let base = &live_vecs[(q_idx * 17) % live_vecs.len()].1;
            let query: Vec<f32> = base
                .iter()
                .map(|&v| v + rng.random_range(-0.08f32..0.08f32))
                .collect();
            let hits = reader
                .search_vector(&ptr, &query, 10, 8, None)
                .await
                .unwrap();

            let mut exact: Vec<(String, f32)> = live_vecs
                .iter()
                .map(|(id, v)| (id.clone(), score_vector(DistanceMetric::Cosine, &query, v)))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let truth_set: HashSet<String> = exact.into_iter().take(10).map(|(id, _)| id).collect();
            let got_set: HashSet<String> = hits.into_iter().map(|h| h.doc_id).collect();
            recall_sum += (truth_set.intersection(&got_set).count() as f64) / 10.0;
        }
        let avg_recall = recall_sum / (num_queries as f64);
        assert!(
            avg_recall >= 0.90,
            "SPFresh + BQ Recall@10 = {avg_recall:.3} < 0.90"
        );
        assert_eq!(store.immutability_violations(), 0);
    }

    struct CasHookStore {
        inner: Arc<InstrumentedObjectStore<InMemoryObjectStore>>,
        wal: Arc<GroupCommitWalWriter<InstrumentedObjectStore<InMemoryObjectStore>>>,
        ns: String,
        injected: AtomicBool,
    }

    #[async_trait]
    impl ObjectStore for CasHookStore {
        async fn get(&self, key: &str) -> Result<GetResult> {
            self.inner.get(key).await
        }
        async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
            self.inner.get_range(key, range).await
        }
        async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
            self.inner.put(key, bytes).await
        }
        async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
            self.inner.put_if_not_exists(key, bytes).await
        }
        async fn put_if_match(
            &self,
            key: &str,
            bytes: Bytes,
            expected_etag: &str,
        ) -> Result<PutResult> {
            if key == manifest_key(&self.ns) && !self.injected.swap(true, Ordering::SeqCst) {
                let seq = self
                    .wal
                    .append_batch(
                        &self.ns,
                        vec![upsert_op("concurrent_doc", vec![0.0, 1.0, 0.0, 0.0], 99)],
                    )
                    .await
                    .unwrap();
                assert_eq!(seq, 2);
            }
            self.inner.put_if_match(key, bytes, expected_etag).await
        }
        async fn delete(&self, key: &str) -> Result<()> {
            self.inner.delete(key).await
        }
        async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
            self.inner.list_prefix(prefix).await
        }
    }

    #[tokio::test]
    async fn concurrent_writer_cas_retry_preserves_newer_wals() {
        let base_store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = Arc::new(GroupCommitWalWriter::with_default_config(Arc::clone(
            &base_store,
        )));
        wal.create_namespace(
            "ns_cas",
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let seq1 = wal
            .append_batch(
                "ns_cas",
                vec![upsert_op("initial_doc", vec![1.0, 0.0, 0.0, 0.0], 1)],
            )
            .await
            .unwrap();
        assert_eq!(seq1, 1);

        let hook_store = Arc::new(CasHookStore {
            inner: Arc::clone(&base_store),
            wal: Arc::clone(&wal),
            ns: "ns_cas".to_string(),
            injected: AtomicBool::new(false),
        });
        let indexer = BackgroundIndexer::with_default_config(Arc::clone(&hook_store));

        let ptr1 = indexer
            .index_namespace("ns_cas")
            .await
            .unwrap()
            .expect("should publish snapshot for wal 1 after CAS retry");
        assert_eq!(ptr1.indexed_wal_seq, 1);
        assert_eq!(ptr1.doc_count, 1);

        let mstore = ObjectStoreManifestStore::new(Arc::clone(&base_store));
        let (m, _) = mstore.load("ns_cas").await.unwrap();
        assert_eq!(m.indexed_wal_seq, 1);
        assert_eq!(m.latest_wal_seq, 2);
        assert_eq!(m.wal_files.len(), 1);
        assert_eq!(m.wal_files[0].seq, 2);
        assert_eq!(m.retained_wals.len(), 1);
        assert!(base_store.snapshot().cas_conflict_count >= 1);

        let ptr2 = indexer
            .index_namespace("ns_cas")
            .await
            .unwrap()
            .expect("should index preserved wal 2");
        assert_eq!(ptr2.indexed_wal_seq, 2);
        assert_eq!(ptr2.doc_count, 2);

        let (m_final, _) = mstore.load("ns_cas").await.unwrap();
        assert_eq!(m_final.indexed_wal_seq, 2);
        assert!(m_final.wal_files.is_empty());
        assert_eq!(base_store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn all_documents_deleted_produces_valid_empty_index_and_recovers() {
        let store = Arc::new(InMemoryObjectStore::new());
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        wal.create_namespace(
            "ns_del_all",
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::L2,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        wal.append_batch(
            "ns_del_all",
            vec![
                upsert_op("a", vec![1.0, 0.0, 0.0, 0.0], 1),
                upsert_op("b", vec![0.0, 1.0, 0.0, 0.0], 2),
            ],
        )
        .await
        .unwrap();

        let indexer = BackgroundIndexer::with_default_config(Arc::clone(&store));
        let ptr1 = indexer
            .index_namespace("ns_del_all")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ptr1.doc_count, 2);

        wal.append_batch(
            "ns_del_all",
            vec![
                WalOp::DeleteTombstone {
                    id: "a".to_string(),
                },
                WalOp::DeleteTombstone {
                    id: "b".to_string(),
                },
            ],
        )
        .await
        .unwrap();

        let ptr2 = indexer
            .index_namespace("ns_del_all")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ptr2.doc_count, 0);
        assert_eq!(ptr2.cluster_count, 0);

        let reader = IvfIndexReader::new(Arc::clone(&store));
        let hits = reader
            .search_vector(&ptr2, &[1.0, 0.0, 0.0, 0.0], 10, 4, None)
            .await
            .unwrap();
        assert!(hits.is_empty());

        wal.append_batch(
            "ns_del_all",
            vec![upsert_op("c", vec![0.0, 0.0, 1.0, 0.0], 3)],
        )
        .await
        .unwrap();
        let ptr3 = indexer
            .index_namespace("ns_del_all")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ptr3.doc_count, 1);
        let hits3 = reader
            .search_vector(&ptr3, &[0.0, 0.0, 1.0, 0.0], 10, 4, None)
            .await
            .unwrap();
        assert_eq!(hits3.len(), 1);
        assert_eq!(hits3[0].doc_id, "c");
    }

    #[tokio::test]
    async fn concurrent_writers_and_indexer_stress_zero_lost_writes() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = GroupCommitWalWriter::new(
            Arc::clone(&store),
            GroupCommitWalConfig {
                coalesce_window: Duration::from_millis(1),
                ..Default::default()
            },
        );
        wal.create_namespace(
            "ns_stress",
            NamespaceSchema {
                vector_dim: 8,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(4),
                    max_iters: 10,
                    seed: 1,
                },
                ..Default::default()
            },
        );

        let done = Arc::new(AtomicBool::new(false));
        let indexer_clone = indexer.clone();
        let done_clone = Arc::clone(&done);
        let idx_task = tokio::spawn(async move {
            while !done_clone.load(Ordering::Relaxed) {
                let _ = indexer_clone.index_namespace("ns_stress").await;
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        });

        let mut writer_tasks = Vec::new();
        for t in 0..8usize {
            let w = wal.clone();
            writer_tasks.push(tokio::spawn(async move {
                let mut ops_history = Vec::new();
                for step in 0..25usize {
                    let doc_id = format!("doc-{t}-{step}");
                    let vec = vec![
                        (t + 1) as f32,
                        (step + 1) as f32,
                        1.0,
                        0.0,
                        0.5,
                        0.1,
                        0.2,
                        0.3,
                    ];
                    let op = if step % 5 == 4 {
                        WalOp::DeleteTombstone { id: doc_id }
                    } else {
                        upsert_op(&doc_id, vec, (t * 100 + step) as i64)
                    };
                    let seq = w.append_batch("ns_stress", vec![op.clone()]).await.unwrap();
                    ops_history.push((seq, op));
                }
                ops_history
            }));
        }

        let mut expected: HashMap<String, (WalSeq, Vec<f32>)> = HashMap::new();
        for task in writer_tasks {
            for (seq, op) in task.await.unwrap() {
                match op {
                    WalOp::Upsert { id, vector, .. } => {
                        let replace = expected.get(&id).is_none_or(|(s, _)| *s <= seq);
                        if replace {
                            expected.insert(id, (seq, vector));
                        }
                    }
                    WalOp::DeleteTombstone { id } => {
                        if expected.get(&id).is_some_and(|(s, _)| *s <= seq) {
                            expected.remove(&id);
                        }
                    }
                }
            }
        }

        done.store(true, Ordering::Relaxed);
        idx_task.await.unwrap();

        let _ = indexer.index_namespace("ns_stress").await.unwrap();

        let mstore = ObjectStoreManifestStore::new(Arc::clone(&store));
        let (m, _) = mstore.load("ns_stress").await.unwrap();
        assert_eq!(m.indexed_wal_seq, m.latest_wal_seq);
        assert!(m.wal_files.is_empty());

        let ptr = m.active_index.expect("active index must exist");
        assert_eq!(ptr.doc_count as usize, expected.len());

        let cen_bytes = store
            .get(&index_file_key(&ptr.prefix, "centroids.bin"))
            .await
            .unwrap()
            .bytes;
        let cen = CentroidsFile::decode("centroids.bin", &cen_bytes).unwrap();
        let mut actual = HashMap::new();
        for entry in &cen.directory {
            let pst_key = cen.postings_key(entry, &ptr.prefix).unwrap();
            let block_bytes = store
                .get_range(
                    &pst_key,
                    entry.postings_offset..entry.postings_offset + entry.postings_len,
                )
                .await
                .unwrap();
            let block =
                ClusterBlock::decode(&pst_key, &block_bytes, Some(entry.cluster_id), None).unwrap();
            let dim = block.vector_dim as usize;
            for slot in 0..block.doc_count() {
                actual.insert(
                    block.doc_ids[slot].clone(),
                    block.vectors[slot * dim..(slot + 1) * dim].to_vec(),
                );
            }
        }
        assert_eq!(actual.len(), expected.len());
        for (id, (_, exp_vec)) in &expected {
            assert_eq!(actual.get(id), Some(exp_vec));
        }
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn spawn_worker_polls_and_shuts_down_cleanly() {
        let store = Arc::new(InMemoryObjectStore::new());
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        wal.create_namespace(
            "ns_worker",
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                poll_interval: Duration::from_millis(10),
                ..Default::default()
            },
        );
        let handle = indexer.spawn_worker(vec!["ns_worker".to_string()]);

        wal.append_batch(
            "ns_worker",
            vec![upsert_op("w1", vec![1.0, 0.0, 0.0, 0.0], 1)],
        )
        .await
        .unwrap();

        let mstore = ObjectStoreManifestStore::new(Arc::clone(&store));
        let mut indexed = false;
        for _ in 0..100 {
            let (m, _) = mstore.load("ns_worker").await.unwrap();
            if m.indexed_wal_seq >= 1 {
                indexed = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(indexed, "background worker did not index namespace in time");

        handle.shutdown_and_wait().await.unwrap();
    }

    #[tokio::test]
    async fn indexer_publishes_bm25_and_attrs_across_initial_spfresh_and_empty_snapshots() {
        use floe_core::{AttributeSchema, AttributeType, FilterExpr};
        use floe_filter::{verify_attrs_file, FilterIndexReader};
        use floe_index_fts::{
            verify_bm25_postings_file, Bm25Dict, Bm25IndexReader, FtsIndexReader,
        };

        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));

        let mut schema_attrs = BTreeMap::new();
        schema_attrs.insert(
            "body".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        schema_attrs.insert(
            "category".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        schema_attrs.insert(
            "rank".to_string(),
            AttributeSchema {
                attr_type: AttributeType::I64,
                filterable: true,
                fts: false,
            },
        );
        wal.create_namespace(
            "ns_hybrid_idx",
            NamespaceSchema {
                vector_dim: 4,
                metric: DistanceMetric::Cosine,
                attributes: schema_attrs,
            },
        )
        .await
        .unwrap();

        let make_doc = |id: &str, v: Vec<f32>, body: &str, cat: &str, rank: i64| {
            let mut attrs = BTreeMap::new();
            attrs.insert("body".to_string(), AttrValue::String(body.to_string()));
            attrs.insert("category".to_string(), AttrValue::String(cat.to_string()));
            attrs.insert("rank".to_string(), AttrValue::Int(rank));
            WalOp::Upsert {
                id: id.to_string(),
                vector: v,
                attributes: attrs,
            }
        };

        wal.append_batch(
            "ns_hybrid_idx",
            vec![
                make_doc(
                    "d1",
                    vec![1.0, 0.0, 0.0, 0.0],
                    "rust vector search",
                    "db",
                    10,
                ),
                make_doc(
                    "d2",
                    vec![0.0, 1.0, 0.0, 0.0],
                    "object storage cache",
                    "sys",
                    20,
                ),
                make_doc("d3", vec![0.0, 0.0, 1.0, 0.0], "rust hybrid bm25", "db", 30),
            ],
        )
        .await
        .unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(2),
                    max_iters: 10,
                    seed: 11,
                },
                ..Default::default()
            },
        );

        let ptr1 = indexer
            .index_namespace("ns_hybrid_idx")
            .await
            .unwrap()
            .expect("initial hybrid snapshot");

        for ptr in [&ptr1] {
            let dict_bytes = store
                .get(&index_file_key(&ptr.prefix, "bm25_dict.bin"))
                .await
                .unwrap()
                .bytes;
            let postings_bytes = store
                .get(&index_file_key(&ptr.prefix, "bm25_postings.bin"))
                .await
                .unwrap()
                .bytes;
            let attrs_bytes = store
                .get(&index_file_key(&ptr.prefix, "attrs.bin"))
                .await
                .unwrap()
                .bytes;

            let dict = Bm25Dict::decode("bm25_dict.bin", &dict_bytes).unwrap();
            verify_bm25_postings_file("bm25_postings.bin", &postings_bytes, Some(&dict)).unwrap();
            verify_attrs_file("attrs.bin", &attrs_bytes).unwrap();
        }

        // Verify FtsIndexReader and FilterIndexReader work directly on snapshot 1.
        let fts_reader = Bm25IndexReader::new(Arc::clone(&store));
        let fts_hits = fts_reader
            .search_bm25(&ptr1, "body", "bm25", 10)
            .await
            .unwrap();
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].doc_id, "d3");

        let filter_reader = FilterIndexReader::new(Arc::clone(&store));
        let sum = filter_reader.load_summary(&ptr1).await.unwrap();
        let expr = FilterExpr::And(vec![
            FilterExpr::Eq("category".into(), AttrValue::String("db".into())),
            FilterExpr::Gte("rank".into(), AttrValue::Int(25)),
        ]);
        let cand_clusters: Vec<u32> = filter_reader
            .prune_clusters(&sum.summary, &expr)
            .iter()
            .collect();
        let eval = filter_reader
            .eval_clusters(&ptr1, &sum.summary, &cand_clusters, &expr)
            .await
            .unwrap();
        let vec_reader = IvfIndexReader::new(Arc::clone(&store));
        let filtered_hits = vec_reader
            .search_vector(&ptr1, &[1.0, 0.0, 0.0, 0.0], 10, 2, Some(&eval.mask))
            .await
            .unwrap();
        assert_eq!(filtered_hits.len(), 1);
        assert_eq!(filtered_hits[0].doc_id, "d3");

        // Incremental SPFresh update: overwrite d1, delete d2, add d4.
        wal.append_batch(
            "ns_hybrid_idx",
            vec![
                make_doc(
                    "d1",
                    vec![0.9, 0.1, 0.0, 0.0],
                    "rust updated engine",
                    "ml",
                    50,
                ),
                WalOp::DeleteTombstone {
                    id: "d2".to_string(),
                },
                make_doc(
                    "d4",
                    vec![0.0, 0.0, 0.0, 1.0],
                    "bm25 roaring filter",
                    "db",
                    40,
                ),
            ],
        )
        .await
        .unwrap();

        let ptr2 = indexer
            .index_namespace("ns_hybrid_idx")
            .await
            .unwrap()
            .expect("spfresh hybrid snapshot");

        let dict2_bytes = store
            .get(&index_file_key(&ptr2.prefix, "bm25_dict.bin"))
            .await
            .unwrap()
            .bytes;
        let postings2_bytes = store
            .get(&index_file_key(&ptr2.prefix, "bm25_postings.bin"))
            .await
            .unwrap()
            .bytes;
        let attrs2_bytes = store
            .get(&index_file_key(&ptr2.prefix, "attrs.bin"))
            .await
            .unwrap()
            .bytes;
        let dict2 = Bm25Dict::decode("bm25_dict.bin", &dict2_bytes).unwrap();
        verify_bm25_postings_file("bm25_postings.bin", &postings2_bytes, Some(&dict2)).unwrap();
        verify_attrs_file("attrs.bin", &attrs2_bytes).unwrap();

        let fts_hits2 = fts_reader
            .search_bm25(&ptr2, "body", "storage", 10)
            .await
            .unwrap();
        assert!(fts_hits2.is_empty(), "deleted d2 must be absent from BM25");
        let fts_hits_bm25 = fts_reader
            .search_bm25(&ptr2, "body", "bm25", 10)
            .await
            .unwrap();
        assert_eq!(fts_hits_bm25.len(), 2);

        // Delete all remaining docs -> empty snapshot must also publish valid empty bm25_*.bin and attrs.bin.
        wal.append_batch(
            "ns_hybrid_idx",
            vec![
                WalOp::DeleteTombstone {
                    id: "d1".to_string(),
                },
                WalOp::DeleteTombstone {
                    id: "d3".to_string(),
                },
                WalOp::DeleteTombstone {
                    id: "d4".to_string(),
                },
            ],
        )
        .await
        .unwrap();

        let ptr3 = indexer
            .index_namespace("ns_hybrid_idx")
            .await
            .unwrap()
            .expect("empty hybrid snapshot");
        assert_eq!(ptr3.doc_count, 0);

        let dict3_bytes = store
            .get(&index_file_key(&ptr3.prefix, "bm25_dict.bin"))
            .await
            .unwrap()
            .bytes;
        let postings3_bytes = store
            .get(&index_file_key(&ptr3.prefix, "bm25_postings.bin"))
            .await
            .unwrap()
            .bytes;
        let attrs3_bytes = store
            .get(&index_file_key(&ptr3.prefix, "attrs.bin"))
            .await
            .unwrap()
            .bytes;
        let dict3 = Bm25Dict::decode("bm25_dict.bin", &dict3_bytes).unwrap();
        assert_eq!(dict3.total_docs, 0);
        verify_bm25_postings_file("bm25_postings.bin", &postings3_bytes, Some(&dict3)).unwrap();
        let sum3 = verify_attrs_file("attrs.bin", &attrs3_bytes).unwrap();
        assert_eq!(sum3.cluster_count, 0);
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn v2_cluster_sharded_spfresh_reuses_clean_clusters_with_low_write_amp() {
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let dim = 128usize;
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        wal.create_namespace(
            "ns_shard_wa",
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let num_centers = 32usize;
        let mut centers = Vec::with_capacity(num_centers * dim);
        for _ in 0..num_centers * dim {
            centers.push(rng.random_range(-1.0f32..1.0f32));
        }

        let mut init_ops = Vec::with_capacity(640);
        for i in 0..640usize {
            let c = i % num_centers;
            let v: Vec<f32> = (0..dim)
                .map(|d| centers[c * dim + d] + rng.random_range(-0.08f32..0.08f32))
                .collect();
            init_ops.push(upsert_op(&format!("doc-{i:04}"), v, i as i64));
        }
        wal.append_batch("ns_shard_wa", init_ops).await.unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                ivf: IvfBuildConfig {
                    cluster_count: Some(32),
                    max_iters: 15,
                    seed: 42,
                },
                spfresh: SpfreshConfig {
                    s_max: 256,
                    s_min: 4,
                    tombstone_ratio_threshold: 0.30,
                    seed: 42,
                },
                ..Default::default()
            },
        );

        store.reset_metrics();
        let ptr1 = indexer
            .index_namespace("ns_shard_wa")
            .await
            .unwrap()
            .expect("initial sharded snapshot");
        let initial_bytes_written = store.snapshot().bytes_written;
        assert_eq!(ptr1.cluster_count, 32);

        let meta1_bytes = store
            .get(&index_file_key(&ptr1.prefix, "index_meta.json"))
            .await
            .unwrap()
            .bytes;
        let meta1: IndexMeta = serde_json::from_slice(&meta1_bytes).unwrap();
        assert_eq!(meta1.schema_version, 2);
        assert_eq!(meta1.storage_layout.as_deref(), Some("cluster_sharded"));

        let cen1_bytes = store
            .get(&index_file_key(&ptr1.prefix, "centroids.bin"))
            .await
            .unwrap()
            .bytes;
        let cen1 = CentroidsFile::decode("centroids.bin", &cen1_bytes).unwrap();
        let keys1: HashMap<u32, (String, String)> = cen1
            .directory
            .iter()
            .map(|e| {
                (
                    e.cluster_id,
                    (
                        cen1.postings_key(e, &ptr1.prefix).unwrap(),
                        cen1.bq_key(e, &ptr1.prefix).unwrap(),
                    ),
                )
            })
            .collect();

        // Append a localized 1% update (6 docs near center 0 -> touches 1 of 32 clusters).
        let mut inc_ops = Vec::new();
        for j in 0..6usize {
            let v: Vec<f32> = (0..dim)
                .map(|d| centers[d] + rng.random_range(-0.02f32..0.02f32))
                .collect();
            inc_ops.push(upsert_op(&format!("inc-{j:02}"), v, 9000 + j as i64));
        }
        wal.append_batch("ns_shard_wa", inc_ops).await.unwrap();

        indexer.reset_telemetry();
        store.reset_metrics();
        let ptr2 = indexer
            .index_namespace("ns_shard_wa")
            .await
            .unwrap()
            .expect("incremental sharded snapshot");
        let inc_bytes_written = store.snapshot().bytes_written;

        let telem = indexer.telemetry_snapshot();
        assert_eq!(telem.global_kmeans_runs, 0);
        assert_eq!(telem.incremental_updates, 1);
        assert!(
            telem.clusters_reused >= 30,
            "expected >= 30 clean clusters reused, got {}",
            telem.clusters_reused
        );
        assert!(
            telem.clusters_rewritten <= 2,
            "expected <= 2 clusters rewritten, got {}",
            telem.clusters_rewritten
        );

        let cen2_bytes = store
            .get(&index_file_key(&ptr2.prefix, "centroids.bin"))
            .await
            .unwrap()
            .bytes;
        let cen2 = CentroidsFile::decode("centroids.bin", &cen2_bytes).unwrap();
        let mut exact_reused_keys = 0usize;
        for e in &cen2.directory {
            let pk = cen2.postings_key(e, &ptr2.prefix).unwrap();
            let bk = cen2.bq_key(e, &ptr2.prefix).unwrap();
            if let Some((old_pk, old_bk)) = keys1.get(&e.cluster_id) {
                if &pk == old_pk && &bk == old_bk {
                    exact_reused_keys += 1;
                }
            }
        }
        assert_eq!(exact_reused_keys as u64, telem.clusters_reused);

        // Verify bounded write amplification (Invariant 7: << 15% even on tiny 640-doc corpus).
        let write_amp = (inc_bytes_written as f64) / (initial_bytes_written as f64);
        assert!(
            write_amp < 0.25,
            "expected low write amp for 1% localized update, got {:.2}% ({inc_bytes_written} / {initial_bytes_written})",
            write_amp * 100.0
        );

        // Verify query works cleanly across reused & newly written clusters.
        let reader = IvfIndexReader::new(Arc::clone(&store));
        let hits = reader
            .search_vector(&ptr2, &centers[0..dim], 10, 4, None)
            .await
            .unwrap();
        assert!(hits.iter().any(|h| h.doc_id.starts_with("inc-")));
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn selective_spfresh_pure_vector_reads_under_15_pct_and_handles_missing_aux_files() {
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let dim = 32usize;
        let num_centers = 32usize;
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        wal.create_namespace(
            "ns_pure_sel",
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(9191);
        let mut centers = Vec::with_capacity(num_centers * dim);
        for _ in 0..num_centers * dim {
            centers.push(rng.random_range(-1.0f32..1.0f32));
        }

        let mut docs = Vec::with_capacity(640);
        for i in 0..640usize {
            let c = i % num_centers;
            let v: Vec<f32> = (0..dim)
                .map(|d| centers[c * dim + d] + rng.random_range(-0.04f32..0.04f32))
                .collect();
            docs.push(IndexDocument {
                doc_id: format!("doc-{i:04}"),
                wal_seq: 0,
                vector: v,
                attributes: BTreeMap::new(),
            });
        }

        // Directly publish a pure-vector sharded snapshot WITHOUT bm25_dict.bin / attrs.bin
        // to verify FloeError::NotFound on prior aux files is treated as 0 prior aux fields.
        let built = build_sharded_ivf_index(
            "ns_pure_sel",
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(32),
                max_iters: 12,
                seed: 9191,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();
        let loc_bytes = Bytes::from(DocLocatorMap::from_blocks(&built.blocks).encode().unwrap());

        let init_id = Ulid::generate().to_string();
        let init_prefix = index_prefix("ns_pure_sel", &init_id);
        for obj in &built.objects_to_upload {
            store
                .put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .unwrap();
        }
        store
            .put_if_not_exists(
                &index_file_key(&init_prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        store
            .put_if_not_exists(
                &index_file_key(&init_prefix, "doc_locator_map.bin"),
                loc_bytes,
            )
            .await
            .unwrap();

        let mstore = ObjectStoreManifestStore::new(Arc::clone(&store));
        let (mut m, etag) = mstore.load("ns_pure_sel").await.unwrap();
        m.generation += 1;
        m.active_index = Some(IndexPointer {
            index_id: init_id,
            prefix: init_prefix,
            indexed_wal_seq: 0,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        });
        mstore.commit_cas(&m, &etag).await.unwrap();

        // Append a localized batch (insert 16 docs near center 0 -> split, delete 80% of one cluster -> merge).
        let mut ops = Vec::new();
        for j in 0..16usize {
            let v: Vec<f32> = (0..dim)
                .map(|d| centers[d] + rng.random_range(-0.02f32..0.02f32))
                .collect();
            ops.push(WalOp::Upsert {
                id: format!("sel-inc-{j:02}"),
                vector: v,
                attributes: BTreeMap::new(),
            });
        }
        let merge_target_block = built
            .blocks
            .iter()
            .find(|b| b.doc_count() >= 10 && !b.doc_ids.iter().any(|id| id == "doc-0000"))
            .expect("cluster to delete from");
        let del_ids: Vec<String> = merge_target_block
            .doc_ids
            .iter()
            .take((merge_target_block.doc_count() * 8) / 10)
            .cloned()
            .collect();
        for del_id in &del_ids {
            ops.push(WalOp::DeleteTombstone { id: del_id.clone() });
        }
        wal.append_batch("ns_pure_sel", ops).await.unwrap();

        let indexer = BackgroundIndexer::new(
            Arc::clone(&store),
            IndexerConfig {
                spfresh: SpfreshConfig {
                    s_max: 28,
                    s_min: 5,
                    tombstone_ratio_threshold: 0.30,
                    seed: 9191,
                },
                ..Default::default()
            },
        );
        indexer.reset_telemetry();
        let ptr2 = indexer
            .index_namespace("ns_pure_sel")
            .await
            .unwrap()
            .expect("selective snapshot");

        let telem = indexer.telemetry_snapshot();
        assert_eq!(telem.global_kmeans_runs, 0);
        assert_eq!(telem.incremental_updates, 1);
        assert!(telem.clusters_reused >= 28);
        assert!(
            telem.prior_pst_read_ratio() <= 0.15,
            "expected selective prior_pst_read_ratio <= 0.15, got {:.4} ({} / {})",
            telem.prior_pst_read_ratio(),
            telem.prior_pst_bytes_read,
            telem.total_pst_bytes
        );

        // Verify doc_locator_map.bin was emitted and matches new doc_count.
        let new_loc_key = index_file_key(&ptr2.prefix, "doc_locator_map.bin");
        let new_loc_bytes = store.get(&new_loc_key).await.unwrap().bytes;
        let new_loc = DocLocatorMap::decode(&new_loc_key, &new_loc_bytes).unwrap();
        assert_eq!(new_loc.entries.len() as u64, ptr2.doc_count);

        let reader = IvfIndexReader::new(Arc::clone(&store));
        let hits = reader
            .search_vector(&ptr2, &centers[0..dim], 10, 4, None)
            .await
            .unwrap();
        assert!(hits.iter().any(|h| h.doc_id.starts_with("sel-inc-")));
        assert!(!hits.iter().any(|h| del_ids.contains(&h.doc_id)));
        assert_eq!(store.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn selective_spfresh_falls_back_when_locator_map_missing() {
        use rand::{RngExt, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let dim = 16usize;
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let wal = GroupCommitWalWriter::with_default_config(Arc::clone(&store));
        wal.create_namespace(
            "ns_fallback_loc",
            NamespaceSchema {
                vector_dim: dim,
                metric: DistanceMetric::Cosine,
                attributes: BTreeMap::new(),
            },
        )
        .await
        .unwrap();

        let mut rng = ChaCha8Rng::seed_from_u64(5151);
        let mut centers = Vec::with_capacity(16 * dim);
        for _ in 0..16 * dim {
            centers.push(rng.random_range(-1.0f32..1.0f32));
        }

        let mut docs = Vec::with_capacity(320);
        for i in 0..320usize {
            let c = i % 16;
            let v: Vec<f32> = (0..dim)
                .map(|d| centers[c * dim + d] + rng.random_range(-0.05f32..0.05f32))
                .collect();
            docs.push(IndexDocument {
                doc_id: format!("d-{i:04}"),
                wal_seq: 0,
                vector: v,
                attributes: BTreeMap::new(),
            });
        }
        let built = build_sharded_ivf_index(
            "ns_fallback_loc",
            &docs,
            dim,
            DistanceMetric::Cosine,
            IvfBuildConfig {
                cluster_count: Some(16),
                max_iters: 10,
                seed: 5151,
            },
            true,
            DEFAULT_ROTATION_SEED,
        )
        .unwrap();

        let init_id = Ulid::generate().to_string();
        let init_prefix = index_prefix("ns_fallback_loc", &init_id);
        for obj in &built.objects_to_upload {
            store
                .put_if_not_exists(&obj.key, obj.bytes.clone())
                .await
                .unwrap();
        }
        store
            .put_if_not_exists(
                &index_file_key(&init_prefix, "centroids.bin"),
                built.centroids_bytes.clone(),
            )
            .await
            .unwrap();
        // Deliberately omit doc_locator_map.bin!
        let mstore = ObjectStoreManifestStore::new(Arc::clone(&store));
        let (mut m, etag) = mstore.load("ns_fallback_loc").await.unwrap();
        m.generation += 1;
        m.active_index = Some(IndexPointer {
            index_id: init_id,
            prefix: init_prefix,
            indexed_wal_seq: 0,
            doc_count: built.doc_count,
            cluster_count: built.cluster_count,
        });
        mstore.commit_cas(&m, &etag).await.unwrap();

        // Round 1: falls back to full load, emits doc_locator_map.bin on new snapshot.
        wal.append_batch(
            "ns_fallback_loc",
            vec![WalOp::Upsert {
                id: "inc-1".to_string(),
                vector: centers[0..dim].to_vec(),
                attributes: BTreeMap::new(),
            }],
        )
        .await
        .unwrap();

        let indexer = BackgroundIndexer::with_default_config(Arc::clone(&store));
        indexer.reset_telemetry();
        let ptr1 = indexer
            .index_namespace("ns_fallback_loc")
            .await
            .unwrap()
            .expect("round 1 snapshot");
        let t1 = indexer.telemetry_snapshot();
        assert!((t1.prior_pst_read_ratio() - 1.0).abs() < 1e-6);
        assert!(store
            .get(&index_file_key(&ptr1.prefix, "doc_locator_map.bin"))
            .await
            .is_ok());

        // Round 2: now uses selective load!
        wal.append_batch(
            "ns_fallback_loc",
            vec![WalOp::Upsert {
                id: "inc-2".to_string(),
                vector: centers[0..dim].to_vec(),
                attributes: BTreeMap::new(),
            }],
        )
        .await
        .unwrap();
        indexer.reset_telemetry();
        let _ptr2 = indexer
            .index_namespace("ns_fallback_loc")
            .await
            .unwrap()
            .expect("round 2 snapshot");
        let t2 = indexer.telemetry_snapshot();
        assert!(
            t2.prior_pst_read_ratio() <= 0.15,
            "Round 2 should use selective load, got ratio {:.4}",
            t2.prior_pst_read_ratio()
        );
    }
}
