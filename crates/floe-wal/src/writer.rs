use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{
    manifest_key, validate_namespace_id, wal_key, DistanceMetric, ETag, FloeError, Manifest,
    NamespaceSchema, ParentBranch, Result, WalFileMeta, WalOp, WalSegment, WalSeq,
};
use floe_storage::ObjectStore;
use parking_lot::Mutex;
use rand::RngExt;
use tokio::sync::oneshot;

use crate::manifest::{ManifestStore, ObjectStoreManifestStore};

#[async_trait]
pub trait WalWriter: Send + Sync + 'static {
    /// Group-commits upserts/deletes into an immutable WAL segment and advances manifest via CAS.
    async fn append_batch(&self, ns: &str, ops: Vec<WalOp>) -> Result<WalSeq>;

    /// O(1) Copy-on-Write branch creating dst_ns pointing to src_ns snapshot.
    async fn branch_namespace(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest>;
}

#[derive(Debug, Clone)]
pub struct GroupCommitWalConfig {
    pub coalesce_window: Duration,
    pub max_batch_ops: usize,
    pub max_cas_retries: usize,
    pub base_backoff: Duration,
    pub max_backoff: Duration,
    pub default_metric: DistanceMetric,
    pub enable_pipelining: bool,
}

impl Default for GroupCommitWalConfig {
    fn default() -> Self {
        Self {
            coalesce_window: Duration::from_millis(2),
            max_batch_ops: 4096,
            max_cas_retries: 128,
            base_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(100),
            default_metric: DistanceMetric::Cosine,
            enable_pipelining: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupCommitStatsSnapshot {
    pub group_commit_batches: u64,
    pub group_commit_callers: u64,
    pub group_commit_ops: u64,
    pub cas_retries: u64,
}

#[derive(Debug, Default)]
struct GroupCommitStats {
    group_commit_batches: AtomicU64,
    group_commit_callers: AtomicU64,
    group_commit_ops: AtomicU64,
    cas_retries: AtomicU64,
    pipelined_batches: AtomicU64,
}

struct PendingAppend {
    ops: Vec<WalOp>,
    tx: oneshot::Sender<Result<WalSeq>>,
}

#[derive(Default)]
struct BatcherState {
    pending: Vec<PendingAppend>,
    flushing: bool,
}

struct NamespaceBatcher {
    state: Mutex<BatcherState>,
}

impl NamespaceBatcher {
    fn new() -> Self {
        Self {
            state: Mutex::new(BatcherState::default()),
        }
    }
}

struct SharedState<S: ObjectStore> {
    store: Arc<S>,
    manifest_store: ObjectStoreManifestStore<S>,
    config: GroupCommitWalConfig,
    batchers: Mutex<HashMap<String, Arc<NamespaceBatcher>>>,
    registered_schemas: Mutex<HashMap<String, NamespaceSchema>>,
    stats: GroupCommitStats,
}

/// Group-commit WAL writer coordinating concurrent appends per namespace into single immutable
/// `<seq:016>.wal` objects via `put_if_not_exists`, committing `manifest.json` via CAS.
pub struct GroupCommitWalWriter<S: ObjectStore> {
    inner: Arc<SharedState<S>>,
}

impl<S: ObjectStore> Clone for GroupCommitWalWriter<S> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<S: ObjectStore> std::fmt::Debug for GroupCommitWalWriter<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupCommitWalWriter")
            .field("config", &self.inner.config)
            .finish()
    }
}

impl<S: ObjectStore> GroupCommitWalWriter<S> {
    pub fn new(store: Arc<S>, config: GroupCommitWalConfig) -> Self {
        let manifest_store = ObjectStoreManifestStore::new(Arc::clone(&store));
        Self {
            inner: Arc::new(SharedState {
                store,
                manifest_store,
                config,
                batchers: Mutex::new(HashMap::new()),
                registered_schemas: Mutex::new(HashMap::new()),
                stats: GroupCommitStats::default(),
            }),
        }
    }

    pub fn with_default_config(store: Arc<S>) -> Self {
        Self::new(store, GroupCommitWalConfig::default())
    }

    pub fn manifest_store(&self) -> &ObjectStoreManifestStore<S> {
        &self.inner.manifest_store
    }

    pub fn stats(&self) -> GroupCommitStatsSnapshot {
        GroupCommitStatsSnapshot {
            group_commit_batches: self
                .inner
                .stats
                .group_commit_batches
                .load(Ordering::Relaxed),
            group_commit_callers: self
                .inner
                .stats
                .group_commit_callers
                .load(Ordering::Relaxed),
            group_commit_ops: self.inner.stats.group_commit_ops.load(Ordering::Relaxed),
            cas_retries: self.inner.stats.cas_retries.load(Ordering::Relaxed),
        }
    }

    pub fn pipelined_batches(&self) -> u64 {
        self.inner.stats.pipelined_batches.load(Ordering::Relaxed)
    }

    /// Explicitly creates a namespace with the given schema via `create_if_absent`.
    pub async fn create_namespace(&self, ns: &str, schema: NamespaceSchema) -> Result<ETag> {
        validate_namespace_id(ns)?;
        let manifest = Manifest {
            schema_version: 1,
            namespace: ns.to_string(),
            generation: 1,
            latest_wal_seq: 0,
            indexed_wal_seq: 0,
            schema: schema.clone(),
            active_index: None,
            parent_branch: None,
            wal_files: Vec::new(),
            retained_indexes: Vec::new(),
            retained_wals: Vec::new(),
        };
        let etag = self
            .inner
            .manifest_store
            .create_if_absent(&manifest)
            .await
            .map_err(|e| match e {
                FloeError::PreconditionFailed { .. } => {
                    FloeError::NamespaceAlreadyExists(ns.to_string())
                }
                other => other,
            })?;
        self.inner
            .registered_schemas
            .lock()
            .insert(ns.to_string(), schema);
        Ok(etag)
    }

    /// Registers a default schema to be used if `manifest.json` is auto-initialized on first write.
    pub fn register_default_schema(&self, ns: &str, schema: NamespaceSchema) -> Result<()> {
        validate_namespace_id(ns)?;
        self.inner
            .registered_schemas
            .lock()
            .insert(ns.to_string(), schema);
        Ok(())
    }

    /// Deletes ONLY `namespaces/{ns}/manifest.json` so `src_ns` and sibling branches remain
    /// untouched until `gc_sweep`. Returns `FloeError::NotFound` if `ns` does not exist.
    pub async fn delete_branch(&self, ns: &str) -> Result<()> {
        validate_namespace_id(ns)?;
        self.inner.manifest_store.delete_manifest(ns).await?;
        self.inner.registered_schemas.lock().remove(ns);
        Ok(())
    }

    async fn run_flush_loop(
        inner: Arc<SharedState<S>>,
        ns: String,
        batcher: Arc<NamespaceBatcher>,
    ) {
        if !inner.config.coalesce_window.is_zero() {
            tokio::time::sleep(inner.config.coalesce_window).await;
        }

        // Loop-scoped manifest cache: strictly isolated to this single active `run_flush_loop`
        // invocation and dropped on exit so idle gaps never see stale manifests.
        let mut cached_manifest: Option<(Manifest, ETag)> = None;
        let mut min_next_seq: WalSeq = 1;
        let mut staged_batches: VecDeque<Vec<PendingAppend>> = VecDeque::new();
        let mut active_uploaded: Option<(UploadedWalBatch, usize)> = None;

        loop {
            let (batch_k, mut attempt) = if let Some(pair) = active_uploaded.take() {
                pair
            } else {
                let raw_items = if let Some(items) = staged_batches.pop_front() {
                    items
                } else {
                    // Lock order: `batchers` -> `batcher.state`
                    let mut map = inner.batchers.lock();
                    let mut state = batcher.state.lock();
                    if state.pending.is_empty() {
                        state.flushing = false;
                        map.remove(&ns);
                        return;
                    }
                    drain_from_state(&mut state, inner.config.max_batch_ops)
                };

                match Self::prepare_and_upload_batch(
                    &inner,
                    &ns,
                    raw_items,
                    &mut cached_manifest,
                    &mut min_next_seq,
                    0,
                )
                .await
                {
                    Some(pair) => pair,
                    None => continue,
                }
            };

            let (manifest, etag) = match cached_manifest.as_ref() {
                Some(pair) => (pair.0.clone(), pair.1.clone()),
                None => {
                    let err = FloeError::Storage(
                        "missing loop-local manifest for uploaded WAL batch".to_string(),
                    );
                    resolve_err_all(batch_k.items, &err);
                    continue;
                }
            };

            let mut next_manifest_k = manifest.clone();
            next_manifest_k.generation = manifest.generation.saturating_add(1);
            next_manifest_k.latest_wal_seq = batch_k.seq;
            next_manifest_k.wal_files.push(WalFileMeta {
                seq: batch_k.seq,
                key: batch_k.seg_key.clone(),
                byte_len: batch_k.byte_len,
                op_count: batch_k.op_count,
                created_at_ms: batch_k.created_at_ms,
            });

            let spec_next = if inner.config.enable_pipelining {
                Self::prepare_speculative_next(
                    &inner,
                    &ns,
                    &batcher,
                    &mut staged_batches,
                    next_manifest_k.schema.vector_dim,
                    batch_k.seq.saturating_add(1).max(min_next_seq),
                )
            } else {
                None
            };

            match spec_next {
                Some(SpeculativePrep::Ready {
                    batch: spec_batch,
                    wal_bytes: spec_wal_bytes,
                }) => {
                    let (cas_res, spec_put_res) = tokio::join!(
                        inner.manifest_store.commit_cas(&next_manifest_k, &etag),
                        inner
                            .store
                            .put_if_not_exists(&spec_batch.seg_key, spec_wal_bytes),
                    );

                    match cas_res {
                        Ok(new_etag) => {
                            Self::record_committed_batch(&inner, &batch_k);
                            resolve_ok_all(batch_k.items, batch_k.seq);
                            cached_manifest = Some((next_manifest_k, new_etag));

                            match spec_put_res {
                                Ok(_) => {
                                    inner
                                        .stats
                                        .pipelined_batches
                                        .fetch_add(1, Ordering::Relaxed);
                                    active_uploaded = Some((spec_batch, 0));
                                }
                                Err(FloeError::PreconditionFailed { .. }) => {
                                    min_next_seq =
                                        min_next_seq.max(spec_batch.seq.saturating_add(1));
                                    inner.stats.cas_retries.fetch_add(1, Ordering::Relaxed);
                                    staged_batches.push_front(spec_batch.items);
                                }
                                Err(e) => {
                                    resolve_err_all(spec_batch.items, &e);
                                }
                            }
                        }
                        Err(FloeError::PreconditionFailed { .. }) => {
                            // Theorem 1 / Eq. 2: Never overwrite/reuse `batch_k.seq` or `spec_batch.seq`.
                            // Leave any speculatively written WAL as an unreferenced orphan for GC.
                            min_next_seq = min_next_seq.max(spec_batch.seq.saturating_add(1));
                            inner.stats.cas_retries.fetch_add(1, Ordering::Relaxed);
                            staged_batches.push_front(spec_batch.items);

                            if attempt < inner.config.max_cas_retries {
                                attempt += 1;
                                backoff_sleep(&inner.config, attempt - 1).await;
                                match inner.manifest_store.load(&ns).await {
                                    Ok(pair) => {
                                        cached_manifest = Some(pair);
                                        if let Some(re_uploaded) = Self::prepare_and_upload_batch(
                                            &inner,
                                            &ns,
                                            batch_k.items,
                                            &mut cached_manifest,
                                            &mut min_next_seq,
                                            attempt,
                                        )
                                        .await
                                        {
                                            active_uploaded = Some(re_uploaded);
                                        }
                                    }
                                    Err(e) => {
                                        cached_manifest = None;
                                        resolve_err_all(batch_k.items, &e);
                                    }
                                }
                            } else {
                                let err = FloeError::PreconditionFailed {
                                    key: manifest_key(&ns),
                                    expected: Some(etag),
                                };
                                cached_manifest = None;
                                resolve_err_all(batch_k.items, &err);
                            }
                        }
                        Err(e) => {
                            cached_manifest = None;
                            staged_batches.push_front(spec_batch.items);
                            resolve_err_all(batch_k.items, &e);
                        }
                    }
                }
                None => {
                    Self::commit_single_batch(
                        &inner,
                        &ns,
                        batch_k,
                        attempt,
                        next_manifest_k,
                        etag,
                        &mut cached_manifest,
                        &mut min_next_seq,
                        &mut active_uploaded,
                    )
                    .await;
                }
            }
        }
    }

    async fn prepare_and_upload_batch(
        inner: &Arc<SharedState<S>>,
        ns: &str,
        mut items: Vec<PendingAppend>,
        cached_manifest: &mut Option<(Manifest, ETag)>,
        min_next_seq: &mut WalSeq,
        initial_attempt: usize,
    ) -> Option<(UploadedWalBatch, usize)> {
        let mut attempt = initial_attempt;
        loop {
            if cached_manifest.is_none() {
                match Self::load_or_init_manifest(inner, ns, &items).await {
                    Ok(Some(pair)) => *cached_manifest = Some(pair),
                    Ok(None) => {
                        resolve_ok_all(items, 0);
                        return None;
                    }
                    Err(e) => {
                        resolve_err_all(items, &e);
                        return None;
                    }
                }
            }

            let (manifest, etag) = match cached_manifest.as_ref() {
                Some(pair) => pair,
                None => return None,
            };

            let expected_dim = manifest.schema.vector_dim;
            let mut valid_items = Vec::with_capacity(items.len());
            for item in items {
                if let Some(bad_dim) = find_dim_mismatch(&item.ops, expected_dim) {
                    let _ = item.tx.send(Err(FloeError::SchemaMismatch {
                        namespace: ns.to_string(),
                        reason: format!("expected vector_dim {expected_dim}, got {bad_dim}"),
                    }));
                } else {
                    valid_items.push(item);
                }
            }
            items = valid_items;
            if items.is_empty() {
                return None;
            }

            let combined_ops: Vec<WalOp> =
                items.iter().flat_map(|it| it.ops.iter().cloned()).collect();
            let op_count = combined_ops.len() as u32;
            let candidate_seq = manifest.latest_wal_seq.saturating_add(1).max(*min_next_seq);
            let created_at_ms = now_ms();
            let seg_key = wal_key(ns, candidate_seq);
            let segment = WalSegment {
                seq: candidate_seq,
                created_at_ms,
                ops: combined_ops,
            };

            let wal_bytes = match segment.encode_bytes() {
                Ok(b) => b,
                Err(e) => {
                    resolve_err_all(items, &e);
                    return None;
                }
            };
            let byte_len = wal_bytes.len() as u64;

            // Write immutable WAL segment strictly via `put_if_not_exists` (NEVER `put`).
            match inner.store.put_if_not_exists(&seg_key, wal_bytes).await {
                Ok(_) => {
                    return Some((
                        UploadedWalBatch {
                            items,
                            seq: candidate_seq,
                            seg_key,
                            byte_len,
                            op_count,
                            created_at_ms,
                        },
                        attempt,
                    ));
                }
                Err(FloeError::PreconditionFailed { .. }) => {
                    *min_next_seq = (*min_next_seq).max(candidate_seq.saturating_add(1));
                    inner.stats.cas_retries.fetch_add(1, Ordering::Relaxed);
                    if attempt >= inner.config.max_cas_retries {
                        let err = FloeError::PreconditionFailed {
                            key: manifest_key(ns),
                            expected: Some(etag.clone()),
                        };
                        *cached_manifest = None;
                        resolve_err_all(items, &err);
                        return None;
                    }
                    attempt += 1;
                    backoff_sleep(&inner.config, attempt - 1).await;
                    match inner.manifest_store.load(ns).await {
                        Ok(pair) => *cached_manifest = Some(pair),
                        Err(e) => {
                            *cached_manifest = None;
                            resolve_err_all(items, &e);
                            return None;
                        }
                    }
                }
                Err(e) => {
                    *cached_manifest = None;
                    resolve_err_all(items, &e);
                    return None;
                }
            }
        }
    }

    fn prepare_speculative_next(
        inner: &Arc<SharedState<S>>,
        ns: &str,
        batcher: &Arc<NamespaceBatcher>,
        staged_batches: &mut VecDeque<Vec<PendingAppend>>,
        expected_dim: usize,
        candidate_seq: WalSeq,
    ) -> Option<SpeculativePrep> {
        loop {
            let candidate_items = if let Some(staged) = staged_batches.pop_front() {
                staged
            } else {
                let mut state = batcher.state.lock();
                if state.pending.is_empty() {
                    return None;
                }
                drain_from_state(&mut state, inner.config.max_batch_ops)
            };

            let mut valid_items = Vec::with_capacity(candidate_items.len());
            for item in candidate_items {
                if let Some(bad_dim) = find_dim_mismatch(&item.ops, expected_dim) {
                    let _ = item.tx.send(Err(FloeError::SchemaMismatch {
                        namespace: ns.to_string(),
                        reason: format!("expected vector_dim {expected_dim}, got {bad_dim}"),
                    }));
                } else {
                    valid_items.push(item);
                }
            }
            if valid_items.is_empty() {
                continue;
            }

            let combined_ops: Vec<WalOp> = valid_items
                .iter()
                .flat_map(|it| it.ops.iter().cloned())
                .collect();
            let op_count = combined_ops.len() as u32;
            let created_at_ms = now_ms();
            let seg_key = wal_key(ns, candidate_seq);
            let segment = WalSegment {
                seq: candidate_seq,
                created_at_ms,
                ops: combined_ops,
            };

            match segment.encode_bytes() {
                Ok(wal_bytes) => {
                    let byte_len = wal_bytes.len() as u64;
                    return Some(SpeculativePrep::Ready {
                        batch: UploadedWalBatch {
                            items: valid_items,
                            seq: candidate_seq,
                            seg_key,
                            byte_len,
                            op_count,
                            created_at_ms,
                        },
                        wal_bytes,
                    });
                }
                Err(e) => {
                    resolve_err_all(valid_items, &e);
                    continue;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn commit_single_batch(
        inner: &Arc<SharedState<S>>,
        ns: &str,
        batch_k: UploadedWalBatch,
        mut attempt: usize,
        next_manifest_k: Manifest,
        etag: String,
        cached_manifest: &mut Option<(Manifest, ETag)>,
        min_next_seq: &mut WalSeq,
        active_uploaded: &mut Option<(UploadedWalBatch, usize)>,
    ) {
        match inner
            .manifest_store
            .commit_cas(&next_manifest_k, &etag)
            .await
        {
            Ok(new_etag) => {
                Self::record_committed_batch(inner, &batch_k);
                resolve_ok_all(batch_k.items, batch_k.seq);
                *cached_manifest = Some((next_manifest_k, new_etag));
            }
            Err(FloeError::PreconditionFailed { .. }) => {
                // Never overwrite or reuse `batch_k.seq`.
                *min_next_seq = (*min_next_seq).max(batch_k.seq.saturating_add(1));
                inner.stats.cas_retries.fetch_add(1, Ordering::Relaxed);
                if attempt < inner.config.max_cas_retries {
                    attempt += 1;
                    backoff_sleep(&inner.config, attempt - 1).await;
                    match inner.manifest_store.load(ns).await {
                        Ok(pair) => {
                            *cached_manifest = Some(pair);
                            if let Some(re_uploaded) = Self::prepare_and_upload_batch(
                                inner,
                                ns,
                                batch_k.items,
                                cached_manifest,
                                min_next_seq,
                                attempt,
                            )
                            .await
                            {
                                *active_uploaded = Some(re_uploaded);
                            }
                        }
                        Err(e) => {
                            *cached_manifest = None;
                            resolve_err_all(batch_k.items, &e);
                        }
                    }
                } else {
                    let err = FloeError::PreconditionFailed {
                        key: manifest_key(ns),
                        expected: Some(etag),
                    };
                    *cached_manifest = None;
                    resolve_err_all(batch_k.items, &err);
                }
            }
            Err(e) => {
                *cached_manifest = None;
                resolve_err_all(batch_k.items, &e);
            }
        }
    }

    fn record_committed_batch(inner: &Arc<SharedState<S>>, batch: &UploadedWalBatch) {
        inner
            .stats
            .group_commit_batches
            .fetch_add(1, Ordering::Relaxed);
        inner
            .stats
            .group_commit_callers
            .fetch_add(batch.items.len() as u64, Ordering::Relaxed);
        inner
            .stats
            .group_commit_ops
            .fetch_add(batch.op_count as u64, Ordering::Relaxed);
    }

    async fn load_or_init_manifest(
        inner: &Arc<SharedState<S>>,
        ns: &str,
        items: &[PendingAppend],
    ) -> Result<Option<(Manifest, ETag)>> {
        match inner.manifest_store.load(ns).await {
            Ok(pair) => Ok(Some(pair)),
            Err(FloeError::NotFound { .. }) => {
                let registered = inner.registered_schemas.lock().get(ns).cloned();
                let schema = match registered {
                    Some(s) => s,
                    None => {
                        let inferred_dim =
                            items
                                .iter()
                                .flat_map(|it| it.ops.iter())
                                .find_map(|op| match op {
                                    WalOp::Upsert { vector, .. } => Some(vector.len()),
                                    WalOp::DeleteTombstone { .. } => None,
                                });
                        match inferred_dim {
                            Some(vector_dim) => NamespaceSchema {
                                vector_dim,
                                metric: inner.config.default_metric,
                                attributes: BTreeMap::new(),
                            },
                            None => return Ok(None),
                        }
                    }
                };

                let manifest = Manifest {
                    schema_version: 1,
                    namespace: ns.to_string(),
                    generation: 1,
                    latest_wal_seq: 0,
                    indexed_wal_seq: 0,
                    schema,
                    active_index: None,
                    parent_branch: None,
                    wal_files: Vec::new(),
                    retained_indexes: Vec::new(),
                    retained_wals: Vec::new(),
                };

                match inner.manifest_store.create_if_absent(&manifest).await {
                    Ok(etag) => Ok(Some((manifest, etag))),
                    Err(FloeError::PreconditionFailed { .. }) => {
                        let pair = inner.manifest_store.load(ns).await?;
                        Ok(Some(pair))
                    }
                    Err(e) => Err(e),
                }
            }
            Err(e) => Err(e),
        }
    }
}

#[async_trait]
impl<S: ObjectStore> WalWriter for GroupCommitWalWriter<S> {
    async fn append_batch(&self, ns: &str, ops: Vec<WalOp>) -> Result<WalSeq> {
        validate_namespace_id(ns)?;

        if ops.is_empty() {
            return match self.inner.manifest_store.load(ns).await {
                Ok((m, _)) => Ok(m.latest_wal_seq),
                Err(FloeError::NotFound { .. }) => Ok(0),
                Err(e) => Err(e),
            };
        }

        // Validate self-consistency of vector dimensions within this batch before enqueueing.
        let mut expected_dim: Option<usize> = None;
        for op in &ops {
            if let WalOp::Upsert { vector, .. } = op {
                match expected_dim {
                    None => expected_dim = Some(vector.len()),
                    Some(d) if d != vector.len() => {
                        return Err(FloeError::SchemaMismatch {
                            namespace: ns.to_string(),
                            reason: format!(
                                "inconsistent vector dimensions within batch: {d} vs {}",
                                vector.len()
                            ),
                        });
                    }
                    Some(_) => {}
                }
            }
        }

        let (tx, rx) = oneshot::channel();
        {
            let mut map = self.inner.batchers.lock();
            let batcher = map
                .entry(ns.to_string())
                .or_insert_with(|| Arc::new(NamespaceBatcher::new()))
                .clone();
            let mut state = batcher.state.lock();
            state.pending.push(PendingAppend { ops, tx });
            if !state.flushing {
                state.flushing = true;
                let inner = Arc::clone(&self.inner);
                let ns_owned = ns.to_string();
                let batcher_clone = Arc::clone(&batcher);
                tokio::spawn(async move {
                    Self::run_flush_loop(inner, ns_owned, batcher_clone).await;
                });
            }
        }

        rx.await.map_err(|_| {
            FloeError::Storage("WAL group-commit flusher dropped response channel".to_string())
        })?
    }

    async fn branch_namespace(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest> {
        validate_namespace_id(src_ns)?;
        validate_namespace_id(dst_ns)?;
        if src_ns == dst_ns {
            return Err(FloeError::InvalidQuery(
                "source and destination namespace for branch cannot be equal".to_string(),
            ));
        }

        let (src_manifest, _) = self.inner.manifest_store.load(src_ns).await?;
        let dst_manifest = Manifest {
            schema_version: 1,
            namespace: dst_ns.to_string(),
            generation: 1,
            latest_wal_seq: src_manifest.latest_wal_seq,
            indexed_wal_seq: src_manifest.indexed_wal_seq,
            schema: src_manifest.schema.clone(),
            active_index: src_manifest.active_index.clone(),
            parent_branch: Some(ParentBranch {
                source_namespace: src_ns.to_string(),
                branched_at_wal_seq: src_manifest.latest_wal_seq,
                branched_at_ms: now_ms(),
            }),
            wal_files: src_manifest.wal_files.clone(),
            retained_indexes: Vec::new(),
            retained_wals: Vec::new(),
        };

        self.inner
            .manifest_store
            .create_if_absent(&dst_manifest)
            .await
            .map_err(|e| match e {
                FloeError::PreconditionFailed { .. } => {
                    FloeError::NamespaceAlreadyExists(dst_ns.to_string())
                }
                other => other,
            })?;

        Ok(dst_manifest)
    }
}

struct UploadedWalBatch {
    items: Vec<PendingAppend>,
    seq: WalSeq,
    seg_key: String,
    byte_len: u64,
    op_count: u32,
    created_at_ms: u64,
}

enum SpeculativePrep {
    Ready {
        batch: UploadedWalBatch,
        wal_bytes: Bytes,
    },
}

fn drain_from_state(state: &mut BatcherState, max_batch_ops: usize) -> Vec<PendingAppend> {
    let mut total_ops = 0usize;
    let mut split_idx = 0usize;
    for item in &state.pending {
        let next = total_ops.saturating_add(item.ops.len());
        if split_idx > 0 && next > max_batch_ops {
            break;
        }
        total_ops = next;
        split_idx += 1;
        if total_ops >= max_batch_ops {
            break;
        }
    }
    state.pending.drain(..split_idx).collect()
}

fn resolve_ok_all(items: Vec<PendingAppend>, seq: WalSeq) {
    for item in items {
        let _ = item.tx.send(Ok(seq));
    }
}

fn resolve_err_all(items: Vec<PendingAppend>, err: &FloeError) {
    for item in items {
        let _ = item.tx.send(Err(clone_error(err)));
    }
}

fn find_dim_mismatch(ops: &[WalOp], expected_dim: usize) -> Option<usize> {
    for op in ops {
        if let WalOp::Upsert { vector, .. } = op {
            if vector.len() != expected_dim {
                return Some(vector.len());
            }
        }
    }
    None
}

async fn backoff_sleep(config: &GroupCommitWalConfig, attempt: usize) {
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

fn clone_error(err: &FloeError) -> FloeError {
    match err {
        FloeError::NotFound { key } => FloeError::NotFound { key: key.clone() },
        FloeError::PreconditionFailed { key, expected } => FloeError::PreconditionFailed {
            key: key.clone(),
            expected: expected.clone(),
        },
        FloeError::CorruptData { key, reason } => FloeError::CorruptData {
            key: key.clone(),
            reason: reason.clone(),
        },
        FloeError::SchemaMismatch { namespace, reason } => FloeError::SchemaMismatch {
            namespace: namespace.clone(),
            reason: reason.clone(),
        },
        FloeError::InvalidQuery(s) => FloeError::InvalidQuery(s.clone()),
        FloeError::NamespaceAlreadyExists(s) => FloeError::NamespaceAlreadyExists(s.clone()),
        FloeError::Storage(s) => FloeError::Storage(s.clone()),
        FloeError::Io(e) => FloeError::Io(std::io::Error::new(e.kind(), e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use async_trait::async_trait;
    use bytes::Bytes;
    use floe_core::{
        manifest_key, wal_key, AttrValue, DistanceMetric, FloeError, NamespaceSchema, Result, WalOp,
    };
    use floe_storage::{
        GetResult, InMemoryObjectStore, InstrumentedObjectStore, LatencyProfile, ObjectStore,
        PutResult,
    };

    use super::*;
    use crate::reader::WalReader;

    fn upsert(id: &str, v: Vec<f32>) -> WalOp {
        let mut attributes = BTreeMap::new();
        attributes.insert("k".to_string(), AttrValue::String(id.to_string()));
        WalOp::Upsert {
            id: id.to_string(),
            vector: v,
            attributes,
        }
    }

    #[tokio::test]
    async fn pipelined_wal_overlaps_writes_and_reduces_manifest_gets() {
        let store = Arc::new(InstrumentedObjectStore::with_latency(
            InMemoryObjectStore::new(),
            LatencyProfile::new(Duration::from_millis(5), Duration::ZERO),
        ));
        let writer = GroupCommitWalWriter::new(
            Arc::clone(&store),
            GroupCommitWalConfig {
                coalesce_window: Duration::from_millis(5),
                max_batch_ops: 2,
                enable_pipelining: true,
                ..Default::default()
            },
        );
        writer
            .create_namespace(
                "ns_pipe",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        store.reset_metrics();
        let mut handles = Vec::new();
        for w in 0..8usize {
            let writer_c = writer.clone();
            handles.push(tokio::spawn(async move {
                let mut seqs = Vec::new();
                for step in 0..4usize {
                    let id = format!("w{w}-s{step}");
                    let seq = writer_c
                        .append_batch("ns_pipe", vec![upsert(&id, vec![w as f32, step as f32])])
                        .await
                        .unwrap();
                    seqs.push((id, seq));
                }
                seqs
            }));
        }

        let mut committed = HashMap::new();
        for h in handles {
            for (id, seq) in h.await.unwrap() {
                committed.insert(id, seq);
            }
        }
        assert_eq!(committed.len(), 32);

        let stats = writer.stats();
        assert!(writer.pipelined_batches() > 0, "expected pipelined batches");
        assert_eq!(stats.group_commit_ops, 32);
        assert_eq!(stats.cas_retries, 0);

        let snap = store.snapshot();
        assert!(
            snap.get_count < stats.group_commit_batches,
            "loop-scoped manifest cache should avoid 1 manifest GET per batch (gets={}, batches={})",
            snap.get_count,
            stats.group_commit_batches
        );
        assert_eq!(store.immutability_violations(), 0);

        let (manifest, _) = writer.manifest_store().load("ns_pipe").await.unwrap();
        let reader = WalReader::new(Arc::clone(&store));
        let segs = reader.read_unindexed_wals(&manifest).await.unwrap();
        let total_ops: usize = segs.iter().map(|s| s.ops.len()).sum();
        assert_eq!(total_ops, 32);
    }

    #[tokio::test]
    async fn pipelined_wal_cas_conflict_theorem1_preserves_next_batch_and_never_reuses_seq() {
        struct ConflictHookStore {
            inner: Arc<InstrumentedObjectStore<InMemoryObjectStore>>,
            ns: String,
            injected: AtomicBool,
        }

        #[async_trait]
        impl ObjectStore for ConflictHookStore {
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
                    // External writer commits seq=10 right before Batch k's CAS lands while
                    // Batch k+1's speculative WAL (seq=2) is concurrently written!
                    let mstore = ObjectStoreManifestStore::new(Arc::clone(&self.inner));
                    let (mut ext_m, ext_etag) = mstore.load(&self.ns).await.unwrap();
                    let ext_seg = WalSegment {
                        seq: 10,
                        created_at_ms: 1000,
                        ops: vec![upsert("ext-0", vec![9.0, 9.0])],
                    };
                    let ext_bytes = ext_seg.encode_bytes().unwrap();
                    let ext_key = wal_key(&self.ns, 10);
                    self.inner
                        .put_if_not_exists(&ext_key, ext_bytes.clone())
                        .await
                        .unwrap();
                    ext_m.generation += 1;
                    ext_m.latest_wal_seq = 10;
                    ext_m.wal_files.push(WalFileMeta {
                        seq: 10,
                        key: ext_key,
                        byte_len: ext_bytes.len() as u64,
                        op_count: 1,
                        created_at_ms: 1000,
                    });
                    mstore.commit_cas(&ext_m, &ext_etag).await.unwrap();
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

        let base = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let hooked = Arc::new(ConflictHookStore {
            inner: Arc::clone(&base),
            ns: "ns_thm1".to_string(),
            injected: AtomicBool::new(false),
        });
        let writer = GroupCommitWalWriter::new(
            Arc::clone(&hooked),
            GroupCommitWalConfig {
                coalesce_window: Duration::from_millis(10),
                max_batch_ops: 1,
                enable_pipelining: true,
                ..Default::default()
            },
        );
        writer
            .create_namespace(
                "ns_thm1",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::L2,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        let (r1, r2) = tokio::join!(
            writer.append_batch("ns_thm1", vec![upsert("k", vec![1.0, 0.0])]),
            writer.append_batch("ns_thm1", vec![upsert("k_next", vec![0.0, 1.0])]),
        );
        let s1 = r1.unwrap();
        let s2 = r2.unwrap();
        assert!(
            s1 > 2,
            "Batch k must advance past speculative seq=2, got {s1}"
        );
        assert!(s2 > s1, "Batch k+1 must advance past Batch k, got {s2}");
        assert_eq!(base.immutability_violations(), 0);

        let (manifest, _) = writer.manifest_store().load("ns_thm1").await.unwrap();
        assert_eq!(manifest.wal_files.len(), 3);
        // Orphaned speculative wal/2.wal must NOT appear in manifest.
        assert!(!manifest.wal_files.iter().any(|w| w.seq == 2));
        // But the orphan object exists on storage for GC to reclaim later.
        assert!(base.get(&wal_key("ns_thm1", 2)).await.is_ok());

        let reader = WalReader::new(Arc::clone(&base));
        let segs = reader.read_unindexed_wals(&manifest).await.unwrap();
        let ids: Vec<_> = segs
            .into_iter()
            .flat_map(|s| s.ops)
            .filter_map(|op| match op {
                WalOp::Upsert { id, .. } => Some(id),
                WalOp::DeleteTombstone { .. } => None,
            })
            .collect();
        assert!(ids.contains(&"ext-0".to_string()));
        assert!(ids.contains(&"k".to_string()));
        assert!(ids.contains(&"k_next".to_string()));
    }

    #[tokio::test]
    async fn pipelined_wal_pre_upload_dim_check_and_exhaustion_preserves_batch_k_plus_1() {
        struct FailFirstCasStore {
            inner: Arc<InstrumentedObjectStore<InMemoryObjectStore>>,
            ns: String,
            cas_calls: AtomicUsize,
        }

        #[async_trait]
        impl ObjectStore for FailFirstCasStore {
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
                if key == manifest_key(&self.ns)
                    && self.cas_calls.fetch_add(1, Ordering::SeqCst) == 0
                {
                    return Err(FloeError::PreconditionFailed {
                        key: key.to_string(),
                        expected: Some(expected_etag.to_string()),
                    });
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

        let base = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let hooked = Arc::new(FailFirstCasStore {
            inner: Arc::clone(&base),
            ns: "ns_exhaust".to_string(),
            cas_calls: AtomicUsize::new(0),
        });
        let writer = GroupCommitWalWriter::new(
            Arc::clone(&hooked),
            GroupCommitWalConfig {
                coalesce_window: Duration::from_millis(10),
                max_batch_ops: 1,
                max_cas_retries: 0,
                enable_pipelining: true,
                ..Default::default()
            },
        );
        writer
            .create_namespace(
                "ns_exhaust",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        // Batch 1 (k): fails CAS with max_cas_retries = 0.
        // Batch 2 (bad): wrong dim (3 != 2), rejected BEFORE speculative put_if_not_exists!
        // Batch 3 (good): MUST NOT be dropped when Batch 1 exhausts retries!
        let (r1, r2, r3) = tokio::join!(
            writer.append_batch("ns_exhaust", vec![upsert("b1", vec![1.0, 0.0])]),
            writer.append_batch("ns_exhaust", vec![upsert("bad", vec![1.0, 2.0, 3.0])]),
            writer.append_batch("ns_exhaust", vec![upsert("b3", vec![0.0, 1.0])]),
        );

        assert!(matches!(r1, Err(FloeError::PreconditionFailed { .. })));
        assert!(matches!(r2, Err(FloeError::SchemaMismatch { .. })));
        let seq3 = r3.expect("Batch k+1 must NOT be dropped on Batch k exhaustion");
        assert!(seq3 >= 2);
        assert_eq!(base.immutability_violations(), 0);
    }

    #[tokio::test]
    async fn pipelined_wal_manifest_cache_drops_on_idle_exit() {
        let store = Arc::new(InstrumentedObjectStore::new(InMemoryObjectStore::new()));
        let writer1 = GroupCommitWalWriter::new(
            Arc::clone(&store),
            GroupCommitWalConfig {
                coalesce_window: Duration::ZERO,
                enable_pipelining: true,
                ..Default::default()
            },
        );
        let writer2 = GroupCommitWalWriter::new(
            Arc::clone(&store),
            GroupCommitWalConfig {
                coalesce_window: Duration::ZERO,
                enable_pipelining: true,
                ..Default::default()
            },
        );
        writer1
            .create_namespace(
                "ns_idle",
                NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
            )
            .await
            .unwrap();

        assert_eq!(
            writer1
                .append_batch("ns_idle", vec![upsert("a", vec![1.0, 0.0])])
                .await
                .unwrap(),
            1
        );
        // Yield so writer1's flush loop exits and drops its loop-local cached manifest.
        tokio::time::sleep(Duration::from_millis(5)).await;

        // External writer advances manifest while writer1 is idle.
        assert_eq!(
            writer2
                .append_batch("ns_idle", vec![upsert("b", vec![0.0, 1.0])])
                .await
                .unwrap(),
            2
        );

        // Next write on writer1 must load fresh manifest on loop entry with 0 CAS retries!
        assert_eq!(
            writer1
                .append_batch("ns_idle", vec![upsert("c", vec![1.0, 1.0])])
                .await
                .unwrap(),
            3
        );
        assert_eq!(writer1.stats().cas_retries, 0);
    }
}
