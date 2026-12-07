use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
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

        loop {
            let drained = {
                // Lock order: `batchers` -> `batcher.state`
                let mut map = inner.batchers.lock();
                let mut state = batcher.state.lock();
                if state.pending.is_empty() {
                    state.flushing = false;
                    map.remove(&ns);
                    return;
                }
                let mut total_ops = 0usize;
                let mut split_idx = 0usize;
                for item in &state.pending {
                    let next = total_ops.saturating_add(item.ops.len());
                    if split_idx > 0 && next > inner.config.max_batch_ops {
                        break;
                    }
                    total_ops = next;
                    split_idx += 1;
                    if total_ops >= inner.config.max_batch_ops {
                        break;
                    }
                }
                let items: Vec<PendingAppend> = state.pending.drain(..split_idx).collect();
                drop(state);
                drop(map);
                items
            };

            Self::flush_group(&inner, &ns, drained).await;
        }
    }

    async fn flush_group(inner: &Arc<SharedState<S>>, ns: &str, mut items: Vec<PendingAppend>) {
        let mut min_next_seq: WalSeq = 1;

        let (mut manifest, mut etag) = match Self::load_or_init_manifest(inner, ns, &items).await {
            Ok(Some(pair)) => pair,
            Ok(None) => {
                // Only deletes on an uninitialized namespace with no schema; return Ok(0).
                for item in items {
                    let _ = item.tx.send(Ok(0));
                }
                return;
            }
            Err(e) => {
                for item in items {
                    let _ = item.tx.send(Err(clone_error(&e)));
                }
                return;
            }
        };

        for attempt in 0..=inner.config.max_cas_retries {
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
                return;
            }

            let combined_ops: Vec<WalOp> =
                items.iter().flat_map(|it| it.ops.iter().cloned()).collect();
            let op_count = combined_ops.len() as u32;
            let candidate_seq = manifest.latest_wal_seq.saturating_add(1).max(min_next_seq);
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
                    for item in items {
                        let _ = item.tx.send(Err(clone_error(&e)));
                    }
                    return;
                }
            };
            let byte_len = wal_bytes.len() as u64;

            // Step 1: Write immutable WAL segment strictly via `put_if_not_exists` (NEVER `put`).
            match inner.store.put_if_not_exists(&seg_key, wal_bytes).await {
                Ok(_) => {}
                Err(FloeError::PreconditionFailed { .. }) => {
                    min_next_seq = candidate_seq.saturating_add(1);
                    inner.stats.cas_retries.fetch_add(1, Ordering::Relaxed);
                    if attempt == inner.config.max_cas_retries {
                        break;
                    }
                    backoff_sleep(&inner.config, attempt).await;
                    match inner.manifest_store.load(ns).await {
                        Ok(pair) => {
                            manifest = pair.0;
                            etag = pair.1;
                        }
                        Err(e) => {
                            for item in items {
                                let _ = item.tx.send(Err(clone_error(&e)));
                            }
                            return;
                        }
                    }
                    continue;
                }
                Err(e) => {
                    for item in items {
                        let _ = item.tx.send(Err(clone_error(&e)));
                    }
                    return;
                }
            }

            // Step 2: Atomically advance `manifest.json` via CAS (`put_if_match`).
            let mut next_manifest = manifest.clone();
            next_manifest.generation = manifest.generation.saturating_add(1);
            next_manifest.latest_wal_seq = candidate_seq;
            next_manifest.wal_files.push(WalFileMeta {
                seq: candidate_seq,
                key: seg_key,
                byte_len,
                op_count,
                created_at_ms,
            });

            match inner.manifest_store.commit_cas(&next_manifest, &etag).await {
                Ok(_) => {
                    inner
                        .stats
                        .group_commit_batches
                        .fetch_add(1, Ordering::Relaxed);
                    inner
                        .stats
                        .group_commit_callers
                        .fetch_add(items.len() as u64, Ordering::Relaxed);
                    inner
                        .stats
                        .group_commit_ops
                        .fetch_add(op_count as u64, Ordering::Relaxed);
                    for item in items {
                        let _ = item.tx.send(Ok(candidate_seq));
                    }
                    return;
                }
                Err(FloeError::PreconditionFailed { .. }) => {
                    // Never overwrite or reuse `candidate_seq`.
                    min_next_seq = candidate_seq.saturating_add(1);
                    inner.stats.cas_retries.fetch_add(1, Ordering::Relaxed);
                    if attempt == inner.config.max_cas_retries {
                        break;
                    }
                    backoff_sleep(&inner.config, attempt).await;
                    match inner.manifest_store.load(ns).await {
                        Ok(pair) => {
                            manifest = pair.0;
                            etag = pair.1;
                        }
                        Err(e) => {
                            for item in items {
                                let _ = item.tx.send(Err(clone_error(&e)));
                            }
                            return;
                        }
                    }
                }
                Err(e) => {
                    for item in items {
                        let _ = item.tx.send(Err(clone_error(&e)));
                    }
                    return;
                }
            }
        }

        let err = FloeError::PreconditionFailed {
            key: manifest_key(ns),
            expected: Some(etag),
        };
        for item in items {
            let _ = item.tx.send(Err(clone_error(&err)));
        }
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
