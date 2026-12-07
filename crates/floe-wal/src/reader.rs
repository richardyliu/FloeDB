use std::sync::Arc;

use floe_core::{validate_namespace_id, wal_key, FloeError, Manifest, Result, WalSegment, WalSeq};
use floe_storage::ObjectStore;

/// Reads and verifies CRC-32C checksummed WAL segments from [`ObjectStore`].
#[derive(Debug)]
pub struct WalReader<S: ObjectStore> {
    store: Arc<S>,
}

impl<S: ObjectStore> Clone for WalReader<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
        }
    }
}

impl<S: ObjectStore> WalReader<S> {
    pub fn new(store: Arc<S>) -> Self {
        Self { store }
    }

    /// Reads and verifies a WAL segment by its authoritative object key.
    pub async fn read_segment_by_key(&self, key: &str) -> Result<WalSegment> {
        let res = self.store.get(key).await?;
        WalSegment::decode(key, &res.bytes)
    }

    /// Reads and verifies a WAL segment for `(ns, seq)`.
    pub async fn read_segment(&self, ns: &str, seq: WalSeq) -> Result<WalSegment> {
        validate_namespace_id(ns)?;
        let key = wal_key(ns, seq);
        self.read_segment_by_key(&key).await
    }

    /// Reads all unindexed WAL segments (`meta.seq > manifest.indexed_wal_seq`) in `seq` order,
    /// using each `WalFileMeta.key` directly (preserving CoW branch parent WAL references).
    pub async fn read_unindexed_wals(&self, manifest: &Manifest) -> Result<Vec<WalSegment>> {
        let mut metas: Vec<_> = manifest
            .wal_files
            .iter()
            .filter(|m| m.seq > manifest.indexed_wal_seq)
            .collect();
        metas.sort_by_key(|m| m.seq);

        let mut segments = Vec::with_capacity(metas.len());
        for meta in metas {
            let seg = self.read_segment_by_key(&meta.key).await?;
            if seg.seq != meta.seq {
                return Err(FloeError::CorruptData {
                    key: meta.key.clone(),
                    reason: format!(
                        "WAL seq mismatch: manifest metadata has {}, segment header has {}",
                        meta.seq, seg.seq
                    ),
                });
            }
            segments.push(seg);
        }
        Ok(segments)
    }
}
