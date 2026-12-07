use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{FloeError, Result};
use parking_lot::RwLock;

use crate::traits::{GetResult, ObjectStore, PutResult};

#[derive(Debug, Clone)]
struct Entry {
    bytes: Bytes,
    etag: String,
}

/// Thread-safe in-memory [`ObjectStore`] with linearizable atomic CAS via monotonic ETags.
#[derive(Debug, Default)]
pub struct InMemoryObjectStore {
    entries: RwLock<BTreeMap<String, Entry>>,
    next_etag: AtomicU64,
}

impl InMemoryObjectStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_etag(&self) -> String {
        let id = self.next_etag.fetch_add(1, Ordering::Relaxed) + 1;
        format!("mem-{id:016x}")
    }
}

#[async_trait]
impl ObjectStore for InMemoryObjectStore {
    async fn get(&self, key: &str) -> Result<GetResult> {
        let guard = self.entries.read();
        let entry = guard.get(key).ok_or_else(|| FloeError::NotFound {
            key: key.to_string(),
        })?;
        Ok(GetResult {
            bytes: entry.bytes.clone(),
            etag: entry.etag.clone(),
        })
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        if range.start > range.end {
            return Err(FloeError::InvalidQuery(format!(
                "invalid byte range {range:?} for {key}"
            )));
        }
        let guard = self.entries.read();
        let entry = guard.get(key).ok_or_else(|| FloeError::NotFound {
            key: key.to_string(),
        })?;
        let len = entry.bytes.len() as u64;
        if range.end > len {
            return Err(FloeError::Storage(format!(
                "byte range {range:?} exceeds object length {len} for {key}"
            )));
        }
        Ok(entry.bytes.slice(range.start as usize..range.end as usize))
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let etag = self.alloc_etag();
        let mut guard = self.entries.write();
        guard.insert(
            key.to_string(),
            Entry {
                bytes,
                etag: etag.clone(),
            },
        );
        Ok(PutResult { etag })
    }

    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let mut guard = self.entries.write();
        if guard.contains_key(key) {
            return Err(FloeError::PreconditionFailed {
                key: key.to_string(),
                expected: None,
            });
        }
        let etag = self.alloc_etag();
        guard.insert(
            key.to_string(),
            Entry {
                bytes,
                etag: etag.clone(),
            },
        );
        Ok(PutResult { etag })
    }

    async fn put_if_match(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: &str,
    ) -> Result<PutResult> {
        let mut guard = self.entries.write();
        let current = guard.get(key);
        match current {
            Some(entry) if entry.etag == expected_etag => {
                let etag = self.alloc_etag();
                guard.insert(
                    key.to_string(),
                    Entry {
                        bytes,
                        etag: etag.clone(),
                    },
                );
                Ok(PutResult { etag })
            }
            _ => Err(FloeError::PreconditionFailed {
                key: key.to_string(),
                expected: Some(expected_etag.to_string()),
            }),
        }
    }

    async fn delete(&self, key: &str) -> Result<()> {
        let mut guard = self.entries.write();
        guard.remove(key);
        Ok(())
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let guard = self.entries.read();
        let keys = guard
            .range(prefix.to_string()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(k, _)| k.clone())
            .collect();
        Ok(keys)
    }
}
