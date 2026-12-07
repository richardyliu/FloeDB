use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{is_immutable_key, FloeError, Result};
use rand::RngExt;

use crate::traits::{GetResult, ObjectStore, ObjectStoreMetricsSnapshot, PutResult};

/// Synthetic object-store RTT profile (`base_rtt +/- jitter`) to emulate cloud physics locally.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LatencyProfile {
    pub base_rtt: Duration,
    pub jitter: Duration,
}

impl LatencyProfile {
    pub fn new(base_rtt: Duration, jitter: Duration) -> Self {
        Self { base_rtt, jitter }
    }

    pub fn sample_delay(&self) -> Duration {
        if self.base_rtt.is_zero() && self.jitter.is_zero() {
            return Duration::ZERO;
        }
        let jitter_ns = self.jitter.as_nanos() as u64;
        let base_ns = self.base_rtt.as_nanos() as u64;
        if jitter_ns == 0 {
            return self.base_rtt;
        }
        let mut rng = rand::rng();
        let offset = rng.random_range(0..=jitter_ns.saturating_mul(2));
        let total_ns = base_ns.saturating_add(offset).saturating_sub(jitter_ns);
        Duration::from_nanos(total_ns)
    }
}

/// Wraps any [`ObjectStore`] to count operations, bytes read/written, inject synthetic RTT,
/// and enforce Invariant 1 (zero overwrites on `*/wal/*` or `*/indexes/*`).
#[derive(Debug)]
pub struct InstrumentedObjectStore<S: ObjectStore> {
    inner: S,
    latency: LatencyProfile,
    get_count: AtomicU64,
    get_range_count: AtomicU64,
    put_count: AtomicU64,
    cas_put_count: AtomicU64,
    cas_conflict_count: AtomicU64,
    delete_count: AtomicU64,
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
    immutability_violations: AtomicU64,
}

impl<S: ObjectStore> InstrumentedObjectStore<S> {
    pub fn new(inner: S) -> Self {
        Self::with_latency(inner, LatencyProfile::default())
    }

    pub fn with_latency(inner: S, latency: LatencyProfile) -> Self {
        Self {
            inner,
            latency,
            get_count: AtomicU64::new(0),
            get_range_count: AtomicU64::new(0),
            put_count: AtomicU64::new(0),
            cas_put_count: AtomicU64::new(0),
            cas_conflict_count: AtomicU64::new(0),
            delete_count: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            bytes_written: AtomicU64::new(0),
            immutability_violations: AtomicU64::new(0),
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn latency_profile(&self) -> LatencyProfile {
        self.latency
    }

    pub fn snapshot(&self) -> ObjectStoreMetricsSnapshot {
        ObjectStoreMetricsSnapshot {
            get_count: self.get_count.load(Ordering::Relaxed),
            get_range_count: self.get_range_count.load(Ordering::Relaxed),
            put_count: self.put_count.load(Ordering::Relaxed),
            cas_put_count: self.cas_put_count.load(Ordering::Relaxed),
            cas_conflict_count: self.cas_conflict_count.load(Ordering::Relaxed),
            delete_count: self.delete_count.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            bytes_written: self.bytes_written.load(Ordering::Relaxed),
        }
    }

    pub fn reset_metrics(&self) {
        self.get_count.store(0, Ordering::Relaxed);
        self.get_range_count.store(0, Ordering::Relaxed);
        self.put_count.store(0, Ordering::Relaxed);
        self.cas_put_count.store(0, Ordering::Relaxed);
        self.cas_conflict_count.store(0, Ordering::Relaxed);
        self.delete_count.store(0, Ordering::Relaxed);
        self.bytes_read.store(0, Ordering::Relaxed);
        self.bytes_written.store(0, Ordering::Relaxed);
    }

    pub fn immutability_violations(&self) -> u64 {
        self.immutability_violations.load(Ordering::Relaxed)
    }

    async fn inject_rtt(&self) {
        let delay = self.latency.sample_delay();
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
    }
}

#[async_trait]
impl<S: ObjectStore> ObjectStore for InstrumentedObjectStore<S> {
    async fn get(&self, key: &str) -> Result<GetResult> {
        self.inject_rtt().await;
        self.get_count.fetch_add(1, Ordering::Relaxed);
        let res = self.inner.get(key).await?;
        self.bytes_read
            .fetch_add(res.bytes.len() as u64, Ordering::Relaxed);
        Ok(res)
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        self.inject_rtt().await;
        self.get_range_count.fetch_add(1, Ordering::Relaxed);
        let bytes = self.inner.get_range(key, range).await?;
        self.bytes_read
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(bytes)
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        self.inject_rtt().await;
        let len = bytes.len() as u64;
        self.put_count.fetch_add(1, Ordering::Relaxed);
        if is_immutable_key(key) {
            // Invariant 1: immutable keys (`*/wal/*`, `*/indexes/*`) must never be overwritten.
            match self.inner.put_if_not_exists(key, bytes).await {
                Ok(res) => {
                    self.bytes_written.fetch_add(len, Ordering::Relaxed);
                    Ok(res)
                }
                Err(FloeError::PreconditionFailed { .. }) => {
                    self.immutability_violations.fetch_add(1, Ordering::Relaxed);
                    tracing::error!(
                        key,
                        "Invariant 1 violation: attempted overwrite on immutable key via put()"
                    );
                    Err(FloeError::Storage(format!(
                        "Invariant 1 violation: attempted overwrite of immutable key '{key}'"
                    )))
                }
                Err(e) => Err(e),
            }
        } else {
            let res = self.inner.put(key, bytes).await?;
            self.bytes_written.fetch_add(len, Ordering::Relaxed);
            Ok(res)
        }
    }

    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        self.inject_rtt().await;
        let len = bytes.len() as u64;
        self.cas_put_count.fetch_add(1, Ordering::Relaxed);
        match self.inner.put_if_not_exists(key, bytes).await {
            Ok(res) => {
                self.bytes_written.fetch_add(len, Ordering::Relaxed);
                Ok(res)
            }
            Err(e @ FloeError::PreconditionFailed { .. }) => {
                self.cas_conflict_count.fetch_add(1, Ordering::Relaxed);
                Err(e)
            }
            Err(e) => Err(e),
        }
    }

    async fn put_if_match(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: &str,
    ) -> Result<PutResult> {
        self.inject_rtt().await;
        if is_immutable_key(key) {
            self.immutability_violations.fetch_add(1, Ordering::Relaxed);
            tracing::error!(
                key,
                "Invariant 1 violation: put_if_match called on immutable key"
            );
            return Err(FloeError::Storage(format!(
                "Invariant 1 violation: put_if_match forbidden on immutable key '{key}'"
            )));
        }
        let len = bytes.len() as u64;
        self.cas_put_count.fetch_add(1, Ordering::Relaxed);
        match self.inner.put_if_match(key, bytes, expected_etag).await {
            Ok(res) => {
                self.bytes_written.fetch_add(len, Ordering::Relaxed);
                Ok(res)
            }
            Err(e @ FloeError::PreconditionFailed { .. }) => {
                self.cas_conflict_count.fetch_add(1, Ordering::Relaxed);
                Err(e)
            }
            Err(e) => Err(e),
        }
    }

    async fn delete(&self, key: &str) -> Result<()> {
        self.inject_rtt().await;
        self.delete_count.fetch_add(1, Ordering::Relaxed);
        self.inner.delete(key).await
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.inject_rtt().await;
        self.inner.list_prefix(prefix).await
    }
}
