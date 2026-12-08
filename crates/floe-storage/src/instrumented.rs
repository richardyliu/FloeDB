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

/// Synthetic straggler tail-latency profile injected on read operations (`get` / `get_range`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StragglerProfile {
    pub tail_probability: f64,
    pub tail_delay: Duration,
}

impl StragglerProfile {
    pub fn new(tail_probability: f64, tail_delay: Duration) -> Self {
        Self {
            tail_probability,
            tail_delay,
        }
    }

    pub fn sample_tail_delay(&self) -> Duration {
        if !self.tail_probability.is_finite()
            || self.tail_probability <= 0.0
            || self.tail_delay.is_zero()
        {
            return Duration::ZERO;
        }
        if self.tail_probability >= 1.0 {
            return self.tail_delay;
        }
        let mut rng = rand::rng();
        let roll: f64 = rng.random_range(0.0f64..1.0f64);
        if roll < self.tail_probability {
            self.tail_delay
        } else {
            Duration::ZERO
        }
    }
}

/// Wraps any [`ObjectStore`] to count operations, bytes read/written, inject synthetic RTT,
/// and enforce Invariant 1 (zero overwrites on `*/wal/*` or `*/indexes/*`).
#[derive(Debug)]
pub struct InstrumentedObjectStore<S: ObjectStore> {
    inner: S,
    latency: LatencyProfile,
    stragglers: StragglerProfile,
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
        Self::with_latency_and_stragglers(inner, latency, StragglerProfile::default())
    }

    pub fn with_latency_and_stragglers(
        inner: S,
        latency: LatencyProfile,
        stragglers: StragglerProfile,
    ) -> Self {
        Self {
            inner,
            latency,
            stragglers,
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

    pub fn straggler_profile(&self) -> StragglerProfile {
        self.stragglers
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

    async fn inject_read_rtt(&self) {
        let base = self.latency.sample_delay();
        let tail = self.stragglers.sample_tail_delay();
        let delay = base.saturating_add(tail);
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
    }
}

#[async_trait]
impl<S: ObjectStore> ObjectStore for InstrumentedObjectStore<S> {
    async fn get(&self, key: &str) -> Result<GetResult> {
        self.get_count.fetch_add(1, Ordering::Relaxed);
        self.inject_read_rtt().await;
        let res = self.inner.get(key).await?;
        self.bytes_read
            .fetch_add(res.bytes.len() as u64, Ordering::Relaxed);
        Ok(res)
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        self.get_range_count.fetch_add(1, Ordering::Relaxed);
        self.inject_read_rtt().await;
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

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use crate::memory::InMemoryObjectStore;

    use super::*;

    #[test]
    fn straggler_profile_defaults_and_bounds() {
        let zero = StragglerProfile::default();
        assert_eq!(zero.tail_probability, 0.0);
        assert_eq!(zero.tail_delay, Duration::ZERO);
        assert_eq!(zero.sample_tail_delay(), Duration::ZERO);

        let always = StragglerProfile::new(1.0, Duration::from_millis(50));
        assert_eq!(always.sample_tail_delay(), Duration::from_millis(50));

        let nan_prob = StragglerProfile::new(f64::NAN, Duration::from_millis(50));
        assert_eq!(nan_prob.sample_tail_delay(), Duration::ZERO);
    }

    #[tokio::test]
    async fn straggler_injection_applies_to_reads_not_writes() {
        let store = InstrumentedObjectStore::with_latency_and_stragglers(
            InMemoryObjectStore::new(),
            LatencyProfile::new(Duration::from_millis(2), Duration::ZERO),
            StragglerProfile::new(1.0, Duration::from_millis(30)),
        );
        assert_eq!(
            store.straggler_profile(),
            StragglerProfile::new(1.0, Duration::from_millis(30))
        );

        let key = "namespaces/straggler/wal/0000000000000001.wal";
        let put_start = Instant::now();
        store
            .put_if_not_exists(key, Bytes::from_static(b"hello-world"))
            .await
            .expect("put");
        let put_elapsed = put_start.elapsed();
        assert!(
            put_elapsed < Duration::from_millis(25),
            "writes must not suffer read straggler delay, took {put_elapsed:?}"
        );

        let get_start = Instant::now();
        let got = store.get_range(key, 0..5).await.expect("get_range");
        assert_eq!(got, Bytes::from_static(b"hello"));
        assert!(
            get_start.elapsed() >= Duration::from_millis(28),
            "get_range should include base + straggler tail delay"
        );

        let full_start = Instant::now();
        let full = store.get(key).await.expect("get");
        assert_eq!(full.bytes, Bytes::from_static(b"hello-world"));
        assert!(
            full_start.elapsed() >= Duration::from_millis(28),
            "get should include base + straggler tail delay"
        );
    }
}
