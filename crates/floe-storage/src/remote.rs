use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{is_immutable_key, FloeError, Result};
use futures::TryStreamExt;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjPath;
use object_store::{
    Error as ObjError, ObjectStore as BackingObjectStore, ObjectStoreExt, PutMode, PutOptions,
    UpdateVersion,
};
use parking_lot::Mutex;

use crate::traits::{GetResult, ObjectStore, PutResult};

/// Configuration for S3 / MinIO / Cloudflare R2 object storage via `object_store`.
#[derive(Debug, Clone)]
pub struct S3Config {
    pub bucket: String,
    pub endpoint: Option<String>,
    pub region: Option<String>,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub allow_http: bool,
}

/// Remote [`ObjectStore`] backed by `object_store` 0.14 (S3 / MinIO / R2 / GCS / LocalFS).
#[derive(Debug, Clone)]
pub struct RemoteObjectStore {
    inner: Arc<dyn BackingObjectStore>,
}

impl RemoteObjectStore {
    pub fn new(inner: Arc<dyn BackingObjectStore>) -> Self {
        Self { inner }
    }

    pub fn from_s3(cfg: &S3Config) -> Result<Self> {
        let mut builder = AmazonS3Builder::new().with_bucket_name(&cfg.bucket);
        if let Some(ep) = &cfg.endpoint {
            builder = builder.with_endpoint(ep);
        }
        if let Some(region) = &cfg.region {
            builder = builder.with_region(region);
        }
        if let Some(ak) = &cfg.access_key_id {
            builder = builder.with_access_key_id(ak);
        }
        if let Some(sk) = &cfg.secret_access_key {
            builder = builder.with_secret_access_key(sk);
        }
        if cfg.allow_http {
            builder = builder.with_allow_http(true);
        }
        let store = builder
            .build()
            .map_err(|e| FloeError::Storage(format!("failed to build S3 store: {e}")))?;
        Ok(Self {
            inner: Arc::new(store),
        })
    }

    pub fn with_hedging(self, config: HedgeConfig) -> HedgedObjectStore<Self> {
        HedgedObjectStore::new(self, config)
    }

    fn to_obj_path(key: &str) -> Result<ObjPath> {
        ObjPath::parse(key.trim_start_matches('/'))
            .map_err(|e| FloeError::InvalidQuery(format!("invalid object key '{key}': {e}")))
    }

    fn map_err(key: &str, expected: Option<String>, err: ObjError) -> FloeError {
        match err {
            ObjError::NotFound { .. } => FloeError::NotFound {
                key: key.to_string(),
            },
            ObjError::AlreadyExists { .. } | ObjError::Precondition { .. } => {
                FloeError::PreconditionFailed {
                    key: key.to_string(),
                    expected,
                }
            }
            ObjError::InvalidPath { source } => {
                FloeError::InvalidQuery(format!("invalid path '{key}': {source}"))
            }
            other => FloeError::Storage(other.to_string()),
        }
    }
}

#[async_trait]
impl ObjectStore for RemoteObjectStore {
    async fn get(&self, key: &str) -> Result<GetResult> {
        let path = Self::to_obj_path(key)?;
        let res = self
            .inner
            .get(&path)
            .await
            .map_err(|e| Self::map_err(key, None, e))?;
        let etag = res.meta.e_tag.clone().unwrap_or_default();
        let bytes = res.bytes().await.map_err(|e| Self::map_err(key, None, e))?;
        Ok(GetResult { bytes, etag })
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        if range.start > range.end {
            return Err(FloeError::InvalidQuery(format!(
                "invalid byte range {range:?} for {key}"
            )));
        }
        let path = Self::to_obj_path(key)?;
        self.inner
            .get_range(&path, range)
            .await
            .map_err(|e| Self::map_err(key, None, e))
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let path = Self::to_obj_path(key)?;
        let res = self
            .inner
            .put(&path, bytes.into())
            .await
            .map_err(|e| Self::map_err(key, None, e))?;
        Ok(PutResult {
            etag: res.e_tag.unwrap_or_default(),
        })
    }

    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let path = Self::to_obj_path(key)?;
        let opts = PutOptions {
            mode: PutMode::Create,
            ..Default::default()
        };
        let res = self
            .inner
            .put_opts(&path, bytes.into(), opts)
            .await
            .map_err(|e| Self::map_err(key, None, e))?;
        Ok(PutResult {
            etag: res.e_tag.unwrap_or_default(),
        })
    }

    async fn put_if_match(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: &str,
    ) -> Result<PutResult> {
        let path = Self::to_obj_path(key)?;
        let opts = PutOptions {
            mode: PutMode::Update(UpdateVersion {
                e_tag: Some(expected_etag.to_string()),
                version: None,
            }),
            ..Default::default()
        };
        let res = self
            .inner
            .put_opts(&path, bytes.into(), opts)
            .await
            .map_err(|e| match e {
                ObjError::NotFound { .. } => FloeError::PreconditionFailed {
                    key: key.to_string(),
                    expected: Some(expected_etag.to_string()),
                },
                other => Self::map_err(key, Some(expected_etag.to_string()), other),
            })?;
        Ok(PutResult {
            etag: res.e_tag.unwrap_or_default(),
        })
    }

    async fn delete(&self, key: &str) -> Result<()> {
        let path = Self::to_obj_path(key)?;
        match self.inner.delete(&path).await {
            Ok(()) | Err(ObjError::NotFound { .. }) => Ok(()),
            Err(e) => Err(Self::map_err(key, None, e)),
        }
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let normalized = prefix.trim_start_matches('/');
        let list_path = if normalized.is_empty() {
            None
        } else {
            let dir_part = match normalized.rfind('/') {
                Some(idx) => &normalized[..=idx],
                None => "",
            };
            if dir_part.is_empty() {
                None
            } else {
                Some(Self::to_obj_path(dir_part)?)
            }
        };
        let stream = self.inner.list(list_path.as_ref());
        let metas: Vec<_> = stream
            .try_collect()
            .await
            .map_err(|e| FloeError::Storage(format!("list_prefix '{prefix}' failed: {e}")))?;
        let mut keys: Vec<String> = metas
            .into_iter()
            .map(|m| m.location.to_string())
            .filter(|k| k.starts_with(normalized))
            .collect();
        keys.sort();
        Ok(keys)
    }
}

/// Configuration for bounded, cancellation-safe hedged `get` and `get_range` reads on
/// immutable objects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HedgeConfig {
    pub enabled: bool,
    pub p50_multiplier: f64,
    pub max_extra_fraction: f64,
    pub window_size: usize,
    pub min_samples: usize,
    pub min_hedge_delay: Duration,
}

impl Default for HedgeConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            p50_multiplier: 1.6,
            max_extra_fraction: 0.10,
            window_size: 128,
            min_samples: 8,
            min_hedge_delay: Duration::from_millis(5),
        }
    }
}

/// Telemetry snapshot for [`HedgedObjectStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HedgeStatsSnapshot {
    pub primary_requests: u64,
    pub hedges_issued: u64,
    pub hedges_won: u64,
    pub primaries_cancelled: u64,
    pub hedges_cancelled: u64,
    pub rolling_p50_us: u64,
}

#[derive(Debug)]
struct LatencyWindow {
    capacity: usize,
    samples: VecDeque<u64>,
}

impl LatencyWindow {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            samples: VecDeque::with_capacity(capacity.min(1024)),
        }
    }

    fn push(&mut self, latency_us: u64) {
        if self.capacity == 0 {
            return;
        }
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(latency_us);
    }

    fn clear(&mut self) {
        self.samples.clear();
    }

    fn p50_us(&self) -> Option<u64> {
        if self.samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<u64> = self.samples.iter().copied().collect();
        let mid = sorted.len() / 2;
        let (_, median, _) = sorted.select_nth_unstable(mid);
        Some(*median)
    }

    fn p50_if_ready(&self, min_samples: usize) -> Option<u64> {
        if self.samples.len() < min_samples {
            return None;
        }
        self.p50_us()
    }
}

/// Wraps any [`ObjectStore`] with bounded, cancellation-safe hedged `get` and `get_range`
/// requests on immutable keys (`floe_core::is_immutable_key`).
///
/// Only winning `Ok` latencies are recorded in the rolling `p50` window so injected or real
/// stragglers never poison `rolling_p50_us`, and extra GETs are strictly capped by
/// `(hedges_issued + 1) <= floor(primary_requests * max_extra_fraction)`.
#[derive(Debug)]
pub struct HedgedObjectStore<S: ObjectStore> {
    inner: S,
    config: HedgeConfig,
    primary_requests: AtomicU64,
    hedges_issued: AtomicU64,
    hedges_won: AtomicU64,
    primaries_cancelled: AtomicU64,
    hedges_cancelled: AtomicU64,
    latency_window: Mutex<LatencyWindow>,
}

impl<S: ObjectStore> HedgedObjectStore<S> {
    pub fn new(inner: S, config: HedgeConfig) -> Self {
        Self {
            inner,
            config,
            primary_requests: AtomicU64::new(0),
            hedges_issued: AtomicU64::new(0),
            hedges_won: AtomicU64::new(0),
            primaries_cancelled: AtomicU64::new(0),
            hedges_cancelled: AtomicU64::new(0),
            latency_window: Mutex::new(LatencyWindow::new(config.window_size)),
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn config(&self) -> HedgeConfig {
        self.config
    }

    pub fn stats(&self) -> HedgeStatsSnapshot {
        let rolling_p50_us = self.latency_window.lock().p50_us().unwrap_or(0);
        HedgeStatsSnapshot {
            primary_requests: self.primary_requests.load(Ordering::Relaxed),
            hedges_issued: self.hedges_issued.load(Ordering::Relaxed),
            hedges_won: self.hedges_won.load(Ordering::Relaxed),
            primaries_cancelled: self.primaries_cancelled.load(Ordering::Relaxed),
            hedges_cancelled: self.hedges_cancelled.load(Ordering::Relaxed),
            rolling_p50_us,
        }
    }

    pub fn reset_stats(&self) {
        self.primary_requests.store(0, Ordering::Relaxed);
        self.hedges_issued.store(0, Ordering::Relaxed);
        self.hedges_won.store(0, Ordering::Relaxed);
        self.primaries_cancelled.store(0, Ordering::Relaxed);
        self.hedges_cancelled.store(0, Ordering::Relaxed);
        self.latency_window.lock().clear();
    }

    fn compute_hedge_delay(&self) -> Option<Duration> {
        if !self.config.enabled {
            return None;
        }
        let p50_us = self
            .latency_window
            .lock()
            .p50_if_ready(self.config.min_samples)?;
        let mult = if self.config.p50_multiplier.is_finite() && self.config.p50_multiplier > 0.0 {
            self.config.p50_multiplier
        } else {
            0.0
        };
        let scaled_us = ((p50_us as f64) * mult).round();
        let scaled = if scaled_us.is_finite() && scaled_us >= 0.0 {
            Duration::from_micros(scaled_us.min(u64::MAX as f64) as u64)
        } else {
            self.config.min_hedge_delay
        };
        Some(scaled.max(self.config.min_hedge_delay))
    }

    fn try_reserve_hedge(&self) -> bool {
        let max_extra = self.config.max_extra_fraction;
        if !max_extra.is_finite() || max_extra <= 0.0 {
            return false;
        }
        let mut cur = self.hedges_issued.load(Ordering::Acquire);
        loop {
            let primaries = self.primary_requests.load(Ordering::Acquire);
            let max_allowed_f = ((primaries as f64) * max_extra).floor();
            let max_allowed = if max_allowed_f.is_finite() && max_allowed_f >= 0.0 {
                max_allowed_f.min(u64::MAX as f64) as u64
            } else {
                0
            };
            if cur.saturating_add(1) > max_allowed {
                return false;
            }
            match self.hedges_issued.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    fn record_ok_latency(&self, elapsed: Duration) {
        let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        self.latency_window.lock().push(us);
    }

    async fn execute_hedged<T, F, Fut>(&self, key: &str, op: F) -> Result<T>
    where
        F: Fn() -> Fut + Send + Sync,
        Fut: std::future::Future<Output = Result<T>> + Send,
        T: Send,
    {
        if !is_immutable_key(key) {
            return op().await;
        }

        self.primary_requests.fetch_add(1, Ordering::AcqRel);
        let start = Instant::now();

        let Some(hedge_delay) = self.compute_hedge_delay() else {
            let res = op().await;
            if res.is_ok() {
                self.record_ok_latency(start.elapsed());
            }
            return res;
        };

        let primary_fut = op();
        tokio::pin!(primary_fut);
        let sleep_fut = tokio::time::sleep(hedge_delay);
        tokio::pin!(sleep_fut);

        enum Phase1Outcome<T> {
            PrimaryFinished(Result<T>),
            DelayElapsed,
        }

        let phase1 = tokio::select! {
            biased;
            res = &mut primary_fut => Phase1Outcome::PrimaryFinished(res),
            () = &mut sleep_fut => Phase1Outcome::DelayElapsed,
        };

        match phase1 {
            Phase1Outcome::PrimaryFinished(res) => {
                if res.is_ok() {
                    self.record_ok_latency(start.elapsed());
                }
                res
            }
            Phase1Outcome::DelayElapsed => {
                if !self.try_reserve_hedge() {
                    let res = primary_fut.await;
                    if res.is_ok() {
                        self.record_ok_latency(start.elapsed());
                    }
                    return res;
                }

                let hedge_start = Instant::now();
                let hedge_fut = op();
                tokio::pin!(hedge_fut);

                enum RaceWinner<T> {
                    Primary(Result<T>),
                    Hedge(Result<T>),
                }

                let first = tokio::select! {
                    biased;
                    res = &mut primary_fut => RaceWinner::Primary(res),
                    res = &mut hedge_fut => RaceWinner::Hedge(res),
                };

                match first {
                    RaceWinner::Primary(Ok(val)) => {
                        self.hedges_cancelled.fetch_add(1, Ordering::Relaxed);
                        self.record_ok_latency(start.elapsed());
                        Ok(val)
                    }
                    RaceWinner::Primary(Err(primary_err)) => match hedge_fut.await {
                        Ok(val) => {
                            self.hedges_won.fetch_add(1, Ordering::Relaxed);
                            self.record_ok_latency(hedge_start.elapsed());
                            Ok(val)
                        }
                        Err(_) => Err(primary_err),
                    },
                    RaceWinner::Hedge(Ok(val)) => {
                        self.hedges_won.fetch_add(1, Ordering::Relaxed);
                        self.primaries_cancelled.fetch_add(1, Ordering::Relaxed);
                        self.record_ok_latency(hedge_start.elapsed());
                        Ok(val)
                    }
                    RaceWinner::Hedge(Err(hedge_err)) => match primary_fut.await {
                        Ok(val) => {
                            self.record_ok_latency(start.elapsed());
                            Ok(val)
                        }
                        Err(_) => Err(hedge_err),
                    },
                }
            }
        }
    }
}

#[async_trait]
impl<S: ObjectStore> ObjectStore for HedgedObjectStore<S> {
    async fn get(&self, key: &str) -> Result<GetResult> {
        self.execute_hedged(key, || self.inner.get(key)).await
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        self.execute_hedged(key, || self.inner.get_range(key, range.clone()))
            .await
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
        self.inner.put_if_match(key, bytes, expected_etag).await
    }

    async fn delete(&self, key: &str) -> Result<()> {
        self.inner.delete(key).await
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.inner.list_prefix(prefix).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use crate::instrumented::{InstrumentedObjectStore, LatencyProfile, StragglerProfile};
    use crate::memory::InMemoryObjectStore;

    use super::*;

    #[derive(Debug)]
    struct ScriptedRangeStore {
        inner: InMemoryObjectStore,
        calls: AtomicU64,
        fail_first: AtomicBool,
        first_delay: Duration,
        second_delay: Duration,
        fail_all: AtomicBool,
    }

    impl ScriptedRangeStore {
        fn new(first_delay: Duration, second_delay: Duration) -> Self {
            Self {
                inner: InMemoryObjectStore::new(),
                calls: AtomicU64::new(0),
                fail_first: AtomicBool::new(false),
                first_delay,
                second_delay,
                fail_all: AtomicBool::new(false),
            }
        }

        async fn scripted_step(&self) -> Result<()> {
            let n = self.calls.fetch_add(1, Ordering::AcqRel);
            if self.fail_all.load(Ordering::Relaxed) {
                return Err(FloeError::Storage("forced failure".to_string()));
            }
            // Calls 0..8 are warmup calls; call 8 is primary straggler; call 9 is fast hedge.
            if n == 8 {
                tokio::time::sleep(self.first_delay).await;
                if self.fail_first.load(Ordering::Relaxed) {
                    return Err(FloeError::Storage("primary failed".to_string()));
                }
            } else if n == 9 {
                tokio::time::sleep(self.second_delay).await;
            } else {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            Ok(())
        }
    }

    #[async_trait]
    impl ObjectStore for ScriptedRangeStore {
        async fn get(&self, key: &str) -> Result<GetResult> {
            self.scripted_step().await?;
            self.inner.get(key).await
        }

        async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
            self.scripted_step().await?;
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
    async fn hedged_store_wins_over_straggler_cancels_primary_and_protects_p50() {
        let backing = ScriptedRangeStore::new(Duration::from_millis(250), Duration::from_millis(2));
        let key = "namespaces/hedge/clusters/01ABC.pst";
        let payload = Bytes::from(vec![42u8; 512]);
        backing
            .put_if_not_exists(key, payload.clone())
            .await
            .expect("put");

        let hedged = HedgedObjectStore::new(
            backing,
            HedgeConfig {
                enabled: true,
                p50_multiplier: 1.6,
                max_extra_fraction: 0.10,
                window_size: 32,
                min_samples: 8,
                min_hedge_delay: Duration::from_millis(5),
            },
        );

        // Warmup 9 reads (so on call 10, floor(10 * 0.10) = 1 hedge allowed).
        for _ in 0..8 {
            let got = hedged.get_range(key, 0..128).await.expect("warmup");
            assert_eq!(got, payload.slice(0..128));
        }
        assert_eq!(hedged.stats().hedges_issued, 0);

        // Call 9 (index 8 in ScriptedRangeStore): straggler 250ms, but primary_requests=9 -> floor(0.9)=0 -> budget blocks!
        // Let's instead do 1 more normal warmup read on index 9? Wait: index 8 is scripted slow.
        // Call index 8 waits 250ms without budget; wait—let's check budget enforcement!
        let slow_blocked = hedged.get_range(key, 0..128).await.expect("budget blocked");
        assert_eq!(slow_blocked, payload.slice(0..128));
        assert_eq!(
            hedged.stats().hedges_issued,
            0,
            "9th primary request must not hedge under 10% cap"
        );

        // Reset and test winning hedge at primary #10:
        hedged.reset_stats();
        assert_eq!(hedged.stats(), HedgeStatsSnapshot::default());
        hedged.inner().calls.store(0, Ordering::Relaxed);

        for _ in 0..8 {
            let _ = hedged.get_range(key, 0..128).await.expect("warmup");
        }
        // Make call #9 fast (override calls counter to 10 for #9, then 8 for #10)
        hedged.inner().calls.store(100, Ordering::Relaxed);
        let _ = hedged.get_range(key, 0..128).await.expect("9th fast");
        hedged.inner().calls.store(8, Ordering::Relaxed);

        let t0 = Instant::now();
        let got = hedged.get_range(key, 0..128).await.expect("hedged win");
        let elapsed = t0.elapsed();
        assert_eq!(got, payload.slice(0..128));
        assert!(
            elapsed < Duration::from_millis(120),
            "hedge should finish far faster than 250ms straggler, took {elapsed:?}"
        );

        let stats = hedged.stats();
        assert_eq!(stats.primary_requests, 10);
        assert_eq!(stats.hedges_issued, 1);
        assert_eq!(stats.hedges_won, 1);
        assert_eq!(stats.primaries_cancelled, 1);
        assert_eq!(stats.hedges_cancelled, 0);
        // Rolling p50 must NOT be poisoned by the cancelled 250ms straggler!
        assert!(
            stats.rolling_p50_us < 20_000,
            "rolling_p50_us poisoned: {}",
            stats.rolling_p50_us
        );
    }

    #[tokio::test]
    async fn hedged_store_never_hedges_mutable_keys_or_records_error_latency() {
        let backing = ScriptedRangeStore::new(Duration::from_millis(50), Duration::from_millis(1));
        let mutable_key = "namespaces/hedge/manifest.json";
        backing
            .put(mutable_key, Bytes::from_static(b"{\"generation\":1}"))
            .await
            .expect("put manifest");

        let hedged = HedgedObjectStore::new(backing, HedgeConfig::default());
        let res = hedged.get_range(mutable_key, 0..4).await.expect("mutable");
        assert_eq!(res, Bytes::from_static(b"{\"ge"));
        let full_res = hedged.get(mutable_key).await.expect("mutable full get");
        assert_eq!(full_res.bytes, Bytes::from_static(b"{\"generation\":1}"));
        assert_eq!(hedged.stats().primary_requests, 0);
        assert_eq!(hedged.stats().hedges_issued, 0);

        // Errors do not poison rolling_p50_us.
        hedged.inner().fail_all.store(true, Ordering::Relaxed);
        let immut_key = "namespaces/hedge/clusters/01ERR.pst";
        let err = hedged.get_range(immut_key, 0..16).await.unwrap_err();
        assert!(matches!(err, FloeError::Storage(_)));
        assert_eq!(hedged.stats().primary_requests, 1);
        assert_eq!(hedged.stats().rolling_p50_us, 0);
    }

    #[tokio::test]
    async fn hedged_store_get_hedges_immutable_keys_and_never_hedges_manifest() {
        let backing = ScriptedRangeStore::new(Duration::from_millis(250), Duration::from_millis(2));
        let immut_key = "namespaces/hedge/wal/0000000000000001.wal";
        let mutable_key = "namespaces/hedge/manifest.json";
        let payload = Bytes::from(vec![7u8; 256]);
        let put_res = backing
            .put_if_not_exists(immut_key, payload.clone())
            .await
            .expect("put immut");
        backing
            .put(mutable_key, Bytes::from_static(b"{\"generation\":42}"))
            .await
            .expect("put manifest");

        let hedged = HedgedObjectStore::new(
            backing,
            HedgeConfig {
                enabled: true,
                p50_multiplier: 1.6,
                max_extra_fraction: 0.10,
                window_size: 32,
                min_samples: 8,
                min_hedge_delay: Duration::from_millis(5),
            },
        );

        // 8 warmup full GETs + 1 fast 9th GET (calls counter bumped past 8 so #9 is fast).
        for _ in 0..8 {
            let got = hedged.get(immut_key).await.expect("warmup get");
            assert_eq!(got.bytes, payload);
            assert_eq!(got.etag, put_res.etag);
        }
        hedged.inner().calls.store(100, Ordering::Relaxed);
        let _ = hedged.get(immut_key).await.expect("9th fast get");

        // 10th primary full GET hits 250ms straggler; hedge wins and cancels primary.
        hedged.inner().calls.store(8, Ordering::Relaxed);
        let t0 = Instant::now();
        let got = hedged.get(immut_key).await.expect("hedged get win");
        let elapsed = t0.elapsed();
        assert_eq!(got.bytes, payload);
        assert_eq!(got.etag, put_res.etag);
        assert!(
            elapsed < Duration::from_millis(120),
            "hedged get should finish far faster than 250ms straggler, took {elapsed:?}"
        );

        let stats_after_immut = hedged.stats();
        assert_eq!(stats_after_immut.primary_requests, 10);
        assert_eq!(stats_after_immut.hedges_issued, 1);
        assert_eq!(stats_after_immut.hedges_won, 1);
        assert_eq!(stats_after_immut.primaries_cancelled, 1);
        assert_eq!(stats_after_immut.hedges_cancelled, 0);
        assert!(
            stats_after_immut.rolling_p50_us < 20_000,
            "rolling_p50_us poisoned: {}",
            stats_after_immut.rolling_p50_us
        );

        // Mutable manifest.json MUST NEVER hedge on get(), even when straggler and budget available.
        hedged.inner().calls.store(8, Ordering::Relaxed);
        let manifest_res = hedged.get(mutable_key).await.expect("manifest get");
        assert_eq!(
            manifest_res.bytes,
            Bytes::from_static(b"{\"generation\":42}")
        );
        assert_eq!(hedged.inner().calls.load(Ordering::Relaxed), 9);
        assert_eq!(hedged.stats(), stats_after_immut);
    }

    #[tokio::test]
    async fn hedged_store_respects_10_percent_cap_under_straggler_storm() {
        let backing = InstrumentedObjectStore::with_latency_and_stragglers(
            InMemoryObjectStore::new(),
            LatencyProfile::new(Duration::from_millis(2), Duration::ZERO),
            StragglerProfile::new(0.50, Duration::from_millis(40)),
        );
        let key = "namespaces/storm/clusters/01STORM.bq";
        backing
            .put_if_not_exists(key, Bytes::from(vec![9u8; 1024]))
            .await
            .expect("put");
        backing.reset_metrics();

        let hedged = HedgedObjectStore::new(
            backing,
            HedgeConfig {
                enabled: true,
                p50_multiplier: 1.2,
                max_extra_fraction: 0.10,
                window_size: 64,
                min_samples: 8,
                min_hedge_delay: Duration::from_millis(5),
            },
        );

        for _ in 0..50 {
            let got = hedged.get_range(key, 0..64).await.expect("get_range");
            assert_eq!(got.len(), 64);
        }

        let stats = hedged.stats();
        assert_eq!(stats.primary_requests, 50);
        assert!(
            stats.hedges_issued <= 5,
            "hedges_issued {} exceeded 10% cap (5)",
            stats.hedges_issued
        );
        let backing_snap = hedged.inner().snapshot();
        assert_eq!(
            backing_snap.get_range_count,
            stats.primary_requests + stats.hedges_issued
        );
        assert_eq!(hedged.inner().immutability_violations(), 0);
    }
}
