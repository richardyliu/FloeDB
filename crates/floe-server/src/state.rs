use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use floe_cache::{CacheLayer, TieredCacheConfig, TieredCacheObjectStore};
use floe_core::{CacheStatsSnapshot, Result};
use floe_indexer::{BackgroundIndexer, IndexerConfig};
use floe_query::FloeQueryEngine;
use floe_storage::{InstrumentedObjectStore, ObjectStore, ObjectStoreMetricsSnapshot};

use crate::embed::{Embedder, HashEmbedder};

/// Atomic Prometheus counters for the HTTP and MCP server.
#[derive(Debug, Default)]
pub struct ServerMetrics {
    pub http_requests_total: AtomicU64,
    pub query_requests_total: AtomicU64,
    pub upsert_docs_total: AtomicU64,
    pub delete_docs_total: AtomicU64,
    pub branch_requests_total: AtomicU64,
    pub query_duration_ms_sum_micros: AtomicU64,
    pub query_duration_ms_count: AtomicU64,
}

impl ServerMetrics {
    pub fn record_http_request(&self) {
        self.http_requests_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_upsert(&self, doc_count: usize) {
        self.upsert_docs_total
            .fetch_add(doc_count as u64, Ordering::Relaxed);
    }

    pub fn record_delete(&self, id_count: usize) {
        self.delete_docs_total
            .fetch_add(id_count as u64, Ordering::Relaxed);
    }

    pub fn record_branch(&self) {
        self.branch_requests_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_query(&self, elapsed_micros: u64) {
        self.query_requests_total.fetch_add(1, Ordering::Relaxed);
        self.query_duration_ms_count.fetch_add(1, Ordering::Relaxed);
        self.query_duration_ms_sum_micros
            .fetch_add(elapsed_micros, Ordering::Relaxed);
    }
}

/// Shared server state backing both Axum HTTP REST endpoints and MCP JSON-RPC tools.
pub struct AppState<S: ObjectStore> {
    pub store: Arc<InstrumentedObjectStore<S>>,
    pub cache: Option<Arc<TieredCacheObjectStore<InstrumentedObjectStore<S>>>>,
    pub engine: Arc<FloeQueryEngine<InstrumentedObjectStore<S>>>,
    pub indexer: Arc<BackgroundIndexer<InstrumentedObjectStore<S>>>,
    pub embedder: Arc<dyn Embedder>,
    pub metrics: Arc<ServerMetrics>,
    pub active_namespaces: Arc<RwLock<BTreeSet<String>>>,
}

impl<S: ObjectStore> Clone for AppState<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
            cache: self.cache.clone(),
            engine: Arc::clone(&self.engine),
            indexer: Arc::clone(&self.indexer),
            embedder: Arc::clone(&self.embedder),
            metrics: Arc::clone(&self.metrics),
            active_namespaces: Arc::clone(&self.active_namespaces),
        }
    }
}

impl<S: ObjectStore> AppState<S> {
    pub fn new(
        inner_store: S,
        cache_config: Option<TieredCacheConfig>,
        indexer_config: IndexerConfig,
    ) -> Result<Self> {
        let store = Arc::new(InstrumentedObjectStore::new(inner_store));
        Self::from_instrumented(store, cache_config, indexer_config)
    }

    pub fn from_instrumented(
        store: Arc<InstrumentedObjectStore<S>>,
        cache_config: Option<TieredCacheConfig>,
        indexer_config: IndexerConfig,
    ) -> Result<Self> {
        let (cache, engine) = match cache_config {
            Some(cfg) => {
                let tiered = Arc::new(TieredCacheObjectStore::new(Arc::clone(&store), cfg)?);
                let cache_dyn: Arc<dyn CacheLayer> = tiered.clone();
                let engine = Arc::new(FloeQueryEngine::with_cache(Arc::clone(&store), cache_dyn));
                (Some(tiered), engine)
            }
            None => (None, Arc::new(FloeQueryEngine::new(Arc::clone(&store)))),
        };
        let indexer = Arc::new(BackgroundIndexer::new(Arc::clone(&store), indexer_config));
        Ok(Self {
            store,
            cache,
            engine,
            indexer,
            embedder: Arc::new(HashEmbedder::default()),
            metrics: Arc::new(ServerMetrics::default()),
            active_namespaces: Arc::new(RwLock::new(BTreeSet::new())),
        })
    }

    pub fn with_embedder(mut self, embedder: Arc<dyn Embedder>) -> Self {
        self.embedder = embedder;
        self
    }

    pub fn register_namespace(&self, ns: &str) {
        let mut guard = self
            .active_namespaces
            .write()
            .unwrap_or_else(|p| p.into_inner());
        guard.insert(ns.to_string());
    }

    pub fn unregister_namespace(&self, ns: &str) {
        let mut guard = self
            .active_namespaces
            .write()
            .unwrap_or_else(|p| p.into_inner());
        guard.remove(ns);
    }

    pub fn registered_namespaces(&self) -> Vec<String> {
        let guard = self
            .active_namespaces
            .read()
            .unwrap_or_else(|p| p.into_inner());
        guard.iter().cloned().collect()
    }

    pub fn cache_stats(&self) -> Option<CacheStatsSnapshot> {
        self.cache.as_ref().map(|c| c.cache_stats())
    }

    pub fn object_store_stats(&self) -> ObjectStoreMetricsSnapshot {
        self.store.snapshot()
    }
}
