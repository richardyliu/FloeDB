use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::time::Instant;

use axum::extract::{Path, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use floe_core::{
    validate_namespace_id, CacheStatsSnapshot, ConsistencyLevel, DocId, Document, FilterExpr,
    FloeError, FusionStrategy, IndexPointer, Manifest, NamespaceSchema, ParentBranch, QueryRequest,
    QueryResponse, TextQuery, WalSeq,
};
use floe_indexer::Indexer;
use floe_query::QueryEngine;
use floe_storage::ObjectStore;
use serde::{Deserialize, Serialize};

use crate::state::AppState;

/// Request payload for `POST /v1/namespaces/{ns}/upsert`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UpsertHttpRequest {
    pub docs: Vec<Document>,
    #[serde(default)]
    pub schema: Option<NamespaceSchema>,
}

/// Response payload for `POST /v1/namespaces/{ns}/upsert` and `/delete`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WalSeqResponse {
    pub seq: WalSeq,
}

/// Request payload for `POST /v1/namespaces/{ns}/delete`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DeleteHttpRequest {
    pub ids: Vec<DocId>,
}

/// Request payload for `POST /v1/namespaces/{ns}/query`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct QueryHttpRequest {
    #[serde(default)]
    pub vector: Option<Vec<f32>>,
    #[serde(default)]
    pub text_query: Option<TextQuery>,
    #[serde(default)]
    pub filter: Option<FilterExpr>,
    pub top_k: usize,
    #[serde(default)]
    pub n_probe: Option<usize>,
    #[serde(default)]
    pub consistency: ConsistencyLevel,
    #[serde(default)]
    pub include_attributes: bool,
    #[serde(default)]
    pub include_vectors: bool,
    #[serde(default)]
    pub fusion: Option<FusionStrategy>,
}

/// Request payload for `POST /v1/namespaces/{ns}/branch`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BranchHttpRequest {
    pub dst_namespace: String,
}

/// Response payload for `DELETE /v1/namespaces/{ns}`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DeleteBranchResponse {
    pub deleted: String,
}

/// Response payload for `POST /v1/namespaces/{ns}/index`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TriggerIndexResponse {
    pub indexed: Option<IndexPointer>,
}

/// Response payload for `GET /v1/namespaces/{ns}/stats`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NamespaceStatsResponse {
    pub namespace: String,
    pub generation: u64,
    pub latest_wal_seq: WalSeq,
    pub indexed_wal_seq: WalSeq,
    pub unindexed_wal_files: usize,
    pub active_index: Option<IndexPointer>,
    pub parent_branch: Option<ParentBranch>,
    pub schema: NamespaceSchema,
    pub cache_stats: Option<CacheStatsSnapshot>,
}

/// Response payload for `GET /health`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

pub struct ApiError(pub FloeError);

impl From<FloeError> for ApiError {
    fn from(err: FloeError) -> Self {
        Self(err)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match &self.0 {
            FloeError::NotFound { .. } => StatusCode::NOT_FOUND,
            FloeError::InvalidQuery(_) | FloeError::SchemaMismatch { .. } => {
                StatusCode::BAD_REQUEST
            }
            FloeError::NamespaceAlreadyExists(_) | FloeError::PreconditionFailed { .. } => {
                StatusCode::CONFLICT
            }
            FloeError::CorruptData { .. } | FloeError::Storage(_) | FloeError::Io(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        (
            status,
            Json(ErrorBody {
                error: self.0.to_string(),
            }),
        )
            .into_response()
    }
}

/// Builds the Axum [`Router`] exposing all Floe v1 REST, `/health`, and `/metrics` endpoints.
pub fn build_router<S: ObjectStore>(state: AppState<S>) -> Router {
    Router::new()
        .route("/health", get(health_handler::<S>))
        .route("/metrics", get(metrics_handler::<S>))
        .route("/v1/namespaces/{ns}/upsert", post(upsert_handler::<S>))
        .route("/v1/namespaces/{ns}/delete", post(delete_handler::<S>))
        .route("/v1/namespaces/{ns}/query", post(query_handler::<S>))
        .route("/v1/namespaces/{ns}/branch", post(branch_handler::<S>))
        .route("/v1/namespaces/{ns}/index", post(index_handler::<S>))
        .route("/v1/namespaces/{ns}/stats", get(stats_handler::<S>))
        .route("/v1/namespaces/{ns}", delete(delete_branch_handler::<S>))
        .with_state(state)
}

async fn health_handler<S: ObjectStore>(State(state): State<AppState<S>>) -> Json<HealthResponse> {
    state.metrics.record_http_request();
    Json(HealthResponse { status: "ok" })
}

async fn metrics_handler<S: ObjectStore>(State(state): State<AppState<S>>) -> Response {
    state.metrics.record_http_request();

    let obj = state.object_store_stats();
    let cache = state.cache_stats().unwrap_or_default();
    let http_reqs = state.metrics.http_requests_total.load(Ordering::Relaxed);
    let query_reqs = state.metrics.query_requests_total.load(Ordering::Relaxed);
    let upsert_docs = state.metrics.upsert_docs_total.load(Ordering::Relaxed);
    let delete_docs = state.metrics.delete_docs_total.load(Ordering::Relaxed);
    let branch_reqs = state.metrics.branch_requests_total.load(Ordering::Relaxed);
    let dur_sum_ms = (state
        .metrics
        .query_duration_ms_sum_micros
        .load(Ordering::Relaxed) as f64)
        / 1000.0;
    let dur_count = state
        .metrics
        .query_duration_ms_count
        .load(Ordering::Relaxed);

    let mut body = String::with_capacity(1024);
    let _ = writeln!(body, "# TYPE floe_http_requests_total counter");
    let _ = writeln!(body, "floe_http_requests_total {http_reqs}");
    let _ = writeln!(body, "# TYPE floe_query_requests_total counter");
    let _ = writeln!(body, "floe_query_requests_total {query_reqs}");
    let _ = writeln!(body, "# TYPE floe_upsert_docs_total counter");
    let _ = writeln!(body, "floe_upsert_docs_total {upsert_docs}");
    let _ = writeln!(body, "# TYPE floe_delete_docs_total counter");
    let _ = writeln!(body, "floe_delete_docs_total {delete_docs}");
    let _ = writeln!(body, "# TYPE floe_branch_requests_total counter");
    let _ = writeln!(body, "floe_branch_requests_total {branch_reqs}");
    let _ = writeln!(body, "# TYPE floe_cache_ram_hits counter");
    let _ = writeln!(body, "floe_cache_ram_hits {}", cache.ram_hits);
    let _ = writeln!(body, "# TYPE floe_cache_nvme_hits counter");
    let _ = writeln!(body, "floe_cache_nvme_hits {}", cache.nvme_hits);
    let _ = writeln!(body, "# TYPE floe_cache_obj_store_fetches counter");
    let _ = writeln!(
        body,
        "floe_cache_obj_store_fetches {}",
        cache.obj_store_fetches
    );
    let _ = writeln!(body, "# TYPE floe_cache_singleflight_coalesced counter");
    let _ = writeln!(
        body,
        "floe_cache_singleflight_coalesced {}",
        cache.singleflight_coalesced
    );
    let _ = writeln!(body, "# TYPE floe_obj_store_get_total counter");
    let _ = writeln!(body, "floe_obj_store_get_total {}", obj.get_count);
    let _ = writeln!(body, "# TYPE floe_obj_store_get_range_total counter");
    let _ = writeln!(
        body,
        "floe_obj_store_get_range_total {}",
        obj.get_range_count
    );
    let _ = writeln!(body, "# TYPE floe_obj_store_bytes_read_total counter");
    let _ = writeln!(body, "floe_obj_store_bytes_read_total {}", obj.bytes_read);
    let _ = writeln!(body, "# TYPE floe_obj_store_bytes_written_total counter");
    let _ = writeln!(
        body,
        "floe_obj_store_bytes_written_total {}",
        obj.bytes_written
    );
    let _ = writeln!(body, "# TYPE floe_query_duration_ms_sum counter");
    let _ = writeln!(body, "floe_query_duration_ms_sum {dur_sum_ms:.3}");
    let _ = writeln!(body, "# TYPE floe_query_duration_ms_count counter");
    let _ = writeln!(body, "floe_query_duration_ms_count {dur_count}");

    let mut resp = (StatusCode::OK, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

async fn upsert_handler<S: ObjectStore>(
    State(state): State<AppState<S>>,
    Path(ns): Path<String>,
    Json(req): Json<UpsertHttpRequest>,
) -> std::result::Result<Json<WalSeqResponse>, ApiError> {
    state.metrics.record_http_request();
    validate_namespace_id(&ns)?;
    if let Some(schema) = req.schema {
        state.engine.register_default_schema(&ns, schema)?;
    }
    let count = req.docs.len();
    let seq = state.engine.upsert(&ns, req.docs).await?;
    state.register_namespace(&ns);
    state.metrics.record_upsert(count);
    Ok(Json(WalSeqResponse { seq }))
}

async fn delete_handler<S: ObjectStore>(
    State(state): State<AppState<S>>,
    Path(ns): Path<String>,
    Json(req): Json<DeleteHttpRequest>,
) -> std::result::Result<Json<WalSeqResponse>, ApiError> {
    state.metrics.record_http_request();
    validate_namespace_id(&ns)?;
    let count = req.ids.len();
    let seq = state.engine.delete(&ns, req.ids).await?;
    state.metrics.record_delete(count);
    Ok(Json(WalSeqResponse { seq }))
}

async fn query_handler<S: ObjectStore>(
    State(state): State<AppState<S>>,
    Path(ns): Path<String>,
    Json(req): Json<QueryHttpRequest>,
) -> std::result::Result<Json<QueryResponse>, ApiError> {
    state.metrics.record_http_request();
    validate_namespace_id(&ns)?;

    let t0 = Instant::now();
    let query_req = QueryRequest {
        namespace: ns,
        vector: req.vector,
        text_query: req.text_query,
        filter: req.filter,
        top_k: req.top_k,
        n_probe: req.n_probe,
        consistency: req.consistency,
        include_attributes: req.include_attributes,
        include_vectors: req.include_vectors,
    };

    let res = match req.fusion {
        Some(strategy) => {
            let engine = (*state.engine).clone().with_fusion_strategy(strategy);
            engine.query(query_req).await?
        }
        None => state.engine.query(query_req).await?,
    };

    let micros = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
    state.metrics.record_query(micros);
    Ok(Json(res))
}

async fn branch_handler<S: ObjectStore>(
    State(state): State<AppState<S>>,
    Path(src_ns): Path<String>,
    Json(req): Json<BranchHttpRequest>,
) -> std::result::Result<(StatusCode, Json<Manifest>), ApiError> {
    state.metrics.record_http_request();
    let manifest = state.engine.branch(&src_ns, &req.dst_namespace).await?;
    state.register_namespace(&req.dst_namespace);
    state.metrics.record_branch();
    Ok((StatusCode::CREATED, Json(manifest)))
}

async fn delete_branch_handler<S: ObjectStore>(
    State(state): State<AppState<S>>,
    Path(ns): Path<String>,
) -> std::result::Result<Json<DeleteBranchResponse>, ApiError> {
    state.metrics.record_http_request();
    state.engine.delete_branch(&ns).await?;
    state.unregister_namespace(&ns);
    Ok(Json(DeleteBranchResponse { deleted: ns }))
}

async fn index_handler<S: ObjectStore>(
    State(state): State<AppState<S>>,
    Path(ns): Path<String>,
) -> std::result::Result<Json<TriggerIndexResponse>, ApiError> {
    state.metrics.record_http_request();
    validate_namespace_id(&ns)?;
    let indexed = state.indexer.index_namespace(&ns).await?;
    Ok(Json(TriggerIndexResponse { indexed }))
}

async fn stats_handler<S: ObjectStore>(
    State(state): State<AppState<S>>,
    Path(ns): Path<String>,
) -> std::result::Result<Json<NamespaceStatsResponse>, ApiError> {
    state.metrics.record_http_request();
    let manifest = state.engine.namespace_stats(&ns).await?;
    let unindexed_wal_files = manifest
        .wal_files
        .iter()
        .filter(|w| w.seq > manifest.indexed_wal_seq)
        .count();
    Ok(Json(NamespaceStatsResponse {
        namespace: manifest.namespace,
        generation: manifest.generation,
        latest_wal_seq: manifest.latest_wal_seq,
        indexed_wal_seq: manifest.indexed_wal_seq,
        unindexed_wal_files,
        active_index: manifest.active_index,
        parent_branch: manifest.parent_branch,
        schema: manifest.schema,
        cache_stats: state.cache_stats(),
    }))
}
