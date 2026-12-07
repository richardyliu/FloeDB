use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use floe_core::{
    DocId, Document, FloeError, Manifest, NamespaceId, QueryRequest, QueryResponse, Result, WalSeq,
};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;

use crate::rendezvous::{NodeEndpoint, RendezvousRouter};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertRequest {
    pub namespace: NamespaceId,
    pub docs: Vec<Document>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpsertResponse {
    pub seq: WalSeq,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteRequest {
    pub namespace: NamespaceId,
    pub ids: Vec<DocId>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteResponse {
    pub seq: WalSeq,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchRequest {
    pub src_namespace: NamespaceId,
    pub dst_namespace: NamespaceId,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub code: String,
    pub message: String,
}

/// Backend trait implemented by a local query node (wrapping `QueryEngine`).
#[async_trait]
pub trait QueryNodeHandler: Send + Sync + 'static {
    async fn upsert(&self, ns: &str, docs: Vec<Document>) -> Result<WalSeq>;
    async fn delete(&self, ns: &str, ids: Vec<DocId>) -> Result<WalSeq>;
    async fn query(&self, req: QueryRequest) -> Result<QueryResponse>;
    async fn branch(&self, src_ns: &str, dst_ns: &str) -> Result<Manifest>;
}

struct HttpFloeError(FloeError);

impl From<FloeError> for HttpFloeError {
    fn from(err: FloeError) -> Self {
        Self(err)
    }
}

impl IntoResponse for HttpFloeError {
    fn into_response(self) -> Response {
        let (status, code, message) = match self.0 {
            FloeError::NotFound { key } => (StatusCode::NOT_FOUND, "not_found", key),
            FloeError::InvalidQuery(msg) => (StatusCode::BAD_REQUEST, "invalid_query", msg),
            FloeError::SchemaMismatch { reason, .. } => {
                (StatusCode::BAD_REQUEST, "schema_mismatch", reason)
            }
            FloeError::NamespaceAlreadyExists(ns) => {
                (StatusCode::CONFLICT, "namespace_already_exists", ns)
            }
            FloeError::PreconditionFailed { key, .. } => {
                (StatusCode::CONFLICT, "precondition_failed", key)
            }
            FloeError::CorruptData { reason, .. } => {
                (StatusCode::INTERNAL_SERVER_ERROR, "corrupt_data", reason)
            }
            FloeError::Storage(msg) => (StatusCode::INTERNAL_SERVER_ERROR, "storage_error", msg),
            FloeError::Io(e) => (StatusCode::INTERNAL_SERVER_ERROR, "io_error", e.to_string()),
        };
        (
            status,
            Json(ErrorResponse {
                code: code.to_string(),
                message,
            }),
        )
            .into_response()
    }
}

/// Minimal HTTP query-node harness wrapping [`QueryNodeHandler`] for Step 3 multi-process
/// / multi-node failover testing before Step 6 `floe-server`.
pub struct QueryNodeServer;

impl QueryNodeServer {
    pub fn app(handler: Arc<dyn QueryNodeHandler>) -> Router {
        Router::new()
            .route("/health", get(node_health))
            .route("/query", post(node_query))
            .route("/upsert", post(node_upsert))
            .route("/delete", post(node_delete))
            .route("/branch", post(node_branch))
            .with_state(handler)
    }

    pub async fn bind_and_serve(
        addr: SocketAddr,
        handler: Arc<dyn QueryNodeHandler>,
    ) -> Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
        let listener = TcpListener::bind(addr).await?;
        let local_addr = listener.local_addr()?;
        let app = Self::app(handler);
        let handle = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app).await {
                tracing::error!(error = %e, "query node HTTP server exited with error");
            }
        });
        Ok((local_addr, handle))
    }

    pub async fn serve(addr: SocketAddr, handler: Arc<dyn QueryNodeHandler>) -> Result<()> {
        let listener = TcpListener::bind(addr).await?;
        axum::serve(listener, Self::app(handler))
            .await
            .map_err(FloeError::Io)
    }
}

async fn node_health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
    })
}

async fn node_query(
    State(handler): State<Arc<dyn QueryNodeHandler>>,
    Json(req): Json<QueryRequest>,
) -> std::result::Result<Json<QueryResponse>, HttpFloeError> {
    let resp = handler.query(req).await?;
    Ok(Json(resp))
}

async fn node_upsert(
    State(handler): State<Arc<dyn QueryNodeHandler>>,
    Json(req): Json<UpsertRequest>,
) -> std::result::Result<Json<UpsertResponse>, HttpFloeError> {
    let seq = handler.upsert(&req.namespace, req.docs).await?;
    Ok(Json(UpsertResponse { seq }))
}

async fn node_delete(
    State(handler): State<Arc<dyn QueryNodeHandler>>,
    Json(req): Json<DeleteRequest>,
) -> std::result::Result<Json<DeleteResponse>, HttpFloeError> {
    let seq = handler.delete(&req.namespace, req.ids).await?;
    Ok(Json(DeleteResponse { seq }))
}

async fn node_branch(
    State(handler): State<Arc<dyn QueryNodeHandler>>,
    Json(req): Json<BranchRequest>,
) -> std::result::Result<Json<Manifest>, HttpFloeError> {
    let manifest = handler
        .branch(&req.src_namespace, &req.dst_namespace)
        .await?;
    Ok(Json(manifest))
}

/// Stateless HTTP Rendezvous-hashing reverse proxy forwarding namespace requests to healthy
/// [`QueryNodeServer`] instances with transparent failover.
pub struct RouterServer;

impl RouterServer {
    pub fn app(router: Arc<RendezvousRouter>) -> Router {
        Router::new()
            .route("/health", get(router_health))
            .route("/route/{ns}", get(router_select))
            .route("/query", post(router_query))
            .route("/upsert", post(router_upsert))
            .route("/delete", post(router_delete))
            .route("/branch", post(router_branch))
            .with_state(router)
    }

    pub async fn bind_and_serve(
        addr: SocketAddr,
        router: Arc<RendezvousRouter>,
    ) -> Result<(SocketAddr, tokio::task::JoinHandle<()>)> {
        let listener = TcpListener::bind(addr).await?;
        let local_addr = listener.local_addr()?;
        let app = Self::app(router);
        let handle = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app).await {
                tracing::error!(error = %e, "router HTTP server exited with error");
            }
        });
        Ok((local_addr, handle))
    }

    pub async fn serve(addr: SocketAddr, router: Arc<RendezvousRouter>) -> Result<()> {
        let listener = TcpListener::bind(addr).await?;
        axum::serve(listener, Self::app(router))
            .await
            .map_err(FloeError::Io)
    }
}

async fn router_health(
    State(router): State<Arc<RendezvousRouter>>,
) -> (StatusCode, Json<HealthResponse>) {
    if router.healthy_nodes().is_empty() {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse {
                status: "degraded".to_string(),
            }),
        )
    } else {
        (
            StatusCode::OK,
            Json(HealthResponse {
                status: "ok".to_string(),
            }),
        )
    }
}

async fn router_select(
    State(router): State<Arc<RendezvousRouter>>,
    Path(ns): Path<String>,
) -> std::result::Result<Json<NodeEndpoint>, HttpFloeError> {
    router
        .select_node(&ns)
        .map(Json)
        .ok_or_else(|| HttpFloeError(FloeError::Storage("no healthy query nodes".to_string())))
}

async fn router_query(
    State(router): State<Arc<RendezvousRouter>>,
    Json(req): Json<QueryRequest>,
) -> std::result::Result<Json<QueryResponse>, HttpFloeError> {
    let resp = router.forward_query(&req).await?;
    Ok(Json(resp))
}

async fn router_upsert(
    State(router): State<Arc<RendezvousRouter>>,
    Json(req): Json<UpsertRequest>,
) -> std::result::Result<Json<UpsertResponse>, HttpFloeError> {
    let resp = router.forward_upsert(&req).await?;
    Ok(Json(resp))
}

async fn router_delete(
    State(router): State<Arc<RendezvousRouter>>,
    Json(req): Json<DeleteRequest>,
) -> std::result::Result<Json<DeleteResponse>, HttpFloeError> {
    let resp = router.forward_delete(&req).await?;
    Ok(Json(resp))
}

async fn router_branch(
    State(router): State<Arc<RendezvousRouter>>,
    Json(req): Json<BranchRequest>,
) -> std::result::Result<Json<Manifest>, HttpFloeError> {
    let resp = router.forward_branch(&req).await?;
    Ok(Json(resp))
}
