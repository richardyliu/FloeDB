use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use floe_core::{FloeError, Manifest, QueryRequest, QueryResponse, Result};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};

use crate::http::{
    BranchRequest, DeleteRequest, DeleteResponse, ErrorResponse, UpsertRequest, UpsertResponse,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeEndpoint {
    pub id: String,
    pub base_url: String,
}

#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub nodes: Vec<NodeEndpoint>,
    pub health_check_interval: Duration,
    pub request_timeout: Duration,
    pub connect_timeout: Duration,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            health_check_interval: Duration::from_millis(500),
            request_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(1),
        }
    }
}

#[derive(Debug)]
struct NodeState {
    endpoint: NodeEndpoint,
    healthy: AtomicBool,
}

/// Stateless Highest Random Weight (Rendezvous) hashing router for namespace cache affinity
/// with active health probing and immediate passive failover.
#[derive(Debug)]
pub struct RendezvousRouter {
    nodes: Vec<NodeState>,
    client: reqwest::Client,
    health_check_interval: Duration,
}

/// Deterministic 64-bit Rendezvous weight for `(node_id, namespace_id)`.
pub fn rendezvous_weight(node_id: &str, namespace_id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in node_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h ^= 0xff;
    h = h.wrapping_mul(0x0100_0000_01b3);
    for &b in namespace_id.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // SplitMix64 avalanche mixing
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

impl RendezvousRouter {
    pub fn new(config: RouterConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .build()
            .map_err(|e| FloeError::Storage(format!("failed to build HTTP client: {e}")))?;

        let nodes = config
            .nodes
            .into_iter()
            .map(|mut ep| {
                ep.base_url = ep.base_url.trim_end_matches('/').to_string();
                NodeState {
                    endpoint: ep,
                    healthy: AtomicBool::new(true),
                }
            })
            .collect();

        Ok(Self {
            nodes,
            client,
            health_check_interval: config.health_check_interval,
        })
    }

    /// Returns all nodes ordered descending by Rendezvous weight for `namespace_id`.
    pub fn ranked_nodes(&self, namespace_id: &str) -> Vec<NodeEndpoint> {
        let mut scored: Vec<(u64, &NodeEndpoint)> = self
            .nodes
            .iter()
            .map(|n| (rendezvous_weight(&n.endpoint.id, namespace_id), &n.endpoint))
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
        scored.into_iter().map(|(_, ep)| ep.clone()).collect()
    }

    /// Returns healthy nodes ordered descending by Rendezvous weight for `namespace_id`.
    pub fn ranked_healthy_nodes(&self, namespace_id: &str) -> Vec<NodeEndpoint> {
        let mut scored: Vec<(u64, &NodeEndpoint)> = self
            .nodes
            .iter()
            .filter(|n| n.healthy.load(Ordering::Relaxed))
            .map(|n| (rendezvous_weight(&n.endpoint.id, namespace_id), &n.endpoint))
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
        scored.into_iter().map(|(_, ep)| ep.clone()).collect()
    }

    /// Selects the primary healthy node for `namespace_id` via Rendezvous hashing.
    pub fn select_node(&self, namespace_id: &str) -> Option<NodeEndpoint> {
        self.ranked_healthy_nodes(namespace_id).into_iter().next()
    }

    pub fn healthy_nodes(&self) -> Vec<NodeEndpoint> {
        self.nodes
            .iter()
            .filter(|n| n.healthy.load(Ordering::Relaxed))
            .map(|n| n.endpoint.clone())
            .collect()
    }

    pub fn all_nodes(&self) -> Vec<NodeEndpoint> {
        self.nodes.iter().map(|n| n.endpoint.clone()).collect()
    }

    pub fn is_healthy(&self, node_id: &str) -> bool {
        self.nodes
            .iter()
            .find(|n| n.endpoint.id == node_id)
            .is_some_and(|n| n.healthy.load(Ordering::Relaxed))
    }

    pub fn mark_unhealthy(&self, node_id: &str) {
        if let Some(n) = self.nodes.iter().find(|n| n.endpoint.id == node_id) {
            n.healthy.store(false, Ordering::Relaxed);
        }
    }

    pub fn mark_healthy(&self, node_id: &str) {
        if let Some(n) = self.nodes.iter().find(|n| n.endpoint.id == node_id) {
            n.healthy.store(true, Ordering::Relaxed);
        }
    }

    /// Probes `/health` on every configured node once and updates health state.
    pub async fn check_all_health(&self) {
        for node in &self.nodes {
            let url = format!("{}/health", node.endpoint.base_url);
            let ok = match self.client.get(&url).send().await {
                Ok(resp) => resp.status().is_success(),
                Err(_) => false,
            };
            let prev = node.healthy.swap(ok, Ordering::Relaxed);
            if prev && !ok {
                tracing::warn!(node_id = %node.endpoint.id, "query node failed health check");
            } else if !prev && ok {
                tracing::info!(node_id = %node.endpoint.id, "query node recovered health check");
            }
        }
    }

    /// Spawns a background periodic health check loop.
    pub fn spawn_health_checks(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let router = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(router.health_check_interval);
            loop {
                ticker.tick().await;
                router.check_all_health().await;
            }
        })
    }

    pub async fn forward_query(&self, req: &QueryRequest) -> Result<QueryResponse> {
        self.forward_post(&req.namespace, "/query", req).await
    }

    pub async fn forward_upsert(&self, req: &UpsertRequest) -> Result<UpsertResponse> {
        self.forward_post(&req.namespace, "/upsert", req).await
    }

    pub async fn forward_delete(&self, req: &DeleteRequest) -> Result<DeleteResponse> {
        self.forward_post(&req.namespace, "/delete", req).await
    }

    pub async fn forward_branch(&self, req: &BranchRequest) -> Result<Manifest> {
        self.forward_post(&req.src_namespace, "/branch", req).await
    }

    async fn forward_post<Req, Resp>(&self, namespace: &str, path: &str, body: &Req) -> Result<Resp>
    where
        Req: Serialize + ?Sized,
        Resp: for<'de> Deserialize<'de>,
    {
        if self.nodes.is_empty() {
            return Err(FloeError::Storage(
                "router has no configured query nodes".to_string(),
            ));
        }

        let mut candidates = self.ranked_healthy_nodes(namespace);
        if candidates.is_empty() {
            candidates = self.ranked_nodes(namespace);
        }

        let mut last_err = None;
        for ep in candidates {
            let url = format!("{}{path}", ep.base_url);
            match self.client.post(&url).json(body).send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        self.mark_healthy(&ep.id);
                        return resp.json::<Resp>().await.map_err(|e| {
                            FloeError::Storage(format!(
                                "invalid JSON response from node '{}': {e}",
                                ep.id
                            ))
                        });
                    }
                    if status.is_server_error() {
                        self.mark_unhealthy(&ep.id);
                        let msg = format!("node '{}' returned HTTP {}", ep.id, status);
                        tracing::warn!(node_id = %ep.id, %status, "upstream 5xx; failing over");
                        last_err = Some(msg);
                        continue;
                    }
                    // 4xx client error is authoritative and must not fail over.
                    return Err(decode_client_error(status, resp).await);
                }
                Err(e) => {
                    self.mark_unhealthy(&ep.id);
                    let msg = format!("transport error to node '{}': {e}", ep.id);
                    tracing::warn!(node_id = %ep.id, error = %e, "node unreachable; failing over");
                    last_err = Some(msg);
                }
            }
        }

        Err(FloeError::Storage(
            last_err.unwrap_or_else(|| "all query nodes failed".to_string()),
        ))
    }
}

async fn decode_client_error(status: StatusCode, resp: reqwest::Response) -> FloeError {
    if let Ok(err_body) = resp.json::<ErrorResponse>().await {
        return match err_body.code.as_str() {
            "not_found" => FloeError::NotFound {
                key: err_body.message,
            },
            "invalid_query" => FloeError::InvalidQuery(err_body.message),
            "schema_mismatch" => FloeError::SchemaMismatch {
                namespace: String::new(),
                reason: err_body.message,
            },
            "namespace_already_exists" => FloeError::NamespaceAlreadyExists(err_body.message),
            "precondition_failed" => FloeError::PreconditionFailed {
                key: err_body.message,
                expected: None,
            },
            "corrupt_data" => FloeError::CorruptData {
                key: String::new(),
                reason: err_body.message,
            },
            _ => FloeError::Storage(format!("HTTP {status}: {}", err_body.message)),
        };
    }
    FloeError::Storage(format!("query node returned HTTP {status}"))
}
