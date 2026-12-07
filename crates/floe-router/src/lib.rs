//! Floe stateless Rendezvous-hashing router and HTTP query-node failover harness.

pub mod http;
pub mod rendezvous;

pub use http::{
    BranchRequest, DeleteRequest, DeleteResponse, ErrorResponse, HealthResponse, QueryNodeHandler,
    QueryNodeServer, RouterServer, UpsertRequest, UpsertResponse,
};
pub use rendezvous::{rendezvous_weight, NodeEndpoint, RendezvousRouter, RouterConfig};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use async_trait::async_trait;
    use floe_core::{
        ConsistencyLevel, DistanceMetric, DocId, Document, FloeError, Manifest, NamespaceSchema,
        QueryExecutionStats, QueryHit, QueryRequest, QueryResponse, Result, WalSeq,
    };

    use super::*;

    struct MockNode {
        node_id: String,
        hits_served: AtomicUsize,
        fail_requests: bool,
    }

    #[async_trait]
    impl QueryNodeHandler for MockNode {
        async fn upsert(&self, _ns: &str, docs: Vec<Document>) -> Result<WalSeq> {
            if self.fail_requests {
                return Err(FloeError::Storage("simulated 500".to_string()));
            }
            Ok(docs.len() as WalSeq)
        }

        async fn delete(&self, _ns: &str, _ids: Vec<DocId>) -> Result<WalSeq> {
            Ok(1)
        }

        async fn query(&self, req: QueryRequest) -> Result<QueryResponse> {
            if self.fail_requests {
                return Err(FloeError::Storage("simulated 500".to_string()));
            }
            if req.namespace == "invalid_missing" {
                return Err(FloeError::NotFound { key: req.namespace });
            }
            self.hits_served.fetch_add(1, Ordering::Relaxed);
            Ok(QueryResponse {
                hits: vec![QueryHit {
                    id: format!("served-by-{}", self.node_id),
                    score: 1.0,
                    attributes: None,
                    vector: None,
                }],
                stats: QueryExecutionStats::default(),
            })
        }

        async fn branch(&self, _src_ns: &str, dst_ns: &str) -> Result<Manifest> {
            Ok(Manifest {
                schema_version: 1,
                namespace: dst_ns.to_string(),
                generation: 1,
                latest_wal_seq: 0,
                indexed_wal_seq: 0,
                schema: NamespaceSchema {
                    vector_dim: 2,
                    metric: DistanceMetric::Cosine,
                    attributes: BTreeMap::new(),
                },
                active_index: None,
                parent_branch: None,
                wal_files: Vec::new(),
                retained_indexes: Vec::new(),
                retained_wals: Vec::new(),
            })
        }
    }

    fn sample_query(ns: &str) -> QueryRequest {
        QueryRequest {
            namespace: ns.to_string(),
            vector: Some(vec![1.0, 0.0]),
            text_query: None,
            filter: None,
            top_k: 5,
            n_probe: None,
            consistency: ConsistencyLevel::Strong,
            include_attributes: false,
            include_vectors: false,
        }
    }

    #[test]
    fn rendezvous_hashing_affinity_and_minimal_disruption() {
        let nodes = vec![
            NodeEndpoint {
                id: "node-a".into(),
                base_url: "http://127.0.0.1:9001".into(),
            },
            NodeEndpoint {
                id: "node-b".into(),
                base_url: "http://127.0.0.1:9002".into(),
            },
            NodeEndpoint {
                id: "node-c".into(),
                base_url: "http://127.0.0.1:9003".into(),
            },
        ];
        let router = RendezvousRouter::new(RouterConfig {
            nodes,
            ..Default::default()
        })
        .expect("router");

        // Deterministic mapping + balanced distribution across 300 namespaces
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut initial = HashMap::new();
        for i in 0..300 {
            let ns = format!("tenant-{i}");
            let chosen = router.select_node(&ns).expect("node").id;
            assert_eq!(chosen, router.select_node(&ns).expect("deterministic").id);
            *counts.entry(chosen.clone()).or_default() += 1;
            initial.insert(ns, chosen);
        }
        assert_eq!(counts.len(), 3);
        for c in counts.values() {
            assert!(*c >= 60, "expected reasonably balanced HRW, got {counts:?}");
        }

        // Removing node-b should ONLY move namespaces previously mapped to node-b.
        router.mark_unhealthy("node-b");
        for i in 0..300 {
            let ns = format!("tenant-{i}");
            let new_chosen = router.select_node(&ns).expect("node").id;
            assert_ne!(new_chosen, "node-b");
            if initial[&ns] != "node-b" {
                assert_eq!(new_chosen, initial[&ns]);
            }
        }
    }

    #[tokio::test]
    async fn three_node_http_kill_one_zero_error_failover() {
        let addr_any: SocketAddr = "127.0.0.1:0".parse().expect("addr");
        let n1 = Arc::new(MockNode {
            node_id: "node-1".into(),
            hits_served: AtomicUsize::new(0),
            fail_requests: false,
        });
        let n2 = Arc::new(MockNode {
            node_id: "node-2".into(),
            hits_served: AtomicUsize::new(0),
            fail_requests: false,
        });
        let n3 = Arc::new(MockNode {
            node_id: "node-3".into(),
            hits_served: AtomicUsize::new(0),
            fail_requests: false,
        });

        let (a1, h1) = QueryNodeServer::bind_and_serve(addr_any, n1.clone())
            .await
            .unwrap();
        let (a2, h2) = QueryNodeServer::bind_and_serve(addr_any, n2.clone())
            .await
            .unwrap();
        let (a3, h3) = QueryNodeServer::bind_and_serve(addr_any, n3.clone())
            .await
            .unwrap();

        let router = Arc::new(
            RendezvousRouter::new(RouterConfig {
                nodes: vec![
                    NodeEndpoint {
                        id: "node-1".into(),
                        base_url: format!("http://{a1}"),
                    },
                    NodeEndpoint {
                        id: "node-2".into(),
                        base_url: format!("http://{a2}"),
                    },
                    NodeEndpoint {
                        id: "node-3".into(),
                        base_url: format!("http://{a3}"),
                    },
                ],
                health_check_interval: Duration::from_millis(50),
                ..Default::default()
            })
            .unwrap(),
        );

        let (router_addr, router_handle) =
            RouterServer::bind_and_serve(addr_any, Arc::clone(&router))
                .await
                .unwrap();

        let client = reqwest::Client::new();
        let target_ns = "affinity_ns_42";
        let primary = router.select_node(target_ns).unwrap();

        // Send 5 queries via RouterServer -> all route strictly to `primary`
        for _ in 0..5 {
            let resp: QueryResponse = client
                .post(format!("http://{router_addr}/query"))
                .json(&sample_query(target_ns))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(resp.hits[0].id, format!("served-by-{}", primary.id));
        }

        // Kill the primary node!
        match primary.id.as_str() {
            "node-1" => h1.abort(),
            "node-2" => h2.abort(),
            "node-3" => h3.abort(),
            _ => unreachable!(),
        }
        tokio::time::sleep(Duration::from_millis(20)).await;

        let expected_secondary = router
            .ranked_nodes(target_ns)
            .into_iter()
            .find(|n| n.id != primary.id)
            .unwrap();

        // Immediate requests via RouterServer MUST transparently fail over with 0 errors!
        for _ in 0..5 {
            let http_resp = client
                .post(format!("http://{router_addr}/query"))
                .json(&sample_query(target_ns))
                .send()
                .await
                .unwrap();
            assert_eq!(http_resp.status(), reqwest::StatusCode::OK);
            let resp: QueryResponse = http_resp.json().await.unwrap();
            assert_eq!(
                resp.hits[0].id,
                format!("served-by-{}", expected_secondary.id)
            );
        }
        assert!(!router.is_healthy(&primary.id));

        // 4xx error is propagated without marking secondary unhealthy
        let err_resp = client
            .post(format!("http://{router_addr}/query"))
            .json(&sample_query("invalid_missing"))
            .send()
            .await
            .unwrap();
        assert_eq!(err_resp.status(), reqwest::StatusCode::NOT_FOUND);
        assert!(router.is_healthy(&expected_secondary.id));

        router_handle.abort();
        h1.abort();
        h2.abort();
        h3.abort();
    }
}
