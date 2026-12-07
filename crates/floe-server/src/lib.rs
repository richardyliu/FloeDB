//! Floe HTTP JSON API, Prometheus metrics, and MCP server.

pub mod embed;
pub mod http;
pub mod mcp;
pub mod state;

pub use embed::{
    build_embedder, resolve_ollama_embed_url, resolve_openai_embeddings_url, EmbedProviderKind,
    Embedder, EmbedderCliConfig, HashEmbedder, OllamaConfig, OllamaEmbedder, OpenAiCompatConfig,
    OpenAiCompatEmbedder,
};
pub use http::{
    build_router, BranchHttpRequest, DeleteBranchResponse, DeleteHttpRequest, HealthResponse,
    NamespaceStatsResponse, QueryHttpRequest, TriggerIndexResponse, UpsertHttpRequest,
    WalSeqResponse,
};
pub use mcp::{
    embed_code_text, handle_jsonrpc_request, serve_mcp_stdio, serve_mcp_streams, MCP_EMBEDDING_DIM,
};
pub use state::{AppState, ServerMetrics};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use floe_cache::TieredCacheConfig;
    use floe_core::{
        AttrValue, AttributeSchema, AttributeType, ConsistencyLevel, DistanceMetric, Document,
        FilterExpr, FusionStrategy, NamespaceSchema, QueryResponse, TextQuery,
    };
    use floe_indexer::IndexerConfig;
    use floe_storage::InMemoryObjectStore;
    use serde_json::{json, Value};
    use tempfile::tempdir;
    use tokio::io::BufReader;

    use super::*;

    fn test_schema() -> NamespaceSchema {
        let mut attributes = BTreeMap::new();
        attributes.insert(
            "body".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: false,
                fts: true,
            },
        );
        attributes.insert(
            "tenant".to_string(),
            AttributeSchema {
                attr_type: AttributeType::String,
                filterable: true,
                fts: false,
            },
        );
        NamespaceSchema {
            vector_dim: 4,
            metric: DistanceMetric::Cosine,
            attributes,
        }
    }

    fn doc(id: &str, vector: Vec<f32>, body: &str, tenant: &str) -> Document {
        let mut attributes = BTreeMap::new();
        attributes.insert("body".to_string(), AttrValue::String(body.to_string()));
        attributes.insert("tenant".to_string(), AttrValue::String(tenant.to_string()));
        Document {
            id: id.to_string(),
            vector,
            attributes,
        }
    }

    #[tokio::test]
    async fn http_rest_api_full_lifecycle_branch_delete_stats_and_metrics() {
        let state = AppState::new(
            InMemoryObjectStore::new(),
            Some(TieredCacheConfig::default()),
            IndexerConfig::default(),
        )
        .unwrap();
        let router = build_router(state);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // 1. Health check
        let health: Value = client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["status"], "ok");

        // 2. Upsert docs with schema
        let upsert_resp = client
            .post(format!("{base}/v1/namespaces/docs_ns/upsert"))
            .json(&json!({
                "schema": test_schema(),
                "docs": [
                    doc("d1", vec![1.0, 0.0, 0.0, 0.0], "rust storage wal", "acme"),
                    doc("d2", vec![0.0, 1.0, 0.0, 0.0], "python cache", "beta"),
                    doc("d3", vec![0.9, 0.1, 0.0, 0.0], "rust hybrid bm25", "acme"),
                ]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(upsert_resp.status(), reqwest::StatusCode::OK);
        let upsert_json: Value = upsert_resp.json().await.unwrap();
        assert_eq!(upsert_json["seq"], 1);

        // 3. Trigger indexing
        let idx_resp = client
            .post(format!("{base}/v1/namespaces/docs_ns/index"))
            .send()
            .await
            .unwrap();
        assert_eq!(idx_resp.status(), reqwest::StatusCode::OK);
        let idx_json: Value = idx_resp.json().await.unwrap();
        assert!(idx_json["indexed"].is_object());

        // 4. Hybrid query + filter
        let query_resp = client
            .post(format!("{base}/v1/namespaces/docs_ns/query"))
            .json(&json!({
                "vector": [1.0, 0.0, 0.0, 0.0],
                "text_query": TextQuery { field: "body".into(), query: "rust".into(), boost: None },
                "filter": FilterExpr::Eq("tenant".into(), AttrValue::String("acme".into())),
                "top_k": 5,
                "consistency": ConsistencyLevel::Strong,
                "include_attributes": true,
                "include_vectors": false,
                "fusion": FusionStrategy::Rrf { k: 60.0 }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(query_resp.status(), reqwest::StatusCode::OK);
        let qr: QueryResponse = query_resp.json().await.unwrap();
        assert_eq!(qr.hits.len(), 2);
        assert_eq!(qr.hits[0].id, "d1");

        // 5. Branch -> write/delete on branch -> parent unaffected
        let branch_resp = client
            .post(format!("{base}/v1/namespaces/docs_ns/branch"))
            .json(&json!({ "dst_namespace": "docs_branch" }))
            .send()
            .await
            .unwrap();
        assert_eq!(branch_resp.status(), reqwest::StatusCode::CREATED);

        let del_resp = client
            .post(format!("{base}/v1/namespaces/docs_branch/delete"))
            .json(&json!({ "ids": ["d1"] }))
            .send()
            .await
            .unwrap();
        assert_eq!(del_resp.status(), reqwest::StatusCode::OK);

        let branch_q: QueryResponse = client
            .post(format!("{base}/v1/namespaces/docs_branch/query"))
            .json(&json!({
                "vector": [1.0, 0.0, 0.0, 0.0],
                "top_k": 5
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!branch_q.hits.iter().any(|h| h.id == "d1"));

        let parent_q: QueryResponse = client
            .post(format!("{base}/v1/namespaces/docs_ns/query"))
            .json(&json!({
                "vector": [1.0, 0.0, 0.0, 0.0],
                "top_k": 5
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(parent_q.hits.iter().any(|h| h.id == "d1"));

        // 6. Stats & Delete branch
        let stats_resp: NamespaceStatsResponse = client
            .get(format!("{base}/v1/namespaces/docs_ns/stats"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stats_resp.namespace, "docs_ns");
        assert_eq!(stats_resp.latest_wal_seq, 1);
        assert_eq!(stats_resp.indexed_wal_seq, 1);
        assert!(stats_resp.cache_stats.is_some());

        let del_branch = client
            .delete(format!("{base}/v1/namespaces/docs_branch"))
            .send()
            .await
            .unwrap();
        assert_eq!(del_branch.status(), reqwest::StatusCode::OK);
        let branch_stats_after = client
            .get(format!("{base}/v1/namespaces/docs_branch/stats"))
            .send()
            .await
            .unwrap();
        assert_eq!(branch_stats_after.status(), reqwest::StatusCode::NOT_FOUND);

        // 7. Prometheus /metrics
        let metrics_resp = client.get(format!("{base}/metrics")).send().await.unwrap();
        assert_eq!(metrics_resp.status(), reqwest::StatusCode::OK);
        let ct = metrics_resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(ct.starts_with("text/plain"));
        let metrics_text = metrics_resp.text().await.unwrap();
        assert!(metrics_text.contains("floe_http_requests_total"));
        assert!(metrics_text.contains("floe_query_requests_total 3"));
        assert!(metrics_text.contains("floe_upsert_docs_total 3"));
        assert!(metrics_text.contains("floe_delete_docs_total 1"));
        assert!(metrics_text.contains("floe_branch_requests_total 1"));
        assert!(metrics_text.contains("floe_obj_store_get_total"));

        server_handle.abort();
    }

    #[tokio::test]
    async fn mcp_stdio_protocol_index_search_and_branching() {
        let dir = tempdir().unwrap();
        let src_dir = dir.path().join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(dir.path().join(".git")).unwrap();
        std::fs::write(dir.path().join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        std::fs::write(
            src_dir.join("wal.rs"),
            "pub fn commit_wal_segment(seq: u64) -> u64 {\n    // group commit cas retry\n    seq + 1\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("README.md"),
            "# Floe Storage\nObject storage vector and BM25 hybrid search.\n",
        )
        .unwrap();

        let state =
            AppState::new(InMemoryObjectStore::new(), None, IndexerConfig::default()).unwrap();

        let requests = vec![
            json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized", "params": {} }),
            json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "index_directory",
                    "arguments": {
                        "path": dir.path().to_string_lossy(),
                        "namespace": "repo_main"
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "search_codebase",
                    "arguments": {
                        "namespace": "repo_main",
                        "query": "group commit cas retry",
                        "top_k": 3,
                        "language": "rust"
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "create_branch",
                    "arguments": {
                        "src_namespace": "repo_main",
                        "dst_namespace": "repo_feat"
                    }
                }
            }),
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "delete_branch",
                    "arguments": { "namespace": "repo_feat" }
                }
            }),
        ];

        let input_str: String = requests.into_iter().map(|v| format!("{v}\n")).collect();
        let mut output_buf = Vec::new();
        serve_mcp_streams(
            state.clone(),
            BufReader::new(input_str.as_bytes()),
            &mut output_buf,
        )
        .await
        .unwrap();

        let out_str = String::from_utf8(output_buf).unwrap();
        let lines: Vec<Value> = out_str
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // Notification produced no output -> 6 responses for ids 1..=6.
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[1]["result"]["tools"].as_array().unwrap().len(), 4);

        // index_directory result
        let idx_text = lines[2]["result"]["content"][0]["text"].as_str().unwrap();
        let idx_payload: Value = serde_json::from_str(idx_text).unwrap();
        assert_eq!(idx_payload["files_indexed"], 2); // .git/HEAD skipped!
        assert_eq!(idx_payload["chunks_indexed"], 2);

        // search_codebase result
        let search_text = lines[3]["result"]["content"][0]["text"].as_str().unwrap();
        let search_payload: Value = serde_json::from_str(search_text).unwrap();
        let hits = search_payload["hits"].as_array().unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0]["file_path"], "src/wal.rs");
        assert_eq!(hits[0]["language"], "rust");

        // create_branch and delete_branch
        assert_eq!(lines[4]["result"]["isError"], false);
        assert_eq!(lines[5]["result"]["isError"], false);
        assert!(matches!(
            state.engine.namespace_stats("repo_feat").await,
            Err(floe_core::FloeError::NotFound { .. })
        ));
    }

    #[tokio::test]
    async fn mcp_index_directory_empty_dir_returns_zero_chunks_cleanly() {
        let empty_dir = tempdir().unwrap();
        let state =
            AppState::new(InMemoryObjectStore::new(), None, IndexerConfig::default()).unwrap();

        let req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "index_directory",
                "arguments": {
                    "path": empty_dir.path().to_string_lossy(),
                    "namespace": "empty_repo"
                }
            }
        });
        let resp_str = handle_jsonrpc_request(&state, &req.to_string())
            .await
            .unwrap();
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["result"]["isError"], false);
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let payload: Value = serde_json::from_str(text).unwrap();
        assert_eq!(payload["files_indexed"], 0);
        assert_eq!(payload["chunks_indexed"], 0);
        assert_eq!(payload["wal_seq"], 0);
        assert!(payload["index_id"].is_null());
        assert_eq!(payload["embed_provider"], "hash");
        assert_eq!(payload["embed_dim"], MCP_EMBEDDING_DIM);
    }

    #[tokio::test]
    async fn openai_compat_embedder_batching_reordering_auth_and_429_retry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        use axum::extract::State;
        use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
        use axum::response::IntoResponse;
        use axum::routing::post;
        use axum::{Json, Router};

        #[derive(Clone)]
        struct MockState {
            calls: Arc<AtomicUsize>,
            expected_auth: String,
        }

        async fn mock_embeddings(
            State(state): State<MockState>,
            headers: HeaderMap,
            Json(body): Json<Value>,
        ) -> impl IntoResponse {
            let auth = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            assert_eq!(auth, state.expected_auth);
            assert_eq!(body["model"], "text-embedding-3-small");
            assert_eq!(body["dimensions"], 768);

            let call_num = state.calls.fetch_add(1, Ordering::SeqCst);
            if call_num < 2 {
                let mut resp = (
                    StatusCode::TOO_MANY_REQUESTS,
                    Json(json!({ "error": "rate limited" })),
                )
                    .into_response();
                resp.headers_mut()
                    .insert(header::RETRY_AFTER, HeaderValue::from_static("0"));
                return resp;
            }

            let inputs = body["input"].as_array().unwrap();
            // Return items in reversed/shuffled index order to verify reordering by `index`.
            let mut data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .map(|(idx, text_val)| {
                    let text = text_val.as_str().unwrap();
                    json!({
                        "index": idx,
                        "embedding": embed_code_text(text, 768),
                    })
                })
                .collect();
            data.reverse();

            (StatusCode::OK, Json(json!({ "data": data }))).into_response()
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route("/v1/embeddings", post(mock_embeddings))
            .with_state(MockState {
                calls: Arc::clone(&calls),
                expected_auth: "Bearer test-secret-key".to_string(),
            });

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let embedder = OpenAiCompatEmbedder::new(OpenAiCompatConfig {
            base_url: format!("http://{addr}"),
            model: "text-embedding-3-small".to_string(),
            dim: 768,
            api_key: Some("test-secret-key".to_string()),
            batch_size: 3,
            max_concurrency: 2,
            max_retries: 4,
            base_retry_delay: Duration::from_millis(10),
            send_dimensions: true,
        })
        .unwrap();

        assert_eq!(embedder.provider_name(), "openai-compat");
        assert_eq!(embedder.dim(), 768);

        let texts: Vec<String> = (0..10)
            .map(|i| format!("rust fn chunk_{i} wal group commit cas retry"))
            .collect();
        let vectors = embedder.embed_batch(&texts).await.unwrap();

        assert_eq!(vectors.len(), texts.len());
        for (text, vec) in texts.iter().zip(&vectors) {
            assert_eq!(vec.len(), 768);
            assert_eq!(vec, &embed_code_text(text, 768));
        }
        // 4 batches (sizes 3, 3, 3, 1) + 2 initial 429 retries = 6 HTTP calls.
        assert_eq!(calls.load(Ordering::SeqCst), 6);

        handle.abort();
    }

    #[tokio::test]
    async fn ollama_embedder_batch_api_embed_768d() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Duration;

        use axum::extract::State;
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use axum::routing::post;
        use axum::{Json, Router};

        #[derive(Clone)]
        struct OllamaMockState {
            calls: Arc<AtomicUsize>,
            dim: usize,
        }

        async fn mock_ollama_embed(
            State(state): State<OllamaMockState>,
            Json(body): Json<Value>,
        ) -> impl IntoResponse {
            assert_eq!(body["model"], "nomic-embed-text");
            state.calls.fetch_add(1, Ordering::SeqCst);
            let inputs = body["input"].as_array().unwrap();
            let embeddings: Vec<Vec<f32>> = inputs
                .iter()
                .map(|v| embed_code_text(v.as_str().unwrap(), state.dim))
                .collect();
            (StatusCode::OK, Json(json!({ "embeddings": embeddings })))
        }

        // 1. Happy path: 768d batching
        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route("/api/embed", post(mock_ollama_embed))
            .with_state(OllamaMockState {
                calls: Arc::clone(&calls),
                dim: 768,
            });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let embedder = OllamaEmbedder::new(OllamaConfig {
            base_url: format!("http://{addr}"),
            model: "nomic-embed-text".to_string(),
            dim: 768,
            batch_size: 2,
            max_concurrency: 2,
            max_retries: 2,
            base_retry_delay: Duration::from_millis(10),
        })
        .unwrap();
        assert_eq!(embedder.provider_name(), "ollama");
        assert_eq!(embedder.dim(), 768);

        let texts: Vec<String> = (0..5)
            .map(|i| format!("ollama semantic snippet #{i} spfresh ivf centroids"))
            .collect();
        let vectors = embedder.embed_batch(&texts).await.unwrap();
        assert_eq!(vectors.len(), 5);
        for (text, vec) in texts.iter().zip(&vectors) {
            assert_eq!(vec.len(), 768);
            assert_eq!(vec, &embed_code_text(text, 768));
        }
        assert_eq!(calls.load(Ordering::SeqCst), 3); // 5 texts / batch_size 2 -> 3 requests
        handle.abort();

        // 2. Dimension validation: server returns 128d while embedder expects 768d
        let bad_app = Router::new()
            .route("/api/embed", post(mock_ollama_embed))
            .with_state(OllamaMockState {
                calls: Arc::new(AtomicUsize::new(0)),
                dim: 128,
            });
        let bad_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bad_addr = bad_listener.local_addr().unwrap();
        let bad_handle = tokio::spawn(async move {
            axum::serve(bad_listener, bad_app).await.unwrap();
        });

        let bad_embedder = OllamaEmbedder::new(OllamaConfig {
            base_url: format!("http://{bad_addr}"),
            dim: 768,
            ..Default::default()
        })
        .unwrap();
        let err = bad_embedder
            .embed_batch(&["test dim mismatch".to_string()])
            .await
            .unwrap_err();
        let err_msg = err.to_string().to_ascii_lowercase();
        assert!(
            err_msg.contains("dimension mismatch")
                && err_msg.contains("768")
                && err_msg.contains("128"),
            "unexpected dim mismatch error: {err}"
        );
        bad_handle.abort();
    }

    #[tokio::test]
    async fn mcp_dimension_mismatch_rejected_cleanly() {
        use std::sync::Arc;

        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("lib.rs"),
            "pub fn wal_commit() -> u64 { 42 }\n",
        )
        .unwrap();

        let state_128 =
            AppState::new(InMemoryObjectStore::new(), None, IndexerConfig::default()).unwrap();

        let idx_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "index_directory",
                "arguments": {
                    "path": dir.path().to_string_lossy(),
                    "namespace": "dim_mismatch_ns"
                }
            }
        });
        let resp_str = handle_jsonrpc_request(&state_128, &idx_req.to_string())
            .await
            .unwrap();
        let resp: Value = serde_json::from_str(&resp_str).unwrap();
        assert_eq!(resp["result"]["isError"], false);

        // Reuse the same underlying store with a 768d embedder.
        let state_768 = state_128
            .clone()
            .with_embedder(Arc::new(HashEmbedder::new(768)));

        // Re-indexing existing 128d namespace with 768d embedder must fail cleanly.
        let reidx_resp_str = handle_jsonrpc_request(&state_768, &idx_req.to_string())
            .await
            .unwrap();
        let reidx_resp: Value = serde_json::from_str(&reidx_resp_str).unwrap();
        assert_eq!(reidx_resp["result"]["isError"], true);
        let reidx_err = reidx_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase();
        assert!(
            reidx_err.contains("schema mismatch"),
            "expected schema mismatch error on index_directory, got: {reidx_err}"
        );

        // Searching existing 128d namespace with 768d embedder must also fail cleanly.
        let search_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "search_codebase",
                "arguments": {
                    "namespace": "dim_mismatch_ns",
                    "query": "wal_commit",
                    "top_k": 5
                }
            }
        });
        let search_resp_str = handle_jsonrpc_request(&state_768, &search_req.to_string())
            .await
            .unwrap();
        let search_resp: Value = serde_json::from_str(&search_resp_str).unwrap();
        assert_eq!(search_resp["result"]["isError"], true);
        let search_err = search_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase();
        assert!(
            search_err.contains("schema mismatch"),
            "expected schema mismatch error on search_codebase, got: {search_err}"
        );
    }

    #[tokio::test]
    async fn mcp_real_codebase_hybrid_search_over_floe_crates_with_mock_openai_and_ollama() {
        use std::path::PathBuf;
        use std::time::Duration;

        use axum::http::StatusCode;
        use axum::routing::post;
        use axum::{Json, Router};

        async fn mock_openai(Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
            let dim = body["dimensions"].as_u64().unwrap_or(768) as usize;
            let inputs = body["input"].as_array().unwrap();
            let data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    json!({
                        "index": i,
                        "embedding": embed_code_text(v.as_str().unwrap(), dim),
                    })
                })
                .collect();
            (StatusCode::OK, Json(json!({ "data": data })))
        }

        async fn mock_ollama(Json(body): Json<Value>) -> (StatusCode, Json<Value>) {
            let inputs = body["input"].as_array().unwrap();
            let embeddings: Vec<Vec<f32>> = inputs
                .iter()
                .map(|v| embed_code_text(v.as_str().unwrap(), 768))
                .collect();
            (StatusCode::OK, Json(json!({ "embeddings": embeddings })))
        }

        let app = Router::new()
            .route("/v1/embeddings", post(mock_openai))
            .route("/api/embed", post(mock_ollama));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let floe_core_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/floe-core");
        assert!(floe_core_dir.is_dir());

        let providers = vec![
            (
                "floe_core_openai",
                "openai-compat",
                768usize,
                build_embedder(&EmbedderCliConfig {
                    provider: EmbedProviderKind::OpenaiCompat,
                    url: Some(format!("http://{addr}/v1")),
                    model: Some("text-embedding-3-small".to_string()),
                    dim: Some(768),
                    api_key: Some("mock-key".to_string()),
                    batch_size: Some(16),
                    concurrency: Some(2),
                    send_dimensions: Some(true),
                })
                .unwrap(),
            ),
            (
                "floe_core_ollama",
                "ollama",
                768usize,
                build_embedder(&EmbedderCliConfig {
                    provider: EmbedProviderKind::Ollama,
                    url: Some(format!("http://{addr}")),
                    model: Some("nomic-embed-text".to_string()),
                    dim: Some(768),
                    api_key: None,
                    batch_size: Some(16),
                    concurrency: Some(2),
                    send_dimensions: None,
                })
                .unwrap(),
            ),
            (
                "floe_core_hash",
                "hash",
                128usize,
                build_embedder(&EmbedderCliConfig {
                    provider: EmbedProviderKind::Hash,
                    ..Default::default()
                })
                .unwrap(),
            ),
        ];

        for (ns, expected_provider, expected_dim, embedder) in providers {
            let state = AppState::new(
                InMemoryObjectStore::new(),
                None,
                IndexerConfig {
                    poll_interval: Duration::from_millis(50),
                    ..Default::default()
                },
            )
            .unwrap()
            .with_embedder(embedder);

            let idx_req = json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "index_directory",
                    "arguments": {
                        "path": floe_core_dir.to_string_lossy(),
                        "namespace": ns,
                        "extensions": ["rs"]
                    }
                }
            });
            let idx_resp: Value = serde_json::from_str(
                &handle_jsonrpc_request(&state, &idx_req.to_string())
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                idx_resp["result"]["isError"], false,
                "index failed for {ns}: {idx_resp}"
            );
            let idx_payload: Value =
                serde_json::from_str(idx_resp["result"]["content"][0]["text"].as_str().unwrap())
                    .unwrap();
            assert!(idx_payload["files_indexed"].as_u64().unwrap() > 0);
            assert!(idx_payload["chunks_indexed"].as_u64().unwrap() > 0);
            assert_eq!(idx_payload["embed_provider"], expected_provider);
            assert_eq!(idx_payload["embed_dim"], expected_dim);

            let manifest = state.engine.namespace_stats(ns).await.unwrap();
            assert_eq!(manifest.schema.vector_dim, expected_dim);

            let search_req = json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "search_codebase",
                    "arguments": {
                        "namespace": ns,
                        "query": "FloeError PreconditionFailed SchemaMismatch",
                        "top_k": 5,
                        "language": "rust"
                    }
                }
            });
            let search_resp: Value = serde_json::from_str(
                &handle_jsonrpc_request(&state, &search_req.to_string())
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(search_resp["result"]["isError"], false);
            let search_payload: Value = serde_json::from_str(
                search_resp["result"]["content"][0]["text"]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(search_payload["embed_provider"], expected_provider);
            assert_eq!(search_payload["embed_dim"], expected_dim);
            let hits = search_payload["hits"].as_array().unwrap();
            assert!(!hits.is_empty(), "expected hits for {ns}");
            assert!(
                hits.iter().any(|h| {
                    let path = h["file_path"].as_str().unwrap_or("");
                    let snippet = h["snippet"].as_str().unwrap_or("");
                    path.ends_with(".rs")
                        && (snippet.contains("FloeError") || snippet.contains("SchemaMismatch"))
                }),
                "expected Rust hit mentioning FloeError/SchemaMismatch for {ns}, got: {hits:?}"
            );
        }

        server_handle.abort();
    }
}
