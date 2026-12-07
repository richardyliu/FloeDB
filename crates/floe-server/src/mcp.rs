use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use floe_core::{
    validate_namespace_id, AttrValue, AttributeSchema, AttributeType, ConsistencyLevel,
    DistanceMetric, Document, FilterExpr, FloeError, NamespaceSchema, QueryRequest, Result,
    TextQuery,
};
use floe_indexer::Indexer;
use floe_query::QueryEngine;
use floe_storage::ObjectStore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

use crate::state::AppState;

pub const MCP_EMBEDDING_DIM: usize = 128;
const CODE_CHUNK_LINES: usize = 60;
const CODE_CHUNK_OVERLAP: usize = 10;
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
const UPSERT_BATCH_SIZE: usize = 500;

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "__pycache__",
];

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[serde(default)]
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i64,
    message: String,
}

#[derive(Debug, Deserialize)]
struct ToolCallParams {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct IndexDirectoryArgs {
    path: String,
    namespace: String,
    #[serde(default)]
    extensions: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct SearchCodebaseArgs {
    namespace: String,
    query: String,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    path_prefix: Option<String>,
    #[serde(default)]
    language: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CreateBranchArgs {
    src_namespace: String,
    dst_namespace: String,
}

#[derive(Debug, Deserialize)]
struct DeleteBranchArgs {
    namespace: String,
}

/// Computes a deterministic L2-normalized feature-hashed embedding over alphanumeric tokens
/// and character trigrams for semantic code search in MCP mode.
pub fn embed_code_text(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut vec = vec![0.0f32; dim];
    let mut token = String::new();

    let emit_token = |tok: &str, out: &mut [f32]| {
        if tok.is_empty() {
            return;
        }
        hash_feature(tok.as_bytes(), 1.0, out);
        let bytes = tok.as_bytes();
        if bytes.len() >= 3 {
            for win in bytes.windows(3) {
                hash_feature(win, 0.5, out);
            }
        }
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lower in ch.to_lowercase() {
                token.push(lower);
            }
        } else if !token.is_empty() {
            emit_token(&token, &mut vec);
            token.clear();
        }
    }
    if !token.is_empty() {
        emit_token(&token, &mut vec);
    }

    let norm_sq: f64 = vec.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq > 0.0 {
        let inv = (1.0 / norm_sq.sqrt()) as f32;
        for x in &mut vec {
            *x *= inv;
        }
    }
    vec
}

#[inline]
fn hash_feature(bytes: &[u8], weight: f32, out: &mut [f32]) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // splitmix64 avalanche
    h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;

    let idx = (h as usize) % out.len();
    let sign = if ((h >> 63) & 1) == 0 {
        1.0f32
    } else {
        -1.0f32
    };
    out[idx] += sign * weight;
}

/// Runs the MCP JSON-RPC 2.0 server over stdin/stdout until EOF.
pub async fn serve_mcp_stdio<S: ObjectStore>(state: AppState<S>) -> Result<()> {
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();
    serve_mcp_streams(state, BufReader::new(stdin), stdout).await
}

/// Runs the MCP JSON-RPC 2.0 server over arbitrary async buffered reader and writer streams.
pub async fn serve_mcp_streams<S, R, W>(
    state: AppState<S>,
    mut reader: R,
    mut writer: W,
) -> Result<()>
where
    S: ObjectStore,
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp_json) = handle_jsonrpc_request(&state, trimmed).await {
            writer.write_all(resp_json.as_bytes()).await?;
            writer.write_all(b"\n").await?;
            writer.flush().await?;
        }
    }
    Ok(())
}

/// Handles a single JSON-RPC 2.0 request line, returning `None` for notifications.
pub async fn handle_jsonrpc_request<S: ObjectStore>(
    state: &AppState<S>,
    raw: &str,
) -> Option<String> {
    let req: JsonRpcRequest = match serde_json::from_str(raw) {
        Ok(r) => r,
        Err(e) => {
            let resp = JsonRpcResponse {
                jsonrpc: "2.0",
                id: Value::Null,
                result: None,
                error: Some(JsonRpcError {
                    code: -32700,
                    message: format!("Parse error: {e}"),
                }),
            };
            return serde_json::to_string(&resp).ok();
        }
    };

    if req.jsonrpc.as_deref().is_some_and(|v| v != "2.0") {
        let id = req.id?;
        let resp = JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32600,
                message: "Invalid Request: jsonrpc must be \"2.0\"".to_string(),
            }),
        };
        return serde_json::to_string(&resp).ok();
    }

    // Notifications (no `id` field) produce no JSON-RPC response.
    let id = req.id?;

    let resp = match req.method.as_str() {
        "initialize" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "floe-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            })),
            error: None,
        },
        "ping" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({})),
            error: None,
        },
        "tools/list" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({ "tools": mcp_tools_schema() })),
            error: None,
        },
        "tools/call" => match serde_json::from_value::<ToolCallParams>(req.params) {
            Ok(call) => {
                let tool_result = execute_mcp_tool(state, &call.name, call.arguments).await;
                match tool_result {
                    Ok(payload) => JsonRpcResponse {
                        jsonrpc: "2.0",
                        id,
                        result: Some(json!({
                            "content": [{
                                "type": "text",
                                "text": serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string())
                            }],
                            "isError": false
                        })),
                        error: None,
                    },
                    Err(e) => JsonRpcResponse {
                        jsonrpc: "2.0",
                        id,
                        result: Some(json!({
                            "content": [{
                                "type": "text",
                                "text": e.to_string()
                            }],
                            "isError": true
                        })),
                        error: None,
                    },
                }
            }
            Err(e) => JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: None,
                error: Some(JsonRpcError {
                    code: -32602,
                    message: format!("Invalid params: {e}"),
                }),
            },
        },
        other => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32601,
                message: format!("Method not found: {other}"),
            }),
        },
    };

    serde_json::to_string(&resp).ok()
}

fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "index_directory",
            "description": "Walk a local directory, chunk source/text files, generate embeddings, upsert into a Floe namespace, and build the hybrid index.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Directory path to index" },
                    "namespace": { "type": "string", "description": "Target Floe namespace ID" },
                    "extensions": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of file extensions to include (e.g. [\"rs\", \"md\"])"
                    }
                },
                "required": ["path", "namespace"]
            }
        },
        {
            "name": "search_codebase",
            "description": "Hybrid vector + BM25 search over an indexed codebase namespace with optional path_prefix and language filters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string", "description": "Floe namespace ID" },
                    "query": { "type": "string", "description": "Natural language or code search query" },
                    "top_k": { "type": "integer", "minimum": 1, "description": "Maximum results to return (default 10)" },
                    "path_prefix": { "type": "string", "description": "Optional relative file path prefix filter" },
                    "language": { "type": "string", "description": "Optional programming language filter (e.g. rust, python)" }
                },
                "required": ["namespace", "query"]
            }
        },
        {
            "name": "create_branch",
            "description": "Create a zero-copy Copy-on-Write branch from an existing namespace.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "src_namespace": { "type": "string" },
                    "dst_namespace": { "type": "string" }
                },
                "required": ["src_namespace", "dst_namespace"]
            }
        },
        {
            "name": "delete_branch",
            "description": "Delete a branch manifest without copying or removing objects still referenced by sibling branches.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": { "type": "string" }
                },
                "required": ["namespace"]
            }
        }
    ])
}

async fn execute_mcp_tool<S: ObjectStore>(
    state: &AppState<S>,
    name: &str,
    args: Value,
) -> Result<Value> {
    match name {
        "index_directory" => {
            let parsed: IndexDirectoryArgs = serde_json::from_value(args).map_err(|e| {
                FloeError::InvalidQuery(format!("invalid index_directory args: {e}"))
            })?;
            tool_index_directory(state, parsed).await
        }
        "search_codebase" => {
            let parsed: SearchCodebaseArgs = serde_json::from_value(args).map_err(|e| {
                FloeError::InvalidQuery(format!("invalid search_codebase args: {e}"))
            })?;
            tool_search_codebase(state, parsed).await
        }
        "create_branch" => {
            let parsed: CreateBranchArgs = serde_json::from_value(args)
                .map_err(|e| FloeError::InvalidQuery(format!("invalid create_branch args: {e}")))?;
            let manifest = state
                .engine
                .branch(&parsed.src_namespace, &parsed.dst_namespace)
                .await?;
            state.register_namespace(&parsed.dst_namespace);
            Ok(json!({
                "source_namespace": parsed.src_namespace,
                "namespace": manifest.namespace,
                "generation": manifest.generation,
                "latest_wal_seq": manifest.latest_wal_seq,
                "indexed_wal_seq": manifest.indexed_wal_seq,
                "parent_branch": manifest.parent_branch,
            }))
        }
        "delete_branch" => {
            let parsed: DeleteBranchArgs = serde_json::from_value(args)
                .map_err(|e| FloeError::InvalidQuery(format!("invalid delete_branch args: {e}")))?;
            state.engine.delete_branch(&parsed.namespace).await?;
            state.unregister_namespace(&parsed.namespace);
            Ok(json!({ "deleted": parsed.namespace }))
        }
        other => Err(FloeError::InvalidQuery(format!(
            "unknown MCP tool '{other}'"
        ))),
    }
}

fn codebase_schema(vector_dim: usize) -> NamespaceSchema {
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
        "file_path".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "language".to_string(),
        AttributeSchema {
            attr_type: AttributeType::String,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "start_line".to_string(),
        AttributeSchema {
            attr_type: AttributeType::I64,
            filterable: true,
            fts: false,
        },
    );
    attributes.insert(
        "end_line".to_string(),
        AttributeSchema {
            attr_type: AttributeType::I64,
            filterable: true,
            fts: false,
        },
    );
    NamespaceSchema {
        vector_dim,
        metric: DistanceMetric::Cosine,
        attributes,
    }
}

async fn ensure_namespace_embed_dim<S: ObjectStore>(
    state: &AppState<S>,
    namespace: &str,
) -> Result<()> {
    match state.engine.namespace_stats(namespace).await {
        Ok(manifest) => {
            let embed_dim = state.embedder.dim();
            if manifest.schema.vector_dim != embed_dim {
                return Err(FloeError::SchemaMismatch {
                    namespace: namespace.to_string(),
                    reason: format!(
                        "namespace vector_dim is {} but configured embedder '{}' produces {}d vectors",
                        manifest.schema.vector_dim,
                        state.embedder.provider_name(),
                        embed_dim,
                    ),
                });
            }
            Ok(())
        }
        Err(FloeError::NotFound { .. }) => Ok(()),
        Err(err) => Err(err),
    }
}

struct PendingChunk {
    id: String,
    attributes: BTreeMap<String, AttrValue>,
    text: String,
}

async fn tool_index_directory<S: ObjectStore>(
    state: &AppState<S>,
    args: IndexDirectoryArgs,
) -> Result<Value> {
    validate_namespace_id(&args.namespace)?;
    let root = PathBuf::from(&args.path);
    if !root.is_dir() {
        return Err(FloeError::InvalidQuery(format!(
            "path '{}' is not a directory",
            args.path
        )));
    }

    ensure_namespace_embed_dim(state, &args.namespace).await?;

    let exts = args.extensions;
    let files = tokio::task::spawn_blocking(move || walk_codebase_dir(&root, exts.as_deref()))
        .await
        .map_err(|e| FloeError::Storage(format!("directory walk task failed: {e}")))??;

    let mut chunks = Vec::new();
    let files_indexed = files.len();
    for (rel_path, content) in files {
        let lang = detect_language(&rel_path);
        for (start_line, end_line, chunk_text) in
            chunk_file_lines(&content, CODE_CHUNK_LINES, CODE_CHUNK_OVERLAP)
        {
            let mut attributes = BTreeMap::new();
            attributes.insert("file_path".to_string(), AttrValue::String(rel_path.clone()));
            attributes.insert("start_line".to_string(), AttrValue::Int(start_line as i64));
            attributes.insert("end_line".to_string(), AttrValue::Int(end_line as i64));
            attributes.insert("language".to_string(), AttrValue::String(lang.to_string()));
            attributes.insert("body".to_string(), AttrValue::String(chunk_text.clone()));
            chunks.push(PendingChunk {
                id: format!("{rel_path}:{start_line}-{end_line}"),
                attributes,
                text: chunk_text,
            });
        }
    }

    let embed_provider = state.embedder.provider_name();
    let embed_dim = state.embedder.dim();
    let chunks_indexed = chunks.len();
    if chunks.is_empty() {
        return Ok(json!({
            "namespace": args.namespace,
            "files_indexed": files_indexed,
            "chunks_indexed": 0,
            "wal_seq": 0,
            "index_id": Value::Null,
            "embed_provider": embed_provider,
            "embed_dim": embed_dim,
        }));
    }

    let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
    let vectors = state.embedder.embed_batch(&texts).await?;
    if vectors.len() != chunks.len() {
        return Err(FloeError::Storage(format!(
            "embedder '{embed_provider}' returned {} vectors for {} chunks",
            vectors.len(),
            chunks.len(),
        )));
    }

    let mut docs = Vec::with_capacity(chunks.len());
    for (chunk, vector) in chunks.into_iter().zip(vectors) {
        if vector.len() != embed_dim {
            return Err(FloeError::SchemaMismatch {
                namespace: args.namespace.clone(),
                reason: format!(
                    "embedder '{embed_provider}' returned {}d vector, expected {}d",
                    vector.len(),
                    embed_dim,
                ),
            });
        }
        docs.push(Document {
            id: chunk.id,
            vector,
            attributes: chunk.attributes,
        });
    }

    state
        .engine
        .register_default_schema(&args.namespace, codebase_schema(embed_dim))?;
    let mut last_seq = 0u64;
    for batch in docs.chunks(UPSERT_BATCH_SIZE) {
        last_seq = state.engine.upsert(&args.namespace, batch.to_vec()).await?;
    }
    state.register_namespace(&args.namespace);

    let ptr = state.indexer.index_namespace(&args.namespace).await?;

    Ok(json!({
        "namespace": args.namespace,
        "files_indexed": files_indexed,
        "chunks_indexed": chunks_indexed,
        "wal_seq": last_seq,
        "index_id": ptr.map(|p| p.index_id),
        "embed_provider": embed_provider,
        "embed_dim": embed_dim,
    }))
}

async fn tool_search_codebase<S: ObjectStore>(
    state: &AppState<S>,
    args: SearchCodebaseArgs,
) -> Result<Value> {
    validate_namespace_id(&args.namespace)?;
    ensure_namespace_embed_dim(state, &args.namespace).await?;

    let embed_provider = state.embedder.provider_name();
    let embed_dim = state.embedder.dim();
    let top_k = args.top_k.unwrap_or(10);
    if top_k == 0 {
        return Ok(json!({
            "namespace": args.namespace,
            "hits": [],
            "embed_provider": embed_provider,
            "embed_dim": embed_dim,
        }));
    }

    let mut query_vecs = state
        .embedder
        .embed_batch(std::slice::from_ref(&args.query))
        .await?;
    let query_vec = query_vecs.pop().ok_or_else(|| {
        FloeError::Storage(format!(
            "embedder '{embed_provider}' returned 0 vectors for query"
        ))
    })?;
    if query_vec.len() != embed_dim {
        return Err(FloeError::SchemaMismatch {
            namespace: args.namespace.clone(),
            reason: format!(
                "embedder '{embed_provider}' returned {}d query vector, expected {}d",
                query_vec.len(),
                embed_dim,
            ),
        });
    }

    let filter = args
        .language
        .map(|lang| FilterExpr::Eq("language".to_string(), AttrValue::String(lang)));
    let query_top_k = if args.path_prefix.is_some() {
        top_k.saturating_mul(6).max(32)
    } else {
        top_k
    };

    let req = QueryRequest {
        namespace: args.namespace.clone(),
        vector: Some(query_vec),
        text_query: Some(TextQuery {
            field: "body".to_string(),
            query: args.query,
            boost: None,
        }),
        filter,
        top_k: query_top_k,
        n_probe: None,
        consistency: ConsistencyLevel::Strong,
        include_attributes: true,
        include_vectors: false,
    };

    let resp = state.engine.query(req).await?;
    let mut formatted_hits = Vec::new();
    for hit in resp.hits {
        let file_path = hit
            .attributes
            .as_ref()
            .and_then(|a| a.get("file_path"))
            .and_then(|v| match v {
                AttrValue::String(s) => Some(s.as_str()),
                _ => None,
            })
            .unwrap_or("");
        if let Some(ref prefix) = args.path_prefix {
            if !file_path.starts_with(prefix.as_str()) {
                continue;
            }
        }
        let start_line = hit
            .attributes
            .as_ref()
            .and_then(|a| a.get("start_line"))
            .and_then(|v| match v {
                AttrValue::Int(n) => Some(*n),
                _ => None,
            });
        let end_line = hit
            .attributes
            .as_ref()
            .and_then(|a| a.get("end_line"))
            .and_then(|v| match v {
                AttrValue::Int(n) => Some(*n),
                _ => None,
            });
        let language = hit
            .attributes
            .as_ref()
            .and_then(|a| a.get("language"))
            .and_then(|v| match v {
                AttrValue::String(s) => Some(s.as_str()),
                _ => None,
            });
        let snippet = hit
            .attributes
            .as_ref()
            .and_then(|a| a.get("body"))
            .and_then(|v| match v {
                AttrValue::String(s) => Some(s.as_str()),
                _ => None,
            })
            .unwrap_or("");

        formatted_hits.push(json!({
            "id": hit.id,
            "score": hit.score,
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "language": language,
            "snippet": snippet,
        }));
        if formatted_hits.len() >= top_k {
            break;
        }
    }

    Ok(json!({
        "namespace": args.namespace,
        "hits": formatted_hits,
        "stats": resp.stats,
        "embed_provider": embed_provider,
        "embed_dim": embed_dim,
    }))
}

fn walk_codebase_dir(root: &Path, extensions: Option<&[String]>) -> Result<Vec<(String, String)>> {
    let normalized_exts: Option<Vec<String>> = extensions.map(|list| {
        list.iter()
            .map(|e| e.trim_start_matches('.').to_ascii_lowercase())
            .collect()
    });

    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let mut entries: Vec<_> = std::fs::read_dir(&dir)?.collect::<std::io::Result<Vec<_>>>()?;
        entries.sort_by_key(|e| e.path());

        for entry in entries {
            let path = entry.path();
            let file_type = entry.file_type()?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();

            if file_type.is_dir() {
                if name_str.starts_with('.') || SKIP_DIRS.contains(&name_str.as_ref()) {
                    continue;
                }
                stack.push(path);
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            if let Some(ref exts) = normalized_exts {
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_default();
                if !exts.iter().any(|allowed| allowed == &ext) {
                    continue;
                }
            }
            let meta = entry.metadata()?;
            if meta.len() == 0 || meta.len() > MAX_FILE_BYTES {
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            if bytes.contains(&0) {
                continue;
            }
            let Ok(text) = String::from_utf8(bytes) else {
                continue;
            };
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            files.push((rel, text));
        }
    }

    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

fn chunk_file_lines(
    content: &str,
    chunk_lines: usize,
    overlap: usize,
) -> Vec<(usize, usize, String)> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let stride = chunk_lines.saturating_sub(overlap).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < lines.len() {
        let end = (start + chunk_lines).min(lines.len());
        let text = lines[start..end].join("\n");
        if !text.trim().is_empty() {
            chunks.push((start + 1, end, text));
        }
        if end == lines.len() {
            break;
        }
        start += stride;
    }
    chunks
}

fn detect_language(rel_path: &str) -> &'static str {
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    match ext.to_ascii_lowercase().as_str() {
        "rs" => "rust",
        "py" => "python",
        "ts" | "tsx" => "typescript",
        "js" | "jsx" => "javascript",
        "go" => "go",
        "java" => "java",
        "c" | "h" => "c",
        "cpp" | "cc" | "cxx" | "hpp" => "cpp",
        "toml" => "toml",
        "json" => "json",
        "yaml" | "yml" => "yaml",
        "md" => "markdown",
        "sh" | "zsh" => "shell",
        "sql" => "sql",
        _ => "text",
    }
}
