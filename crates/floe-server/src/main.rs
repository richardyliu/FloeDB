use std::collections::BTreeSet;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use clap::{Parser, ValueEnum};
use floe_cache::TieredCacheConfig;
use floe_core::{FloeError, Result};
use floe_indexer::{Indexer, IndexerConfig};
use floe_server::{
    build_embedder, build_router, serve_mcp_stdio, AppState, EmbedProviderKind, EmbedderCliConfig,
};
use floe_storage::{
    InMemoryObjectStore, LocalFsObjectStore, ObjectStore, RemoteObjectStore, S3Config,
};
use tokio::sync::watch;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ServerMode {
    Http,
    Mcp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum StorageKind {
    Memory,
    Localfs,
    S3,
}

#[derive(Debug, Parser)]
#[command(name = "floe-server", about = "Floe HTTP REST & MCP Server")]
struct Cli {
    #[arg(long, value_enum, default_value_t = ServerMode::Http)]
    mode: ServerMode,

    #[arg(long, default_value = "0.0.0.0:8080")]
    bind: String,

    #[arg(long, value_enum, default_value_t = StorageKind::Memory)]
    storage: StorageKind,

    #[arg(long)]
    data_dir: Option<PathBuf>,

    #[arg(long)]
    nvme_dir: Option<PathBuf>,

    #[arg(long, default_value_t = 256)]
    ram_cache_mb: u64,

    #[arg(long, default_value_t = 1024)]
    nvme_cache_mb: u64,

    #[arg(long)]
    s3_endpoint: Option<String>,

    #[arg(long)]
    s3_bucket: Option<String>,

    #[arg(long)]
    s3_region: Option<String>,

    #[arg(long)]
    s3_access_key: Option<String>,

    #[arg(long)]
    s3_secret_key: Option<String>,

    #[arg(long, default_value_t = true)]
    s3_allow_http: bool,

    #[arg(long, default_value_t = 500)]
    indexer_interval_ms: u64,

    /// Semantic embedding provider for MCP indexing/search (`hash`, `openai-compat`, `ollama`; env: FLOE_EMBED_PROVIDER)
    #[arg(long, value_enum)]
    embed_provider: Option<EmbedProviderKind>,

    /// Base URL for remote embedding provider (env: FLOE_EMBED_URL)
    #[arg(long)]
    embed_url: Option<String>,

    /// Model name for embedding provider (env: FLOE_EMBED_MODEL)
    #[arg(long)]
    embed_model: Option<String>,

    /// Output vector dimension for embedding provider (env: FLOE_EMBED_DIM)
    #[arg(long)]
    embed_dim: Option<usize>,

    /// API key for embedding provider (env: FLOE_EMBED_API_KEY, fallback: OPENAI_API_KEY)
    #[arg(long)]
    embed_api_key: Option<String>,

    /// Max texts per embedding HTTP batch request
    #[arg(long, default_value_t = 64)]
    embed_batch_size: usize,

    /// Max concurrent in-flight embedding HTTP batch requests
    #[arg(long, default_value_t = 4)]
    embed_concurrency: usize,
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    let res = match cli.storage {
        StorageKind::Memory => {
            let store = InMemoryObjectStore::new();
            run_with_store(&cli, store).await
        }
        StorageKind::Localfs => {
            let dir = cli
                .data_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from("/tmp/floe-data"));
            let store = LocalFsObjectStore::new(dir)?;
            run_with_store(&cli, store).await
        }
        StorageKind::S3 => {
            let bucket = cli.s3_bucket.clone().ok_or_else(|| {
                FloeError::InvalidQuery("--s3-bucket is required for s3 storage".into())
            })?;
            let store = RemoteObjectStore::from_s3(&S3Config {
                bucket,
                endpoint: cli.s3_endpoint.clone(),
                region: cli.s3_region.clone(),
                access_key_id: cli.s3_access_key.clone(),
                secret_access_key: cli.s3_secret_key.clone(),
                allow_http: cli.s3_allow_http,
            })?;
            run_with_store(&cli, store).await
        }
    };

    if let Err(err) = res {
        tracing::error!(error = %err, "floe-server exited with error");
        return Err(err.into());
    }
    Ok(())
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn resolve_embedder_cli_config(cli: &Cli) -> Result<EmbedderCliConfig> {
    let provider = match cli.embed_provider {
        Some(p) => p,
        None => match env_non_empty("FLOE_EMBED_PROVIDER") {
            Some(raw) => <EmbedProviderKind as FromStr>::from_str(&raw)?,
            None => EmbedProviderKind::Hash,
        },
    };
    let dim = match cli.embed_dim {
        Some(d) => Some(d),
        None => match env_non_empty("FLOE_EMBED_DIM") {
            Some(raw) => Some(raw.parse::<usize>().map_err(|e| {
                FloeError::InvalidQuery(format!("invalid FLOE_EMBED_DIM '{raw}': {e}"))
            })?),
            None => None,
        },
    };

    Ok(EmbedderCliConfig {
        provider,
        url: cli
            .embed_url
            .clone()
            .or_else(|| env_non_empty("FLOE_EMBED_URL")),
        model: cli
            .embed_model
            .clone()
            .or_else(|| env_non_empty("FLOE_EMBED_MODEL")),
        dim,
        api_key: cli
            .embed_api_key
            .clone()
            .or_else(|| env_non_empty("FLOE_EMBED_API_KEY")),
        batch_size: Some(cli.embed_batch_size),
        concurrency: Some(cli.embed_concurrency),
        send_dimensions: None,
    })
}

async fn run_with_store<S: ObjectStore>(cli: &Cli, inner_store: S) -> Result<()> {
    let embed_cfg = resolve_embedder_cli_config(cli)?;
    let embedder = build_embedder(&embed_cfg)?;
    tracing::info!(
        provider = embedder.provider_name(),
        dim = embedder.dim(),
        "configured MCP embedding provider"
    );

    let cache_cfg = TieredCacheConfig {
        ram_capacity_bytes: cli.ram_cache_mb.saturating_mul(1024 * 1024),
        nvme_capacity_bytes: cli.nvme_cache_mb.saturating_mul(1024 * 1024),
        nvme_dir: cli.nvme_dir.clone(),
        ..Default::default()
    };
    let indexer_cfg = IndexerConfig {
        poll_interval: Duration::from_millis(cli.indexer_interval_ms.max(10)),
        ..Default::default()
    };
    let state = AppState::new(inner_store, Some(cache_cfg), indexer_cfg)?.with_embedder(embedder);

    match cli.mode {
        ServerMode::Mcp => serve_mcp_stdio(state).await,
        ServerMode::Http => {
            let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
            let bg_state = state.clone();
            let poll_interval = Duration::from_millis(cli.indexer_interval_ms.max(10));
            let bg_handle = tokio::spawn(async move {
                loop {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    let mut namespaces: BTreeSet<String> =
                        bg_state.registered_namespaces().into_iter().collect();
                    if let Ok(keys) = bg_state.store.list_prefix("namespaces/").await {
                        for k in keys {
                            if let Some(rest) = k.strip_prefix("namespaces/") {
                                if let Some((ns, file)) = rest.split_once('/') {
                                    if file == "manifest.json" && !ns.is_empty() {
                                        namespaces.insert(ns.to_string());
                                    }
                                }
                            }
                        }
                    }
                    for ns in namespaces {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                        if let Err(err) = bg_state.indexer.index_namespace(&ns).await {
                            if !matches!(err, FloeError::NotFound { .. }) {
                                tracing::warn!(namespace = ns, error = %err, "background indexing failed");
                            }
                        }
                    }
                    tokio::select! {
                        _ = tokio::time::sleep(poll_interval) => {}
                        changed = shutdown_rx.changed() => {
                            if changed.is_err() || *shutdown_rx.borrow() {
                                break;
                            }
                        }
                    }
                }
            });

            let router = build_router(state);
            let listener = tokio::net::TcpListener::bind(&cli.bind).await?;
            tracing::info!(bind = %cli.bind, "floe-server HTTP listening");
            axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await
                .map_err(|e| FloeError::Storage(format!("HTTP server error: {e}")))?;

            let _ = shutdown_tx.send(true);
            let _ = bg_handle.await;
            Ok(())
        }
    }
}
