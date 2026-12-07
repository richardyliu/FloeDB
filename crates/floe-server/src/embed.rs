//! Pluggable semantic embedding providers for Floe MCP indexing and search.

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use clap::ValueEnum;
use floe_core::{FloeError, Result};
use futures::stream::{self, StreamExt, TryStreamExt};
use reqwest::header::RETRY_AFTER;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};

use crate::mcp::{embed_code_text, MCP_EMBEDDING_DIM};

const MAX_RETRY_DELAY: Duration = Duration::from_secs(30);
const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(60);

/// Asynchronous semantic embedding provider trait (`spec_traits.md` §7).
#[async_trait]
pub trait Embedder: Send + Sync + 'static {
    /// Generates one embedding vector per input string in matching order.
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Output vector dimensionality produced by this provider/model.
    fn dim(&self) -> usize;

    /// Canonical provider identifier (`"hash"`, `"openai-compat"`, `"ollama"`).
    fn provider_name(&self) -> &str;
}

/// Supported built-in embedding provider kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum EmbedProviderKind {
    #[default]
    #[value(name = "hash")]
    Hash,
    #[value(name = "openai-compat")]
    OpenaiCompat,
    #[value(name = "ollama")]
    Ollama,
}

impl EmbedProviderKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hash => "hash",
            Self::OpenaiCompat => "openai-compat",
            Self::Ollama => "ollama",
        }
    }
}

impl fmt::Display for EmbedProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EmbedProviderKind {
    type Err = FloeError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hash" => Ok(Self::Hash),
            "openai-compat" | "openai_compat" | "openai" => Ok(Self::OpenaiCompat),
            "ollama" => Ok(Self::Ollama),
            other => Err(FloeError::InvalidQuery(format!(
                "unsupported embed provider '{other}'; expected one of: hash, openai-compat, ollama"
            ))),
        }
    }
}

/// CLI / builder configuration for constructing a runtime [`Embedder`].
#[derive(Debug, Clone, Default)]
pub struct EmbedderCliConfig {
    pub provider: EmbedProviderKind,
    pub url: Option<String>,
    pub model: Option<String>,
    pub dim: Option<usize>,
    pub api_key: Option<String>,
    pub batch_size: Option<usize>,
    pub concurrency: Option<usize>,
    pub send_dimensions: Option<bool>,
}

/// Builds an [`Arc<dyn Embedder>`] from CLI/environment configuration.
pub fn build_embedder(cfg: &EmbedderCliConfig) -> Result<Arc<dyn Embedder>> {
    match cfg.provider {
        EmbedProviderKind::Hash => {
            let dim = cfg.dim.unwrap_or(MCP_EMBEDDING_DIM);
            if dim == 0 {
                return Err(FloeError::InvalidQuery(
                    "embedding dimension must be greater than 0".to_string(),
                ));
            }
            Ok(Arc::new(HashEmbedder::new(dim)))
        }
        EmbedProviderKind::OpenaiCompat => {
            let mut oai = OpenAiCompatConfig::default();
            if let Some(url) = cfg.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                oai.base_url = url.to_string();
            }
            if let Some(model) = cfg
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                oai.model = model.to_string();
            }
            if let Some(dim) = cfg.dim {
                oai.dim = dim;
            }
            oai.api_key = cfg
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .or_else(resolve_env_api_key);
            if let Some(batch_size) = cfg.batch_size {
                oai.batch_size = batch_size;
            }
            if let Some(concurrency) = cfg.concurrency {
                oai.max_concurrency = concurrency;
            }
            if let Some(send_dimensions) = cfg.send_dimensions {
                oai.send_dimensions = send_dimensions;
            }
            Ok(Arc::new(OpenAiCompatEmbedder::new(oai)?))
        }
        EmbedProviderKind::Ollama => {
            let mut ollama = OllamaConfig::default();
            if let Some(url) = cfg.url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                ollama.base_url = url.to_string();
            }
            if let Some(model) = cfg
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                ollama.model = model.to_string();
            }
            if let Some(dim) = cfg.dim {
                ollama.dim = dim;
            }
            if let Some(batch_size) = cfg.batch_size {
                ollama.batch_size = batch_size;
            }
            if let Some(concurrency) = cfg.concurrency {
                ollama.max_concurrency = concurrency;
            }
            Ok(Arc::new(OllamaEmbedder::new(ollama)?))
        }
    }
}

fn resolve_env_api_key() -> Option<String> {
    std::env::var("FLOE_EMBED_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("OPENAI_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

/// Deterministic offline feature-hashing embedder (default `128d`).
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dim: usize,
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self {
            dim: MCP_EMBEDDING_DIM,
        }
    }
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim }
    }
}

#[async_trait]
impl Embedder for HashEmbedder {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if self.dim == 0 {
            return Err(FloeError::InvalidQuery(
                "HashEmbedder dimension must be greater than 0".to_string(),
            ));
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        Ok(texts
            .iter()
            .map(|text| embed_code_text(text, self.dim))
            .collect())
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn provider_name(&self) -> &str {
        "hash"
    }
}

/// Configuration for [`OpenAiCompatEmbedder`].
#[derive(Debug, Clone)]
pub struct OpenAiCompatConfig {
    pub base_url: String,
    pub model: String,
    pub dim: usize,
    pub api_key: Option<String>,
    pub batch_size: usize,
    pub max_concurrency: usize,
    pub max_retries: usize,
    pub base_retry_delay: Duration,
    pub send_dimensions: bool,
}

impl Default for OpenAiCompatConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".to_string(),
            model: "text-embedding-3-small".to_string(),
            dim: 1536,
            api_key: None,
            batch_size: 64,
            max_concurrency: 4,
            max_retries: 4,
            base_retry_delay: Duration::from_millis(200),
            send_dimensions: true,
        }
    }
}

/// OpenAI `/v1/embeddings`-compatible HTTP embedding provider with batching,
/// bounded concurrency, response index reordering, and exponential backoff retry.
#[derive(Debug, Clone)]
pub struct OpenAiCompatEmbedder {
    client: Client,
    endpoint_url: String,
    model: String,
    dim: usize,
    api_key: Option<String>,
    batch_size: usize,
    max_concurrency: usize,
    max_retries: usize,
    base_retry_delay: Duration,
    send_dimensions: bool,
}

#[derive(Debug, Serialize)]
struct OpenAiEmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    dimensions: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbedResponse {
    data: Vec<OpenAiEmbedItem>,
}

#[derive(Debug, Deserialize)]
struct OpenAiEmbedItem {
    index: usize,
    embedding: Vec<f32>,
}

impl OpenAiCompatEmbedder {
    pub fn new(config: OpenAiCompatConfig) -> Result<Self> {
        if config.dim == 0 {
            return Err(FloeError::InvalidQuery(
                "OpenAiCompatConfig.dim must be greater than 0".to_string(),
            ));
        }
        if config.batch_size == 0 {
            return Err(FloeError::InvalidQuery(
                "OpenAiCompatConfig.batch_size must be greater than 0".to_string(),
            ));
        }
        if config.max_concurrency == 0 {
            return Err(FloeError::InvalidQuery(
                "OpenAiCompatConfig.max_concurrency must be greater than 0".to_string(),
            ));
        }
        if config.base_url.trim().is_empty() {
            return Err(FloeError::InvalidQuery(
                "OpenAiCompatConfig.base_url must not be empty".to_string(),
            ));
        }
        if config.model.trim().is_empty() {
            return Err(FloeError::InvalidQuery(
                "OpenAiCompatConfig.model must not be empty".to_string(),
            ));
        }

        let client = Client::builder()
            .timeout(DEFAULT_HTTP_TIMEOUT)
            .build()
            .map_err(|e| FloeError::Storage(format!("failed to build HTTP client: {e}")))?;

        let api_key = config
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .or_else(resolve_env_api_key);

        let endpoint_url = resolve_openai_embeddings_url(&config.base_url);

        Ok(Self {
            client,
            endpoint_url,
            model: config.model,
            dim: config.dim,
            api_key,
            batch_size: config.batch_size,
            max_concurrency: config.max_concurrency,
            max_retries: config.max_retries,
            base_retry_delay: config.base_retry_delay,
            send_dimensions: config.send_dimensions,
        })
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    async fn embed_chunk(&self, chunk: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let body = OpenAiEmbedRequest {
            model: &self.model,
            input: &chunk,
            dimensions: self.send_dimensions.then_some(self.dim),
        };

        let resp_text = send_json_with_retry(
            &self.client,
            &self.endpoint_url,
            self.api_key.as_deref(),
            &body,
            self.max_retries,
            self.base_retry_delay,
            "openai-compat",
        )
        .await?;

        let mut parsed: OpenAiEmbedResponse = serde_json::from_str(&resp_text).map_err(|e| {
            FloeError::Storage(format!(
                "openai-compat failed to parse embeddings response: {e}"
            ))
        })?;

        if parsed.data.len() != chunk.len() {
            return Err(FloeError::Storage(format!(
                "openai-compat returned {} embeddings for batch of {} texts",
                parsed.data.len(),
                chunk.len()
            )));
        }

        parsed.data.sort_by_key(|item| item.index);
        let mut out = Vec::with_capacity(parsed.data.len());
        for (expected_idx, item) in parsed.data.into_iter().enumerate() {
            if item.index != expected_idx {
                return Err(FloeError::Storage(format!(
                    "openai-compat response index mismatch: expected {expected_idx}, got {}",
                    item.index
                )));
            }
            if item.embedding.len() != self.dim {
                return Err(FloeError::SchemaMismatch {
                    namespace: "openai-compat".to_string(),
                    reason: format!(
                        "embedding vector dimension mismatch: expected {}, got {}",
                        self.dim,
                        item.embedding.len()
                    ),
                });
            }
            out.push(item.embedding);
        }
        Ok(out)
    }
}

#[async_trait]
impl Embedder for OpenAiCompatEmbedder {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let chunks: Vec<Vec<String>> = texts.chunks(self.batch_size).map(|c| c.to_vec()).collect();
        let batch_results: Vec<Vec<Vec<f32>>> = stream::iter(chunks)
            .map(|chunk| self.embed_chunk(chunk))
            .buffered(self.max_concurrency)
            .try_collect()
            .await?;

        let mut all = Vec::with_capacity(texts.len());
        for batch in batch_results {
            all.extend(batch);
        }
        Ok(all)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn provider_name(&self) -> &str {
        "openai-compat"
    }
}

/// Resolves an OpenAI-compatible base URL into its embeddings endpoint URL.
pub fn resolve_openai_embeddings_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/embeddings") {
        trimmed.to_string()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/embeddings")
    } else {
        format!("{trimmed}/v1/embeddings")
    }
}

/// Configuration for [`OllamaEmbedder`].
#[derive(Debug, Clone)]
pub struct OllamaConfig {
    pub base_url: String,
    pub model: String,
    pub dim: usize,
    pub batch_size: usize,
    pub max_concurrency: usize,
    pub max_retries: usize,
    pub base_retry_delay: Duration,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434".to_string(),
            model: "nomic-embed-text".to_string(),
            dim: 768,
            batch_size: 32,
            max_concurrency: 2,
            max_retries: 3,
            base_retry_delay: Duration::from_millis(200),
        }
    }
}

/// Local/remote Ollama `/api/embed` batch embedding provider.
#[derive(Debug, Clone)]
pub struct OllamaEmbedder {
    client: Client,
    endpoint_url: String,
    model: String,
    dim: usize,
    batch_size: usize,
    max_concurrency: usize,
    max_retries: usize,
    base_retry_delay: Duration,
}

#[derive(Debug, Serialize)]
struct OllamaEmbedRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Debug, Deserialize)]
struct OllamaEmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

impl OllamaEmbedder {
    pub fn new(config: OllamaConfig) -> Result<Self> {
        if config.dim == 0 {
            return Err(FloeError::InvalidQuery(
                "OllamaConfig.dim must be greater than 0".to_string(),
            ));
        }
        if config.batch_size == 0 {
            return Err(FloeError::InvalidQuery(
                "OllamaConfig.batch_size must be greater than 0".to_string(),
            ));
        }
        if config.max_concurrency == 0 {
            return Err(FloeError::InvalidQuery(
                "OllamaConfig.max_concurrency must be greater than 0".to_string(),
            ));
        }
        if config.base_url.trim().is_empty() {
            return Err(FloeError::InvalidQuery(
                "OllamaConfig.base_url must not be empty".to_string(),
            ));
        }
        if config.model.trim().is_empty() {
            return Err(FloeError::InvalidQuery(
                "OllamaConfig.model must not be empty".to_string(),
            ));
        }

        let client = Client::builder()
            .timeout(DEFAULT_HTTP_TIMEOUT)
            .build()
            .map_err(|e| FloeError::Storage(format!("failed to build HTTP client: {e}")))?;

        let endpoint_url = resolve_ollama_embed_url(&config.base_url);

        Ok(Self {
            client,
            endpoint_url,
            model: config.model,
            dim: config.dim,
            batch_size: config.batch_size,
            max_concurrency: config.max_concurrency,
            max_retries: config.max_retries,
            base_retry_delay: config.base_retry_delay,
        })
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    async fn embed_chunk(&self, chunk: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let body = OllamaEmbedRequest {
            model: &self.model,
            input: &chunk,
        };

        let resp_text = send_json_with_retry(
            &self.client,
            &self.endpoint_url,
            None,
            &body,
            self.max_retries,
            self.base_retry_delay,
            "ollama",
        )
        .await?;

        let parsed: OllamaEmbedResponse = serde_json::from_str(&resp_text).map_err(|e| {
            FloeError::Storage(format!("ollama failed to parse /api/embed response: {e}"))
        })?;

        if parsed.embeddings.len() != chunk.len() {
            return Err(FloeError::Storage(format!(
                "ollama returned {} embeddings for batch of {} texts",
                parsed.embeddings.len(),
                chunk.len()
            )));
        }

        for vec in &parsed.embeddings {
            if vec.len() != self.dim {
                return Err(FloeError::SchemaMismatch {
                    namespace: "ollama".to_string(),
                    reason: format!(
                        "embedding vector dimension mismatch: expected {}, got {}",
                        self.dim,
                        vec.len()
                    ),
                });
            }
        }
        Ok(parsed.embeddings)
    }
}

#[async_trait]
impl Embedder for OllamaEmbedder {
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let chunks: Vec<Vec<String>> = texts.chunks(self.batch_size).map(|c| c.to_vec()).collect();
        let batch_results: Vec<Vec<Vec<f32>>> = stream::iter(chunks)
            .map(|chunk| self.embed_chunk(chunk))
            .buffered(self.max_concurrency)
            .try_collect()
            .await?;

        let mut all = Vec::with_capacity(texts.len());
        for batch in batch_results {
            all.extend(batch);
        }
        Ok(all)
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn provider_name(&self) -> &str {
        "ollama"
    }
}

/// Resolves an Ollama base URL into its `/api/embed` endpoint URL.
pub fn resolve_ollama_embed_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/api/embed") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/api/embed")
    }
}

async fn send_json_with_retry<T: Serialize + ?Sized>(
    client: &Client,
    url: &str,
    bearer_token: Option<&str>,
    body: &T,
    max_retries: usize,
    base_retry_delay: Duration,
    provider: &str,
) -> Result<String> {
    let mut attempt = 0usize;
    loop {
        let mut req = client.post(url).json(body);
        if let Some(token) = bearer_token.filter(|t| !t.is_empty()) {
            req = req.bearer_auth(token);
        }

        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    match resp.text().await {
                        Ok(text) => return Ok(text),
                        Err(err) if attempt < max_retries && is_transient_reqwest_error(&err) => {
                            let delay = exponential_backoff(base_retry_delay, attempt);
                            attempt += 1;
                            if !delay.is_zero() {
                                tokio::time::sleep(delay).await;
                            }
                            continue;
                        }
                        Err(err) => {
                            return Err(FloeError::Storage(format!(
                                "{provider} failed reading response body: {err}"
                            )));
                        }
                    }
                }

                let retry_after = parse_retry_after_secs(&resp);
                let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
                let err_body = resp.text().await.unwrap_or_default();
                let snippet: String = err_body.chars().take(512).collect();

                if retryable && attempt < max_retries {
                    let delay = retry_after
                        .map(|secs| Duration::from_secs(secs).min(MAX_RETRY_DELAY))
                        .unwrap_or_else(|| exponential_backoff(base_retry_delay, attempt));
                    tracing::warn!(
                        provider,
                        status = status.as_u16(),
                        attempt,
                        delay_ms = delay.as_millis() as u64,
                        "embedding request failed with retryable HTTP status; retrying"
                    );
                    attempt += 1;
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    continue;
                }

                return Err(FloeError::Storage(format!(
                    "{provider} embedding request to {url} failed with HTTP {}: {}",
                    status.as_u16(),
                    snippet
                )));
            }
            Err(err) => {
                if attempt < max_retries && is_transient_reqwest_error(&err) {
                    let delay = exponential_backoff(base_retry_delay, attempt);
                    tracing::warn!(
                        provider,
                        attempt,
                        delay_ms = delay.as_millis() as u64,
                        error = %err,
                        "embedding HTTP transport error; retrying"
                    );
                    attempt += 1;
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    continue;
                }
                return Err(FloeError::Storage(format!(
                    "{provider} embedding request to {url} transport error: {err}"
                )));
            }
        }
    }
}

fn is_transient_reqwest_error(err: &reqwest::Error) -> bool {
    !err.is_builder() && (err.is_timeout() || err.is_connect() || err.is_request() || err.is_body())
}

fn parse_retry_after_secs(resp: &reqwest::Response) -> Option<u64> {
    resp.headers()
        .get(RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

fn exponential_backoff(base: Duration, attempt: usize) -> Duration {
    let shift = attempt.min(16) as u32;
    let mult = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
    base.saturating_mul(mult).min(MAX_RETRY_DELAY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_url_resolution_variants() {
        assert_eq!(
            resolve_openai_embeddings_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            resolve_openai_embeddings_url("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            resolve_openai_embeddings_url("http://127.0.0.1:8000"),
            "http://127.0.0.1:8000/v1/embeddings"
        );
        assert_eq!(
            resolve_openai_embeddings_url("http://127.0.0.1:8000/v1/embeddings/"),
            "http://127.0.0.1:8000/v1/embeddings"
        );
    }

    #[test]
    fn ollama_url_resolution_variants() {
        assert_eq!(
            resolve_ollama_embed_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434/api/embed"
        );
        assert_eq!(
            resolve_ollama_embed_url("http://127.0.0.1:11434/"),
            "http://127.0.0.1:11434/api/embed"
        );
        assert_eq!(
            resolve_ollama_embed_url("http://127.0.0.1:11434/api/embed/"),
            "http://127.0.0.1:11434/api/embed"
        );
    }
}
