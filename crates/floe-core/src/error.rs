/// Unified error taxonomy across all Floe crates.
#[derive(Debug, thiserror::Error)]
pub enum FloeError {
    #[error("object not found: {key}")]
    NotFound { key: String },

    #[error("CAS precondition failed for {key} (expected etag {expected:?})")]
    PreconditionFailed {
        key: String,
        expected: Option<String>,
    },

    #[error("data corruption detected in {key}: {reason}")]
    CorruptData { key: String, reason: String },

    #[error("schema mismatch in namespace {namespace}: {reason}")]
    SchemaMismatch { namespace: String, reason: String },

    #[error("invalid query or filter: {0}")]
    InvalidQuery(String),

    #[error("namespace already exists: {0}")]
    NamespaceAlreadyExists(String),

    #[error("storage backend error: {0}")]
    Storage(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, FloeError>;
