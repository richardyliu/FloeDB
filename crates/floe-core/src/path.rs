use crate::{FloeError, Result, WalSeq};

/// Validates that a namespace ID is 1..=64 bytes and contains only `[a-zA-Z0-9_-]`.
pub fn validate_namespace_id(ns: &str) -> Result<()> {
    if ns.is_empty() || ns.len() > 64 {
        return Err(FloeError::InvalidQuery(format!(
            "namespace id must be 1..=64 characters, got length {}",
            ns.len()
        )));
    }
    if !ns
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(FloeError::InvalidQuery(format!(
            "namespace id '{ns}' contains invalid characters; only [a-zA-Z0-9_-] allowed"
        )));
    }
    Ok(())
}

/// Canonical object-store key for a namespace's `manifest.json`.
pub fn manifest_key(ns: &str) -> String {
    format!("namespaces/{ns}/manifest.json")
}

/// Canonical object-store key for a WAL segment.
pub fn wal_key(ns: &str, seq: WalSeq) -> String {
    format!("namespaces/{ns}/wal/{seq:016}.wal")
}

/// Canonical object-store prefix for an immutable index snapshot.
pub fn index_prefix(ns: &str, index_id: &str) -> String {
    format!("namespaces/{ns}/indexes/{index_id}")
}

/// Canonical object-store key for a file inside an index snapshot prefix.
pub fn index_file_key(prefix: &str, file: &str) -> String {
    let trimmed_prefix = prefix.trim_end_matches('/');
    let trimmed_file = file.trim_start_matches('/');
    format!("{trimmed_prefix}/{trimmed_file}")
}

/// Canonical object-store key for a v2 immutable sharded cluster postings file.
pub fn cluster_postings_key(ns: &str, cluster_ulid: &str) -> String {
    format!("namespaces/{ns}/clusters/{cluster_ulid}.pst")
}

/// Canonical object-store key for a v2 immutable sharded cluster BQ file.
pub fn cluster_bq_key(ns: &str, cluster_ulid: &str) -> String {
    format!("namespaces/{ns}/clusters/{cluster_ulid}.bq")
}

/// Returns `true` if `key` is a v2 sharded cluster object (`*/clusters/*`).
pub fn is_cluster_key(key: &str) -> bool {
    let normalized = key.trim_start_matches('/');
    normalized.contains("/clusters/") || normalized.starts_with("clusters/")
}

/// Returns `true` if `key` is an immutable WAL, index, or cluster object
/// (`*/wal/*`, `*/indexes/*`, or `*/clusters/*`).
pub fn is_immutable_key(key: &str) -> bool {
    let normalized = key.trim_start_matches('/');
    normalized.contains("/wal/")
        || normalized.contains("/indexes/")
        || normalized.contains("/clusters/")
        || normalized.starts_with("wal/")
        || normalized.starts_with("indexes/")
        || normalized.starts_with("clusters/")
}
