use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{manifest_key, validate_namespace_id, ETag, FloeError, Manifest, Result};
use floe_storage::ObjectStore;

#[async_trait]
pub trait ManifestStore: Send + Sync + 'static {
    async fn load(&self, ns: &str) -> Result<(Manifest, ETag)>;
    async fn create_if_absent(&self, manifest: &Manifest) -> Result<ETag>;
    async fn commit_cas(&self, manifest: &Manifest, expected_etag: &str) -> Result<ETag>;
}

/// CAS-backed [`ManifestStore`] reading and writing `namespaces/<ns>/manifest.json`
/// directly on [`ObjectStore`] (never cached).
#[derive(Debug)]
pub struct ObjectStoreManifestStore<S: ObjectStore> {
    store: Arc<S>,
}

impl<S: ObjectStore> Clone for ObjectStoreManifestStore<S> {
    fn clone(&self) -> Self {
        Self {
            store: Arc::clone(&self.store),
        }
    }
}

impl<S: ObjectStore> ObjectStoreManifestStore<S> {
    pub fn new(store: Arc<S>) -> Self {
        Self { store }
    }

    pub fn store(&self) -> &Arc<S> {
        &self.store
    }

    /// Deletes ONLY `namespaces/<ns>/manifest.json` after verifying it exists,
    /// returning `FloeError::NotFound` if the namespace/branch manifest does not exist.
    pub async fn delete_manifest(&self, ns: &str) -> Result<()> {
        validate_namespace_id(ns)?;
        let _ = self.load(ns).await?;
        let key = manifest_key(ns);
        self.store.delete(&key).await
    }

    fn validate_manifest(key: &str, expected_ns: &str, manifest: &Manifest) -> Result<()> {
        if manifest.schema_version != 1 {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "unsupported manifest schema_version {}",
                    manifest.schema_version
                ),
            });
        }
        if manifest.namespace != expected_ns {
            return Err(FloeError::CorruptData {
                key: key.to_string(),
                reason: format!(
                    "manifest namespace '{}' does not match requested '{}'",
                    manifest.namespace, expected_ns
                ),
            });
        }
        Ok(())
    }
}

#[async_trait]
impl<S: ObjectStore> ManifestStore for ObjectStoreManifestStore<S> {
    async fn load(&self, ns: &str) -> Result<(Manifest, ETag)> {
        validate_namespace_id(ns)?;
        let key = manifest_key(ns);
        let res = self.store.get(&key).await?;
        let manifest: Manifest =
            serde_json::from_slice(&res.bytes).map_err(|e| FloeError::CorruptData {
                key: key.clone(),
                reason: format!("invalid manifest JSON: {e}"),
            })?;
        Self::validate_manifest(&key, ns, &manifest)?;
        Ok((manifest, res.etag))
    }

    async fn create_if_absent(&self, manifest: &Manifest) -> Result<ETag> {
        validate_namespace_id(&manifest.namespace)?;
        let key = manifest_key(&manifest.namespace);
        Self::validate_manifest(&key, &manifest.namespace, manifest)?;
        if manifest.generation == 0 {
            return Err(FloeError::InvalidQuery(
                "manifest generation must be >= 1".to_string(),
            ));
        }
        let bytes = Bytes::from(
            serde_json::to_vec(manifest)
                .map_err(|e| FloeError::Storage(format!("manifest serialize error: {e}")))?,
        );
        let put = self.store.put_if_not_exists(&key, bytes).await?;
        Ok(put.etag)
    }

    async fn commit_cas(&self, manifest: &Manifest, expected_etag: &str) -> Result<ETag> {
        validate_namespace_id(&manifest.namespace)?;
        let key = manifest_key(&manifest.namespace);
        Self::validate_manifest(&key, &manifest.namespace, manifest)?;
        if manifest.generation == 0 {
            return Err(FloeError::InvalidQuery(
                "manifest generation must be >= 1".to_string(),
            ));
        }
        let bytes = Bytes::from(
            serde_json::to_vec(manifest)
                .map_err(|e| FloeError::Storage(format!("manifest serialize error: {e}")))?,
        );
        let put = self.store.put_if_match(&key, bytes, expected_etag).await?;
        Ok(put.etag)
    }
}
