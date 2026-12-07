use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{FloeError, Result};
use futures::TryStreamExt;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjPath;
use object_store::{
    Error as ObjError, ObjectStore as BackingObjectStore, ObjectStoreExt, PutMode, PutOptions,
    UpdateVersion,
};

use crate::traits::{GetResult, ObjectStore, PutResult};

/// Configuration for S3 / MinIO / Cloudflare R2 object storage via `object_store`.
#[derive(Debug, Clone)]
pub struct S3Config {
    pub bucket: String,
    pub endpoint: Option<String>,
    pub region: Option<String>,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub allow_http: bool,
}

/// Remote [`ObjectStore`] backed by `object_store` 0.14 (S3 / MinIO / R2 / GCS / LocalFS).
#[derive(Debug, Clone)]
pub struct RemoteObjectStore {
    inner: Arc<dyn BackingObjectStore>,
}

impl RemoteObjectStore {
    pub fn new(inner: Arc<dyn BackingObjectStore>) -> Self {
        Self { inner }
    }

    pub fn from_s3(cfg: &S3Config) -> Result<Self> {
        let mut builder = AmazonS3Builder::new().with_bucket_name(&cfg.bucket);
        if let Some(ep) = &cfg.endpoint {
            builder = builder.with_endpoint(ep);
        }
        if let Some(region) = &cfg.region {
            builder = builder.with_region(region);
        }
        if let Some(ak) = &cfg.access_key_id {
            builder = builder.with_access_key_id(ak);
        }
        if let Some(sk) = &cfg.secret_access_key {
            builder = builder.with_secret_access_key(sk);
        }
        if cfg.allow_http {
            builder = builder.with_allow_http(true);
        }
        let store = builder
            .build()
            .map_err(|e| FloeError::Storage(format!("failed to build S3 store: {e}")))?;
        Ok(Self {
            inner: Arc::new(store),
        })
    }

    fn to_obj_path(key: &str) -> Result<ObjPath> {
        ObjPath::parse(key.trim_start_matches('/'))
            .map_err(|e| FloeError::InvalidQuery(format!("invalid object key '{key}': {e}")))
    }

    fn map_err(key: &str, expected: Option<String>, err: ObjError) -> FloeError {
        match err {
            ObjError::NotFound { .. } => FloeError::NotFound {
                key: key.to_string(),
            },
            ObjError::AlreadyExists { .. } | ObjError::Precondition { .. } => {
                FloeError::PreconditionFailed {
                    key: key.to_string(),
                    expected,
                }
            }
            ObjError::InvalidPath { source } => {
                FloeError::InvalidQuery(format!("invalid path '{key}': {source}"))
            }
            other => FloeError::Storage(other.to_string()),
        }
    }
}

#[async_trait]
impl ObjectStore for RemoteObjectStore {
    async fn get(&self, key: &str) -> Result<GetResult> {
        let path = Self::to_obj_path(key)?;
        let res = self
            .inner
            .get(&path)
            .await
            .map_err(|e| Self::map_err(key, None, e))?;
        let etag = res.meta.e_tag.clone().unwrap_or_default();
        let bytes = res.bytes().await.map_err(|e| Self::map_err(key, None, e))?;
        Ok(GetResult { bytes, etag })
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        if range.start > range.end {
            return Err(FloeError::InvalidQuery(format!(
                "invalid byte range {range:?} for {key}"
            )));
        }
        let path = Self::to_obj_path(key)?;
        self.inner
            .get_range(&path, range)
            .await
            .map_err(|e| Self::map_err(key, None, e))
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let path = Self::to_obj_path(key)?;
        let res = self
            .inner
            .put(&path, bytes.into())
            .await
            .map_err(|e| Self::map_err(key, None, e))?;
        Ok(PutResult {
            etag: res.e_tag.unwrap_or_default(),
        })
    }

    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let path = Self::to_obj_path(key)?;
        let opts = PutOptions {
            mode: PutMode::Create,
            ..Default::default()
        };
        let res = self
            .inner
            .put_opts(&path, bytes.into(), opts)
            .await
            .map_err(|e| Self::map_err(key, None, e))?;
        Ok(PutResult {
            etag: res.e_tag.unwrap_or_default(),
        })
    }

    async fn put_if_match(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: &str,
    ) -> Result<PutResult> {
        let path = Self::to_obj_path(key)?;
        let opts = PutOptions {
            mode: PutMode::Update(UpdateVersion {
                e_tag: Some(expected_etag.to_string()),
                version: None,
            }),
            ..Default::default()
        };
        let res = self
            .inner
            .put_opts(&path, bytes.into(), opts)
            .await
            .map_err(|e| match e {
                ObjError::NotFound { .. } => FloeError::PreconditionFailed {
                    key: key.to_string(),
                    expected: Some(expected_etag.to_string()),
                },
                other => Self::map_err(key, Some(expected_etag.to_string()), other),
            })?;
        Ok(PutResult {
            etag: res.e_tag.unwrap_or_default(),
        })
    }

    async fn delete(&self, key: &str) -> Result<()> {
        let path = Self::to_obj_path(key)?;
        match self.inner.delete(&path).await {
            Ok(()) | Err(ObjError::NotFound { .. }) => Ok(()),
            Err(e) => Err(Self::map_err(key, None, e)),
        }
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let normalized = prefix.trim_start_matches('/');
        let list_path = if normalized.is_empty() {
            None
        } else {
            let dir_part = match normalized.rfind('/') {
                Some(idx) => &normalized[..=idx],
                None => "",
            };
            if dir_part.is_empty() {
                None
            } else {
                Some(Self::to_obj_path(dir_part)?)
            }
        };
        let stream = self.inner.list(list_path.as_ref());
        let metas: Vec<_> = stream
            .try_collect()
            .await
            .map_err(|e| FloeError::Storage(format!("list_prefix '{prefix}' failed: {e}")))?;
        let mut keys: Vec<String> = metas
            .into_iter()
            .map(|m| m.location.to_string())
            .filter(|k| k.starts_with(normalized))
            .collect();
        keys.sort();
        Ok(keys)
    }
}
