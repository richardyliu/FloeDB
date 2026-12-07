use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use bytes::Bytes;
use floe_core::{FloeError, Result};
use tokio::sync::Mutex;

use crate::traits::{GetResult, ObjectStore, PutResult};

const LOCK_STRIPES: usize = 4096;

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Race-free local filesystem [`ObjectStore`] with striped async key locks, `create_new(true)`
/// temp files, atomic `hard_link`/`rename` commits, and sidecar ETag versioning.
#[derive(Debug)]
pub struct LocalFsObjectStore {
    data_root: PathBuf,
    meta_root: PathBuf,
    tmp_root: PathBuf,
    stripes: Vec<Arc<Mutex<()>>>,
    seq: AtomicU64,
}

impl LocalFsObjectStore {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        let data_root = root.join("data");
        let meta_root = root.join("meta");
        let tmp_root = root.join("tmp");
        fs::create_dir_all(&data_root)?;
        fs::create_dir_all(&meta_root)?;
        fs::create_dir_all(&tmp_root)?;

        let mut stripes = Vec::with_capacity(LOCK_STRIPES);
        for _ in 0..LOCK_STRIPES {
            stripes.push(Arc::new(Mutex::new(())));
        }

        Ok(Self {
            data_root,
            meta_root,
            tmp_root,
            stripes,
            seq: AtomicU64::new(1),
        })
    }

    fn stripe_lock(&self, key: &str) -> Arc<Mutex<()>> {
        // FNV-1a 64-bit hash for deterministic uniform stripe distribution.
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in key.as_bytes() {
            hash ^= *b as u64;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        Arc::clone(&self.stripes[(hash as usize) % LOCK_STRIPES])
    }

    fn validate_and_resolve(&self, key: &str) -> Result<(PathBuf, PathBuf)> {
        let rel = validate_relative_key(key)?;
        let data_path = self.data_root.join(&rel);
        let mut meta_rel = rel.as_os_str().to_os_string();
        meta_rel.push(".etag");
        let meta_path = self.meta_root.join(meta_rel);
        Ok((data_path, meta_path))
    }

    fn next_etag(&self) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        format!("fs-{nanos:x}-{n:016x}")
    }

    fn create_temp_file(&self, contents: &[u8]) -> Result<(PathBuf, TempFileGuard)> {
        for _ in 0..16 {
            let n = self.seq.fetch_add(1, Ordering::Relaxed);
            let tmp_path = self
                .tmp_root
                .join(format!("tmp-{}-{n}.part", std::process::id()));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(mut file) => {
                    let guard = TempFileGuard::new(tmp_path.clone());
                    file.write_all(contents)?;
                    file.sync_all()?;
                    return Ok((tmp_path, guard));
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(FloeError::Io(e)),
            }
        }
        Err(FloeError::Storage(
            "failed to allocate unique temp file".to_string(),
        ))
    }
}

fn validate_relative_key(key: &str) -> Result<PathBuf> {
    if key.is_empty() {
        return Err(FloeError::InvalidQuery(
            "object key cannot be empty".to_string(),
        ));
    }
    let trimmed = key.trim_start_matches('/');
    if trimmed.is_empty() {
        return Err(FloeError::InvalidQuery(
            "object key cannot be root".to_string(),
        ));
    }
    let mut rel = PathBuf::new();
    for segment in trimmed.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return Err(FloeError::InvalidQuery(format!(
                "invalid segment in object key '{key}'"
            )));
        }
        let comp = Path::new(segment).components().next();
        match comp {
            Some(Component::Normal(_)) => rel.push(segment),
            _ => {
                return Err(FloeError::InvalidQuery(format!(
                    "invalid path component in object key '{key}'"
                )));
            }
        }
    }
    Ok(rel)
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn read_etag_file(meta_path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(meta_path) {
        Ok(s) => Ok(Some(s.trim().to_string())),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(FloeError::Io(e)),
    }
}

fn collect_keys_recursive(
    root: &Path,
    dir: &Path,
    prefix: &str,
    out: &mut Vec<String>,
) -> Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(FloeError::Io(e)),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            collect_keys_recursive(root, &path, prefix, out)?;
        } else if file_type.is_file() {
            if let Ok(rel) = path.strip_prefix(root) {
                let mut parts = Vec::new();
                for comp in rel.components() {
                    if let Component::Normal(s) = comp {
                        parts.push(s.to_string_lossy().into_owned());
                    }
                }
                let key = parts.join("/");
                if key.starts_with(prefix) {
                    out.push(key);
                }
            }
        }
    }
    Ok(())
}

async fn run_blocking<F, T>(f: F) -> Result<T>
where
    F: FnOnce() -> Result<T> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| FloeError::Storage(format!("blocking io task failed: {e}")))?
}

#[async_trait]
impl ObjectStore for LocalFsObjectStore {
    async fn get(&self, key: &str) -> Result<GetResult> {
        let (data_path, meta_path) = self.validate_and_resolve(key)?;
        let key_owned = key.to_string();
        let lock = self.stripe_lock(key);
        let _guard = lock.lock().await;

        run_blocking(move || {
            let bytes = match fs::read(&data_path) {
                Ok(b) => Bytes::from(b),
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    return Err(FloeError::NotFound { key: key_owned });
                }
                Err(e) => return Err(FloeError::Io(e)),
            };
            let etag = match read_etag_file(&meta_path)? {
                Some(e) => e,
                None => {
                    let meta = fs::metadata(&data_path)?;
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    format!("fs-ext-{}-{mtime:x}", meta.len())
                }
            };
            Ok(GetResult { bytes, etag })
        })
        .await
    }

    async fn get_range(&self, key: &str, range: std::ops::Range<u64>) -> Result<Bytes> {
        if range.start > range.end {
            return Err(FloeError::InvalidQuery(format!(
                "invalid byte range {range:?} for {key}"
            )));
        }
        let (data_path, _) = self.validate_and_resolve(key)?;
        let key_owned = key.to_string();
        let lock = self.stripe_lock(key);
        let _guard = lock.lock().await;

        run_blocking(move || {
            let mut file = match fs::File::open(&data_path) {
                Ok(f) => f,
                Err(e) if e.kind() == ErrorKind::NotFound => {
                    return Err(FloeError::NotFound { key: key_owned });
                }
                Err(e) => return Err(FloeError::Io(e)),
            };
            let file_len = file.metadata()?.len();
            if range.end > file_len {
                return Err(FloeError::Storage(format!(
                    "byte range {range:?} exceeds object length {file_len} for {key_owned}"
                )));
            }
            let len = (range.end - range.start) as usize;
            if len == 0 {
                return Ok(Bytes::new());
            }
            file.seek(SeekFrom::Start(range.start))?;
            let mut buf = vec![0u8; len];
            file.read_exact(&mut buf)?;
            Ok(Bytes::from(buf))
        })
        .await
    }

    async fn put(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let (data_path, meta_path) = self.validate_and_resolve(key)?;
        let etag = self.next_etag();
        let (tmp_data, mut data_guard) = self.create_temp_file(&bytes)?;
        let (tmp_meta, mut meta_guard) = self.create_temp_file(etag.as_bytes())?;

        let lock = self.stripe_lock(key);
        let _guard = lock.lock().await;

        run_blocking(move || {
            let _keep_data = &mut data_guard;
            let _keep_meta = &mut meta_guard;
            ensure_parent_dir(&data_path)?;
            ensure_parent_dir(&meta_path)?;
            fs::rename(&tmp_data, &data_path)?;
            _keep_data.disarm();
            fs::rename(&tmp_meta, &meta_path)?;
            _keep_meta.disarm();
            Ok(PutResult { etag })
        })
        .await
    }

    async fn put_if_not_exists(&self, key: &str, bytes: Bytes) -> Result<PutResult> {
        let (data_path, meta_path) = self.validate_and_resolve(key)?;
        let key_owned = key.to_string();
        let etag = self.next_etag();
        let (tmp_data, mut data_guard) = self.create_temp_file(&bytes)?;
        let (tmp_meta, mut meta_guard) = self.create_temp_file(etag.as_bytes())?;

        let lock = self.stripe_lock(key);
        let _guard = lock.lock().await;

        run_blocking(move || {
            let _keep_data = &mut data_guard;
            let _keep_meta = &mut meta_guard;
            if data_path.exists() {
                return Err(FloeError::PreconditionFailed {
                    key: key_owned,
                    expected: None,
                });
            }
            ensure_parent_dir(&data_path)?;
            ensure_parent_dir(&meta_path)?;
            // `hard_link` is atomic at the OS VFS layer and fails with AlreadyExists on race.
            match fs::hard_link(&tmp_data, &data_path) {
                Ok(()) => {
                    let _ = fs::remove_file(&tmp_data);
                    _keep_data.disarm();
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    return Err(FloeError::PreconditionFailed {
                        key: key_owned,
                        expected: None,
                    });
                }
                Err(e) => return Err(FloeError::Io(e)),
            }
            fs::rename(&tmp_meta, &meta_path)?;
            _keep_meta.disarm();
            Ok(PutResult { etag })
        })
        .await
    }

    async fn put_if_match(
        &self,
        key: &str,
        bytes: Bytes,
        expected_etag: &str,
    ) -> Result<PutResult> {
        let (data_path, meta_path) = self.validate_and_resolve(key)?;
        let key_owned = key.to_string();
        let expected_owned = expected_etag.to_string();
        let new_etag = self.next_etag();
        let (tmp_data, mut data_guard) = self.create_temp_file(&bytes)?;
        let (tmp_meta, mut meta_guard) = self.create_temp_file(new_etag.as_bytes())?;

        let lock = self.stripe_lock(key);
        let _guard = lock.lock().await;

        run_blocking(move || {
            let _keep_data = &mut data_guard;
            let _keep_meta = &mut meta_guard;
            if !data_path.exists() {
                return Err(FloeError::PreconditionFailed {
                    key: key_owned,
                    expected: Some(expected_owned),
                });
            }
            let current = read_etag_file(&meta_path)?;
            if current.as_deref() != Some(expected_owned.as_str()) {
                return Err(FloeError::PreconditionFailed {
                    key: key_owned,
                    expected: Some(expected_owned),
                });
            }
            ensure_parent_dir(&data_path)?;
            ensure_parent_dir(&meta_path)?;
            fs::rename(&tmp_data, &data_path)?;
            _keep_data.disarm();
            fs::rename(&tmp_meta, &meta_path)?;
            _keep_meta.disarm();
            Ok(PutResult { etag: new_etag })
        })
        .await
    }

    async fn delete(&self, key: &str) -> Result<()> {
        let (data_path, meta_path) = self.validate_and_resolve(key)?;
        let lock = self.stripe_lock(key);
        let _guard = lock.lock().await;

        run_blocking(move || {
            match fs::remove_file(&data_path) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(FloeError::Io(e)),
            }
            match fs::remove_file(&meta_path) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(FloeError::Io(e)),
            }
            Ok(())
        })
        .await
    }

    async fn list_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let data_root = self.data_root.clone();
        let prefix_owned = prefix.trim_start_matches('/').to_string();
        run_blocking(move || {
            let mut out = Vec::new();
            collect_keys_recursive(&data_root, &data_root, &prefix_owned, &mut out)?;
            out.sort();
            Ok(out)
        })
        .await
    }
}
