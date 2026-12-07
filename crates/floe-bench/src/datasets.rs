//! Dataset loaders, TEXMEX `.fvecs`/`.ivecs` codecs, SIFT-1M cache helper,
//! generic JSONL / raw binary loaders, exact ground truth computation, and
//! adversarial hard-distribution generator for Floe benchmarks.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use floe_core::{score_vector, DistanceMetric, DocId, Document, FloeError, Result};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Deserialize;

/// Default local cache directory for the official TEXMEX SIFT-1M dataset.
pub const DEFAULT_SIFT1M_DIR: &str = ".floe-data/datasets/sift1m";

/// Official IRISA TEXMEX FTP URL for SIFT-1M (`sift.tar.gz`).
pub const SIFT1M_TAR_URL: &str = "ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz";

/// Exact expected byte size of `sift_base.fvecs` (`1,000,000 * (4 + 128 * 4)`).
pub const SIFT1M_BASE_BYTES: u64 = 516_000_000;

/// Exact expected byte size of `sift_query.fvecs` (`10,000 * (4 + 128 * 4)`).
pub const SIFT1M_QUERY_BYTES: u64 = 5_160_000;

/// Exact expected byte size of `sift_groundtruth.ivecs` (`10,000 * (4 + 100 * 4)`).
pub const SIFT1M_GT_BYTES: u64 = 4_040_000;

/// Verified SHA-256 digest of official TEXMEX `sift_base.fvecs`.
pub const SIFT1M_BASE_SHA256: &str =
    "21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816";

/// Verified SHA-256 digest of official TEXMEX `sift_query.fvecs`.
pub const SIFT1M_QUERY_SHA256: &str =
    "f7fc9be140accdfd64116c2fa2365ecdb69b8f084970c6b0532db5ff79ac8fdc";

/// Verified SHA-256 digest of official TEXMEX `sift_groundtruth.ivecs`.
pub const SIFT1M_GT_SHA256: &str =
    "2b71de0a8d5a83e6a84eec3e23fb8b611d8801dd9b3a6cd62f070ab65ea65f4f";

/// Upper safety bound on vector dimension / neighbor list length to prevent OOM
/// allocations when parsing corrupted binary headers.
const MAX_RECORD_ELEMENTS: usize = 1_048_576;

/// Buffered I/O capacity (1 MiB) for high-throughput dataset reads/writes.
const IO_BUF_CAPACITY: usize = 1 << 20;

/// Loaded vector benchmark dataset with queries and exact top-K ground truth.
#[derive(Debug, Clone)]
pub struct VectorDataset {
    pub name: String,
    pub metric: DistanceMetric,
    pub dim: usize,
    pub doc_ids: Vec<DocId>,
    pub base_vectors: Vec<Vec<f32>>,
    pub queries: Vec<Vec<f32>>,
    pub ground_truth: Vec<Vec<DocId>>,
}

impl VectorDataset {
    /// Converts the dataset's base vectors and IDs into Floe [`Document`]s with
    /// empty attribute maps.
    #[allow(clippy::wrong_self_convention)]
    pub fn into_documents(&self) -> Vec<Document> {
        self.doc_ids
            .iter()
            .zip(self.base_vectors.iter())
            .map(|(id, vector)| Document {
                id: id.clone(),
                vector: vector.clone(),
                attributes: BTreeMap::new(),
            })
            .collect()
    }

    /// Number of base vectors in the dataset.
    pub fn len(&self) -> usize {
        self.base_vectors.len()
    }

    /// Returns `true` if the dataset contains no base vectors.
    pub fn is_empty(&self) -> bool {
        self.base_vectors.is_empty()
    }
}

/// Resolved local paths to the cached SIFT-1M TEXMEX files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sift1mPaths {
    pub base_fvecs: PathBuf,
    pub query_fvecs: PathBuf,
    pub gt_ivecs: PathBuf,
}

/// Canonical Floe document ID for a 0-based TEXMEX vector index.
pub fn texmex_doc_id(index: usize) -> DocId {
    format!("vec-{index:07}")
}

fn corrupt(path: &Path, reason: impl Into<String>) -> FloeError {
    FloeError::CorruptData {
        key: path.display().to_string(),
        reason: reason.into(),
    }
}

/// Attempts to read an exact 4-byte little-endian `i32` record header.
///
/// Returns:
/// - `Ok(None)` on clean EOF (0 bytes read)
/// - `Ok(Some(header))` on a full 4-byte header
/// - `Err(FloeError::CorruptData)` if 1..=3 trailing bytes are present at EOF
fn read_optional_i32_le<R: Read>(reader: &mut R, path: &Path) -> Result<Option<i32>> {
    let mut buf = [0u8; 4];
    let mut filled = 0usize;
    while filled < 4 {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(None);
                }
                return Err(corrupt(
                    path,
                    format!("unexpected partial trailing header ({filled} of 4 bytes)"),
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(FloeError::Io(e)),
        }
    }
    Ok(Some(i32::from_le_bytes(buf)))
}

fn read_exact_or_corrupt<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    path: &Path,
    record_idx: usize,
) -> Result<()> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Err(corrupt(
            path,
            format!("truncated record payload at index {record_idx}"),
        )),
        Err(e) => Err(FloeError::Io(e)),
    }
}

/// Reads a TEXMEX `.fvecs` file (`[dim: i32 LE][dim * f32 LE]` per record).
///
/// Validates `dim > 0`, consistent `dim` across all records, finite `f32`
/// values, and exact EOF without partial trailing bytes. Returns
/// [`FloeError::CorruptData`] on truncation, empty files, or schema mismatch.
pub fn read_fvecs(path: &Path, limit: Option<usize>) -> Result<(usize, Vec<Vec<f32>>)> {
    if limit == Some(0) {
        return Ok((0, Vec::new()));
    }

    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);

    let mut expected_dim: Option<usize> = None;
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut vectors: Vec<Vec<f32>> = Vec::new();

    while limit.is_none_or(|max| vectors.len() < max) {
        let Some(dim_i32) = read_optional_i32_le(&mut reader, path)? else {
            break;
        };

        if dim_i32 <= 0 {
            return Err(corrupt(
                path,
                format!(
                    "non-positive vector dimension {dim_i32} at record {}",
                    vectors.len()
                ),
            ));
        }
        let dim = dim_i32 as usize;
        if dim > MAX_RECORD_ELEMENTS {
            return Err(corrupt(
                path,
                format!(
                    "vector dimension {dim} exceeds safety limit {MAX_RECORD_ELEMENTS} at record {}",
                    vectors.len()
                ),
            ));
        }

        match expected_dim {
            None => {
                expected_dim = Some(dim);
                let payload_bytes = dim
                    .checked_mul(4)
                    .ok_or_else(|| corrupt(path, "vector payload byte size overflow"))?;
                raw_buf.resize(payload_bytes, 0);

                let record_bytes = (payload_bytes as u64).saturating_add(4);
                if let Some(est_records) = file_len.checked_div(record_bytes) {
                    let est_records = est_records as usize;
                    let cap = limit.map_or(est_records, |max| max.min(est_records));
                    vectors.reserve(cap);
                }
            }
            Some(prev) if prev != dim => {
                return Err(corrupt(
                    path,
                    format!(
                        "inconsistent dimension at record {}: expected {prev}, got {dim}",
                        vectors.len()
                    ),
                ));
            }
            Some(_) => {}
        }

        read_exact_or_corrupt(&mut reader, &mut raw_buf, path, vectors.len())?;

        let mut vec = Vec::with_capacity(dim);
        for (coord_idx, &chunk) in raw_buf.as_chunks::<4>().0.iter().enumerate() {
            let val = f32::from_le_bytes(chunk);
            if !val.is_finite() {
                return Err(corrupt(
                    path,
                    format!(
                        "non-finite float at record {} coord {coord_idx}: {val}",
                        vectors.len()
                    ),
                ));
            }
            vec.push(val);
        }
        vectors.push(vec);
    }

    let dim = expected_dim.ok_or_else(|| corrupt(path, "empty .fvecs file (0 records)"))?;
    Ok((dim, vectors))
}

/// Reads a TEXMEX `.ivecs` file (`[k: i32 LE][k * i32 LE]` per record).
///
/// Validates `k > 0`, non-negative integer IDs, consistent `k` across all
/// records, and exact EOF without partial trailing bytes. Returns
/// [`FloeError::CorruptData`] on truncation, empty files, or invalid records.
pub fn read_ivecs(path: &Path, limit: Option<usize>) -> Result<(usize, Vec<Vec<u32>>)> {
    if limit == Some(0) {
        return Ok((0, Vec::new()));
    }

    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);

    let mut expected_k: Option<usize> = None;
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut lists: Vec<Vec<u32>> = Vec::new();

    while limit.is_none_or(|max| lists.len() < max) {
        let Some(k_i32) = read_optional_i32_le(&mut reader, path)? else {
            break;
        };

        if k_i32 <= 0 {
            return Err(corrupt(
                path,
                format!("non-positive list length {k_i32} at record {}", lists.len()),
            ));
        }
        let k = k_i32 as usize;
        if k > MAX_RECORD_ELEMENTS {
            return Err(corrupt(
                path,
                format!(
                    "list length {k} exceeds safety limit {MAX_RECORD_ELEMENTS} at record {}",
                    lists.len()
                ),
            ));
        }

        match expected_k {
            None => {
                expected_k = Some(k);
                let payload_bytes = k
                    .checked_mul(4)
                    .ok_or_else(|| corrupt(path, "ivecs payload byte size overflow"))?;
                raw_buf.resize(payload_bytes, 0);

                let record_bytes = (payload_bytes as u64).saturating_add(4);
                if let Some(est_records) = file_len.checked_div(record_bytes) {
                    let est_records = est_records as usize;
                    let cap = limit.map_or(est_records, |max| max.min(est_records));
                    lists.reserve(cap);
                }
            }
            Some(prev) if prev != k => {
                return Err(corrupt(
                    path,
                    format!(
                        "inconsistent list length at record {}: expected {prev}, got {k}",
                        lists.len()
                    ),
                ));
            }
            Some(_) => {}
        }

        read_exact_or_corrupt(&mut reader, &mut raw_buf, path, lists.len())?;

        let mut row = Vec::with_capacity(k);
        for (elem_idx, &chunk) in raw_buf.as_chunks::<4>().0.iter().enumerate() {
            let id_i32 = i32::from_le_bytes(chunk);
            if id_i32 < 0 {
                return Err(corrupt(
                    path,
                    format!(
                        "negative neighbor id {id_i32} at record {} pos {elem_idx}",
                        lists.len()
                    ),
                ));
            }
            row.push(id_i32 as u32);
        }
        lists.push(row);
    }

    let k = expected_k.ok_or_else(|| corrupt(path, "empty .ivecs file (0 records)"))?;
    Ok((k, lists))
}

/// Writes vectors in TEXMEX `.fvecs` binary format (`[dim: i32 LE][dim * f32 LE]`).
pub fn write_fvecs(path: &Path, vectors: &[Vec<f32>]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let expected_dim = vectors.first().map(Vec::len).unwrap_or(0);
    if !vectors.is_empty() && expected_dim == 0 {
        return Err(FloeError::InvalidQuery(
            "cannot write zero-dimensional vectors to .fvecs".to_string(),
        ));
    }
    let dim_i32 = i32::try_from(expected_dim).map_err(|_| {
        FloeError::InvalidQuery(format!("vector dimension {expected_dim} exceeds i32::MAX"))
    })?;

    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(IO_BUF_CAPACITY, file);
    for (idx, vec) in vectors.iter().enumerate() {
        if vec.len() != expected_dim {
            return Err(FloeError::InvalidQuery(format!(
                "inconsistent vector dimension at index {idx}: expected {expected_dim}, got {}",
                vec.len()
            )));
        }
        writer.write_all(&dim_i32.to_le_bytes())?;
        for &val in vec {
            if !val.is_finite() {
                return Err(FloeError::InvalidQuery(format!(
                    "non-finite float in vector {idx}: {val}"
                )));
            }
            writer.write_all(&val.to_le_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}

/// Writes integer ID lists in TEXMEX `.ivecs` binary format (`[k: i32 LE][k * i32 LE]`).
pub fn write_ivecs(path: &Path, lists: &[Vec<u32>]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let expected_k = lists.first().map(Vec::len).unwrap_or(0);
    if !lists.is_empty() && expected_k == 0 {
        return Err(FloeError::InvalidQuery(
            "cannot write empty neighbor lists to .ivecs".to_string(),
        ));
    }
    let k_i32 = i32::try_from(expected_k).map_err(|_| {
        FloeError::InvalidQuery(format!("list length {expected_k} exceeds i32::MAX"))
    })?;

    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(IO_BUF_CAPACITY, file);
    for (idx, row) in lists.iter().enumerate() {
        if row.len() != expected_k {
            return Err(FloeError::InvalidQuery(format!(
                "inconsistent list length at index {idx}: expected {expected_k}, got {}",
                row.len()
            )));
        }
        writer.write_all(&k_i32.to_le_bytes())?;
        for &id in row {
            let id_i32 = i32::try_from(id).map_err(|_| {
                FloeError::InvalidQuery(format!("id {id} at record {idx} exceeds i32::MAX"))
            })?;
            writer.write_all(&id_i32.to_le_bytes())?;
        }
    }
    writer.flush()?;
    Ok(())
}

/// Loads a TEXMEX `.fvecs` + optional `.ivecs` dataset.
///
/// Maps vector index `i` to [`texmex_doc_id(i)`] (`vec-0000000`, ...).
///
/// **Subset ground-truth safety:** If `gt_path` is `None`, OR if `base_limit`
/// loads fewer vectors than the full `base_path` corpus, or if the `.ivecs`
/// lists have fewer than `top_k` entries, this function automatically recomputes
/// exact brute-force top-`top_k` ground truth on the loaded base subset using
/// `rayon` so out-of-range IDs from a full-corpus `.ivecs` file are never used.
#[allow(clippy::too_many_arguments)]
pub fn load_texmex_dataset(
    name: &str,
    base_path: &Path,
    queries_path: &Path,
    gt_path: Option<&Path>,
    metric: DistanceMetric,
    base_limit: Option<usize>,
    query_limit: Option<usize>,
    top_k: usize,
) -> Result<VectorDataset> {
    let base_file_len = fs::metadata(base_path)?.len();
    let (base_dim, base_vectors) = read_fvecs(base_path, base_limit)?;
    let (query_dim, queries) = read_fvecs(queries_path, query_limit)?;

    if !base_vectors.is_empty() && !queries.is_empty() && base_dim != query_dim {
        return Err(corrupt(
            queries_path,
            format!("query dimension {query_dim} does not match base dimension {base_dim}"),
        ));
    }
    let dim = if base_dim > 0 { base_dim } else { query_dim };

    let doc_ids: Vec<DocId> = (0..base_vectors.len()).map(texmex_doc_id).collect();
    let effective_k = top_k.min(base_vectors.len());

    // Determine whether we loaded the complete base file (exact byte match).
    let record_bytes = (dim as u64).saturating_mul(4).saturating_add(4);
    let loaded_full_base = record_bytes > 0
        && (base_vectors.len() as u64).saturating_mul(record_bytes) == base_file_len;

    let ground_truth = match gt_path {
        Some(gt) if loaded_full_base => {
            let (gt_k, gt_lists) = read_ivecs(gt, query_limit)?;
            if gt_lists.len() < queries.len() {
                return Err(corrupt(
                    gt,
                    format!(
                        "ground truth has {} rows, fewer than {} queries",
                        gt_lists.len(),
                        queries.len()
                    ),
                ));
            }
            if gt_k >= effective_k {
                let mut mapped = Vec::with_capacity(queries.len());
                for (q_idx, row) in gt_lists.iter().take(queries.len()).enumerate() {
                    let mut ids = Vec::with_capacity(effective_k);
                    for &vec_idx in row.iter().take(effective_k) {
                        let idx = vec_idx as usize;
                        if idx >= base_vectors.len() {
                            return Err(corrupt(
                                gt,
                                format!(
                                    "ground truth index {idx} out of bounds (base_len={}) at query {q_idx}",
                                    base_vectors.len()
                                ),
                            ));
                        }
                        ids.push(texmex_doc_id(idx));
                    }
                    mapped.push(ids);
                }
                mapped
            } else {
                compute_exact_ground_truth(&doc_ids, &base_vectors, &queries, metric, effective_k)
            }
        }
        _ => compute_exact_ground_truth(&doc_ids, &base_vectors, &queries, metric, effective_k),
    };

    Ok(VectorDataset {
        name: name.to_string(),
        metric,
        dim,
        doc_ids,
        base_vectors,
        queries,
        ground_truth,
    })
}

fn file_matches_size(path: &Path, expected_bytes: u64) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() == expected_bytes)
        .unwrap_or(false)
}

/// Ensures the official TEXMEX SIFT-1M files exist and match exact byte sizes
/// inside `cache_dir`, downloading and extracting them via `curl` + `tar` only
/// when missing or incomplete.
///
/// Honors optional `FLOE_SIFT1M_URL` (override primary URL) and
/// `FLOE_SIFT1M_MIRROR_URL` (fallback HTTP mirror if the primary download fails).
pub fn fetch_sift1m(cache_dir: &Path) -> Result<Sift1mPaths> {
    let paths = Sift1mPaths {
        base_fvecs: cache_dir.join("sift_base.fvecs"),
        query_fvecs: cache_dir.join("sift_query.fvecs"),
        gt_ivecs: cache_dir.join("sift_groundtruth.ivecs"),
    };

    if file_matches_size(&paths.base_fvecs, SIFT1M_BASE_BYTES)
        && file_matches_size(&paths.query_fvecs, SIFT1M_QUERY_BYTES)
        && file_matches_size(&paths.gt_ivecs, SIFT1M_GT_BYTES)
    {
        return Ok(paths);
    }

    fs::create_dir_all(cache_dir)?;

    let tar_path = cache_dir.join("sift.tar.gz");
    let primary_url =
        std::env::var("FLOE_SIFT1M_URL").unwrap_or_else(|_| SIFT1M_TAR_URL.to_string());
    let mut candidate_urls = vec![primary_url];
    if let Ok(mirror) = std::env::var("FLOE_SIFT1M_MIRROR_URL") {
        if !mirror.trim().is_empty() {
            candidate_urls.push(mirror);
        }
    }

    let mut downloaded = false;
    let mut last_err = String::new();
    for url in &candidate_urls {
        let output = Command::new("curl")
            .args(["-fSL", "--retry", "3", "--connect-timeout", "30", "-o"])
            .arg(&tar_path)
            .arg(url)
            .output()?;
        if output.status.success() {
            downloaded = true;
            break;
        }
        last_err = format!(
            "curl failed for {url} (status {}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    if !downloaded {
        let _ = fs::remove_file(&tar_path);
        return Err(FloeError::Storage(format!(
            "failed to download SIFT-1M dataset: {last_err}"
        )));
    }

    let tar_output = Command::new("tar")
        .arg("-xzf")
        .arg(&tar_path)
        .arg("-C")
        .arg(cache_dir)
        .args([
            "--strip-components=1",
            "sift/sift_base.fvecs",
            "sift/sift_query.fvecs",
            "sift/sift_groundtruth.ivecs",
        ])
        .output()?;

    let _ = fs::remove_file(&tar_path);

    if !tar_output.status.success() {
        return Err(FloeError::Storage(format!(
            "failed to extract SIFT-1M archive (status {}): {}",
            tar_output.status,
            String::from_utf8_lossy(&tar_output.stderr).trim()
        )));
    }

    for (path, expected) in [
        (&paths.base_fvecs, SIFT1M_BASE_BYTES),
        (&paths.query_fvecs, SIFT1M_QUERY_BYTES),
        (&paths.gt_ivecs, SIFT1M_GT_BYTES),
    ] {
        let actual = fs::metadata(path)
            .map(|m| m.len())
            .map_err(|e| corrupt(path, format!("missing extracted file: {e}")))?;
        if actual != expected {
            return Err(corrupt(
                path,
                format!("unexpected file size: expected {expected} bytes, got {actual} bytes"),
            ));
        }
    }

    Ok(paths)
}

/// Convenience helper that fetches/verifies the SIFT-1M cache and loads it as a
/// [`VectorDataset`] under `DistanceMetric::L2`.
pub fn load_sift1m(
    cache_dir: &Path,
    base_limit: Option<usize>,
    query_limit: Option<usize>,
    top_k: usize,
) -> Result<VectorDataset> {
    let paths = fetch_sift1m(cache_dir)?;
    load_texmex_dataset(
        "sift1m_l2",
        &paths.base_fvecs,
        &paths.query_fvecs,
        Some(&paths.gt_ivecs),
        DistanceMetric::L2,
        base_limit,
        query_limit,
        top_k,
    )
}

#[derive(Deserialize)]
struct JsonlVectorRow {
    #[serde(default)]
    id: Option<String>,
    vector: Vec<f32>,
}

/// Reads newline-delimited JSON vector records of the form
/// `{"id": "...", "vector": [f32, ...]}`.
///
/// Blank lines are skipped. When `"id"` is omitted, assigns `jsonl-{i:07}`
/// based on the 0-based record index. Validates `dim > 0`, consistent `dim`,
/// and finite floats across all records.
pub fn read_jsonl_vectors(
    path: &Path,
    limit: Option<usize>,
) -> Result<(usize, Vec<DocId>, Vec<Vec<f32>>)> {
    if limit == Some(0) {
        return Ok((0, Vec::new(), Vec::new()));
    }

    let file = File::open(path)?;
    let reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);

    let mut expected_dim: Option<usize> = None;
    let mut doc_ids = Vec::new();
    let mut vectors = Vec::new();

    for (line_idx, line_res) in reader.lines().enumerate() {
        if limit.is_some_and(|max| vectors.len() >= max) {
            break;
        }
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let row: JsonlVectorRow = serde_json::from_str(trimmed).map_err(|e| {
            corrupt(
                path,
                format!("invalid JSONL vector at line {}: {e}", line_idx + 1),
            )
        })?;

        let dim = row.vector.len();
        if dim == 0 {
            return Err(corrupt(
                path,
                format!("empty vector at line {}", line_idx + 1),
            ));
        }

        match expected_dim {
            None => expected_dim = Some(dim),
            Some(prev) if prev != dim => {
                return Err(corrupt(
                    path,
                    format!(
                        "inconsistent vector dimension at line {}: expected {prev}, got {dim}",
                        line_idx + 1
                    ),
                ));
            }
            Some(_) => {}
        }

        for (coord_idx, &val) in row.vector.iter().enumerate() {
            if !val.is_finite() {
                return Err(corrupt(
                    path,
                    format!(
                        "non-finite float at line {} coord {coord_idx}: {val}",
                        line_idx + 1
                    ),
                ));
            }
        }

        let record_idx = vectors.len();
        let id = row.id.unwrap_or_else(|| format!("jsonl-{record_idx:07}"));
        doc_ids.push(id);
        vectors.push(row.vector);
    }

    let dim = expected_dim.ok_or_else(|| corrupt(path, "empty JSONL vector file (0 records)"))?;
    Ok((dim, doc_ids, vectors))
}

/// Reads packed little-endian `f32` vectors (`N * dim * 4` bytes).
///
/// Validates `dim > 0`, exact file byte length multiple of `dim * 4`, and
/// finite `f32` values.
pub fn read_raw_f32_bin(path: &Path, dim: usize, limit: Option<usize>) -> Result<Vec<Vec<f32>>> {
    if dim == 0 {
        return Err(FloeError::InvalidQuery(
            "raw binary f32 dimension must be > 0".to_string(),
        ));
    }
    if dim > MAX_RECORD_ELEMENTS {
        return Err(FloeError::InvalidQuery(format!(
            "raw binary f32 dimension {dim} exceeds safety limit {MAX_RECORD_ELEMENTS}"
        )));
    }

    let record_bytes = dim
        .checked_mul(4)
        .ok_or_else(|| FloeError::InvalidQuery("raw binary record size overflow".to_string()))?;
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();

    if file_len == 0 {
        if limit == Some(0) {
            return Ok(Vec::new());
        }
        return Err(corrupt(path, "empty raw f32 binary file (0 bytes)"));
    }
    if file_len % (record_bytes as u64) != 0 {
        return Err(corrupt(
            path,
            format!(
                "file size {file_len} is not a multiple of record size {record_bytes} (dim={dim})"
            ),
        ));
    }

    let total_records = (file_len / (record_bytes as u64)) as usize;
    let to_read = limit.map_or(total_records, |max| max.min(total_records));
    if to_read == 0 {
        return Ok(Vec::new());
    }

    let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);
    let mut raw_buf = vec![0u8; record_bytes];
    let mut vectors = Vec::with_capacity(to_read);

    for rec_idx in 0..to_read {
        read_exact_or_corrupt(&mut reader, &mut raw_buf, path, rec_idx)?;
        let mut vec = Vec::with_capacity(dim);
        for (coord_idx, &chunk) in raw_buf.as_chunks::<4>().0.iter().enumerate() {
            let val = f32::from_le_bytes(chunk);
            if !val.is_finite() {
                return Err(corrupt(
                    path,
                    format!("non-finite float at record {rec_idx} coord {coord_idx}: {val}"),
                ));
            }
            vec.push(val);
        }
        vectors.push(vec);
    }

    Ok(vectors)
}

/// Wrapper for bounded top-K min-heap: orders the *worst* element at the top
/// of a `BinaryHeap` (max-heap) so we can evict the worst entry in `O(log k)`.
struct WorstFirst<'a> {
    score: f32,
    doc_id: &'a str,
}

impl PartialEq for WorstFirst<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.score.total_cmp(&other.score) == Ordering::Equal && self.doc_id == other.doc_id
    }
}

impl Eq for WorstFirst<'_> {}

impl Ord for WorstFirst<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed relative to best-first order: lower score is "greater" (evicted first);
        // on tie, lexicographically larger doc_id is "greater" (evicted first).
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.doc_id.cmp(other.doc_id))
    }
}

impl PartialOrd for WorstFirst<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Computes exact brute-force top-`top_k` ground truth in parallel with `rayon`
/// using [`floe_core::score_vector`] and deterministic tie-breaking by `doc_id`
/// (higher score first; lexicographically smaller `doc_id` wins ties).
pub fn compute_exact_ground_truth(
    doc_ids: &[DocId],
    base_vectors: &[Vec<f32>],
    queries: &[Vec<f32>],
    metric: DistanceMetric,
    top_k: usize,
) -> Vec<Vec<DocId>> {
    let n = doc_ids.len().min(base_vectors.len());
    let k = top_k.min(n);
    if k == 0 {
        return vec![Vec::new(); queries.len()];
    }

    queries
        .par_iter()
        .map(|query| {
            let mut heap: BinaryHeap<WorstFirst<'_>> = BinaryHeap::with_capacity(k + 1);
            for idx in 0..n {
                let candidate = WorstFirst {
                    score: score_vector(metric, query, &base_vectors[idx]),
                    doc_id: doc_ids[idx].as_str(),
                };
                if heap.len() < k {
                    heap.push(candidate);
                } else if let Some(worst) = heap.peek() {
                    // Candidate is strictly better than current worst iff candidate < worst
                    // under WorstFirst ordering.
                    if candidate < *worst {
                        heap.pop();
                        heap.push(candidate);
                    }
                }
            }

            let mut results: Vec<WorstFirst<'_>> = heap.into_vec();
            // Sort best-first (ascending under WorstFirst ordering).
            results.sort();
            results.into_iter().map(|e| e.doc_id.to_string()).collect()
        })
        .collect()
}

/// Samples a pair of independent standard normal `N(0, 1)` variates via the
/// Box-Muller transform.
fn sample_normal_pair(rng: &mut ChaCha8Rng) -> (f32, f32) {
    // Keep u1 strictly in (0, 1] to avoid ln(0).
    let u1: f64 = rng.random_range(f64::EPSILON..1.0);
    let u2: f64 = rng.random_range(0.0..1.0);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

fn fill_isotropic_gaussian(rng: &mut ChaCha8Rng, out: &mut [f32]) {
    let mut i = 0;
    while i < out.len() {
        let (z0, z1) = sample_normal_pair(rng);
        out[i] = z0;
        if i + 1 < out.len() {
            out[i + 1] = z1;
        }
        i += 2;
    }
}

fn normalize_l2_in_place(vec: &mut [f32]) {
    let norm_sq: f64 = vec.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = (1.0 / norm) as f32;
        for x in vec.iter_mut() {
            *x *= inv;
        }
    } else if let Some(first) = vec.first_mut() {
        *first = 1.0;
    }
}

fn sample_zipf_index(rng: &mut ChaCha8Rng, cdf: &[f64]) -> usize {
    if cdf.is_empty() {
        return 0;
    }
    let u: f64 = rng.random_range(0.0..1.0);
    let idx = cdf.partition_point(|&c| c < u);
    idx.min(cdf.len() - 1)
}

/// Generates an adversarial hard-distribution dataset that faithfully mimics
/// real high-dimensional semantic embeddings (e.g., Cohere / OpenAI 768d) with
/// heavy Voronoi boundary crossing.
///
/// Distribution design:
/// - **Zipfian cluster weights**: `w_r ~ 1 / (r + 1)^0.9` producing realistic
///   skewed topic frequencies where hot modes span multiple IVF centroids.
/// - **Shared low-rank latent subspace + heavy isotropic Gaussian noise**
///   (Box-Muller): modes overlap on a shared semantic manifold while documents
///   carry both subspace spread and heavy isotropic Gaussian perturbation,
///   L2-normalized for `DistanceMetric::Cosine`.
/// - **Boundary-straddling queries**: each query blends two nearby modes
///   (picked from the primary mode's nearest neighbors) plus heavy isotropic
///   noise, ensuring naive `n_probe = 4` (with `K >= 256`) drops below `0.70`
///   Recall@10 while `n_probe = 32..64` climbs above `0.90+`.
///
/// Clearly named `hard_zipf_isotropic_{doc_count}_{dim}d` (distinct from
/// `"sift1m_l2"`).
pub fn generate_hard_distribution(
    doc_count: usize,
    dim: usize,
    num_queries: usize,
    top_k: usize,
    seed: u64,
) -> VectorDataset {
    let name = format!("hard_zipf_isotropic_{doc_count}_{dim}d");
    if doc_count == 0 || dim == 0 {
        return VectorDataset {
            name,
            metric: DistanceMetric::Cosine,
            dim,
            doc_ids: Vec::new(),
            base_vectors: Vec::new(),
            queries: Vec::new(),
            ground_truth: Vec::new(),
        };
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let num_modes = ((doc_count as f64).sqrt().round() as usize)
        .clamp(32, 512)
        .min(doc_count.max(1));
    let latent_rank = (dim / 2).clamp(16, 64).min(dim);

    // 1. Construct a shared low-rank latent subspace basis (latent_rank x dim).
    let mut basis = Vec::with_capacity(latent_rank);
    for _ in 0..latent_rank {
        let mut b = vec![0.0f32; dim];
        fill_isotropic_gaussian(&mut rng, &mut b);
        normalize_l2_in_place(&mut b);
        basis.push(b);
    }

    // 2. Construct high-overlap modes predominantly inside the shared latent subspace
    //    plus mild full-space spread so modes are distinct yet strongly correlated.
    let mut modes = Vec::with_capacity(num_modes);
    let mut coeffs = vec![0.0f32; latent_rank];
    let mut noise = vec![0.0f32; dim];
    let inv_sqrt_d = 1.0f32 / (dim as f32).sqrt();

    for _ in 0..num_modes {
        fill_isotropic_gaussian(&mut rng, &mut coeffs);
        fill_isotropic_gaussian(&mut rng, &mut noise);

        let mut mode = vec![0.0f32; dim];
        for (c, b_vec) in coeffs.iter().zip(basis.iter()) {
            for (m_val, &b_val) in mode.iter_mut().zip(b_vec.iter()) {
                *m_val += c * b_val;
            }
        }
        normalize_l2_in_place(&mut mode);
        for (m_val, &n_val) in mode.iter_mut().zip(noise.iter()) {
            *m_val += 0.20 * inv_sqrt_d * n_val;
        }
        normalize_l2_in_place(&mut mode);
        modes.push(mode);
    }

    // 3. Zipfian cluster weight CDF: w_r = 1 / (r + 1)^0.9.
    let mut cdf = Vec::with_capacity(num_modes);
    let mut total_weight = 0.0f64;
    for r in 0..num_modes {
        total_weight += 1.0 / ((r + 1) as f64).powf(0.9);
        cdf.push(total_weight);
    }
    for c in &mut cdf {
        *c /= total_weight;
    }

    // 4. For each mode, precompute its top-3 nearest other modes by cosine similarity
    //    so queries can blend genuinely adjacent modes across Voronoi boundaries.
    let nearest_modes: Vec<Vec<usize>> = (0..num_modes)
        .map(|i| {
            let mut sims: Vec<(f32, usize)> = (0..num_modes)
                .filter(|&j| j != i)
                .map(|j| {
                    (
                        score_vector(DistanceMetric::Cosine, &modes[i], &modes[j]),
                        j,
                    )
                })
                .collect();
            sims.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            sims.into_iter().take(3).map(|(_, j)| j).collect()
        })
        .collect();

    // 5. Generate base vectors: Zipfian mode + shared-subspace drift + heavy
    //    isotropic Gaussian noise (Box-Muller), L2-normalized.
    //    Tuned so documents spread broadly across neighboring Voronoi cells while
    //    preserving strong neighborhood structure in the shared manifold.
    const DOC_SUBSPACE_SIGMA: f32 = 1.65;
    const DOC_ISOTROPIC_SIGMA: f32 = 1.45;

    let mut doc_ids = Vec::with_capacity(doc_count);
    let mut base_vectors = Vec::with_capacity(doc_count);
    let mut sub_dir = vec![0.0f32; dim];

    for i in 0..doc_count {
        let r = sample_zipf_index(&mut rng, &cdf);
        fill_isotropic_gaussian(&mut rng, &mut coeffs);
        fill_isotropic_gaussian(&mut rng, &mut noise);

        sub_dir.fill(0.0);
        for (c, b_vec) in coeffs.iter().zip(basis.iter()) {
            for (s_val, &b_val) in sub_dir.iter_mut().zip(b_vec.iter()) {
                *s_val += c * b_val;
            }
        }
        normalize_l2_in_place(&mut sub_dir);

        let mut vec = modes[r].clone();
        for d in 0..dim {
            vec[d] += DOC_SUBSPACE_SIGMA * sub_dir[d] + DOC_ISOTROPIC_SIGMA * inv_sqrt_d * noise[d];
        }
        normalize_l2_in_place(&mut vec);

        doc_ids.push(format!("hard-{i:07}"));
        base_vectors.push(vec);
    }

    // 6. Generate queries: blend of two nearby modes + subspace drift + heavy
    //    isotropic Gaussian noise, L2-normalized.
    const QUERY_SUBSPACE_SIGMA: f32 = 1.15;
    const QUERY_ISOTROPIC_SIGMA: f32 = 1.05;

    let mut queries = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let r1 = sample_zipf_index(&mut rng, &cdf);
        let r2 = if nearest_modes[r1].is_empty() {
            r1
        } else {
            let pick = rng.random_range(0..nearest_modes[r1].len());
            nearest_modes[r1][pick]
        };
        let lambda: f32 = rng.random_range(0.32f32..0.55f32);

        fill_isotropic_gaussian(&mut rng, &mut coeffs);
        fill_isotropic_gaussian(&mut rng, &mut noise);

        sub_dir.fill(0.0);
        for (c, b_vec) in coeffs.iter().zip(basis.iter()) {
            for (s_val, &b_val) in sub_dir.iter_mut().zip(b_vec.iter()) {
                *s_val += c * b_val;
            }
        }
        normalize_l2_in_place(&mut sub_dir);

        let mut q = vec![0.0f32; dim];
        for d in 0..dim {
            q[d] = (1.0 - lambda) * modes[r1][d] + lambda * modes[r2][d];
        }
        normalize_l2_in_place(&mut q);
        for d in 0..dim {
            q[d] +=
                QUERY_SUBSPACE_SIGMA * sub_dir[d] + QUERY_ISOTROPIC_SIGMA * inv_sqrt_d * noise[d];
        }
        normalize_l2_in_place(&mut q);
        queries.push(q);
    }

    let ground_truth = compute_exact_ground_truth(
        &doc_ids,
        &base_vectors,
        &queries,
        DistanceMetric::Cosine,
        top_k,
    );

    VectorDataset {
        name,
        metric: DistanceMetric::Cosine,
        dim,
        doc_ids,
        base_vectors,
        queries,
        ground_truth,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use tempfile::tempdir;

    use super::*;

    /// Lightweight spherical k-means used inside unit tests to verify the IVF
    /// Recall@10 curve of `generate_hard_distribution` without coupling to
    /// internal `floe-index-vec` APIs.
    fn simple_spherical_kmeans(
        vectors: &[Vec<f32>],
        dim: usize,
        k: usize,
        iters: usize,
        seed: u64,
    ) -> (Vec<Vec<f32>>, Vec<Vec<usize>>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut centroids = Vec::with_capacity(k);
        for _ in 0..k {
            let idx = rng.random_range(0..vectors.len());
            centroids.push(vectors[idx].clone());
        }

        let mut assignments = vec![0usize; vectors.len()];
        for _ in 0..iters {
            assignments = vectors
                .par_iter()
                .map(|v| {
                    let mut best_c = 0usize;
                    let mut best_s = f32::NEG_INFINITY;
                    for (c, cen) in centroids.iter().enumerate() {
                        let s = score_vector(DistanceMetric::Cosine, v, cen);
                        if s > best_s {
                            best_s = s;
                            best_c = c;
                        }
                    }
                    best_c
                })
                .collect();

            let mut sums = vec![vec![0.0f32; dim]; k];
            let mut counts = vec![0usize; k];
            for (doc_idx, &c) in assignments.iter().enumerate() {
                counts[c] += 1;
                for (s, &x) in sums[c].iter_mut().zip(vectors[doc_idx].iter()) {
                    *s += x;
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    normalize_l2_in_place(&mut sums[c]);
                    centroids[c] = std::mem::take(&mut sums[c]);
                }
            }
        }

        let mut postings = vec![Vec::new(); k];
        for (doc_idx, &c) in assignments.iter().enumerate() {
            postings[c].push(doc_idx);
        }
        (centroids, postings)
    }

    #[test]
    fn fvecs_roundtrip_and_limit() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("sample.fvecs");
        let vectors = vec![
            vec![1.0f32, -2.5, 3.25, 0.0],
            vec![4.5, 5.0, -6.75, 7.125],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        write_fvecs(&path, &vectors).expect("write_fvecs");

        let (dim, loaded) = read_fvecs(&path, None).expect("read_fvecs all");
        assert_eq!(dim, 4);
        assert_eq!(loaded, vectors);

        let (dim_lim, loaded_lim) = read_fvecs(&path, Some(2)).expect("read_fvecs limit");
        assert_eq!(dim_lim, 4);
        assert_eq!(loaded_lim, &vectors[..2]);

        let (dim_zero, loaded_zero) = read_fvecs(&path, Some(0)).expect("read_fvecs zero");
        assert_eq!(dim_zero, 0);
        assert!(loaded_zero.is_empty());
    }

    #[test]
    fn fvecs_corruption_and_truncation_detection() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("valid.fvecs");
        let vectors = vec![vec![1.0f32, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        write_fvecs(&path, &vectors).expect("write_fvecs");
        let raw = fs::read(&path).expect("read raw");

        // 1. Truncated payload at any non-boundary offset returns CorruptData.
        for trunc_len in [0usize, 1, 2, 3, 4, 8, 15, raw.len() - 1] {
            let p = dir.path().join(format!("trunc_{trunc_len}.fvecs"));
            fs::write(&p, &raw[..trunc_len]).expect("write trunc");
            let err = read_fvecs(&p, None).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "trunc_len={trunc_len} expected CorruptData, got {err:?}"
            );
        }

        // 2. Trailing garbage bytes (1..=3 bytes) return CorruptData.
        for extra in [1usize, 2, 3] {
            let mut extended = raw.clone();
            extended.extend(std::iter::repeat_n(0xABu8, extra));
            let p = dir.path().join(format!("trailing_{extra}.fvecs"));
            fs::write(&p, &extended).expect("write trailing");
            let err = read_fvecs(&p, None).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "extra={extra} expected CorruptData, got {err:?}"
            );
        }

        // 3. Dimension mismatch on second record returns CorruptData.
        let mut mismatched = Vec::new();
        mismatched.extend_from_slice(&2i32.to_le_bytes());
        mismatched.extend_from_slice(&1.0f32.to_le_bytes());
        mismatched.extend_from_slice(&2.0f32.to_le_bytes());
        mismatched.extend_from_slice(&3i32.to_le_bytes());
        mismatched.extend_from_slice(&1.0f32.to_le_bytes());
        mismatched.extend_from_slice(&2.0f32.to_le_bytes());
        mismatched.extend_from_slice(&3.0f32.to_le_bytes());
        let p_mis = dir.path().join("mismatch.fvecs");
        fs::write(&p_mis, &mismatched).expect("write mismatch");
        assert!(matches!(
            read_fvecs(&p_mis, None).unwrap_err(),
            FloeError::CorruptData { .. }
        ));

        // 4. Non-positive or absurd dimension returns CorruptData without panicking.
        for bad_dim in [0i32, -5, i32::MAX] {
            let p_bad = dir.path().join(format!("baddim_{bad_dim}.fvecs"));
            fs::write(&p_bad, bad_dim.to_le_bytes()).expect("write bad dim");
            assert!(matches!(
                read_fvecs(&p_bad, None).unwrap_err(),
                FloeError::CorruptData { .. }
            ));
        }

        // 5. NaN coordinate returns CorruptData.
        let mut nan_bytes = Vec::new();
        nan_bytes.extend_from_slice(&1i32.to_le_bytes());
        nan_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        let p_nan = dir.path().join("nan.fvecs");
        fs::write(&p_nan, &nan_bytes).expect("write nan");
        assert!(matches!(
            read_fvecs(&p_nan, None).unwrap_err(),
            FloeError::CorruptData { .. }
        ));
    }

    #[test]
    fn ivecs_roundtrip_and_corruption_detection() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("gt.ivecs");
        let lists = vec![vec![5u32, 2, 9], vec![0, 1, 4]];
        write_ivecs(&path, &lists).expect("write_ivecs");

        let (k, loaded) = read_ivecs(&path, None).expect("read_ivecs");
        assert_eq!(k, 3);
        assert_eq!(loaded, lists);

        let (k_lim, loaded_lim) = read_ivecs(&path, Some(1)).expect("read_ivecs limit");
        assert_eq!(k_lim, 3);
        assert_eq!(loaded_lim, vec![vec![5u32, 2, 9]]);

        // Negative neighbor ID must fail with CorruptData.
        let mut neg_bytes = Vec::new();
        neg_bytes.extend_from_slice(&2i32.to_le_bytes());
        neg_bytes.extend_from_slice(&0i32.to_le_bytes());
        neg_bytes.extend_from_slice(&(-1i32).to_le_bytes());
        let p_neg = dir.path().join("neg.ivecs");
        fs::write(&p_neg, &neg_bytes).expect("write neg");
        assert!(matches!(
            read_ivecs(&p_neg, None).unwrap_err(),
            FloeError::CorruptData { .. }
        ));

        // Partial trailing byte must fail with CorruptData.
        let mut raw = fs::read(&path).expect("read raw");
        raw.push(0x01);
        let p_trail = dir.path().join("trail.ivecs");
        fs::write(&p_trail, &raw).expect("write trail");
        assert!(matches!(
            read_ivecs(&p_trail, None).unwrap_err(),
            FloeError::CorruptData { .. }
        ));
    }

    #[test]
    fn load_texmex_recomputes_gt_on_base_subset() {
        let dir = tempdir().expect("tempdir");
        let base_path = dir.path().join("base.fvecs");
        let query_path = dir.path().join("query.fvecs");
        let gt_path = dir.path().join("gt.ivecs");

        // 6 base vectors in 2D; index 5 is closest to query [10.0, 0.0].
        let base = vec![
            vec![0.0f32, 0.0],
            vec![1.0, 0.0],
            vec![2.0, 0.0],
            vec![3.0, 0.0],
            vec![8.0, 0.0],
            vec![10.0, 0.0],
        ];
        let queries = vec![vec![10.0f32, 0.0]];
        // Full-corpus L2 ground truth puts indices 5, 4, 3 first.
        let full_gt = vec![vec![5u32, 4, 3]];

        write_fvecs(&base_path, &base).expect("write base");
        write_fvecs(&query_path, &queries).expect("write query");
        write_ivecs(&gt_path, &full_gt).expect("write gt");

        // Full load uses the provided .ivecs directly.
        let full_ds = load_texmex_dataset(
            "tiny_full",
            &base_path,
            &query_path,
            Some(&gt_path),
            DistanceMetric::L2,
            None,
            None,
            3,
        )
        .expect("load full");
        assert_eq!(full_ds.len(), 6);
        assert_eq!(
            full_ds.ground_truth[0],
            vec![texmex_doc_id(5), texmex_doc_id(4), texmex_doc_id(3)]
        );
        assert_eq!(full_ds.into_documents().len(), 6);

        // Subset load (base_limit = 4) MUST NOT reuse full_gt (which contains 5 and 4!).
        let sub_ds = load_texmex_dataset(
            "tiny_sub",
            &base_path,
            &query_path,
            Some(&gt_path),
            DistanceMetric::L2,
            Some(4),
            None,
            3,
        )
        .expect("load subset");
        assert_eq!(sub_ds.len(), 4);
        assert_eq!(
            sub_ds.ground_truth[0],
            vec![texmex_doc_id(3), texmex_doc_id(2), texmex_doc_id(1)]
        );
    }

    #[test]
    fn jsonl_loader_parses_explicit_and_auto_ids() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("vecs.jsonl");
        let content = "\n{\"id\": \"alpha\", \"vector\": [1.0, 0.0, -1.0]}\n   \n{\"vector\": [0.5, 0.5, 0.0]}\n{\"id\": \"gamma\", \"vector\": [2.0, 3.0, 4.0]}\n";
        fs::write(&path, content).expect("write jsonl");

        let (dim, ids, vecs) = read_jsonl_vectors(&path, None).expect("read jsonl");
        assert_eq!(dim, 3);
        assert_eq!(ids, vec!["alpha", "jsonl-0000001", "gamma"]);
        assert_eq!(vecs.len(), 3);
        assert_eq!(vecs[1], vec![0.5, 0.5, 0.0]);

        let (dim_lim, ids_lim, vecs_lim) =
            read_jsonl_vectors(&path, Some(2)).expect("read jsonl limit");
        assert_eq!(dim_lim, 3);
        assert_eq!(ids_lim, vec!["alpha", "jsonl-0000001"]);
        assert_eq!(vecs_lim.len(), 2);

        // Dimension mismatch returns CorruptData.
        let bad_path = dir.path().join("bad.jsonl");
        fs::write(
            &bad_path,
            "{\"vector\": [1.0, 2.0]}\n{\"vector\": [1.0, 2.0, 3.0]}\n",
        )
        .expect("write bad jsonl");
        assert!(matches!(
            read_jsonl_vectors(&bad_path, None).unwrap_err(),
            FloeError::CorruptData { .. }
        ));
    }

    #[test]
    fn raw_f32_bin_loader_and_validation() {
        let dir = tempdir().expect("tempdir");
        let path = dir.path().join("raw.bin");
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, -4.0, 5.5, 6.25];
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in &data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(&path, &bytes).expect("write raw bin");

        let loaded = read_raw_f32_bin(&path, 3, None).expect("read raw bin");
        assert_eq!(loaded, vec![vec![1.0, 2.0, 3.0], vec![-4.0, 5.5, 6.25]]);

        let limited = read_raw_f32_bin(&path, 3, Some(1)).expect("read raw bin limit");
        assert_eq!(limited, vec![vec![1.0, 2.0, 3.0]]);

        // Wrong dim (file length 24 is not a multiple of 4*4 = 16) -> CorruptData.
        assert!(matches!(
            read_raw_f32_bin(&path, 4, None).unwrap_err(),
            FloeError::CorruptData { .. }
        ));

        // Zero dim -> InvalidQuery.
        assert!(matches!(
            read_raw_f32_bin(&path, 0, None).unwrap_err(),
            FloeError::InvalidQuery(_)
        ));
    }

    #[test]
    fn exact_ground_truth_deterministic_tie_breaking() {
        let doc_ids = vec![
            "doc-b".to_string(),
            "doc-a".to_string(),
            "doc-c".to_string(),
            "doc-d".to_string(),
        ];
        // doc-b and doc-a have identical vectors and therefore identical scores.
        let base = vec![
            vec![1.0f32, 0.0],
            vec![1.0, 0.0],
            vec![0.0, 1.0],
            vec![-1.0, 0.0],
        ];
        let queries = vec![vec![1.0f32, 0.0]];

        let gt = compute_exact_ground_truth(&doc_ids, &base, &queries, DistanceMetric::Cosine, 3);
        assert_eq!(gt[0], vec!["doc-a", "doc-b", "doc-c"]);
    }

    #[test]
    fn hard_distribution_properties_and_ivf_recall_curve() {
        let doc_count = 8_000;
        let dim = 128;
        let num_queries = 40;
        let top_k = 10;

        let ds = generate_hard_distribution(doc_count, dim, num_queries, top_k, 20261206);
        assert_eq!(ds.name, "hard_zipf_isotropic_8000_128d");
        assert_eq!(ds.metric, DistanceMetric::Cosine);
        assert_eq!(ds.dim, dim);
        assert_eq!(ds.doc_ids.len(), doc_count);
        assert_eq!(ds.base_vectors.len(), doc_count);
        assert_eq!(ds.queries.len(), num_queries);
        assert_eq!(ds.ground_truth.len(), num_queries);

        // Verify unit normalization on base and query vectors.
        for v in ds.base_vectors.iter().take(100).chain(ds.queries.iter()) {
            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
        }

        // Fit IVF k-means with K = 256 and check Recall@10 separation between
        // naive n_probe = 4 (< 0.70) and n_probe = 64 (>= 0.90).
        let (centroids, postings) = simple_spherical_kmeans(&ds.base_vectors, dim, 256, 10, 42);

        let eval_recall = |n_probe: usize| -> f64 {
            let mut sum_recall = 0.0f64;
            for (q_idx, q) in ds.queries.iter().enumerate() {
                let mut c_scores: Vec<(f32, usize)> = centroids
                    .iter()
                    .enumerate()
                    .map(|(c, cen)| (score_vector(DistanceMetric::Cosine, q, cen), c))
                    .collect();
                c_scores.sort_by(|a, b| b.0.total_cmp(&a.0));

                let mut cand_scores: Vec<(f32, usize)> = Vec::new();
                for &(_, c) in c_scores.iter().take(n_probe) {
                    for &doc_idx in &postings[c] {
                        let s = score_vector(DistanceMetric::Cosine, q, &ds.base_vectors[doc_idx]);
                        cand_scores.push((s, doc_idx));
                    }
                }
                cand_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
                let approx_top: HashSet<&str> = cand_scores
                    .iter()
                    .take(top_k)
                    .map(|&(_, idx)| ds.doc_ids[idx].as_str())
                    .collect();
                let gt_set: HashSet<&str> =
                    ds.ground_truth[q_idx].iter().map(String::as_str).collect();
                sum_recall += approx_top.intersection(&gt_set).count() as f64 / top_k as f64;
            }
            sum_recall / ds.queries.len() as f64
        };

        let r4 = eval_recall(4);
        let r32 = eval_recall(32);
        let r64 = eval_recall(64);
        assert!(
            r4 < 0.70,
            "expected naive n_probe=4 Recall@10 < 0.70 on hard distribution, got r4={r4:.3} (r32={r32:.3}, r64={r64:.3})"
        );
        assert!(
            r64 >= 0.90,
            "expected n_probe=64 Recall@10 >= 0.90 on hard distribution, got r64={r64:.3} (r4={r4:.3}, r32={r32:.3})"
        );
        assert!(
            r32 > r4,
            "expected recall to climb with n_probe: r4={r4:.3}, r32={r32:.3}, r64={r64:.3}"
        );
    }
}
