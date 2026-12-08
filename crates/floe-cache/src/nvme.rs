use std::collections::{HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use floe_core::codec::crc32c::crc32c;
use floe_core::{FloeError, Result};
use parking_lot::Mutex;

const CHUNK_MAGIC: [u8; 4] = *b"FCK1";
const CHUNK_HEADER_FIXED_LEN: usize = 4 + 4 + 8 + 8; // magic + key_len + start + end
const CHUNK_FOOTER_LEN: usize = 4;

/// Default NVMe chunk size (256 KiB) for bounded cold range-read amplification.
pub const DEFAULT_NVME_CHUNK_SIZE: u64 = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum CacheKey {
    Full(String),
    Range { key: String, start: u64, end: u64 },
}

impl CacheKey {
    pub fn object_key(&self) -> &str {
        match self {
            Self::Full(k) => k,
            Self::Range { key, .. } => key,
        }
    }

    pub fn bounds(&self) -> (u64, u64) {
        match self {
            Self::Full(_) => (u64::MAX, u64::MAX),
            Self::Range { start, end, .. } => (*start, *end),
        }
    }

    pub fn filename(&self) -> String {
        // 128-bit FNV-1a-style pair for uniform flat filename distribution.
        let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
        let (start, end) = self.bounds();
        for &b in self.object_key().as_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0100_0000_01b3);
            h2 = h2.wrapping_mul(0x0100_0000_01b3) ^ (b as u64);
        }
        for b in start.to_le_bytes() {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0100_0000_01b3);
        }
        for b in end.to_le_bytes() {
            h2 ^= b as u64;
            h2 = h2.wrapping_mul(0x0100_0000_01b3);
        }
        format!("{h1:016x}{h2:016x}.chunk")
    }
}

struct NvmeEntryMeta {
    path: PathBuf,
    payload_len: u64,
}

#[derive(Default)]
struct NvmeIndex {
    bytes_used: u64,
    entries: HashMap<String, NvmeEntryMeta>, // filename -> meta
    lru_order: VecDeque<String>,
}

/// Local NVMe SSD chunk cache with Castagnoli CRC-32C verification, atomic temp+rename writes,
/// and disk quota LRU eviction.
pub(crate) struct NvmeChunkStore {
    dir: PathBuf,
    tmp_dir: PathBuf,
    capacity_bytes: u64,
    index: Mutex<NvmeIndex>,
    tmp_seq: AtomicU64,
}

impl NvmeChunkStore {
    pub fn new(dir: PathBuf, capacity_bytes: u64) -> Result<Self> {
        let tmp_dir = dir.join("tmp");
        fs::create_dir_all(&dir)?;
        fs::create_dir_all(&tmp_dir)?;

        // Clean up any leftover temp files from a prior crash.
        if let Ok(rd) = fs::read_dir(&tmp_dir) {
            for entry in rd.flatten() {
                let _ = fs::remove_file(entry.path());
            }
        }

        let mut index = NvmeIndex::default();
        if let Ok(rd) = fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("chunk") {
                    if let Ok(meta) = entry.metadata() {
                        let fname = entry.file_name().to_string_lossy().into_owned();
                        let len = meta.len();
                        index.bytes_used = index.bytes_used.saturating_add(len);
                        index.entries.insert(
                            fname.clone(),
                            NvmeEntryMeta {
                                path,
                                payload_len: len,
                            },
                        );
                        index.lru_order.push_back(fname);
                    }
                }
            }
        }

        Ok(Self {
            dir,
            tmp_dir,
            capacity_bytes,
            index: Mutex::new(index),
            tmp_seq: AtomicU64::new(1),
        })
    }

    pub fn bytes_used(&self) -> u64 {
        self.index.lock().bytes_used
    }

    /// Reads and verifies CRC-32C of a cached chunk. Any missing or corrupt file is deleted
    /// and treated as a cache miss (`Ok(None)`).
    pub fn get(&self, key: &CacheKey) -> Option<Bytes> {
        if self.capacity_bytes == 0 {
            return None;
        }
        let fname = key.filename();
        let path = self.dir.join(&fname);
        let raw = match fs::read(&path) {
            Ok(b) => b,
            Err(_) => {
                self.remove_index_entry(&fname);
                return None;
            }
        };

        match decode_and_verify_chunk(&raw, key) {
            Ok(payload) => {
                let mut idx = self.index.lock();
                if let Some(pos) = idx.lru_order.iter().position(|f| f == &fname) {
                    idx.lru_order.remove(pos);
                    idx.lru_order.push_back(fname);
                }
                Some(payload)
            }
            Err(reason) => {
                tracing::warn!(chunk_file = %path.display(), %reason, "corrupt NVMe cache chunk deleted; falling back to ObjectStore");
                let _ = fs::remove_file(&path);
                self.remove_index_entry(&fname);
                None
            }
        }
    }

    pub fn put(&self, key: &CacheKey, payload: &[u8]) -> Result<()> {
        if self.capacity_bytes == 0 {
            return Ok(());
        }
        let encoded = encode_chunk(key, payload)?;
        let total_len = encoded.len() as u64;
        if total_len > self.capacity_bytes {
            return Ok(());
        }

        let fname = key.filename();
        let dest_path = self.dir.join(&fname);

        // Write to temp file + flush/sync + atomic rename.
        let tmp_path = loop {
            let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
            let candidate = self
                .tmp_dir
                .join(format!("chunk-{}-{seq}.tmp", std::process::id()));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(mut f) => {
                    if let Err(e) = f.write_all(&encoded).and_then(|()| f.sync_data()) {
                        let _ = fs::remove_file(&candidate);
                        return Err(FloeError::Io(e));
                    }
                    break candidate;
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(FloeError::Io(e)),
            }
        };

        if let Err(e) = fs::rename(&tmp_path, &dest_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(FloeError::Io(e));
        }

        let mut idx = self.index.lock();
        if let Some(prev) = idx.entries.remove(&fname) {
            idx.bytes_used = idx.bytes_used.saturating_sub(prev.payload_len);
            if let Some(pos) = idx.lru_order.iter().position(|f| f == &fname) {
                idx.lru_order.remove(pos);
            }
        }
        idx.bytes_used = idx.bytes_used.saturating_add(total_len);
        idx.entries.insert(
            fname.clone(),
            NvmeEntryMeta {
                path: dest_path,
                payload_len: total_len,
            },
        );
        idx.lru_order.push_back(fname);

        while idx.bytes_used > self.capacity_bytes {
            let Some(victim_fname) = idx.lru_order.pop_front() else {
                break;
            };
            if let Some(victim) = idx.entries.remove(&victim_fname) {
                idx.bytes_used = idx.bytes_used.saturating_sub(victim.payload_len);
                let _ = fs::remove_file(victim.path);
            }
        }

        Ok(())
    }

    pub fn clear(&self) {
        let mut idx = self.index.lock();
        for (_, meta) in idx.entries.drain() {
            let _ = fs::remove_file(meta.path);
        }
        idx.lru_order.clear();
        idx.bytes_used = 0;

        if let Ok(rd) = fs::read_dir(&self.dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()) == Some("chunk") {
                    let _ = fs::remove_file(p);
                }
            }
        }
    }

    fn remove_index_entry(&self, fname: &str) {
        let mut idx = self.index.lock();
        if let Some(meta) = idx.entries.remove(fname) {
            idx.bytes_used = idx.bytes_used.saturating_sub(meta.payload_len);
        }
        if let Some(pos) = idx.lru_order.iter().position(|f| f == fname) {
            idx.lru_order.remove(pos);
        }
    }
}

fn encode_chunk(key: &CacheKey, payload: &[u8]) -> Result<Vec<u8>> {
    let key_bytes = key.object_key().as_bytes();
    let key_len = u32::try_from(key_bytes.len())
        .map_err(|_| FloeError::InvalidQuery("cache key exceeds u32 length".to_string()))?;
    let (start, end) = key.bounds();

    let mut buf = Vec::with_capacity(
        CHUNK_HEADER_FIXED_LEN + key_bytes.len() + payload.len() + CHUNK_FOOTER_LEN,
    );
    buf.extend_from_slice(&CHUNK_MAGIC);
    buf.extend_from_slice(&key_len.to_le_bytes());
    buf.extend_from_slice(&start.to_le_bytes());
    buf.extend_from_slice(&end.to_le_bytes());
    buf.extend_from_slice(key_bytes);
    buf.extend_from_slice(payload);
    let checksum = crc32c(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    Ok(buf)
}

fn decode_and_verify_chunk(raw: &[u8], expected: &CacheKey) -> std::result::Result<Bytes, String> {
    if raw.len() < CHUNK_HEADER_FIXED_LEN + CHUNK_FOOTER_LEN {
        return Err("truncated chunk file".to_string());
    }
    let split = raw.len() - CHUNK_FOOTER_LEN;
    let body = &raw[..split];
    let expected_crc =
        u32::from_le_bytes([raw[split], raw[split + 1], raw[split + 2], raw[split + 3]]);
    let actual_crc = crc32c(body);
    if actual_crc != expected_crc {
        return Err(format!(
            "CRC32C mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        ));
    }

    if body[0..4] != CHUNK_MAGIC {
        return Err("invalid chunk magic".to_string());
    }
    let key_len = u32::from_le_bytes([body[4], body[5], body[6], body[7]]) as usize;
    let start = u64::from_le_bytes([
        body[8], body[9], body[10], body[11], body[12], body[13], body[14], body[15],
    ]);
    let end = u64::from_le_bytes([
        body[16], body[17], body[18], body[19], body[20], body[21], body[22], body[23],
    ]);

    let key_end = CHUNK_HEADER_FIXED_LEN
        .checked_add(key_len)
        .ok_or_else(|| "key_len overflow".to_string())?;
    if key_end > body.len() {
        return Err("truncated key in chunk".to_string());
    }
    let stored_key = std::str::from_utf8(&body[CHUNK_HEADER_FIXED_LEN..key_end])
        .map_err(|_| "non-UTF8 key in chunk".to_string())?;

    let (exp_start, exp_end) = expected.bounds();
    if stored_key != expected.object_key() || start != exp_start || end != exp_end {
        return Err("chunk key/range mismatch".to_string());
    }

    Ok(Bytes::copy_from_slice(&body[key_end..]))
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn default_nvme_chunk_size_is_256_kib() {
        assert_eq!(DEFAULT_NVME_CHUNK_SIZE, 256 * 1024);
    }

    #[test]
    fn nvme_chunk_roundtrip_zero_read_amplification_and_crc_verification() {
        let dir = tempdir().expect("tempdir");
        let store = NvmeChunkStore::new(dir.path().to_path_buf(), 4 * 1024 * 1024).expect("nvme");

        // Arbitrary unaligned range smaller than 256 KiB: stored and returned verbatim (1.0x amp).
        let key = CacheKey::Range {
            key: "namespaces/test/clusters/01ABC.pst".to_string(),
            start: 16,
            end: 16 + 131_072,
        };
        let payload: Vec<u8> = (0..131_072u32).map(|i| (i % 251) as u8).collect();
        store.put(&key, &payload).expect("put chunk");

        let got = store.get(&key).expect("cache hit");
        assert_eq!(got.len(), payload.len());
        assert_eq!(got.as_ref(), payload.as_slice());

        // Corrupt chunk file on disk -> CRC-32C detects, deletes file, returns None.
        let chunk_path = dir.path().join(key.filename());
        assert!(chunk_path.exists());
        let mut raw = fs::read(&chunk_path).expect("read chunk");
        let mid = raw.len() / 2;
        raw[mid] ^= 0x01;
        fs::write(&chunk_path, &raw).expect("write corrupt chunk");

        assert!(store.get(&key).is_none());
        assert!(!chunk_path.exists());
        assert_eq!(store.bytes_used(), 0);
    }

    #[test]
    fn nvme_chunk_key_or_range_mismatch_rejected() {
        let key1 = CacheKey::Range {
            key: "namespaces/test/clusters/01A.pst".to_string(),
            start: 0,
            end: 64,
        };
        let key2 = CacheKey::Range {
            key: "namespaces/test/clusters/01A.pst".to_string(),
            start: 0,
            end: 128,
        };
        let encoded = encode_chunk(&key1, &[7u8; 64]).expect("encode");
        let err = decode_and_verify_chunk(&encoded, &key2).unwrap_err();
        assert!(err.contains("mismatch"), "unexpected error: {err}");
    }
}
