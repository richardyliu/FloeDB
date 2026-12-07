//! Pure-Rust CRC-32C (Castagnoli, reflected polynomial `0x82F63B78`) using slicing-by-8.
//!
//! Note: `crc32fast` implements IEEE CRC-32 (`0xEDB88320`) and MUST NOT be used for Floe's
//! `crc32c` wire fields.

const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn build_tables() -> [[u32; 256]; 8] {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut idx = 0usize;
        while idx < 256 {
            let prev = tables[t - 1][idx];
            tables[t][idx] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            idx += 1;
        }
        t += 1;
    }
    tables
}

static CRC32C_TABLES: [[u32; 256]; 8] = build_tables();

/// Streaming CRC-32C hasher.
#[derive(Debug, Clone, Copy)]
pub struct Crc32cHasher {
    state: u32,
}

impl Default for Crc32cHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32cHasher {
    #[inline]
    pub const fn new() -> Self {
        Self { state: !0u32 }
    }

    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        let (chunks, remainder) = data.as_chunks::<8>();
        for chunk in chunks {
            let lo = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ crc;
            let hi = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            crc = CRC32C_TABLES[7][(lo & 0xFF) as usize]
                ^ CRC32C_TABLES[6][((lo >> 8) & 0xFF) as usize]
                ^ CRC32C_TABLES[5][((lo >> 16) & 0xFF) as usize]
                ^ CRC32C_TABLES[4][((lo >> 24) & 0xFF) as usize]
                ^ CRC32C_TABLES[3][(hi & 0xFF) as usize]
                ^ CRC32C_TABLES[2][((hi >> 8) & 0xFF) as usize]
                ^ CRC32C_TABLES[1][((hi >> 16) & 0xFF) as usize]
                ^ CRC32C_TABLES[0][((hi >> 24) & 0xFF) as usize];
        }
        for &b in remainder {
            crc = (crc >> 8) ^ CRC32C_TABLES[0][((crc ^ (b as u32)) & 0xFF) as usize];
        }
        self.state = crc;
    }

    #[inline]
    pub const fn finalize(self) -> u32 {
        !self.state
    }
}

/// Computes the CRC-32C (Castagnoli) checksum of `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    let mut hasher = Crc32cHasher::new();
    hasher.update(data);
    hasher.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3720_standard_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0x0000_0000);
    }

    #[test]
    fn streaming_matches_oneshot() {
        let data = b"the quick brown fox jumps over the lazy dog 1234567890!";
        let expected = crc32c(data);
        for split in 0..=data.len() {
            let mut h = Crc32cHasher::new();
            h.update(&data[..split]);
            h.update(&data[split..]);
            assert_eq!(h.finalize(), expected);
        }
    }
}
