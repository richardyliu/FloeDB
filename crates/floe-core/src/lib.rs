//! Floe core types, codecs, distance math, path helpers, and CRC-32C checksums.

pub mod codec;
pub mod error;
pub mod math;
pub mod path;
pub mod types;

pub use codec::crc32c::{crc32c, Crc32cHasher};
pub use error::{FloeError, Result};
pub use math::{cosine_similarity, dot_product, neg_l2_squared, score_vector};
pub use path::{
    cluster_bq_key, cluster_postings_key, index_file_key, index_prefix, is_cluster_key,
    is_immutable_key, manifest_key, validate_namespace_id, wal_key,
};
pub use types::*;

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn namespace_validation_rules() {
        assert!(validate_namespace_id("my_docs-01").is_ok());
        assert!(validate_namespace_id("a").is_ok());
        assert!(validate_namespace_id(&"a".repeat(64)).is_ok());

        assert!(matches!(
            validate_namespace_id(""),
            Err(FloeError::InvalidQuery(_))
        ));
        assert!(matches!(
            validate_namespace_id(&"a".repeat(65)),
            Err(FloeError::InvalidQuery(_))
        ));
        assert!(matches!(
            validate_namespace_id("bad/ns"),
            Err(FloeError::InvalidQuery(_))
        ));
        assert!(matches!(
            validate_namespace_id("../escape"),
            Err(FloeError::InvalidQuery(_))
        ));
        assert!(matches!(
            validate_namespace_id("with space"),
            Err(FloeError::InvalidQuery(_))
        ));
    }

    #[test]
    fn canonical_keys() {
        assert_eq!(manifest_key("demo"), "namespaces/demo/manifest.json");
        assert_eq!(
            wal_key("demo", 42),
            "namespaces/demo/wal/0000000000000042.wal"
        );
        assert_eq!(
            index_prefix("demo", "01JEX9K2M4N6P8Q0R2S4T6V8W0"),
            "namespaces/demo/indexes/01JEX9K2M4N6P8Q0R2S4T6V8W0"
        );
        assert_eq!(
            index_file_key("namespaces/demo/indexes/abc", "postings.bin"),
            "namespaces/demo/indexes/abc/postings.bin"
        );
        assert!(is_immutable_key("namespaces/demo/wal/0000000000000001.wal"));
        assert!(is_immutable_key(
            "namespaces/demo/indexes/abc/centroids.bin"
        ));
        assert!(!is_immutable_key("namespaces/demo/manifest.json"));
    }

    #[test]
    fn wal_segment_roundtrip_and_corruption_detection() {
        let mut attrs = BTreeMap::new();
        attrs.insert("tenant".to_string(), AttrValue::String("acme".to_string()));
        attrs.insert("count".to_string(), AttrValue::Int(7));
        attrs.insert("active".to_string(), AttrValue::Bool(true));

        let seg = WalSegment {
            seq: 99,
            created_at_ms: 1_764_990_000_123,
            ops: vec![
                WalOp::Upsert {
                    id: "doc-1".to_string(),
                    vector: vec![0.1, -0.5, 2.25, 0.0],
                    attributes: attrs,
                },
                WalOp::DeleteTombstone {
                    id: "doc-2".to_string(),
                },
            ],
        };

        let encoded = seg.encode().expect("encode wal");
        let decoded = WalSegment::decode("test.wal", &encoded).expect("decode wal");
        assert_eq!(decoded, seg);

        // Every single bit flip in the entire file must return CorruptData.
        for byte_idx in 0..encoded.len() {
            let mut corrupted = encoded.clone();
            corrupted[byte_idx] ^= 0x01;
            let err = WalSegment::decode("test.wal", &corrupted).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "bit flip at byte {byte_idx} did not return CorruptData: {err:?}"
            );
        }

        // Truncation at any length must return CorruptData.
        for len in 0..encoded.len() {
            let err = WalSegment::decode("test.wal", &encoded[..len]).unwrap_err();
            assert!(
                matches!(err, FloeError::CorruptData { .. }),
                "truncation at len {len} did not return CorruptData: {err:?}"
            );
        }
    }

    #[test]
    fn distance_math_higher_is_better() {
        let a = [1.0f32, 0.0];
        let b = [0.0f32, 1.0];
        let c = [2.0f32, 0.0];
        assert!((score_vector(DistanceMetric::Cosine, &a, &c) - 1.0).abs() < 1e-6);
        assert!(score_vector(DistanceMetric::Cosine, &a, &b).abs() < 1e-6);
        assert!((score_vector(DistanceMetric::Cosine, &[0.0, 0.0], &a) - 0.0).abs() < 1e-6);
        assert!((score_vector(DistanceMetric::DotProduct, &a, &c) - 2.0).abs() < 1e-6);
        assert!((score_vector(DistanceMetric::L2, &a, &a) - 0.0).abs() < 1e-6);
        assert!((score_vector(DistanceMetric::L2, &a, &c) - (-1.0)).abs() < 1e-6);
    }
}
