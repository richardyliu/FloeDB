use std::collections::{BTreeMap, BTreeSet};

use floe_core::{AttrValue, NamespaceSchema};

/// Deterministically tokenizes text by splitting on non-alphanumeric boundaries
/// (ASCII and Unicode) and lowercasing each non-empty token.
pub fn tokenize(text: &str) -> Vec<String> {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let mut tokens = Vec::new();
        let mut start: Option<usize> = None;
        for (idx, &b) in bytes.iter().enumerate() {
            if b.is_ascii_alphanumeric() {
                if start.is_none() {
                    start = Some(idx);
                }
            } else if let Some(s) = start.take() {
                let mut tok = String::with_capacity(idx - s);
                for &ch in &bytes[s..idx] {
                    tok.push((ch as char).to_ascii_lowercase());
                }
                tokens.push(tok);
            }
        }
        if let Some(s) = start {
            let mut tok = String::with_capacity(bytes.len() - s);
            for &ch in &bytes[s..] {
                tok.push((ch as char).to_ascii_lowercase());
            }
            tokens.push(tok);
        }
        return tokens;
    }

    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Extracts all tokens for `field` from a document's attributes, supporting
/// `AttrValue::String` and `AttrValue::StringList`.
pub fn extract_field_tokens(attrs: &BTreeMap<String, AttrValue>, field: &str) -> Vec<String> {
    match attrs.get(field) {
        Some(AttrValue::String(s)) => tokenize(s),
        Some(AttrValue::StringList(list)) => {
            let mut tokens = Vec::new();
            for item in list {
                tokens.extend(tokenize(item));
            }
            tokens
        }
        _ => Vec::new(),
    }
}

/// Determines which attribute fields should be FTS-indexed for a snapshot.
///
/// - If `schema.attributes` is non-empty, returns all fields where `attr_schema.fts == true`
///   (in deterministic lexicographical order).
/// - If `schema.attributes` is empty (auto-init schema), infers all fields observed with
///   `AttrValue::String` or `AttrValue::StringList` across `doc_attrs`.
pub fn select_fts_fields<'a, I>(schema: &NamespaceSchema, doc_attrs: I) -> Vec<String>
where
    I: IntoIterator<Item = &'a BTreeMap<String, AttrValue>>,
{
    if !schema.attributes.is_empty() {
        return schema
            .attributes
            .iter()
            .filter(|(_, attr_schema)| attr_schema.fts)
            .map(|(name, _)| name.clone())
            .collect();
    }

    let mut inferred = BTreeSet::new();
    for attrs in doc_attrs {
        for (name, val) in attrs {
            if matches!(val, AttrValue::String(_) | AttrValue::StringList(_)) {
                inferred.insert(name.clone());
            }
        }
    }
    inferred.into_iter().collect()
}
