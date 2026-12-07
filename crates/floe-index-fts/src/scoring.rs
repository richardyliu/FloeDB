use std::collections::{BTreeMap, HashMap};

use floe_core::AttrValue;

use crate::tokenizer::{extract_field_tokens, tokenize};

/// Robertson/Lucene BM25 tuning parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Config {
    pub k1: f32,
    pub b: f32,
}

impl Default for Bm25Config {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

/// Corpus-level BM25 statistics used both during index scoring and WAL-tail document scoring.
#[derive(Debug, Clone, PartialEq)]
pub struct Bm25CorpusStats {
    pub total_docs: u64,
    pub k1: f32,
    pub b: f32,
    pub field_avg_doc_lens: BTreeMap<String, f32>,
}

impl Bm25CorpusStats {
    pub fn avg_doc_len(&self, field: &str) -> f32 {
        self.field_avg_doc_lens.get(field).copied().unwrap_or(0.0)
    }
}

/// Aggregates tokenized query terms into `(term -> query_term_frequency)`.
///
/// Repeated query terms (e.g. `"rust rust"`) accumulate `qtf = 2` so both Block-Max WAND
/// (using one cursor per unique term weighted by `boost * qtf`) and naive/WAL scoring
/// produce identical scores.
pub fn query_term_counts(query_text: &str) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    for tok in tokenize(query_text) {
        *counts.entry(tok).or_insert(0) += 1;
    }
    counts
}

/// Exact Robertson/Lucene BM25 IDF:
/// `IDF(t) = ln(1.0 + (N - df + 0.5) / (df + 0.5))`
#[inline]
pub fn bm25_idf(total_docs: u64, df: u32) -> f64 {
    if total_docs == 0 {
        return 0.0;
    }
    let n = total_docs as f64;
    let df_f = df as f64;
    (1.0 + (n - df_f + 0.5) / (df_f + 0.5)).ln()
}

/// Exact BM25 TF length normalization factor:
/// `tf_norm = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))`
#[inline]
pub fn bm25_tf_norm(tf: u32, k1: f32, b: f32, doc_len: u32, avg_doc_len: f32) -> f64 {
    if tf == 0 {
        return 0.0;
    }
    let tf_f = tf as f64;
    let k1_f = k1 as f64;
    let b_f = b as f64;
    let dl_f = doc_len as f64;
    let avg_f = (avg_doc_len as f64).max(1e-6);
    let denom = tf_f + k1_f * (1.0 - b_f + b_f * (dl_f / avg_f));
    if denom <= 0.0 {
        0.0
    } else {
        (tf_f * (k1_f + 1.0)) / denom
    }
}

/// Exact single-term BM25 contribution in `f64`.
#[inline]
pub fn bm25_term_score(
    idf: f64,
    tf: u32,
    k1: f32,
    b: f32,
    doc_len: u32,
    avg_doc_len: f32,
    weight: f64,
) -> f64 {
    weight * idf * bm25_tf_norm(tf, k1, b, doc_len, avg_doc_len)
}

/// Converts an `f64` block/term upper bound into a slightly rounded-up `f32` (`+ 1e-5`)
/// so float32 quantization NEVER causes Block-Max WAND to falsely prune a top-K document.
#[inline]
pub(crate) fn upper_bound_f32(score_f64: f64) -> f32 {
    if score_f64 <= 0.0 {
        return 0.0;
    }
    (score_f64 as f32) + 1e-5
}

/// Scores a single document's `field` against pre-counted `query_terms` using the exact
/// Robertson/Lucene BM25 formula and `stats` / `term_dfs`.
///
/// Used both by `floe-query` for unindexed WAL documents and as the exact scoring reference.
pub fn score_bm25_document(
    attrs: &BTreeMap<String, AttrValue>,
    field: &str,
    query_terms: &BTreeMap<String, u32>,
    boost: f32,
    stats: &Bm25CorpusStats,
    term_dfs: &BTreeMap<String, u32>,
) -> f32 {
    if query_terms.is_empty() || stats.total_docs == 0 || boost == 0.0 {
        return 0.0;
    }
    let tokens = extract_field_tokens(attrs, field);
    if tokens.is_empty() {
        return 0.0;
    }
    let doc_len = tokens.len() as u32;
    let avg_dl = stats.avg_doc_len(field);
    let mut tf_map: HashMap<&str, u32> = HashMap::new();
    for tok in &tokens {
        if query_terms.contains_key(tok.as_str()) {
            *tf_map.entry(tok.as_str()).or_insert(0) += 1;
        }
    }
    if tf_map.is_empty() {
        return 0.0;
    }

    let boost_f64 = boost as f64;
    let mut total = 0.0f64;
    for (term, &qtf) in query_terms {
        if let Some(&tf) = tf_map.get(term.as_str()) {
            let df = term_dfs.get(term).copied().unwrap_or(0);
            let idf = bm25_idf(stats.total_docs, df);
            let weight = boost_f64 * (qtf as f64);
            total += bm25_term_score(idf, tf, stats.k1, stats.b, doc_len, avg_dl, weight);
        }
    }
    total as f32
}
