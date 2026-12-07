use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use floe_core::{AttrValue, FilterExpr};

/// Evaluates a [`FilterExpr`] against a document's attribute map.
pub fn eval_filter(expr: &FilterExpr, attrs: &BTreeMap<String, AttrValue>) -> bool {
    match expr {
        FilterExpr::Eq(field, target) => eval_eq(attrs.get(field), target),
        FilterExpr::Ne(field, target) => !eval_eq(attrs.get(field), target),
        FilterExpr::In(field, targets) => {
            let attr = attrs.get(field);
            targets.iter().any(|t| eval_eq(attr, t))
        }
        FilterExpr::Lt(field, target) => {
            compare_attr(attrs.get(field), target) == Some(Ordering::Less)
        }
        FilterExpr::Lte(field, target) => matches!(
            compare_attr(attrs.get(field), target),
            Some(Ordering::Less | Ordering::Equal)
        ),
        FilterExpr::Gt(field, target) => {
            compare_attr(attrs.get(field), target) == Some(Ordering::Greater)
        }
        FilterExpr::Gte(field, target) => matches!(
            compare_attr(attrs.get(field), target),
            Some(Ordering::Greater | Ordering::Equal)
        ),
        FilterExpr::And(children) => children.iter().all(|c| eval_filter(c, attrs)),
        FilterExpr::Or(children) => children.iter().any(|c| eval_filter(c, attrs)),
        FilterExpr::Not(inner) => !eval_filter(inner, attrs),
    }
}

/// Collects all attribute field names referenced in `expr`.
pub fn collect_referenced_fields(expr: &FilterExpr) -> BTreeSet<String> {
    let mut fields = BTreeSet::new();
    collect_fields_rec(expr, &mut fields);
    fields
}

fn collect_fields_rec(expr: &FilterExpr, out: &mut BTreeSet<String>) {
    match expr {
        FilterExpr::Eq(f, _)
        | FilterExpr::Ne(f, _)
        | FilterExpr::In(f, _)
        | FilterExpr::Lt(f, _)
        | FilterExpr::Lte(f, _)
        | FilterExpr::Gt(f, _)
        | FilterExpr::Gte(f, _) => {
            out.insert(f.clone());
        }
        FilterExpr::And(children) | FilterExpr::Or(children) => {
            for c in children {
                collect_fields_rec(c, out);
            }
        }
        FilterExpr::Not(inner) => collect_fields_rec(inner, out),
    }
}

#[inline]
pub(crate) fn eval_eq(attr: Option<&AttrValue>, target: &AttrValue) -> bool {
    match (attr, target) {
        (None | Some(AttrValue::Null), AttrValue::Null) => true,
        (None | Some(AttrValue::Null), _) => false,
        (Some(AttrValue::Bool(a)), AttrValue::Bool(b)) => a == b,
        (Some(AttrValue::Int(a)), AttrValue::Int(b)) => a == b,
        (Some(AttrValue::Float(a)), AttrValue::Float(b)) => a == b,
        (Some(AttrValue::Int(a)), AttrValue::Float(b)) => (*a as f64) == *b && !b.is_nan(),
        (Some(AttrValue::Float(a)), AttrValue::Int(b)) => *a == (*b as f64) && !a.is_nan(),
        (Some(AttrValue::String(a)), AttrValue::String(b)) => a == b,
        (Some(AttrValue::StringList(list)), AttrValue::String(b)) => list.iter().any(|s| s == b),
        (Some(AttrValue::StringList(a)), AttrValue::StringList(b)) => a == b,
        _ => false,
    }
}

#[inline]
pub(crate) fn compare_attr(attr: Option<&AttrValue>, target: &AttrValue) -> Option<Ordering> {
    let attr = attr?;
    match (attr, target) {
        (AttrValue::Int(a), AttrValue::Int(b)) => Some(a.cmp(b)),
        (AttrValue::Float(a), AttrValue::Float(b)) => {
            if a.is_nan() || b.is_nan() {
                None
            } else {
                a.partial_cmp(b)
            }
        }
        (AttrValue::Int(a), AttrValue::Float(b)) => {
            if b.is_nan() {
                None
            } else {
                (*a as f64).partial_cmp(b)
            }
        }
        (AttrValue::Float(a), AttrValue::Int(b)) => {
            if a.is_nan() {
                None
            } else {
                a.partial_cmp(&(*b as f64))
            }
        }
        (AttrValue::String(a), AttrValue::String(b)) => Some(a.cmp(b)),
        (AttrValue::Bool(a), AttrValue::Bool(b)) => Some(a.cmp(b)),
        _ => None,
    }
}
