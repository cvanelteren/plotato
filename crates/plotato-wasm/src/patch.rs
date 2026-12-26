//! Pure-Rust RFC 6902 JSON Patch and RFC 6901 JSON Pointer implementation
//! for low-latency incremental `FigureSpec` updates in WebAssembly and native builds.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Errors returned when parsing or applying an RFC 6902 JSON Patch document.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PatchError {
    #[error("invalid JSON Pointer '{pointer}': {reason}")]
    InvalidPointer { pointer: String, reason: String },
    #[error("patch operation {op_index} ({op}) failed at '{path}': {reason}")]
    OperationFailed {
        op_index: usize,
        op: &'static str,
        path: String,
        reason: String,
    },
    #[error("patch test operation {op_index} failed at '{path}': value mismatch")]
    TestFailed { op_index: usize, path: String },
}

/// A single RFC 6902 JSON Patch operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum JsonPatchOp {
    Add { path: String, value: Value },
    Remove { path: String },
    Replace { path: String, value: Value },
    Move { from: String, path: String },
    Copy { from: String, path: String },
    Test { path: String, value: Value },
}

impl JsonPatchOp {
    fn op_name(&self) -> &'static str {
        match self {
            Self::Add { .. } => "add",
            Self::Remove { .. } => "remove",
            Self::Replace { .. } => "replace",
            Self::Move { .. } => "move",
            Self::Copy { .. } => "copy",
            Self::Test { .. } => "test",
        }
    }

    fn path(&self) -> &str {
        match self {
            Self::Add { path, .. }
            | Self::Remove { path }
            | Self::Replace { path, .. }
            | Self::Move { path, .. }
            | Self::Copy { path, .. }
            | Self::Test { path, .. } => path,
        }
    }
}

/// Parse an RFC 6901 JSON Pointer into unescaped reference tokens.
pub fn parse_json_pointer(pointer: &str) -> Result<Vec<String>, PatchError> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    if !pointer.starts_with('/') {
        return Err(PatchError::InvalidPointer {
            pointer: pointer.to_string(),
            reason: "non-empty pointer must start with '/'".to_string(),
        });
    }
    let mut tokens = Vec::new();
    for raw in pointer[1..].split('/') {
        let mut out = String::with_capacity(raw.len());
        let bytes = raw.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'~' {
                if i + 1 >= bytes.len() {
                    return Err(PatchError::InvalidPointer {
                        pointer: pointer.to_string(),
                        reason: "dangling '~' escape".to_string(),
                    });
                }
                match bytes[i + 1] {
                    b'0' => out.push('~'),
                    b'1' => out.push('/'),
                    other => {
                        return Err(PatchError::InvalidPointer {
                            pointer: pointer.to_string(),
                            reason: format!("invalid escape '~{}'", other as char),
                        });
                    }
                }
                i += 2;
            } else {
                let ch = raw[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        tokens.push(out);
    }
    Ok(tokens)
}

fn parse_array_index(token: &str) -> Option<usize> {
    if token.is_empty() {
        return None;
    }
    if token.len() > 1 && token.starts_with('0') {
        return None;
    }
    if !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    token.parse::<usize>().ok()
}

fn is_proper_prefix(prefix: &[String], full: &[String]) -> bool {
    prefix.len() < full.len() && full[..prefix.len()] == *prefix
}

fn resolve_ref<'a>(root: &'a Value, tokens: &[String]) -> Option<&'a Value> {
    let mut cur = root;
    for tok in tokens {
        match cur {
            Value::Object(map) => cur = map.get(tok)?,
            Value::Array(arr) => {
                let idx = parse_array_index(tok)?;
                cur = arr.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(cur)
}

fn resolve_parent_mut<'a>(
    root: &'a mut Value,
    tokens: &[String],
    op_index: usize,
    op: &'static str,
    path: &str,
) -> Result<&'a mut Value, PatchError> {
    let mut cur = root;
    for tok in tokens {
        match cur {
            Value::Object(map) => {
                cur = map
                    .get_mut(tok)
                    .ok_or_else(|| PatchError::OperationFailed {
                        op_index,
                        op,
                        path: path.to_string(),
                        reason: format!("parent object key '{tok}' not found"),
                    })?;
            }
            Value::Array(arr) => {
                let idx = parse_array_index(tok).ok_or_else(|| PatchError::OperationFailed {
                    op_index,
                    op,
                    path: path.to_string(),
                    reason: format!("invalid array index '{tok}'"),
                })?;
                let len = arr.len();
                cur = arr
                    .get_mut(idx)
                    .ok_or_else(|| PatchError::OperationFailed {
                        op_index,
                        op,
                        path: path.to_string(),
                        reason: format!("array index {idx} out of bounds (len {len})"),
                    })?;
            }
            _ => {
                return Err(PatchError::OperationFailed {
                    op_index,
                    op,
                    path: path.to_string(),
                    reason: format!("cannot traverse non-container at token '{tok}'"),
                });
            }
        }
    }
    Ok(cur)
}

fn op_add(
    doc: &mut Value,
    tokens: &[String],
    value: Value,
    op_index: usize,
    op: &'static str,
    path: &str,
) -> Result<(), PatchError> {
    if tokens.is_empty() {
        *doc = value;
        return Ok(());
    }
    let (last, parent_tokens) = tokens.split_last().unwrap();
    let parent = resolve_parent_mut(doc, parent_tokens, op_index, op, path)?;
    match parent {
        Value::Object(map) => {
            map.insert(last.clone(), value);
            Ok(())
        }
        Value::Array(arr) => {
            if last == "-" {
                arr.push(value);
                Ok(())
            } else {
                let idx = parse_array_index(last).ok_or_else(|| PatchError::OperationFailed {
                    op_index,
                    op,
                    path: path.to_string(),
                    reason: format!("invalid array index '{last}'"),
                })?;
                if idx > arr.len() {
                    return Err(PatchError::OperationFailed {
                        op_index,
                        op,
                        path: path.to_string(),
                        reason: format!(
                            "array insert index {idx} out of bounds (len {})",
                            arr.len()
                        ),
                    });
                }
                arr.insert(idx, value);
                Ok(())
            }
        }
        _ => Err(PatchError::OperationFailed {
            op_index,
            op,
            path: path.to_string(),
            reason: "target parent is not an object or array".to_string(),
        }),
    }
}

fn op_remove(
    doc: &mut Value,
    tokens: &[String],
    op_index: usize,
    op: &'static str,
    path: &str,
) -> Result<Value, PatchError> {
    if tokens.is_empty() {
        return Err(PatchError::OperationFailed {
            op_index,
            op,
            path: path.to_string(),
            reason: "cannot remove document root".to_string(),
        });
    }
    let (last, parent_tokens) = tokens.split_last().unwrap();
    let parent = resolve_parent_mut(doc, parent_tokens, op_index, op, path)?;
    match parent {
        Value::Object(map) => map.remove(last).ok_or_else(|| PatchError::OperationFailed {
            op_index,
            op,
            path: path.to_string(),
            reason: format!("key '{last}' does not exist"),
        }),
        Value::Array(arr) => {
            let idx = parse_array_index(last).ok_or_else(|| PatchError::OperationFailed {
                op_index,
                op,
                path: path.to_string(),
                reason: format!("invalid array index '{last}'"),
            })?;
            if idx >= arr.len() {
                return Err(PatchError::OperationFailed {
                    op_index,
                    op,
                    path: path.to_string(),
                    reason: format!("array index {idx} out of bounds (len {})", arr.len()),
                });
            }
            Ok(arr.remove(idx))
        }
        _ => Err(PatchError::OperationFailed {
            op_index,
            op,
            path: path.to_string(),
            reason: "target parent is not an object or array".to_string(),
        }),
    }
}

fn op_replace(
    doc: &mut Value,
    tokens: &[String],
    value: Value,
    op_index: usize,
    path: &str,
) -> Result<(), PatchError> {
    if tokens.is_empty() {
        *doc = value;
        return Ok(());
    }
    let (last, parent_tokens) = tokens.split_last().unwrap();
    let parent = resolve_parent_mut(doc, parent_tokens, op_index, "replace", path)?;
    match parent {
        Value::Object(map) => {
            if let Some(slot) = map.get_mut(last) {
                *slot = value;
                Ok(())
            } else {
                Err(PatchError::OperationFailed {
                    op_index,
                    op: "replace",
                    path: path.to_string(),
                    reason: format!("key '{last}' does not exist"),
                })
            }
        }
        Value::Array(arr) => {
            let idx = parse_array_index(last).ok_or_else(|| PatchError::OperationFailed {
                op_index,
                op: "replace",
                path: path.to_string(),
                reason: format!("invalid array index '{last}'"),
            })?;
            if let Some(slot) = arr.get_mut(idx) {
                *slot = value;
                Ok(())
            } else {
                Err(PatchError::OperationFailed {
                    op_index,
                    op: "replace",
                    path: path.to_string(),
                    reason: format!("array index {idx} out of bounds (len {})", arr.len()),
                })
            }
        }
        _ => Err(PatchError::OperationFailed {
            op_index,
            op: "replace",
            path: path.to_string(),
            reason: "target parent is not an object or array".to_string(),
        }),
    }
}

/// RFC 6902 section 4.6 value equality (treats numerically identical JSON numbers such as
/// `1` and `1.0` as equal).
pub fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            if x == y {
                return true;
            }
            match (x.as_f64(), y.as_f64()) {
                (Some(fx), Some(fy)) => fx == fy,
                _ => false,
            }
        }
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(x, y)| json_values_equal(x, y))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .all(|(k, vx)| ym.get(k).is_some_and(|vy| json_values_equal(vx, vy)))
        }
        _ => false,
    }
}

/// Atomically apply an RFC 6902 patch array to `doc`, returning the patched JSON value.
///
/// If any operation fails, the original document is left untouched and a [`PatchError`]
/// is returned.
pub fn apply_json_patch(doc: &Value, ops: &[JsonPatchOp]) -> Result<Value, PatchError> {
    let mut next = doc.clone();
    for (op_index, op) in ops.iter().enumerate() {
        let path = op.path();
        let path_tokens = parse_json_pointer(path)?;
        match op {
            JsonPatchOp::Add { value, .. } => {
                op_add(
                    &mut next,
                    &path_tokens,
                    value.clone(),
                    op_index,
                    "add",
                    path,
                )?;
            }
            JsonPatchOp::Remove { .. } => {
                let _ = op_remove(&mut next, &path_tokens, op_index, "remove", path)?;
            }
            JsonPatchOp::Replace { value, .. } => {
                op_replace(&mut next, &path_tokens, value.clone(), op_index, path)?;
            }
            JsonPatchOp::Move { from, .. } => {
                let from_tokens = parse_json_pointer(from)?;
                if is_proper_prefix(&from_tokens, &path_tokens) {
                    return Err(PatchError::OperationFailed {
                        op_index,
                        op: "move",
                        path: path.to_string(),
                        reason: format!("cannot move '{from}' into its own descendant '{path}'"),
                    });
                }
                if from_tokens == path_tokens {
                    if resolve_ref(&next, &from_tokens).is_none() {
                        return Err(PatchError::OperationFailed {
                            op_index,
                            op: "move",
                            path: path.to_string(),
                            reason: format!("source path '{from}' does not exist"),
                        });
                    }
                    continue;
                }
                let val = op_remove(&mut next, &from_tokens, op_index, "move", from)?;
                op_add(&mut next, &path_tokens, val, op_index, "move", path)?;
            }
            JsonPatchOp::Copy { from, .. } => {
                let from_tokens = parse_json_pointer(from)?;
                let val = resolve_ref(&next, &from_tokens).cloned().ok_or_else(|| {
                    PatchError::OperationFailed {
                        op_index,
                        op: "copy",
                        path: path.to_string(),
                        reason: format!("source path '{from}' does not exist"),
                    }
                })?;
                op_add(&mut next, &path_tokens, val, op_index, "copy", path)?;
            }
            JsonPatchOp::Test { value, .. } => {
                let actual = resolve_ref(&next, &path_tokens).ok_or_else(|| {
                    PatchError::OperationFailed {
                        op_index,
                        op: op.op_name(),
                        path: path.to_string(),
                        reason: "target path does not exist".to_string(),
                    }
                })?;
                if !json_values_equal(actual, value) {
                    return Err(PatchError::TestFailed {
                        op_index,
                        path: path.to_string(),
                    });
                }
            }
        }
    }
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pointer_unescaping_follows_rfc6901_order() {
        assert_eq!(parse_json_pointer("").unwrap(), Vec::<String>::new());
        assert_eq!(
            parse_json_pointer("/a~1b/c~0d/e~01f").unwrap(),
            vec!["a/b", "c~d", "e~1f"]
        );
        assert!(parse_json_pointer("no-leading-slash").is_err());
        assert!(parse_json_pointer("/bad~2escape").is_err());
    }

    #[test]
    fn rfc6902_add_replace_remove_move_copy_test() {
        let doc = json!({
            "title": "Initial",
            "axes": [
                { "id": 0, "series": [ { "x": [0, 1], "y": [1, 2] } ] }
            ]
        });
        let ops: Vec<JsonPatchOp> = serde_json::from_value(json!([
            { "op": "test", "path": "/title", "value": "Initial" },
            { "op": "replace", "path": "/title", "value": "Updated" },
            { "op": "add", "path": "/axes/0/series/0/x/-", "value": 2 },
            { "op": "add", "path": "/axes/0/series/0/y/-", "value": 4 },
            { "op": "copy", "from": "/title", "path": "/subtitle" },
            { "op": "move", "from": "/subtitle", "path": "/caption" },
            { "op": "remove", "path": "/axes/0/series/0/x/0" }
        ]))
        .unwrap();

        let out = apply_json_patch(&doc, &ops).unwrap();
        assert_eq!(out["title"], "Updated");
        assert_eq!(out["caption"], "Updated");
        assert!(out.get("subtitle").is_none());
        assert_eq!(out["axes"][0]["series"][0]["x"], json!([1, 2]));
        assert_eq!(out["axes"][0]["series"][0]["y"], json!([1, 2, 4]));
    }

    #[test]
    fn failed_patch_is_atomic_and_rejects_self_descendant_move() {
        let doc = json!({ "a": { "b": 1 } });
        let bad_move: Vec<JsonPatchOp> = serde_json::from_value(json!([
            { "op": "move", "from": "/a", "path": "/a/b/c" }
        ]))
        .unwrap();
        assert!(apply_json_patch(&doc, &bad_move).is_err());

        let bad_test: Vec<JsonPatchOp> = serde_json::from_value(json!([
            { "op": "replace", "path": "/a/b", "value": 99 },
            { "op": "test", "path": "/a/b", "value": 1 }
        ]))
        .unwrap();
        assert!(matches!(
            apply_json_patch(&doc, &bad_test),
            Err(PatchError::TestFailed { op_index: 1, .. })
        ));
        // Original document untouched
        assert_eq!(doc["a"]["b"], 1);
    }
}
