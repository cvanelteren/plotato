//! Pure-Rust RFC 6902 JSON Patch engine with atomic `FigureSpec` validation and rollback.

use crate::{CoreError, FIGURE_SPEC_SCHEMA_VERSION, FigureSpec};
use serde_json::Value;

/// Decode an RFC 6901 JSON Pointer into unescaped reference tokens.
///
/// The empty string `""` denotes the root document (returns an empty `Vec`).
/// Any non-empty pointer must start with `'/'`; escape sequences `~1` -> `'/'`
/// and `~0` -> `'~'` are decoded in a single left-to-right pass.
pub fn parse_json_pointer(pointer: &str) -> Result<Vec<String>, CoreError> {
    if pointer.is_empty() {
        return Ok(Vec::new());
    }
    if !pointer.starts_with('/') {
        return Err(CoreError::InvalidSpec(format!(
            "invalid JSON Pointer {pointer:?}: non-empty pointer must start with '/'"
        )));
    }

    let mut tokens = Vec::new();
    for raw in pointer[1..].split('/') {
        let mut decoded = String::with_capacity(raw.len());
        let mut chars = raw.chars();
        while let Some(ch) = chars.next() {
            if ch == '~' {
                match chars.next() {
                    Some('0') => decoded.push('~'),
                    Some('1') => decoded.push('/'),
                    Some(other) => {
                        return Err(CoreError::InvalidSpec(format!(
                            "invalid JSON Pointer escape '~{other}' in {pointer:?}"
                        )));
                    }
                    None => {
                        return Err(CoreError::InvalidSpec(format!(
                            "dangling '~' escape in JSON Pointer {pointer:?}"
                        )));
                    }
                }
            } else {
                decoded.push(ch);
            }
        }
        tokens.push(decoded);
    }
    Ok(tokens)
}

/// Strictly parse an RFC 6901 array index (`"0"` or `[1-9][0-9]*`).
fn parse_array_index(token: &str, pointer: &str) -> Result<usize, CoreError> {
    if token.is_empty() {
        return Err(CoreError::InvalidSpec(format!(
            "empty array index in JSON Pointer {pointer:?}"
        )));
    }
    let bytes = token.as_bytes();
    if bytes.len() > 1 && bytes[0] == b'0' {
        return Err(CoreError::InvalidSpec(format!(
            "leading zero in array index {token:?} at {pointer:?}"
        )));
    }
    if !bytes.iter().all(|b| b.is_ascii_digit()) {
        return Err(CoreError::InvalidSpec(format!(
            "invalid array index {token:?} at {pointer:?}"
        )));
    }
    token.parse::<usize>().map_err(|_| {
        CoreError::InvalidSpec(format!(
            "array index {token:?} overflows usize at {pointer:?}"
        ))
    })
}

/// Exact comparison between a 128-bit integer and an IEEE-754 `f64` without lossy rounding.
fn i128_eq_f64(i: i128, f: f64) -> bool {
    if !f.is_finite() || f.fract() != 0.0 {
        return false;
    }
    // Every finite integral f64 in [-2^127, 2^127) converts losslessly to i128.
    const MIN_I128_F64: f64 = -170_141_183_460_469_231_731_687_303_715_884_105_728.0; // -2^127
    const MAX_I128_EXCL_F64: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0; // 2^127
    if !(MIN_I128_F64..MAX_I128_EXCL_F64).contains(&f) {
        return false;
    }
    (f as i128) == i
}

fn json_number_as_i128(n: &serde_json::Number) -> Option<i128> {
    if let Some(i) = n.as_i64() {
        Some(i128::from(i))
    } else {
        n.as_u64().map(i128::from)
    }
}

/// Exact RFC 6902 §4.6 numeric equality without lossy `i64 as f64` rounding.
fn json_number_eq(x: &serde_json::Number, y: &serde_json::Number) -> bool {
    match (json_number_as_i128(x), json_number_as_i128(y)) {
        (Some(xi), Some(yi)) => xi == yi,
        (Some(xi), None) => y.as_f64().is_some_and(|yf| i128_eq_f64(xi, yf)),
        (None, Some(yi)) => x.as_f64().is_some_and(|xf| i128_eq_f64(yi, xf)),
        (None, None) => match (x.as_f64(), y.as_f64()) {
            (Some(xf), Some(yf)) => xf == yf,
            _ => false,
        },
    }
}

/// RFC 6902 §4.6 semantic JSON equality (handles exact mathematical numeric equality such as `1 == 1.0`
/// while preserving 64-bit integer precision so `9007199254740993 != 9007199254740992.0`).
fn json_value_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => json_number_eq(x, y),
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys.iter()).all(|(x, y)| json_value_eq(x, y))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .all(|(k, xv)| ym.get(k).is_some_and(|yv| json_value_eq(xv, yv)))
        }
        _ => false,
    }
}

fn resolve_ref<'a>(
    root: &'a Value,
    tokens: &[String],
    pointer: &str,
) -> Result<&'a Value, CoreError> {
    let mut current = root;
    for token in tokens {
        match current {
            Value::Object(map) => {
                current = map.get(token).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "JSON Pointer {pointer:?}: object key {token:?} not found"
                    ))
                })?;
            }
            Value::Array(arr) => {
                let idx = parse_array_index(token, pointer)?;
                current = arr.get(idx).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "JSON Pointer {pointer:?}: array index {idx} out of bounds (len {})",
                        arr.len()
                    ))
                })?;
            }
            _ => {
                return Err(CoreError::InvalidSpec(format!(
                    "JSON Pointer {pointer:?}: cannot traverse into non-container at {token:?}"
                )));
            }
        }
    }
    Ok(current)
}

fn resolve_parent_mut<'a>(
    root: &'a mut Value,
    parent_tokens: &[String],
    pointer: &str,
) -> Result<&'a mut Value, CoreError> {
    let mut current = root;
    for token in parent_tokens {
        match current {
            Value::Object(map) => {
                current = map.get_mut(token).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "JSON Pointer {pointer:?}: parent object key {token:?} not found"
                    ))
                })?;
            }
            Value::Array(arr) => {
                let idx = parse_array_index(token, pointer)?;
                let len = arr.len();
                current = arr.get_mut(idx).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "JSON Pointer {pointer:?}: parent array index {idx} out of bounds (len {len})"
                    ))
                })?;
            }
            _ => {
                return Err(CoreError::InvalidSpec(format!(
                    "JSON Pointer {pointer:?}: parent at {token:?} is not an object or array"
                )));
            }
        }
    }
    Ok(current)
}

fn op_add(doc: &mut Value, pointer: &str, value: Value) -> Result<(), CoreError> {
    let tokens = parse_json_pointer(pointer)?;
    if tokens.is_empty() {
        *doc = value;
        return Ok(());
    }
    let (last, parent_tokens) = tokens.split_last().expect("non-empty tokens");
    let parent = resolve_parent_mut(doc, parent_tokens, pointer)?;
    match parent {
        Value::Object(map) => {
            map.insert(last.clone(), value);
            Ok(())
        }
        Value::Array(arr) => {
            if last == "-" {
                arr.push(value);
                return Ok(());
            }
            let idx = parse_array_index(last, pointer)?;
            if idx > arr.len() {
                return Err(CoreError::InvalidSpec(format!(
                    "patch 'add' at {pointer:?}: array index {idx} out of bounds (len {})",
                    arr.len()
                )));
            }
            arr.insert(idx, value);
            Ok(())
        }
        _ => Err(CoreError::InvalidSpec(format!(
            "patch 'add' at {pointer:?}: target parent is not an object or array"
        ))),
    }
}

fn op_remove(doc: &mut Value, pointer: &str) -> Result<Value, CoreError> {
    let tokens = parse_json_pointer(pointer)?;
    if tokens.is_empty() {
        return Err(CoreError::InvalidSpec(
            "patch 'remove' cannot remove the root document".to_string(),
        ));
    }
    let (last, parent_tokens) = tokens.split_last().expect("non-empty tokens");
    let parent = resolve_parent_mut(doc, parent_tokens, pointer)?;
    match parent {
        Value::Object(map) => map.remove(last).ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "patch 'remove' at {pointer:?}: key {last:?} does not exist"
            ))
        }),
        Value::Array(arr) => {
            let idx = parse_array_index(last, pointer)?;
            if idx >= arr.len() {
                return Err(CoreError::InvalidSpec(format!(
                    "patch 'remove' at {pointer:?}: array index {idx} out of bounds (len {})",
                    arr.len()
                )));
            }
            Ok(arr.remove(idx))
        }
        _ => Err(CoreError::InvalidSpec(format!(
            "patch 'remove' at {pointer:?}: target parent is not an object or array"
        ))),
    }
}

fn op_replace(doc: &mut Value, pointer: &str, value: Value) -> Result<(), CoreError> {
    let tokens = parse_json_pointer(pointer)?;
    if tokens.is_empty() {
        *doc = value;
        return Ok(());
    }
    let (last, parent_tokens) = tokens.split_last().expect("non-empty tokens");
    let parent = resolve_parent_mut(doc, parent_tokens, pointer)?;
    match parent {
        Value::Object(map) => {
            let slot = map.get_mut(last).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "patch 'replace' at {pointer:?}: key {last:?} does not exist"
                ))
            })?;
            *slot = value;
            Ok(())
        }
        Value::Array(arr) => {
            let idx = parse_array_index(last, pointer)?;
            let len = arr.len();
            let slot = arr.get_mut(idx).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "patch 'replace' at {pointer:?}: array index {idx} out of bounds (len {len})"
                ))
            })?;
            *slot = value;
            Ok(())
        }
        _ => Err(CoreError::InvalidSpec(format!(
            "patch 'replace' at {pointer:?}: target parent is not an object or array"
        ))),
    }
}

fn op_move(doc: &mut Value, from: &str, path: &str) -> Result<(), CoreError> {
    let from_tokens = parse_json_pointer(from)?;
    let path_tokens = parse_json_pointer(path)?;
    // RFC 6902 §4.4: `from` MUST NOT be a proper prefix of `path`.
    if path_tokens.len() > from_tokens.len() && path_tokens[..from_tokens.len()] == from_tokens[..]
    {
        return Err(CoreError::InvalidSpec(format!(
            "patch 'move' cannot move {from:?} into its own child {path:?}"
        )));
    }
    if from_tokens == path_tokens {
        let _ = resolve_ref(doc, &from_tokens, from)?;
        return Ok(());
    }
    let removed = op_remove(doc, from)?;
    op_add(doc, path, removed)
}

fn op_copy(doc: &mut Value, from: &str, path: &str) -> Result<(), CoreError> {
    let from_tokens = parse_json_pointer(from)?;
    let cloned = resolve_ref(doc, &from_tokens, from)?.clone();
    op_add(doc, path, cloned)
}

fn op_test(doc: &Value, pointer: &str, expected: &Value) -> Result<(), CoreError> {
    let tokens = parse_json_pointer(pointer)?;
    let actual = resolve_ref(doc, &tokens, pointer)?;
    if json_value_eq(actual, expected) {
        Ok(())
    } else {
        Err(CoreError::InvalidSpec(format!(
            "patch 'test' failed at {pointer:?}: expected {expected}, found {actual}"
        )))
    }
}

/// Apply an RFC 6902 JSON Patch array atomically to an arbitrary `serde_json::Value`.
///
/// If any operation fails, `doc` is left completely untouched.
pub fn apply_json_patch(doc: &mut Value, patch: &Value) -> Result<(), CoreError> {
    let ops = patch.as_array().ok_or_else(|| {
        CoreError::InvalidSpec("JSON Patch document must be a JSON array of operations".to_string())
    })?;

    let mut working = doc.clone();
    for (idx, op_val) in ops.iter().enumerate() {
        let obj = op_val.as_object().ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "JSON Patch operation at index {idx} must be a JSON object"
            ))
        })?;
        let op = obj.get("op").and_then(Value::as_str).ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "JSON Patch operation at index {idx} missing string 'op'"
            ))
        })?;
        let path = obj.get("path").and_then(Value::as_str).ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "JSON Patch operation '{op}' at index {idx} missing string 'path'"
            ))
        })?;

        match op {
            "add" => {
                let value = obj
                    .get("value")
                    .ok_or_else(|| {
                        CoreError::InvalidSpec(format!(
                            "JSON Patch 'add' at index {idx} missing 'value'"
                        ))
                    })?
                    .clone();
                op_add(&mut working, path, value)?;
            }
            "remove" => {
                let _ = op_remove(&mut working, path)?;
            }
            "replace" => {
                let value = obj
                    .get("value")
                    .ok_or_else(|| {
                        CoreError::InvalidSpec(format!(
                            "JSON Patch 'replace' at index {idx} missing 'value'"
                        ))
                    })?
                    .clone();
                op_replace(&mut working, path, value)?;
            }
            "move" => {
                let from = obj.get("from").and_then(Value::as_str).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "JSON Patch 'move' at index {idx} missing string 'from'"
                    ))
                })?;
                op_move(&mut working, from, path)?;
            }
            "copy" => {
                let from = obj.get("from").and_then(Value::as_str).ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "JSON Patch 'copy' at index {idx} missing string 'from'"
                    ))
                })?;
                op_copy(&mut working, from, path)?;
            }
            "test" => {
                let value = obj.get("value").ok_or_else(|| {
                    CoreError::InvalidSpec(format!(
                        "JSON Patch 'test' at index {idx} missing 'value'"
                    ))
                })?;
                op_test(&working, path, value)?;
            }
            other => {
                return Err(CoreError::InvalidSpec(format!(
                    "unsupported JSON Patch operation {other:?} at index {idx}"
                )));
            }
        }
    }

    *doc = working;
    Ok(())
}

/// Apply an RFC 6902 JSON Patch atomically to a [`FigureSpec`].
///
/// The patch is applied to a cloned JSON representation of `spec`, deserialized back
/// into a [`FigureSpec`] (enforcing `schema_version == 1` and type invariants), and
/// validated with [`FigureSpec::validate`]. `spec` is mutated ONLY if every operation
/// and post-patch validation succeeds.
pub fn apply_json_patch_spec(spec: &mut FigureSpec, patch: &Value) -> Result<(), CoreError> {
    let mut doc = serde_json::to_value(&*spec)?;
    apply_json_patch(&mut doc, patch)?;

    let candidate: FigureSpec = serde_json::from_value(doc).map_err(|e| {
        CoreError::InvalidSpec(format!(
            "patched FigureSpec failed deserialization/schema check: {e}"
        ))
    })?;
    if candidate.schema_version != FIGURE_SPEC_SCHEMA_VERSION {
        return Err(CoreError::InvalidSpec(format!(
            "unsupported FigureSpec schema_version {} (expected {FIGURE_SPEC_SCHEMA_VERSION})",
            candidate.schema_version
        )));
    }
    candidate.validate()?;
    *spec = candidate;
    Ok(())
}

/// Parse a JSON string representing an RFC 6902 patch array and apply it atomically to `spec`.
pub fn apply_json_patch_str(spec: &mut FigureSpec, patch_json: &str) -> Result<(), CoreError> {
    let patch: Value = serde_json::from_str(patch_json)?;
    apply_json_patch_spec(spec, &patch)
}

impl FigureSpec {
    /// Atomically apply an RFC 6902 JSON Patch string to this [`FigureSpec`].
    ///
    /// If any operation fails or the patched figure fails deserialization /
    /// [`FigureSpec::validate`], `self` is left completely unchanged.
    pub fn apply_patch(&mut self, patch_json: &str) -> Result<(), CoreError> {
        apply_json_patch_str(self, patch_json)
    }

    /// Atomically apply a parsed RFC 6902 JSON Patch [`serde_json::Value`] to this [`FigureSpec`].
    pub fn apply_patch_value(&mut self, patch: &Value) -> Result<(), CoreError> {
        apply_json_patch_spec(self, patch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rfc6901_pointer_escaping_and_strict_indices() {
        assert_eq!(parse_json_pointer("").unwrap(), Vec::<String>::new());
        assert_eq!(
            parse_json_pointer("/a~1b/c~0d/e~01f").unwrap(),
            vec!["a/b", "c~d", "e~1f"]
        );
        assert!(parse_json_pointer("missing_leading_slash").is_err());
        assert!(parse_json_pointer("/bad~2escape").is_err());
        assert!(parse_json_pointer("/trailing~").is_err());

        // Strict array index parsing
        let mut doc = json!({"arr": [10, 20]});
        assert!(
            apply_json_patch(
                &mut doc,
                &json!([{"op": "replace", "path": "/arr/01", "value": 99}])
            )
            .is_err()
        );
        assert!(
            apply_json_patch(
                &mut doc,
                &json!([{"op": "replace", "path": "/arr/-1", "value": 99}])
            )
            .is_err()
        );
        assert!(apply_json_patch(&mut doc, &json!([{"op": "remove", "path": "/arr/-"}])).is_err());
        assert!(
            apply_json_patch(
                &mut doc,
                &json!([{"op": "replace", "path": "/arr/-", "value": 99}])
            )
            .is_err()
        );
        assert_eq!(doc, json!({"arr": [10, 20]}));
    }

    #[test]
    fn rfc6902_all_six_operations_and_json_numeric_equality() {
        let mut doc = json!({
            "a/b": 1,
            "c~d": [10, 20],
            "keep": {"x": 1.0}
        });
        let patch = json!([
            {"op": "test", "path": "/a~1b", "value": 1.0},
            {"op": "add", "path": "/c~0d/-", "value": 30},
            {"op": "add", "path": "/c~0d/1", "value": 15},
            {"op": "replace", "path": "/a~1b", "value": 42},
            {"op": "copy", "from": "/c~0d/2", "path": "/copied"},
            {"op": "move", "from": "/c~0d/0", "path": "/moved"},
            {"op": "remove", "path": "/keep/x"}
        ]);
        apply_json_patch(&mut doc, &patch).unwrap();
        assert_eq!(
            doc,
            json!({
                "a/b": 42,
                "c~d": [15, 20, 30],
                "keep": {},
                "copied": 20,
                "moved": 10
            })
        );

        // Move into own child is forbidden
        let mut nested = json!({"a": {"b": 1}});
        assert!(
            apply_json_patch(
                &mut nested,
                &json!([{"op": "move", "from": "/a", "path": "/a/b"}])
            )
            .is_err()
        );
        assert_eq!(nested, json!({"a": {"b": 1}}));
    }

    #[test]
    fn figure_spec_apply_patch_updates_and_rolls_back_atomically() {
        let mut spec = FigureSpec::subplots(1, 2);
        spec.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], Some("Wave"))
            .unwrap();
        spec.axes_mut(0).unwrap().set_title("Initial Title");
        let snapshot = spec.clone();

        // Valid multi-op patch: test + replace title + append point + copy title to panel 1
        let ok_patch = json!([
            {"op": "test", "path": "/schema_version", "value": 1},
            {"op": "replace", "path": "/axes/0/config/title", "value": "Patched Title"},
            {"op": "add", "path": "/suptitle", "value": "Live Suptitle"},
            {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 3.0},
            {"op": "add", "path": "/axes/0/series/0/Line/y/-", "value": 4.0},
            {"op": "copy", "from": "/axes/0/config/title", "path": "/axes/1/config/title"}
        ]);
        spec.apply_patch_value(&ok_patch).unwrap();
        assert_eq!(spec.suptitle.as_deref(), Some("Live Suptitle"));
        assert_eq!(spec.axes[0].config.title.as_deref(), Some("Patched Title"));
        assert_eq!(spec.axes[1].config.title.as_deref(), Some("Patched Title"));

        let before_fail = spec.clone();

        // Mid-patch failure rolls back completely
        let mid_fail = json!([
            {"op": "replace", "path": "/suptitle", "value": "Should Rollback"},
            {"op": "test", "path": "/axes/0/config/title", "value": "Wrong Title"}
        ]);
        assert!(spec.apply_patch_value(&mid_fail).is_err());
        assert_eq!(spec, before_fail);

        // Post-patch schema_version violation rolls back completely
        let bad_schema = json!([
            {"op": "replace", "path": "/suptitle", "value": "Should Rollback"},
            {"op": "replace", "path": "/schema_version", "value": 99}
        ]);
        assert!(spec.apply_patch_value(&bad_schema).is_err());
        assert_eq!(spec, before_fail);

        // Post-patch validation error (negative dpi) rolls back completely
        let bad_dpi = json!([
            {"op": "replace", "path": "/suptitle", "value": "Should Rollback"},
            {"op": "replace", "path": "/dpi", "value": -50.0}
        ]);
        assert!(spec.apply_patch_value(&bad_dpi).is_err());
        assert_eq!(spec, before_fail);

        // Post-patch invalid ScaleKind rolls back completely
        let bad_scale = json!([
            {"op": "replace", "path": "/axes/0/config/xscale", "value": "NotARealScale"}
        ]);
        assert!(spec.apply_patch_value(&bad_scale).is_err());
        assert_eq!(spec, before_fail);

        // Post-patch mismatched line x/y length rolls back completely
        let bad_len = json!([
            {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 99.0}
        ]);
        assert!(spec.apply_patch_value(&bad_len).is_err());
        assert_eq!(spec, before_fail);

        // Ensure original snapshot differed from patched state
        assert_ne!(spec, snapshot);
    }

    #[test]
    fn rfc6902_exact_64bit_integer_vs_float_equality_and_log_validation() {
        // 2^53 + 1 must NOT equal 2^53 as float, while exact integers DO equal their float form
        let mut doc = json!({"big": 9_007_199_254_740_993_i64, "exact": 9_007_199_254_740_992_i64});
        assert!(
            apply_json_patch(
                &mut doc,
                &json!([{"op": "test", "path": "/big", "value": 9_007_199_254_740_992.0}])
            )
            .is_err()
        );
        apply_json_patch(
            &mut doc,
            &json!([{"op": "test", "path": "/exact", "value": 9_007_199_254_740_992.0}]),
        )
        .unwrap();

        // Log base=1 and negative-only log limits roll back atomically on FigureSpec
        let mut spec = FigureSpec::subplots(1, 1);
        spec.add_line(0, vec![1.0, 10.0], vec![1.0, 2.0], None)
            .unwrap();
        let before = spec.clone();

        assert!(
            spec.apply_patch_value(&json!([
                {"op": "replace", "path": "/axes/0/config/xscale", "value": {"Log": {"base": 1.0}}},
                {"op": "replace", "path": "/axes/0/config/xlim", "value": [1.0, 10.0]}
            ]))
            .is_err()
        );
        assert_eq!(spec, before);

        assert!(
            spec.apply_patch_value(&json!([
                {"op": "replace", "path": "/axes/0/config/xscale", "value": {"Log": {"base": 10.0}}},
                {"op": "replace", "path": "/axes/0/config/xlim", "value": [-10.0, -1.0]}
            ]))
            .is_err()
        );
        assert_eq!(spec, before);
    }
}
