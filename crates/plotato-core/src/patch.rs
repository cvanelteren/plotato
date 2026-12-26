//! Pure-Rust RFC 6902 JSON Patch engine with atomic `FigureSpec` validation and rollback.

use crate::{CoreError, FIGURE_SPEC_SCHEMA_VERSION, FIGURE_SPEC_VERSION, FigureSpec};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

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
/// If any operation fails, `doc` is left completely untouched. The document is cloned once;
/// every operation is then applied in place.
pub fn apply_json_patch(doc: &mut Value, patch: &Value) -> Result<(), CoreError> {
    let ops = patch_ops(patch)?;
    let mut working = doc.clone();
    for (idx, op_val) in ops.iter().enumerate() {
        apply_patch_op(&mut working, idx, op_val)?;
    }
    *doc = working;
    Ok(())
}

fn patch_ops(patch: &Value) -> Result<&Vec<Value>, CoreError> {
    patch.as_array().ok_or_else(|| {
        CoreError::InvalidSpec("JSON Patch document must be a JSON array of operations".to_string())
    })
}

/// Apply operation `op_val` (at position `idx` of its patch, used in every diagnostic) in
/// place to `doc`. Returns the operation name. On error `doc` may be partially modified, so
/// callers must apply patches to a detached copy.
fn apply_patch_op<'a>(
    doc: &mut Value,
    idx: usize,
    op_val: &'a Value,
) -> Result<&'a str, CoreError> {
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
            op_add(doc, path, value)?;
        }
        "remove" => {
            let _ = op_remove(doc, path)?;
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
            op_replace(doc, path, value)?;
        }
        "move" => {
            let from = obj.get("from").and_then(Value::as_str).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "JSON Patch 'move' at index {idx} missing string 'from'"
                ))
            })?;
            op_move(doc, from, path)?;
        }
        "copy" => {
            let from = obj.get("from").and_then(Value::as_str).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "JSON Patch 'copy' at index {idx} missing string 'from'"
                ))
            })?;
            op_copy(doc, from, path)?;
        }
        "test" => {
            let value = obj.get("value").ok_or_else(|| {
                CoreError::InvalidSpec(format!("JSON Patch 'test' at index {idx} missing 'value'"))
            })?;
            op_test(doc, path, value)?;
        }
        other => {
            return Err(CoreError::InvalidSpec(format!(
                "unsupported JSON Patch operation {other:?} at index {idx}"
            )));
        }
    }
    Ok(op)
}

/// Apply an RFC 6902 JSON Patch atomically to a [`FigureSpec`].
///
/// The patch is applied to a cloned JSON representation of `spec`, deserialized back
/// into a [`FigureSpec`] (enforcing `schema_version == 1` and type invariants), and
/// validated with [`FigureSpec::validate`]. `spec` is mutated ONLY if every operation
/// and post-patch validation succeeds.
pub fn apply_json_patch_spec(spec: &mut FigureSpec, patch: &Value) -> Result<(), CoreError> {
    let candidate = json_patch_candidate(spec, patch)?;
    candidate.validate()?;
    *spec = candidate;
    Ok(())
}

/// Apply an RFC 6902 patch to a copy of `spec` and deserialize it (schema-checked) WITHOUT
/// running [`FigureSpec::validate`], so callers can normalize the candidate (e.g. resolve
/// copied legend entries) before validating and committing it.
///
/// Equivalent to [`json_patch_candidate_with_entry_ids`] with an entry-id floor of 1.
pub fn json_patch_candidate(spec: &FigureSpec, patch: &Value) -> Result<FigureSpec, CoreError> {
    json_patch_candidate_with_entry_ids(spec, patch, Some(1), &BTreeMap::new()).map(|(c, _)| c)
}

/// Largest `entry_id` of any legend entry in a serialized `FigureSpec` document.
fn max_entry_id_in_doc(doc: &Value) -> Option<u64> {
    doc.get("guides")?
        .as_array()?
        .iter()
        .filter_map(|g| g.get("Legend")?.get("entries")?.as_array())
        .flatten()
        .filter_map(|e| e.get("entry_id")?.as_u64())
        .max()
}

/// Entry ids per legend id currently present in a serialized `FigureSpec` (id-less legends
/// are skipped: they have no identity yet).
fn legend_entry_id_sets(doc: &Value) -> BTreeMap<u64, BTreeSet<u64>> {
    let mut out: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    let Some(guides) = doc.get("guides").and_then(Value::as_array) else {
        return out;
    };
    for g in guides {
        let Some(leg) = g.get("Legend") else { continue };
        let Some(lid) = leg.get("id").and_then(Value::as_u64) else {
            continue;
        };
        let set = out.entry(lid).or_default();
        if let Some(entries) = leg.get("entries").and_then(Value::as_array) {
            set.extend(entries.iter().filter_map(|e| e.get("entry_id")?.as_u64()));
        }
    }
    out
}

/// Entry indices of guide `gi` written by a `copy` to `path`: one slot for
/// `/guides/<gi>/Legend/entries/<idx|->`, every entry for the whole array
/// `/guides/<gi>/Legend/entries`.
fn copied_entry_slots(doc: &Value, path: &str) -> Option<(usize, std::ops::Range<usize>)> {
    let toks = parse_json_pointer(path).ok()?;
    let (gi, idx) = match toks.as_slice() {
        [g, gi, kind, ent] if g == "guides" && kind == "Legend" && ent == "entries" => (gi, None),
        [g, gi, kind, ent, idx] if g == "guides" && kind == "Legend" && ent == "entries" => {
            (gi, Some(idx))
        }
        _ => return None,
    };
    let gi: usize = gi.parse().ok()?;
    let len = doc
        .get("guides")?
        .get(gi)?
        .get("Legend")?
        .get("entries")?
        .as_array()?
        .len();
    let range = match idx {
        None => 0..len,
        Some(i) if i == "-" => len.checked_sub(1)?..len,
        Some(i) => {
            let i: usize = i.parse().ok()?;
            (i < len).then_some(i..i + 1)?
        }
    };
    Some((gi, range))
}

/// Monotonic allocator for fresh legend entry ids during one patch run.
struct EntryIdAlloc {
    next: Option<u64>,
}

impl EntryIdAlloc {
    fn fresh(&mut self, doc: &Value) -> Result<u64, CoreError> {
        let above_live = match max_entry_id_in_doc(doc) {
            Some(m) => m.checked_add(1),
            None => Some(1),
        };
        let fresh = match (self.next, above_live) {
            (Some(n), Some(m)) => n.max(m),
            _ => {
                return Err(CoreError::InvalidSpec(
                    "legend entry id space exhausted".to_string(),
                ));
            }
        };
        self.next = fresh.checked_add(1);
        Ok(fresh)
    }
}

/// Give the entry at `/guides/<gi>/Legend/entries/<i>` a fresh id and drop its provenance.
fn retag_entry(
    doc: &mut Value,
    gi: usize,
    i: usize,
    alloc: &mut EntryIdAlloc,
) -> Result<(), CoreError> {
    let fresh = alloc.fresh(doc)?;
    if let Some(Value::Object(entry)) = doc.pointer_mut(&format!("/guides/{gi}/Legend/entries/{i}"))
    {
        entry.insert("entry_id".to_string(), Value::from(fresh));
        entry.remove("source");
    }
    Ok(())
}

/// Apply an RFC 6902 patch to a detached copy of `spec` in a single pass (the spec is
/// serialized once and every operation is applied in place, keeping its true index for
/// diagnostics) and deserialize it (schema-checked) WITHOUT running [`FigureSpec::validate`].
///
/// Legend entry identity is protected after every operation:
/// - every entry written by a `copy` into `/guides/<gi>/Legend/entries/<idx|->` or onto the
///   whole `/guides/<gi>/Legend/entries` array gets a fresh monotonic `entry_id` and loses its
///   provenance `source`;
/// - an entry id that (re)appears in legend `L` after `L` already held it — before the patch
///   (`retired[L]`, the caller's per-legend history), at the start of the patch, or earlier in
///   the same patch (e.g. removed, then an entry with that id moved in from another legend) —
///   is replaced by a fresh id (provenance dropped), so a handle bound to the removed entry can
///   never address the newcomer. An explicit write of such an id to an `entry_id` field is
///   rejected instead.
///
/// Fresh ids are never below `entry_id_floor` nor any id present at that point of the run;
/// `entry_id_floor = None` means the entry-id space is exhausted. Returns the candidate and the
/// next unused entry id.
pub fn json_patch_candidate_with_entry_ids(
    spec: &FigureSpec,
    patch: &Value,
    entry_id_floor: Option<u64>,
    retired: &BTreeMap<u64, BTreeSet<u64>>,
) -> Result<(FigureSpec, Option<u64>), CoreError> {
    let ops = patch_ops(patch)?;
    let mut doc = serde_json::to_value(spec)?;
    let mut alloc = EntryIdAlloc {
        next: entry_id_floor,
    };
    let mut current = legend_entry_id_sets(&doc);
    let mut seen = retired.clone();
    for (lid, ids) in &current {
        seen.entry(*lid).or_default().extend(ids.iter().copied());
    }
    for (idx, op_val) in ops.iter().enumerate() {
        let op = apply_patch_op(&mut doc, idx, op_val)?;
        let path = op_val
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if op == "copy"
            && let Some((gi, range)) = copied_entry_slots(&doc, path)
        {
            for i in range {
                retag_entry(&mut doc, gi, i, &mut alloc)?;
            }
        }
        let after = legend_entry_id_sets(&doc);
        let explicit_id_write = path.ends_with("/entry_id");
        let mut reused: Vec<(u64, u64)> = Vec::new();
        for (lid, ids) in &after {
            let before = current.get(lid);
            let held = seen.get(lid);
            for &eid in ids {
                if !before.is_some_and(|b| b.contains(&eid))
                    && held.is_some_and(|h| h.contains(&eid))
                {
                    reused.push((*lid, eid));
                }
            }
        }
        if !reused.is_empty() {
            if explicit_id_write {
                let (_, eid) = reused[0];
                return Err(CoreError::InvalidSpec(format!(
                    "JSON Patch operation at index {idx}: legend entry id {eid} belonged to a \
                     removed entry and cannot be reused"
                )));
            }
            for (lid, eid) in reused {
                let slots: Vec<(usize, usize)> = doc
                    .get("guides")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .enumerate()
                    .filter_map(|(gi, g)| {
                        let leg = g.get("Legend")?;
                        (leg.get("id")?.as_u64()? == lid)
                            .then_some((gi, leg.get("entries")?.as_array()?))
                    })
                    .flat_map(|(gi, entries)| {
                        entries.iter().enumerate().filter_map(move |(i, e)| {
                            (e.get("entry_id")?.as_u64()? == eid).then_some((gi, i))
                        })
                    })
                    .collect();
                for (gi, i) in slots {
                    retag_entry(&mut doc, gi, i, &mut alloc)?;
                }
            }
        }
        current = legend_entry_id_sets(&doc);
        for (lid, ids) in &current {
            seen.entry(*lid).or_default().extend(ids.iter().copied());
        }
    }

    let candidate: FigureSpec = serde_json::from_value(doc).map_err(|e| {
        CoreError::InvalidSpec(format!(
            "patched FigureSpec failed deserialization/schema check: {e}"
        ))
    })?;
    if candidate.spec_version != FIGURE_SPEC_VERSION {
        return Err(CoreError::InvalidSpec(format!(
            "unsupported FigureSpec spec_version {:?} (expected {FIGURE_SPEC_VERSION:?})",
            candidate.spec_version
        )));
    }
    if candidate.schema_version != FIGURE_SPEC_SCHEMA_VERSION {
        return Err(CoreError::InvalidSpec(format!(
            "unsupported FigureSpec schema_version {} (expected {FIGURE_SPEC_SCHEMA_VERSION})",
            candidate.schema_version
        )));
    }
    Ok((candidate, alloc.next))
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

    /// Patched (schema-checked, NOT validated) copy of this [`FigureSpec`]; `self` is untouched.
    pub fn patched_candidate(&self, patch_json: &str) -> Result<FigureSpec, CoreError> {
        let patch: Value = serde_json::from_str(patch_json)?;
        json_patch_candidate(self, &patch)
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

    #[test]
    fn copied_legend_entries_get_fresh_ids_before_later_ops() {
        use crate::spec::{GuideSpec, GuideTarget, LegendLocation};
        let entry = |label: &str, eid: u64| crate::LegendEntry {
            label: label.to_string(),
            color: plotato_style::Color::BLACK,
            kind: crate::LegendSwatchKind::Patch,
            markersize: None,
            edgecolor: None,
            markerfacecolor: None,
            markeredgewidth: None,
            hatch: None,
            text_color: None,
            entry_id: Some(eid),
            source: Some(format!("q:{eid}")),
        };
        let mut spec = FigureSpec::subplots(1, 1);
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            Some(vec![entry("A", 1), entry("B", 2)]),
            None,
        );
        let ents = |s: &FigureSpec| match &s.guides[0] {
            GuideSpec::Legend { entries, .. } => entries
                .iter()
                .map(|e| (e.label.clone(), e.entry_id, e.source.clone()))
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        let e = "/guides/0/Legend/entries/";
        let run = |ops: Value, floor| {
            json_patch_candidate_with_entry_ids(&spec, &ops, floor, &BTreeMap::new())
        };
        // Copy before the source, then rename the SOURCE (now at index 1) in the same patch:
        // the original keeps id 1 under its new label; the copy is a fresh, provenance-free id.
        let (c, next) = run(
            json!([
                {"op": "copy", "from": format!("{e}0"), "path": format!("{e}0")},
                {"op": "replace", "path": format!("{e}1/label"), "value": "Renamed"},
            ]),
            Some(10),
        )
        .unwrap();
        c.validate().unwrap();
        assert_eq!(
            ents(&c),
            vec![
                ("A".into(), Some(10), None),
                ("Renamed".into(), Some(1), Some("q:1".into())),
                ("B".into(), Some(2), Some("q:2".into())),
            ]
        );
        assert_eq!(next, Some(11));
        // Copy then remove the source: the survivor is the copy, never id 1.
        let (c, _) = run(
            json!([
                {"op": "copy", "from": format!("{e}0"), "path": format!("{e}-")},
                {"op": "remove", "path": format!("{e}0")},
            ]),
            Some(1),
        )
        .unwrap();
        c.validate().unwrap();
        assert_eq!(
            ents(&c),
            vec![
                ("B".into(), Some(2), Some("q:2".into())),
                ("A".into(), Some(3), None)
            ]
        );
        // Two copies of the same source get two distinct fresh ids.
        let (c, _) = run(
            json!([
                {"op": "copy", "from": format!("{e}1"), "path": format!("{e}-")},
                {"op": "copy", "from": format!("{e}1"), "path": format!("{e}0")},
            ]),
            Some(1),
        )
        .unwrap();
        c.validate().unwrap();
        let ids: Vec<_> = ents(&c).iter().map(|t| t.1).collect();
        assert_eq!(ids, vec![Some(4), Some(1), Some(2), Some(3)]);
        // An exhausted entry-id space rejects the copy instead of aliasing an id.
        assert!(
            run(
                json!([{"op": "copy", "from": format!("{e}0"), "path": format!("{e}0")}]),
                None
            )
            .is_err()
        );
        // The plain core patch path tags copies too, so it validates.
        let mut plain = spec.clone();
        plain
            .apply_patch_value(&json!([
                {"op": "copy", "from": format!("{e}0"), "path": format!("{e}0")}
            ]))
            .unwrap();
        assert_eq!(ents(&plain)[0].1, Some(3));
    }

    fn two_legend_spec(left: &[u64], right: &[u64]) -> FigureSpec {
        use crate::spec::{GuideTarget, LegendLocation};
        let entry = |label: String, eid: u64| crate::LegendEntry {
            label,
            color: plotato_style::Color::BLACK,
            kind: crate::LegendSwatchKind::Patch,
            markersize: None,
            edgecolor: None,
            markerfacecolor: None,
            markeredgewidth: None,
            hatch: None,
            text_color: None,
            entry_id: Some(eid),
            source: Some(format!("s:0:{eid}")),
        };
        let mut spec = FigureSpec::subplots(1, 1);
        for (side, ids, loc) in [
            ("L", left, LegendLocation::UpperLeft),
            ("R", right, LegendLocation::UpperRight),
        ] {
            let entries = ids
                .iter()
                .map(|&i| entry(format!("{side}{i}"), i))
                .collect();
            spec.add_legend(GuideTarget::Axes(0), loc, Some(entries), None);
        }
        spec
    }

    fn legend_ids(s: &FigureSpec) -> Vec<Vec<(String, Option<u64>, bool)>> {
        s.guides
            .iter()
            .filter_map(|g| match g {
                crate::spec::GuideSpec::Legend { entries, .. } => Some(
                    entries
                        .iter()
                        .map(|e| (e.label.clone(), e.entry_id, e.source.is_some()))
                        .collect(),
                ),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn whole_array_entry_copy_gets_fresh_ids() {
        let spec = two_legend_spec(&[1, 2], &[3, 4]);
        let ops = json!([{"op": "copy", "from": "/guides/1/Legend/entries", "path": "/guides/0/Legend/entries"}]);
        let (c, next) =
            json_patch_candidate_with_entry_ids(&spec, &ops, Some(5), &BTreeMap::new()).unwrap();
        c.validate().unwrap();
        let got = legend_ids(&c);
        assert_eq!(
            got[0],
            vec![("R3".into(), Some(5), false), ("R4".into(), Some(6), false)]
        );
        assert_eq!(
            got[1],
            vec![("R3".into(), Some(3), true), ("R4".into(), Some(4), true)]
        );
        assert_eq!(next, Some(7));
    }

    #[test]
    fn removed_id_moved_back_in_same_batch_is_retagged() {
        // Overlapping ids across legends (e.g. an imported legacy plate).
        let spec = two_legend_spec(&[1, 2], &[1, 2]);
        let ops = json!([
            {"op": "remove", "path": "/guides/0/Legend/entries/0"},
            {"op": "move", "from": "/guides/1/Legend/entries/0", "path": "/guides/0/Legend/entries/0"},
        ]);
        let (c, _) =
            json_patch_candidate_with_entry_ids(&spec, &ops, Some(3), &BTreeMap::new()).unwrap();
        c.validate().unwrap();
        let got = legend_ids(&c);
        assert_eq!(
            got[0],
            vec![("R1".into(), Some(3), false), ("L2".into(), Some(2), true)]
        );
        assert_eq!(got[1], vec![("R2".into(), Some(2), true)]);
        // Same for an id the caller reports as retired from legend 1 before this patch.
        let spec = two_legend_spec(&[2], &[1]);
        let retired = BTreeMap::from([(1_u64, BTreeSet::from([1_u64, 2]))]);
        let ops = json!([{"op": "move", "from": "/guides/1/Legend/entries/0", "path": "/guides/0/Legend/entries/-"}]);
        let (c, _) = json_patch_candidate_with_entry_ids(&spec, &ops, Some(9), &retired).unwrap();
        assert_eq!(legend_ids(&c)[0][1], ("R1".into(), Some(9), false));
        // A move inside one legend keeps identity.
        let spec = two_legend_spec(&[1, 2], &[3]);
        let ops = json!([{"op": "move", "from": "/guides/0/Legend/entries/0", "path": "/guides/0/Legend/entries/1"}]);
        let (c, _) =
            json_patch_candidate_with_entry_ids(&spec, &ops, Some(4), &BTreeMap::new()).unwrap();
        assert_eq!(
            legend_ids(&c)[0],
            vec![("L2".into(), Some(2), true), ("L1".into(), Some(1), true)]
        );
    }

    #[test]
    fn explicit_reuse_of_id_removed_earlier_in_batch_is_rejected_with_index() {
        let spec = two_legend_spec(&[1, 2], &[3]);
        let ops = json!([
            {"op": "remove", "path": "/guides/0/Legend/entries/0"},
            {"op": "replace", "path": "/guides/0/Legend/entries/0/entry_id", "value": 1},
        ]);
        let err = json_patch_candidate_with_entry_ids(&spec, &ops, Some(4), &BTreeMap::new())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("index 1") && err.contains("removed entry"),
            "{err}"
        );
    }

    #[test]
    fn batch_errors_report_the_outer_operation_index() {
        let spec = two_legend_spec(&[1], &[2]);
        for (bad, prefix) in [("copy", 1), ("replace", 3), ("unknown", 2)] {
            let mut ops: Vec<Value> = (0..prefix)
                .map(|i| json!({"op": "replace", "path": "/guides/0/Legend/entries/0/label", "value": format!("N{i}")}))
                .collect();
            ops.push(json!({"op": bad, "path": "/guides/0/Legend/entries/0"}));
            let err = json_patch_candidate(&spec, &Value::Array(ops.clone()))
                .unwrap_err()
                .to_string();
            assert!(err.contains(&format!("index {prefix}")), "{bad}: {err}");
            let mut doc = serde_json::to_value(&spec).unwrap();
            let before = doc.clone();
            let err = apply_json_patch(&mut doc, &Value::Array(ops))
                .unwrap_err()
                .to_string();
            assert!(err.contains(&format!("index {prefix}")), "{bad}: {err}");
            assert_eq!(doc, before);
        }
    }
}
