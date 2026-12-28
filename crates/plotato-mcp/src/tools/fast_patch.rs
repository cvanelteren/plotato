//! Fast-path direct RFC 6902 patching for common scalar/config `FigureSpec` mutations.
//!
//! Avoids serializing an entire `FigureSpec` (including large numeric series arrays) to a
//! `serde_json::Value` tree and deserializing it back when every operation in a patch targets
//! always-serialized scalar or axes-config fields. Any unrecognized path, non-replace/add op,
//! or invalid value returns `None` so callers fall back to `plotato_core::apply_json_patch_spec`
//! for 100% identical RFC 6902 behavior and diagnostics.

use plotato_core::FigureSpec;
use serde_json::Value;

fn parse_opt_string(v: &Value) -> Option<Option<String>> {
    match v {
        Value::Null => Some(None),
        Value::String(s) => Some(Some(s.clone())),
        _ => None,
    }
}

fn parse_opt_pair_f64(v: &Value) -> Option<Option<(f64, f64)>> {
    match v {
        Value::Null => Some(None),
        Value::Array(arr) if arr.len() == 2 => {
            let a = arr[0].as_f64()?;
            let b = arr[1].as_f64()?;
            if a.is_finite() && b.is_finite() {
                Some(Some((a, b)))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_opt_f64(v: &Value) -> Option<Option<f64>> {
    match v {
        Value::Null => Some(None),
        _ => {
            let n = v.as_f64()?;
            n.is_finite().then_some(Some(n))
        }
    }
}

fn parse_opt_bool(v: &Value) -> Option<Option<bool>> {
    match v {
        Value::Null => Some(None),
        Value::Bool(b) => Some(Some(*b)),
        _ => None,
    }
}

fn apply_single_op_fast(spec: &mut FigureSpec, op_val: &Value) -> Option<()> {
    let obj = op_val.as_object()?;
    let op = obj.get("op")?.as_str()?;
    // All target fields below are always serialized on FigureSpec/AxesConfig/GridSpec
    // (no `skip_serializing_if`), so RFC 6902 `replace` and `add` are identical.
    if op != "replace" && op != "add" {
        return None;
    }
    let path = obj.get("path")?.as_str()?;
    let value = obj.get("value")?;

    match path {
        "/dpi" => {
            let dpi = value.as_f64()?;
            if !dpi.is_finite() || dpi <= 0.0 {
                return None;
            }
            spec.dpi = dpi;
            Some(())
        }
        "/suptitle" => {
            spec.suptitle = parse_opt_string(value)?;
            Some(())
        }
        "/size_in" => {
            let sz = parse_opt_pair_f64(value)?;
            if let Some((w, h)) = sz
                && (w <= 0.0 || h <= 0.0)
            {
                return None;
            }
            spec.size_in = sz;
            Some(())
        }
        "/grid/wspace_pt" => {
            spec.grid.wspace_pt = parse_opt_f64(value)?;
            Some(())
        }
        "/grid/hspace_pt" => {
            spec.grid.hspace_pt = parse_opt_f64(value)?;
            Some(())
        }
        _ => {
            let rest = path.strip_prefix("/axes/")?;
            let (idx_str, tail) = rest.split_once("/config/")?;
            let ax_idx: usize = idx_str.parse().ok()?;
            let ax = spec.axes.get_mut(ax_idx)?;
            match tail {
                "title" => {
                    ax.config.title = parse_opt_string(value)?;
                    Some(())
                }
                "xlabel" => {
                    ax.config.xlabel = parse_opt_string(value)?;
                    Some(())
                }
                "ylabel" => {
                    ax.config.ylabel = parse_opt_string(value)?;
                    Some(())
                }
                "xlim" => {
                    ax.config.xlim = parse_opt_pair_f64(value)?;
                    Some(())
                }
                "ylim" => {
                    ax.config.ylim = parse_opt_pair_f64(value)?;
                    Some(())
                }
                "grid_x" => {
                    ax.config.grid_x = parse_opt_bool(value)?;
                    Some(())
                }
                "grid_y" => {
                    ax.config.grid_y = parse_opt_bool(value)?;
                    Some(())
                }
                "invert_x" => {
                    ax.config.invert_x = value.as_bool()?;
                    Some(())
                }
                "invert_y" => {
                    ax.config.invert_y = value.as_bool()?;
                    Some(())
                }
                _ => None,
            }
        }
    }
}

/// Attempt to apply `ops` directly to a cloned candidate of `spec` without JSON round-tripping.
///
/// Returns `Some(patched_and_validated_spec)` if every operation succeeded via the fast path
/// and passed `FigureSpec::validate()`, or `None` to fall back to `apply_json_patch_spec`.
pub(super) fn try_apply_patch_ops_fast(spec: &FigureSpec, ops: &[Value]) -> Option<FigureSpec> {
    if ops.is_empty() {
        return None;
    }
    // Pre-check that all ops look eligible before cloning `spec`.
    for op_val in ops {
        let obj = op_val.as_object()?;
        let op = obj.get("op")?.as_str()?;
        if op != "replace" && op != "add" {
            return None;
        }
        let path = obj.get("path")?.as_str()?;
        let ok = matches!(
            path,
            "/dpi" | "/suptitle" | "/size_in" | "/grid/wspace_pt" | "/grid/hspace_pt"
        ) || path
            .strip_prefix("/axes/")
            .and_then(|rest| rest.split_once("/config/"))
            .is_some_and(|(_, tail)| {
                matches!(
                    tail,
                    "title"
                        | "xlabel"
                        | "ylabel"
                        | "xlim"
                        | "ylim"
                        | "grid_x"
                        | "grid_y"
                        | "invert_x"
                        | "invert_y"
                )
            });
        if !ok {
            return None;
        }
    }

    let mut candidate = spec.clone();
    for op_val in ops {
        apply_single_op_fast(&mut candidate, op_val)?;
    }
    candidate.validate().ok()?;
    Some(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::apply_json_patch_spec;
    use serde_json::json;

    #[test]
    fn fast_patch_matches_canonical_rfc6902_patch_exactly() {
        let mut base = FigureSpec::subplots(1, 2);
        base.suptitle = Some("Old".to_string());
        base.dpi = 100.0;
        let patch = json!([
            {"op": "replace", "path": "/suptitle", "value": "New Title ($t$)"},
            {"op": "replace", "path": "/dpi", "value": 180.0},
            {"op": "replace", "path": "/size_in", "value": [7.5, 4.0]},
            {"op": "replace", "path": "/grid/wspace_pt", "value": 18.0},
            {"op": "replace", "path": "/axes/0/config/title", "value": "Panel A"},
            {"op": "replace", "path": "/axes/0/config/xlabel", "value": "Time ($t$, s)"},
            {"op": "replace", "path": "/axes/0/config/xlim", "value": [0.0, 10.0]},
            {"op": "replace", "path": "/axes/1/config/grid_x", "value": true},
            {"op": "replace", "path": "/axes/1/config/invert_y", "value": true}
        ]);

        let ops = patch.as_array().expect("array");
        let fast = try_apply_patch_ops_fast(&base, ops).expect("fast path should handle patch");

        let mut canonical = base.clone();
        apply_json_patch_spec(&mut canonical, &patch).expect("canonical patch");

        assert_eq!(fast, canonical);
    }

    #[test]
    fn fast_patch_falls_back_cleanly_on_invalid_or_complex_ops() {
        let base = FigureSpec::subplots(1, 1);

        // Invalid dpi falls back so canonical error message is emitted.
        let bad_dpi = json!([{"op": "replace", "path": "/dpi", "value": -5.0}]);
        assert!(try_apply_patch_ops_fast(&base, bad_dpi.as_array().expect("arr")).is_none());

        // Unsupported path falls back cleanly.
        let guides_op = json!([{"op": "add", "path": "/guides/-", "value": {}}]);
        assert!(try_apply_patch_ops_fast(&base, guides_op.as_array().expect("arr")).is_none());

        // Non-replace/add op falls back cleanly.
        let remove_op = json!([{"op": "remove", "path": "/suptitle"}]);
        assert!(try_apply_patch_ops_fast(&base, remove_op.as_array().expect("arr")).is_none());
    }
}
