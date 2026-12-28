use super::*;

const BOUNDARY_EPS: f64 = 1e-11;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn checked_lcm(a: usize, b: usize) -> Option<usize> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    let g = gcd(a, b);
    (a / g).checked_mul(b)
}

pub(super) fn validate_ratios(
    ratios: &[f64],
    expected_len: usize,
    label: &str,
) -> Result<(), CoreError> {
    if ratios.len() != expected_len {
        return Err(CoreError::InvalidSpec(format!(
            "{label} length ({}) does not match child count ({expected_len})",
            ratios.len()
        )));
    }
    let mut sum = 0.0_f64;
    for (idx, &r) in ratios.iter().enumerate() {
        if !r.is_finite() || r <= 0.0 {
            return Err(CoreError::InvalidSpec(format!(
                "{label}[{idx}] must be finite and > 0, got {r}"
            )));
        }
        sum += r;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{label} sum must be finite and > 0"
        )));
    }
    for (idx, &r) in ratios.iter().enumerate() {
        let frac = r / sum;
        if !frac.is_finite() || frac <= BOUNDARY_EPS {
            return Err(CoreError::InvalidSpec(format!(
                "{label}[{idx}] normalized share ({frac:.3e}) is too small and collapses partition boundaries (must exceed {BOUNDARY_EPS:.0e})"
            )));
        }
    }
    Ok(())
}

fn is_uniform(weights: &[f64]) -> bool {
    if weights.len() <= 1 {
        return true;
    }
    let first = weights[0];
    let tol = (first.abs() * 1e-9).max(BOUNDARY_EPS);
    weights.iter().all(|&w| (w - first).abs() <= tol)
}

pub(super) fn normalized_boundaries(weights: &[f64]) -> Result<Vec<f64>, CoreError> {
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(CoreError::InvalidSpec(
            "partition weights must sum to a finite positive number".to_string(),
        ));
    }
    let mut bounds = Vec::with_capacity(weights.len() + 1);
    bounds.push(0.0);
    let mut acc = 0.0;
    for (i, &w) in weights.iter().enumerate() {
        let frac = w / total;
        if !frac.is_finite() || frac <= BOUNDARY_EPS {
            return Err(CoreError::InvalidSpec(format!(
                "partition weight fraction ({frac:.3e}) collapses under floating-point tolerance ({BOUNDARY_EPS:.0e})"
            )));
        }
        acc += w;
        if i + 1 == weights.len() {
            bounds.push(1.0);
        } else {
            bounds.push((acc / total).clamp(0.0, 1.0));
        }
    }
    for pair in bounds.windows(2) {
        if pair[1] - pair[0] <= BOUNDARY_EPS {
            return Err(CoreError::InvalidSpec(
                "extreme ratio range collapses adjacent partition boundaries".to_string(),
            ));
        }
    }
    Ok(bounds)
}

type UnifiedAxisResult = (usize, Vec<f64>, Vec<Vec<(usize, usize)>>);

/// Unify multiple children's cross-axis partitions into a single shared grid axis.
///
/// Returns `(total_cells, normalized_cell_fracs, per_child_maps)` where `per_child_maps[i][k]`
/// gives `(start, end_excl)` in `0..total_cells` for child `i`'s `k`-th cell.
/// Every child's cells are guaranteed strictly ordered, contiguous, and non-overlapping.
fn unify_cross_axis(
    child_weights: &[&[f64]],
    axis_name: &str,
) -> Result<UnifiedAxisResult, CoreError> {
    let all_uniform = child_weights.iter().all(|w| is_uniform(w));
    if all_uniform {
        let mut total: usize = 1;
        for w in child_weights {
            let n = w.len();
            total = checked_lcm(total, n).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "composed {axis_name} count overflows usize during LCM unification"
                ))
            })?;
            if total > MAX_COMPOSED_GRID_DIM {
                return Err(CoreError::InvalidSpec(format!(
                    "composed {axis_name} count ({total}) exceeds maximum supported grid dimension ({MAX_COMPOSED_GRID_DIM})"
                )));
            }
        }
        let frac = 1.0 / (total as f64);
        let fracs = vec![frac; total];
        let mut maps = Vec::with_capacity(child_weights.len());
        for w in child_weights {
            let n = w.len();
            let step = total / n;
            let mut m = Vec::with_capacity(n);
            for k in 0..n {
                m.push((k * step, (k + 1) * step));
            }
            maps.push(m);
        }
        return Ok((total, fracs, maps));
    }

    // Non-uniform weights: compute exact normalized cumulative boundaries for every child.
    let mut child_bounds = Vec::with_capacity(child_weights.len());
    for w in child_weights {
        child_bounds.push(normalized_boundaries(w)?);
    }

    let mut all_b: Vec<f64> = child_bounds.iter().flatten().copied().collect();
    all_b.sort_by(|a, b| a.total_cmp(b));

    let mut unique_b: Vec<f64> = Vec::with_capacity(all_b.len());
    for b in all_b {
        if let Some(&last) = unique_b.last() {
            if (b - last).abs() > BOUNDARY_EPS {
                unique_b.push(b);
            }
        } else {
            unique_b.push(0.0);
        }
    }
    if unique_b.len() < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "composed {axis_name} partition collapsed to a single boundary"
        )));
    }
    unique_b[0] = 0.0;
    if let Some(last) = unique_b.last_mut() {
        *last = 1.0;
    }

    let total = unique_b.len() - 1;
    if total > MAX_COMPOSED_GRID_DIM {
        return Err(CoreError::InvalidSpec(format!(
            "composed {axis_name} count ({total}) exceeds maximum supported grid dimension ({MAX_COMPOSED_GRID_DIM})"
        )));
    }

    let mut fracs = Vec::with_capacity(total);
    for j in 0..total {
        let span = unique_b[j + 1] - unique_b[j];
        if !span.is_finite() || span <= BOUNDARY_EPS {
            return Err(CoreError::InvalidSpec(format!(
                "composed {axis_name} ratio partition collapsed under floating-point precision"
            )));
        }
        fracs.push(span);
    }
    let sum_f: f64 = fracs.iter().sum();
    for f in &mut fracs {
        *f /= sum_f;
    }

    let find_boundary_idx = |val: f64| -> usize {
        let mut best_idx = 0usize;
        let mut best_dist = f64::INFINITY;
        for (idx, &ub) in unique_b.iter().enumerate() {
            let d = (ub - val).abs();
            if d < best_dist {
                best_dist = d;
                best_idx = idx;
            }
        }
        best_idx
    };

    let mut maps = Vec::with_capacity(child_bounds.len());
    for cb in &child_bounds {
        let n = cb.len() - 1;
        let mut m = Vec::with_capacity(n);
        let mut expected_start = 0usize;
        for k in 0..n {
            let s = find_boundary_idx(cb[k]);
            let e = find_boundary_idx(cb[k + 1]);
            if s != expected_start || e <= s || e > total {
                return Err(CoreError::InvalidSpec(format!(
                    "composed {axis_name} ratio partition collapsed under floating-point precision (extreme ratio range)"
                )));
            }
            m.push((s, e));
            expected_start = e;
        }
        if expected_start != total {
            return Err(CoreError::InvalidSpec(format!(
                "composed {axis_name} ratio partition failed to cover unified grid"
            )));
        }
        maps.push(m);
    }

    Ok((total, fracs, maps))
}

fn leaf_natural_extent(ratios: &[f64], count: usize, has_explicit_size: bool) -> f64 {
    let sum: f64 = ratios.iter().sum();
    let count_f = count as f64;
    if has_explicit_size {
        if sum < count_f && sum > 0.0 {
            sum
        } else {
            count_f
        }
    } else if sum > 0.0 && sum <= count_f * 2.0 {
        sum
    } else {
        count_f
    }
}

fn scale_weights(weights: &[f64], target_sum: f64) -> Vec<f64> {
    let cur: f64 = weights.iter().sum();
    if cur <= 0.0 {
        let each = target_sum / (weights.len().max(1) as f64);
        return vec![each; weights.len()];
    }
    let scale = target_sum / cur;
    weights.iter().map(|&w| w * scale).collect()
}

pub(super) fn resolve_tree<'a>(
    node: &'a ComposeNode,
    leaf_specs: &mut Vec<&'a FigureSpec>,
) -> Result<ResolvedNode<'a>, CoreError> {
    match node {
        ComposeNode::Empty => Ok(ResolvedNode {
            nrows: 1,
            ncols: 1,
            row_weights: vec![1.0],
            col_weights: vec![1.0],
            nat_w: 1.0,
            nat_h: 1.0,
            kind: ResolvedKind::Empty,
        }),
        ComposeNode::Figure(spec) => {
            spec.validate()?;
            if spec.grid.nrows > MAX_COMPOSED_GRID_DIM || spec.grid.ncols > MAX_COMPOSED_GRID_DIM {
                return Err(CoreError::InvalidSpec(format!(
                    "figure grid {}x{} exceeds maximum supported composed grid dimension ({MAX_COMPOSED_GRID_DIM})",
                    spec.grid.nrows, spec.grid.ncols
                )));
            }
            validate_ratios(&spec.grid.width_ratios, spec.grid.ncols, "width_ratios")?;
            validate_ratios(&spec.grid.height_ratios, spec.grid.nrows, "height_ratios")?;
            leaf_specs.push(spec.as_ref());
            let has_size = spec.size_in.is_some();
            let nat_w = leaf_natural_extent(&spec.grid.width_ratios, spec.grid.ncols, has_size);
            let nat_h = leaf_natural_extent(&spec.grid.height_ratios, spec.grid.nrows, has_size);
            let col_weights = scale_weights(&spec.grid.width_ratios, nat_w);
            let row_weights = scale_weights(&spec.grid.height_ratios, nat_h);
            Ok(ResolvedNode {
                nrows: spec.grid.nrows,
                ncols: spec.grid.ncols,
                row_weights,
                col_weights,
                nat_w,
                nat_h,
                kind: ResolvedKind::Figure(spec.as_ref()),
            })
        }
        ComposeNode::HStack { children, ratios } => {
            if children.is_empty() {
                return Err(CoreError::InvalidSpec(
                    "cannot compose an empty HStack".to_string(),
                ));
            }
            if let Some(r) = ratios {
                validate_ratios(r, children.len(), "HStack ratios")?;
            }
            let mut resolved_children = Vec::with_capacity(children.len());
            for child in children {
                resolved_children.push(resolve_tree(child, leaf_specs)?);
            }

            let total_w: f64 = resolved_children.iter().map(|c| c.nat_w).sum();
            let target_ws: Vec<f64> = if let Some(r) = ratios {
                let r_sum: f64 = r.iter().sum();
                r.iter().map(|&rv| total_w * (rv / r_sum)).collect()
            } else {
                resolved_children.iter().map(|c| c.nat_w).collect()
            };

            let mut total_cols: usize = 0;
            let mut child_col_offsets = Vec::with_capacity(resolved_children.len());
            let mut col_weights = Vec::new();
            for (child, target_w) in resolved_children.iter().zip(target_ws.iter()) {
                child_col_offsets.push(total_cols);
                total_cols = total_cols.checked_add(child.ncols).ok_or_else(|| {
                    CoreError::InvalidSpec("composed column count overflows usize".to_string())
                })?;
                if total_cols > MAX_COMPOSED_GRID_DIM {
                    return Err(CoreError::InvalidSpec(format!(
                        "composed column count ({total_cols}) exceeds maximum supported grid dimension ({MAX_COMPOSED_GRID_DIM})"
                    )));
                }
                col_weights.extend(scale_weights(&child.col_weights, *target_w));
            }
            // Validate combined column partition doesn't collapse under nested extreme ratios.
            normalized_boundaries(&col_weights)?;

            let row_slices: Vec<&[f64]> = resolved_children
                .iter()
                .map(|c| c.row_weights.as_slice())
                .collect();
            let (total_rows, row_fracs, child_row_maps) = unify_cross_axis(&row_slices, "row")?;
            let nat_h = resolved_children
                .iter()
                .map(|c| c.nat_h)
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let row_weights: Vec<f64> = row_fracs.iter().map(|&f| f * nat_h).collect();

            Ok(ResolvedNode {
                nrows: total_rows,
                ncols: total_cols,
                row_weights,
                col_weights,
                nat_w: total_w,
                nat_h,
                kind: ResolvedKind::HStack {
                    children: resolved_children,
                    child_row_maps,
                    child_col_offsets,
                },
            })
        }
        ComposeNode::VStack { children, ratios } => {
            if children.is_empty() {
                return Err(CoreError::InvalidSpec(
                    "cannot compose an empty VStack".to_string(),
                ));
            }
            if let Some(r) = ratios {
                validate_ratios(r, children.len(), "VStack ratios")?;
            }
            let mut resolved_children = Vec::with_capacity(children.len());
            for child in children {
                resolved_children.push(resolve_tree(child, leaf_specs)?);
            }

            let total_h: f64 = resolved_children.iter().map(|c| c.nat_h).sum();
            let target_hs: Vec<f64> = if let Some(r) = ratios {
                let r_sum: f64 = r.iter().sum();
                r.iter().map(|&rv| total_h * (rv / r_sum)).collect()
            } else {
                resolved_children.iter().map(|c| c.nat_h).collect()
            };

            let mut total_rows: usize = 0;
            let mut child_row_offsets = Vec::with_capacity(resolved_children.len());
            let mut row_weights = Vec::new();
            for (child, target_h) in resolved_children.iter().zip(target_hs.iter()) {
                child_row_offsets.push(total_rows);
                total_rows = total_rows.checked_add(child.nrows).ok_or_else(|| {
                    CoreError::InvalidSpec("composed row count overflows usize".to_string())
                })?;
                if total_rows > MAX_COMPOSED_GRID_DIM {
                    return Err(CoreError::InvalidSpec(format!(
                        "composed row count ({total_rows}) exceeds maximum supported grid dimension ({MAX_COMPOSED_GRID_DIM})"
                    )));
                }
                row_weights.extend(scale_weights(&child.row_weights, *target_h));
            }
            // Validate combined row partition doesn't collapse under nested extreme ratios.
            normalized_boundaries(&row_weights)?;

            let col_slices: Vec<&[f64]> = resolved_children
                .iter()
                .map(|c| c.col_weights.as_slice())
                .collect();
            let (total_cols, col_fracs, child_col_maps) = unify_cross_axis(&col_slices, "column")?;
            let nat_w = resolved_children
                .iter()
                .map(|c| c.nat_w)
                .fold(0.0_f64, f64::max)
                .max(1.0);
            let col_weights: Vec<f64> = col_fracs.iter().map(|&f| f * nat_w).collect();

            Ok(ResolvedNode {
                nrows: total_rows,
                ncols: total_cols,
                row_weights,
                col_weights,
                nat_w,
                nat_h: total_h,
                kind: ResolvedKind::VStack {
                    children: resolved_children,
                    child_row_offsets,
                    child_col_maps,
                },
            })
        }
    }
}
