//! Non-destructive patchwork figure composition engine (`ComposeNode`, `ComposeOptions`,
//! `compose_specs`, `compose_h`, `compose_v`, `compose_grid`).
//!
//! Composes arbitrary nested horizontal (`HStack`) and vertical (`VStack`) trees of
//! [`FigureSpec`] leaves and [`ComposeNode::Empty`] spacers into a single unified,
//! validated [`FigureSpec`] with exact grid LCM/boundary unification, exhaustive ID
//! remapping, colormap collision renaming (including against sibling built-in references),
//! annotation remapping, per-child shared-limit preservation, contrast-safe mixed-theme
//! adaptation, and optional legend collection/deduplication.

use std::collections::{HashMap, HashSet};
use std::ops::{BitOr, Div};

use plotato_style::Theme;

use crate::CoreError;
use crate::scale::ScaleKind;
use crate::spec::{
    AbcConfig, AxesProjection, AxesSpec, FIGURE_SPEC_SCHEMA_VERSION, FigureSpec, GridCell,
    GridSpec, GuideAlign, GuideSpec, GuideTarget, LegendEntry, LegendLocation, SeriesSpec,
    ShareMode, Side, TextMode,
};
use crate::ternary::is_dark_theme;

/// Upper bound on unified grid rows or columns produced by composition.
pub const MAX_COMPOSED_GRID_DIM: usize = 256;

const BOUNDARY_EPS: f64 = 1e-11;

/// Recursive composition tree combining [`FigureSpec`] leaves and empty spacers.
#[derive(Debug, Clone, PartialEq)]
pub enum ComposeNode {
    /// A leaf figure (cloned non-destructively during composition).
    Figure(Box<FigureSpec>),
    /// An empty spacer cell occupying a slot with no axes.
    Empty,
    /// Horizontal stack of child nodes placed left-to-right.
    HStack {
        children: Vec<ComposeNode>,
        ratios: Option<Vec<f64>>,
    },
    /// Vertical stack of child nodes placed top-to-bottom.
    VStack {
        children: Vec<ComposeNode>,
        ratios: Option<Vec<f64>>,
    },
}

impl ComposeNode {
    /// Wrap a [`FigureSpec`] as a leaf node.
    pub fn figure(spec: FigureSpec) -> Self {
        Self::Figure(Box::new(spec))
    }

    /// Create an empty spacer node.
    pub fn empty() -> Self {
        Self::Empty
    }

    /// Create a horizontal stack of child nodes with automatic proportional widths.
    pub fn hstack(children: Vec<ComposeNode>) -> Self {
        Self::HStack {
            children,
            ratios: None,
        }
    }

    /// Create a horizontal stack with explicit relative width ratios.
    pub fn hstack_with_ratios(children: Vec<ComposeNode>, ratios: Vec<f64>) -> Self {
        Self::HStack {
            children,
            ratios: Some(ratios),
        }
    }

    /// Create a vertical stack of child nodes with automatic proportional heights.
    pub fn vstack(children: Vec<ComposeNode>) -> Self {
        Self::VStack {
            children,
            ratios: None,
        }
    }

    /// Create a vertical stack with explicit relative height ratios.
    pub fn vstack_with_ratios(children: Vec<ComposeNode>, ratios: Vec<f64>) -> Self {
        Self::VStack {
            children,
            ratios: Some(ratios),
        }
    }

    /// Attach relative ratios to an [`HStack`](Self::HStack) or [`VStack`](Self::VStack) node.
    pub fn with_ratios(mut self, new_ratios: Vec<f64>) -> Self {
        match &mut self {
            Self::HStack { ratios, .. } | Self::VStack { ratios, .. } => {
                *ratios = Some(new_ratios);
            }
            Self::Figure(_) | Self::Empty => {}
        }
        self
    }

    /// Compose this tree into a unified [`FigureSpec`] using `opts`.
    pub fn to_spec(&self, opts: &ComposeOptions) -> Result<FigureSpec, CoreError> {
        compose_specs(self, opts)
    }
}

impl From<FigureSpec> for ComposeNode {
    fn from(spec: FigureSpec) -> Self {
        Self::Figure(Box::new(spec))
    }
}

impl From<&FigureSpec> for ComposeNode {
    fn from(spec: &FigureSpec) -> Self {
        Self::Figure(Box::new(spec.clone()))
    }
}

impl BitOr for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> Self::Output {
        match (self, rhs) {
            (
                ComposeNode::HStack {
                    mut children,
                    ratios: None,
                },
                ComposeNode::HStack {
                    children: rhs_children,
                    ratios: None,
                },
            ) => {
                children.extend(rhs_children);
                ComposeNode::HStack {
                    children,
                    ratios: None,
                }
            }
            (
                ComposeNode::HStack {
                    mut children,
                    ratios: None,
                },
                other,
            ) => {
                children.push(other);
                ComposeNode::HStack {
                    children,
                    ratios: None,
                }
            }
            (
                other,
                ComposeNode::HStack {
                    mut children,
                    ratios: None,
                },
            ) => {
                children.insert(0, other);
                ComposeNode::HStack {
                    children,
                    ratios: None,
                }
            }
            (lhs, rhs) => ComposeNode::HStack {
                children: vec![lhs, rhs],
                ratios: None,
            },
        }
    }
}

impl BitOr<&ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> Self::Output {
        self.clone() | rhs.clone()
    }
}

impl BitOr<ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: ComposeNode) -> Self::Output {
        self.clone() | rhs
    }
}

impl BitOr<&ComposeNode> for ComposeNode {
    type Output = ComposeNode;

    fn bitor(self, rhs: &ComposeNode) -> Self::Output {
        self | rhs.clone()
    }
}

impl Div for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> Self::Output {
        match (self, rhs) {
            (
                ComposeNode::VStack {
                    mut children,
                    ratios: None,
                },
                ComposeNode::VStack {
                    children: rhs_children,
                    ratios: None,
                },
            ) => {
                children.extend(rhs_children);
                ComposeNode::VStack {
                    children,
                    ratios: None,
                }
            }
            (
                ComposeNode::VStack {
                    mut children,
                    ratios: None,
                },
                other,
            ) => {
                children.push(other);
                ComposeNode::VStack {
                    children,
                    ratios: None,
                }
            }
            (
                other,
                ComposeNode::VStack {
                    mut children,
                    ratios: None,
                },
            ) => {
                children.insert(0, other);
                ComposeNode::VStack {
                    children,
                    ratios: None,
                }
            }
            (lhs, rhs) => ComposeNode::VStack {
                children: vec![lhs, rhs],
                ratios: None,
            },
        }
    }
}

impl Div<&ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> Self::Output {
        self.clone() / rhs.clone()
    }
}

impl Div<ComposeNode> for &ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: ComposeNode) -> Self::Output {
        self.clone() / rhs
    }
}

impl Div<&ComposeNode> for ComposeNode {
    type Output = ComposeNode;

    fn div(self, rhs: &ComposeNode) -> Self::Output {
        self / rhs.clone()
    }
}

/// Optional figure-level configuration applied when composing a [`ComposeNode`] tree.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ComposeOptions {
    /// Automatic panel lettering configuration (e.g. `"(a)"`, `"A."`).
    pub abc: Option<AbcConfig>,
    /// Figure-level super-title for the composed plate.
    pub suptitle: Option<String>,
    /// When `Some(side)`, collect legends across all child figures (explicit legends and
    /// labeled series on un-legended panels), deduplicate identical swatch entries, remove
    /// collected per-axes legends, and emit one unified figure-level outer legend on `side`.
    pub collect_legends: Option<Side>,
    /// Optional explicit horizontal spacing between subplot columns in points.
    pub wspace_pt: Option<f64>,
    /// Optional explicit vertical spacing between subplot rows in points.
    pub hspace_pt: Option<f64>,
    /// Optional explicit composed figure dimensions `(width_in, height_in)` in inches.
    pub size_in: Option<(f64, f64)>,
    /// Optional theme override for the composed plate (defaults to the first non-empty
    /// child figure's effective theme).
    pub theme: Option<Theme>,
    /// Whether to align axis labels across rows/columns of the composed plate.
    pub align_labels: Option<bool>,
    /// Whether to align row titles across subplots in each row.
    pub align_row_titles: Option<bool>,
    /// X-axis sharing mode for the composed plate (defaults to [`ShareMode::None`]).
    pub share_x: Option<ShareMode>,
    /// Y-axis sharing mode for the composed plate (defaults to [`ShareMode::None`]).
    pub share_y: Option<ShareMode>,
}

impl ComposeOptions {
    /// Construct default composition options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable automatic panel lettering with `style` (e.g. `"(a)"`, `"A"`).
    pub fn with_abc(mut self, style: impl Into<String>) -> Self {
        self.abc = Some(AbcConfig {
            style: style.into(),
            ..AbcConfig::default()
        });
        self
    }

    /// Enable automatic panel lettering with an explicit [`AbcConfig`].
    pub fn with_abc_config(mut self, abc: AbcConfig) -> Self {
        self.abc = Some(abc);
        self
    }

    /// Set the composed figure's super-title.
    pub fn with_suptitle(mut self, suptitle: impl Into<String>) -> Self {
        self.suptitle = Some(suptitle.into());
        self
    }

    /// Collect and deduplicate child legends into a single figure-level legend on `side`.
    pub fn with_collect_legends(mut self, side: Side) -> Self {
        self.collect_legends = Some(side);
        self
    }

    /// Set horizontal spacing between columns in points.
    pub fn with_wspace_pt(mut self, pt: f64) -> Self {
        self.wspace_pt = Some(pt);
        self
    }

    /// Set vertical spacing between rows in points.
    pub fn with_hspace_pt(mut self, pt: f64) -> Self {
        self.hspace_pt = Some(pt);
        self
    }

    /// Set explicit composed figure size `(width_in, height_in)` in inches.
    pub fn with_size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.size_in = Some((width_in, height_in));
        self
    }

    /// Set the base [`Theme`] of the composed plate.
    pub fn with_theme(mut self, theme: Theme) -> Self {
        self.theme = Some(theme);
        self
    }

    /// Set `grid.align_labels` on the composed plate.
    pub fn with_align_labels(mut self, align: bool) -> Self {
        self.align_labels = Some(align);
        self
    }

    /// Set `grid.align_row_titles` on the composed plate.
    pub fn with_align_row_titles(mut self, align: bool) -> Self {
        self.align_row_titles = Some(align);
        self
    }

    /// Set x-axis sharing mode on the composed plate.
    pub fn with_share_x(mut self, mode: ShareMode) -> Self {
        self.share_x = Some(mode);
        self
    }

    /// Set y-axis sharing mode on the composed plate.
    pub fn with_share_y(mut self, mode: ShareMode) -> Self {
        self.share_y = Some(mode);
        self
    }
}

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

fn side_to_outer_legend_loc(side: Side) -> LegendLocation {
    match side {
        Side::Top => LegendLocation::OuterTop,
        Side::Bottom => LegendLocation::OuterBottom,
        Side::Left => LegendLocation::OuterLeft,
        Side::Right => LegendLocation::OuterRight,
    }
}

fn is_outer_legend_loc(loc: LegendLocation) -> bool {
    matches!(
        loc,
        LegendLocation::OuterTop
            | LegendLocation::OuterBottom
            | LegendLocation::OuterLeft
            | LegendLocation::OuterRight
    )
}

fn validate_ratios(ratios: &[f64], expected_len: usize, label: &str) -> Result<(), CoreError> {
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

fn normalized_boundaries(weights: &[f64]) -> Result<Vec<f64>, CoreError> {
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

/// Unify multiple children's cross-axis partitions into a single shared grid axis.
///
/// Returns `(total_cells, normalized_cell_fracs, per_child_maps)` where `per_child_maps[i][k]`
/// gives `(start, end_excl)` in `0..total_cells` for child `i`'s `k`-th cell.
/// Every child's cells are guaranteed strictly ordered, contiguous, and non-overlapping.
#[allow(clippy::type_complexity)]
fn unify_cross_axis(
    child_weights: &[&[f64]],
    axis_name: &str,
) -> Result<(usize, Vec<f64>, Vec<Vec<(usize, usize)>>), CoreError> {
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

struct ResolvedNode<'a> {
    nrows: usize,
    ncols: usize,
    row_weights: Vec<f64>,
    col_weights: Vec<f64>,
    nat_w: f64,
    nat_h: f64,
    kind: ResolvedKind<'a>,
}

enum ResolvedKind<'a> {
    Empty,
    Figure(&'a FigureSpec),
    HStack {
        children: Vec<ResolvedNode<'a>>,
        child_row_maps: Vec<Vec<(usize, usize)>>,
        child_col_offsets: Vec<usize>,
    },
    VStack {
        children: Vec<ResolvedNode<'a>>,
        child_row_offsets: Vec<usize>,
        child_col_maps: Vec<Vec<(usize, usize)>>,
    },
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

fn resolve_tree<'a>(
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

/// Parse trailing `_r`/`_R`/`_s`/`_S` modifiers using the exact parity rules of
/// [`FigureSpec::resolve_colormap`]. Returns `(base, rev, shift)` where `rev || shift`
/// is `true` iff at least one modifier remains active after toggling.
fn parse_cmap_modifiers(name: &str) -> (&str, bool, bool) {
    let mut base = name.trim();
    let mut rev = false;
    let mut shift = false;
    loop {
        if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
            rev = !rev;
            base = b;
        } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
            shift = !shift;
            base = b;
        } else {
            break;
        }
    }
    (base, rev, shift)
}

/// Exact-case lookup first, then case-insensitive fallback, matching
/// [`FigureSpec::resolve_colormap`].
fn lookup_custom_key<'a>(map: &'a HashMap<String, Vec<[u8; 4]>>, key: &str) -> Option<&'a String> {
    if let Some((k, _)) = map.get_key_value(key) {
        return Some(k);
    }
    map.keys().find(|k| k.eq_ignore_ascii_case(key))
}

fn collect_series_cmaps(series: &[SeriesSpec], out: &mut HashSet<String>) {
    for ser in series {
        let name_opt = match ser {
            SeriesSpec::Scatter {
                colormap: Some(cm), ..
            }
            | SeriesSpec::Scatter3D {
                colormap: Some(cm), ..
            }
            | SeriesSpec::StreamPlot {
                colormap: Some(cm), ..
            } => Some(cm.as_str()),
            SeriesSpec::Image { colormap: cm, .. }
            | SeriesSpec::GeoRaster { colormap: cm, .. }
            | SeriesSpec::QuadMesh { colormap: cm, .. }
            | SeriesSpec::Contour { colormap: cm, .. }
            | SeriesSpec::Surface3D { colormap: cm, .. }
            | SeriesSpec::HexBin { colormap: cm, .. }
            | SeriesSpec::TriColor { colormap: cm, .. }
            | SeriesSpec::TriContour { colormap: cm, .. } => Some(cm.as_str()),
            _ => None,
        };
        if let Some(cm) = name_opt {
            let trimmed = cm.trim();
            if !trimmed.is_empty() {
                out.insert(trimmed.to_string());
            }
        }
    }
}

fn collect_axes_cmaps_recursive(ax: &AxesSpec, out: &mut HashSet<String>) {
    collect_series_cmaps(&ax.series, out);
    if let Some(tx) = &ax.twin_x {
        collect_axes_cmaps_recursive(tx, out);
    }
    if let Some(ty) = &ax.twin_y {
        collect_axes_cmaps_recursive(ty, out);
    }
    for twin in &ax.extra_twins {
        collect_axes_cmaps_recursive(twin, out);
    }
    for panel in &ax.panels {
        collect_axes_cmaps_recursive(&panel.axes, out);
    }
    for inset in &ax.insets {
        collect_axes_cmaps_recursive(&inset.axes, out);
    }
}

fn has_cmap_modifier_suffix(name: &str) -> bool {
    let trimmed = name.trim();
    parse_cmap_modifiers(trimmed).0.len() < trimmed.len()
}

/// Per-child resolved colormap binding summary matching [`FigureSpec::resolve_colormap`]
/// precedence: exact-case custom key first, then case-insensitive custom key, then
/// stripped `_r`/`_s` base custom key (ONLY when `rev || shift` remains active after toggling),
/// otherwise built-in colormap.
struct ChildCmapUsage {
    /// For each custom key (in exact child registry casing), the sorted list of suffixes
    /// (`""`, `"_r"`, `"_s"`, `"_r_s"`, ...) used to reference it in this child.
    suffixes_by_key: HashMap<String, Vec<String>>,
}

fn analyze_child_cmap_usage(child: &FigureSpec) -> (ChildCmapUsage, HashSet<String>) {
    let mut raw_refs = HashSet::new();
    for ax in &child.axes {
        collect_axes_cmaps_recursive(ax, &mut raw_refs);
    }
    for guide in &child.guides {
        if let GuideSpec::Colorbar { colormap, .. } = guide {
            let trimmed = colormap.trim();
            if !trimmed.is_empty() {
                raw_refs.insert(trimmed.to_string());
            }
        }
    }

    let mut suffixes_by_key: HashMap<String, Vec<String>> = HashMap::new();
    for k in child.custom_colormaps.keys() {
        suffixes_by_key.insert(k.clone(), Vec::new());
    }

    let mut builtin_reserved = HashSet::new();

    for raw in raw_refs {
        let trimmed = raw.trim();
        let exact_lower = trimmed.to_ascii_lowercase();
        // 1. Exact-case match first, then CI match in child's custom_colormaps (no suffix stripping).
        if let Some(exact_key) = lookup_custom_key(&child.custom_colormaps, trimmed) {
            let entry = suffixes_by_key.entry(exact_key.clone()).or_default();
            if !entry.iter().any(|s| s.is_empty()) {
                entry.push(String::new());
            }
            continue;
        }
        // 2. Strip trailing `_r`/`_R`/`_s`/`_S` modifiers using exact toggle parity:
        //    `spec.rs` ONLY resolves against custom base when `rev || shift` remains true.
        let (base, rev, shift) = parse_cmap_modifiers(trimmed);
        let suffix = &trimmed[base.len()..];
        let base_lower = base.to_ascii_lowercase();
        if (rev || shift)
            && let Some(base_key) = lookup_custom_key(&child.custom_colormaps, base)
        {
            let suf_lower = suffix.to_ascii_lowercase();
            let entry = suffixes_by_key.entry(base_key.clone()).or_default();
            if !entry.iter().any(|s| s == &suf_lower) {
                entry.push(suf_lower);
            }
            continue;
        }
        // 3. Built-in reference: reserve exact name globally, and also reserve `base_lower`
        //    when an active modifier (`rev || shift`) could otherwise match a custom base.
        builtin_reserved.insert(exact_lower);
        if (rev || shift) && !base_lower.is_empty() {
            builtin_reserved.insert(base_lower);
        }
    }

    for list in suffixes_by_key.values_mut() {
        list.sort();
    }

    (ChildCmapUsage { suffixes_by_key }, builtin_reserved)
}

fn collect_builtin_reserved_keys(leaves: &[&FigureSpec]) -> HashSet<String> {
    let mut reserved = HashSet::new();
    for leaf in leaves {
        let (_, child_builtins) = analyze_child_cmap_usage(leaf);
        reserved.extend(child_builtins);
    }
    reserved
}

/// Rewrite a single colormap reference in a child figure using `child_custom` and
/// `key_map` (exact child key -> plate key) while strictly preserving
/// [`FigureSpec::resolve_colormap`] exact-case precedence and modifier toggle parity.
fn rewrite_colormap_name(
    name: &mut String,
    child_custom: &HashMap<String, Vec<[u8; 4]>>,
    key_map: &HashMap<String, String>,
) {
    if child_custom.is_empty() || key_map.is_empty() {
        return;
    }
    let trimmed = name.trim();
    if let Some(child_key) = lookup_custom_key(child_custom, trimmed) {
        if let Some(plate_key) = key_map.get(child_key)
            && plate_key != trimmed
        {
            *name = plate_key.clone();
        }
        return;
    }
    let (base, rev, shift) = parse_cmap_modifiers(trimmed);
    if (rev || shift)
        && let Some(child_key) = lookup_custom_key(child_custom, base)
    {
        let suffix = &trimmed[base.len()..];
        if let Some(plate_key) = key_map.get(child_key) {
            let rewritten = format!("{plate_key}{suffix}");
            if rewritten != trimmed {
                *name = rewritten;
            }
        }
    }
}

fn rewrite_series_colormaps(
    series: &mut [SeriesSpec],
    child_custom: &HashMap<String, Vec<[u8; 4]>>,
    key_map: &HashMap<String, String>,
) {
    if child_custom.is_empty() || key_map.is_empty() {
        return;
    }
    for ser in series {
        match ser {
            SeriesSpec::Scatter {
                colormap: Some(cm), ..
            }
            | SeriesSpec::Scatter3D {
                colormap: Some(cm), ..
            }
            | SeriesSpec::StreamPlot {
                colormap: Some(cm), ..
            } => rewrite_colormap_name(cm, child_custom, key_map),
            SeriesSpec::Image { colormap: cm, .. }
            | SeriesSpec::GeoRaster { colormap: cm, .. }
            | SeriesSpec::QuadMesh { colormap: cm, .. }
            | SeriesSpec::Contour { colormap: cm, .. }
            | SeriesSpec::Surface3D { colormap: cm, .. }
            | SeriesSpec::HexBin { colormap: cm, .. }
            | SeriesSpec::TriColor { colormap: cm, .. }
            | SeriesSpec::TriContour { colormap: cm, .. } => {
                rewrite_colormap_name(cm, child_custom, key_map)
            }
            _ => {}
        }
    }
}

fn rewrite_axes_colormaps_recursive(
    ax: &mut AxesSpec,
    child_custom: &HashMap<String, Vec<[u8; 4]>>,
    key_map: &HashMap<String, String>,
) {
    if child_custom.is_empty() || key_map.is_empty() {
        return;
    }
    rewrite_series_colormaps(&mut ax.series, child_custom, key_map);
    if let Some(tx) = &mut ax.twin_x {
        rewrite_axes_colormaps_recursive(tx, child_custom, key_map);
    }
    if let Some(ty) = &mut ax.twin_y {
        rewrite_axes_colormaps_recursive(ty, child_custom, key_map);
    }
    for twin in &mut ax.extra_twins {
        rewrite_axes_colormaps_recursive(twin, child_custom, key_map);
    }
    for panel in &mut ax.panels {
        rewrite_axes_colormaps_recursive(&mut panel.axes, child_custom, key_map);
    }
    for inset in &mut ax.insets {
        rewrite_axes_colormaps_recursive(&mut inset.axes, child_custom, key_map);
    }
}

fn remap_axes_recursive(
    ax: &mut AxesSpec,
    new_cell: GridCell,
    next_id: &mut usize,
    id_map: &mut HashMap<usize, usize>,
) {
    let old_id = ax.id;
    let new_id = *next_id;
    *next_id += 1;
    ax.id = new_id;
    ax.cell = new_cell;
    id_map.insert(old_id, new_id);

    if let Some(tx) = &mut ax.twin_x {
        remap_axes_recursive(tx, new_cell, next_id, id_map);
    }
    if let Some(ty) = &mut ax.twin_y {
        remap_axes_recursive(ty, new_cell, next_id, id_map);
    }
    for twin in &mut ax.extra_twins {
        remap_axes_recursive(twin, new_cell, next_id, id_map);
    }
    for panel in &mut ax.panels {
        remap_axes_recursive(&mut panel.axes, new_cell, next_id, id_map);
    }
    for inset in &mut ax.insets {
        remap_axes_recursive(&mut inset.axes, new_cell, next_id, id_map);
    }
}

/// Preserve per-child visual theme differences while guaranteeing legible text contrast
/// against the composed plate's `base_theme.figure_facecolor`.
fn apply_child_theme_diff(ax: &mut AxesSpec, child_theme: &Theme, base_theme: &Theme) {
    if child_theme == base_theme {
        return;
    }
    let same_polarity = is_dark_theme(child_theme) == is_dark_theme(base_theme);

    // Interior plot-box appearance (drawn inside the axes rectangle)
    if child_theme.axes_facecolor != base_theme.axes_facecolor && ax.config.facecolor.is_none() {
        ax.config.facecolor = Some(child_theme.axes_facecolor);
    }
    if child_theme.axes_spines != base_theme.axes_spines && ax.config.spines.is_none() {
        ax.config.spines = Some(child_theme.axes_spines);
    }
    if child_theme.axes_grid != base_theme.axes_grid {
        if ax.config.grid_x.is_none() {
            ax.config.grid_x = Some(child_theme.axes_grid);
        }
        if ax.config.grid_y.is_none() {
            ax.config.grid_y = Some(child_theme.axes_grid);
        }
    }
    if child_theme.grid_color != base_theme.grid_color && ax.config.grid_color.is_none() {
        ax.config.grid_color = Some(child_theme.grid_color);
    }
    if (child_theme.grid_alpha - base_theme.grid_alpha).abs() > 1e-6
        && ax.config.grid_alpha.is_none()
    {
        ax.config.grid_alpha = Some(child_theme.grid_alpha as f64);
    }

    // Outer chrome (title, axis labels, tick labels, spines) sits on top of
    // `base_theme.figure_facecolor`: only carry child outer text/spine colors when
    // the child shares light/dark polarity with the plate canvas, preventing near-white
    // titles on white canvases or near-black text on dark canvases.
    if same_polarity {
        if child_theme.axes_edgecolor != base_theme.axes_edgecolor {
            if ax.config.spine_color_bottom.is_none() {
                ax.config.spine_color_bottom = Some(child_theme.axes_edgecolor);
            }
            if ax.config.spine_color_top.is_none() {
                ax.config.spine_color_top = Some(child_theme.axes_edgecolor);
            }
            if ax.config.spine_color_left.is_none() {
                ax.config.spine_color_left = Some(child_theme.axes_edgecolor);
            }
            if ax.config.spine_color_right.is_none() {
                ax.config.spine_color_right = Some(child_theme.axes_edgecolor);
            }
        }
        if child_theme.title_color != base_theme.title_color && ax.config.title_color.is_none() {
            ax.config.title_color = Some(child_theme.title_color);
        }
        if child_theme.label_color != base_theme.label_color {
            if ax.config.xlabel_color.is_none() {
                ax.config.xlabel_color = Some(child_theme.label_color);
            }
            if ax.config.ylabel_color.is_none() {
                ax.config.ylabel_color = Some(child_theme.label_color);
            }
        }
        if child_theme.tick_color != base_theme.tick_color {
            if ax.config.tick_color_x.is_none() {
                ax.config.tick_color_x = Some(child_theme.tick_color);
            }
            if ax.config.tick_color_y.is_none() {
                ax.config.tick_color_y = Some(child_theme.tick_color);
            }
            if ax.config.tick_label_color_x.is_none() {
                ax.config.tick_label_color_x = Some(child_theme.tick_color);
            }
            if ax.config.tick_label_color_y.is_none() {
                ax.config.tick_label_color_y = Some(child_theme.tick_color);
            }
        }
    }

    if let Some(tx) = &mut ax.twin_x {
        apply_child_theme_diff(tx, child_theme, base_theme);
    }
    if let Some(ty) = &mut ax.twin_y {
        apply_child_theme_diff(ty, child_theme, base_theme);
    }
    for twin in &mut ax.extra_twins {
        apply_child_theme_diff(twin, child_theme, base_theme);
    }
    for panel in &mut ax.panels {
        apply_child_theme_diff(&mut panel.axes, child_theme, base_theme);
    }
    for inset in &mut ax.insets {
        apply_child_theme_diff(&mut inset.axes, child_theme, base_theme);
    }
}

/// Compute unique `share_group_x` / `share_group_y` group IDs for a child figure's axes
/// so the real layout solver (`plotato-layout::bounds`) preserves that child's exact shared
/// axis bounds (including twins, histograms, zero-anchored bars, logit/symlog, explicit
/// limits, and margins) inside an unshared composed plate.
fn assign_child_share_groups(
    child: &FigureSpec,
    is_x: bool,
    next_group_id: &mut u32,
) -> Vec<Option<u32>> {
    let n = child.axes.len();
    let mut out = vec![None; n];
    if n <= 1 {
        return out;
    }

    let (raw_mode, raw_level) = if is_x {
        (child.grid.share_x, child.grid.share_x_level)
    } else {
        (child.grid.share_y, child.grid.share_y_level)
    };
    let lvl = raw_level
        .map(|l| l.min(4))
        .unwrap_or(if raw_mode == ShareMode::None { 0 } else { 3 });
    let eff_mode = if lvl < 2 {
        ShareMode::None
    } else if lvl >= 4 {
        ShareMode::All
    } else if raw_mode == ShareMode::None {
        ShareMode::Auto
    } else {
        raw_mode
    };

    if eff_mode == ShareMode::None {
        // Preserve and remap any pre-existing per-axes share groups from an already-composed child.
        let mut remap: HashMap<u32, u32> = HashMap::new();
        for (idx, ax) in child.axes.iter().enumerate() {
            let existing = if is_x {
                ax.share_group_x
            } else {
                ax.share_group_y
            };
            if let Some(old_gid) = existing {
                let new_gid = *remap.entry(old_gid).or_insert_with(|| {
                    let g = *next_group_id;
                    *next_group_id = next_group_id.saturating_add(1);
                    g
                });
                out[idx] = Some(new_gid);
            }
        }
        return out;
    }

    // Mirror `plotato-layout::bounds::build_share_groups` bucketing (bucket + exact ScaleKind).
    let mut groups: Vec<((usize, ScaleKind), Vec<usize>)> = Vec::new();
    for (idx, ax) in child.axes.iter().enumerate() {
        let is_pie_only = !ax.series.is_empty()
            && ax
                .series
                .iter()
                .all(|s| matches!(s, SeriesSpec::Pie { .. }));
        if !matches!(
            ax.projection,
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_)
        ) || is_pie_only
        {
            continue;
        }
        let bucket = match eff_mode {
            ShareMode::None => continue,
            ShareMode::All => 0,
            ShareMode::Auto => {
                if is_x {
                    ax.cell.col * 100_000 + ax.cell.colspan
                } else {
                    ax.cell.row * 100_000 + ax.cell.rowspan
                }
            }
            ShareMode::Col => ax.cell.col * 100_000 + ax.cell.colspan,
            ShareMode::Row => ax.cell.row * 100_000 + ax.cell.rowspan,
        };
        let scale = if is_x {
            ax.config.xscale.clone()
        } else {
            ax.config.yscale.clone()
        };
        let key = (bucket, scale);
        if let Some((_, members)) = groups.iter_mut().find(|(k, _)| *k == key) {
            members.push(idx);
        } else {
            groups.push((key, vec![idx]));
        }
    }

    for (_, members) in groups {
        if members.len() > 1 {
            let gid = *next_group_id;
            *next_group_id = next_group_id.saturating_add(1);
            for idx in members {
                out[idx] = Some(gid);
            }
        }
    }
    out
}

fn push_unique_legend_entry(out: &mut Vec<LegendEntry>, entry: LegendEntry) {
    if !out.iter().any(|e| e == &entry) {
        out.push(entry);
    }
}

struct ComposeState {
    base_theme: Theme,
    plate_share_x: ShareMode,
    plate_share_y: ShareMode,
    /// Lowercase keys that MUST NOT be registered as literal custom keys on the plate:
    /// initialized with all built-in references (exact + stripped base), and expanded
    /// dynamically with `P + s` whenever any child commits a modified reference `(P, s)`.
    forbid_literal_keys_lower: HashSet<String>,
    col_cum: Vec<f64>,
    row_cum: Vec<f64>,
    next_axes_id: usize,
    next_colorbar_id: u64,
    next_share_group_x: u32,
    next_share_group_y: u32,
    child_idx: usize,
    axes: Vec<AxesSpec>,
    guides: Vec<GuideSpec>,
    annotations: Vec<crate::spec::AnnotationSpec>,
    custom_colormaps: HashMap<String, Vec<[u8; 4]>>,
    typst_preambles: Vec<String>,
    collect_legends: bool,
    collected_legend_entries: Vec<LegendEntry>,
}

impl ComposeState {
    fn has_plate_key_ci(&self, name: &str) -> bool {
        self.custom_colormaps
            .keys()
            .any(|k| k.eq_ignore_ascii_case(name))
    }

    /// Return `true` iff every non-empty suffix `s` in `used_suffixes` resolves cleanly
    /// via `FigureSpec::resolve_colormap(candidate + s)` to `(candidate, s)` with zero
    /// collision against existing literal plate keys.
    fn suffixes_safe_for_plate_key(&self, candidate: &str, used_suffixes: &[String]) -> bool {
        let has_nonempty_suffix = used_suffixes.iter().any(|s| !s.is_empty());
        if !has_nonempty_suffix {
            return true;
        }
        if has_cmap_modifier_suffix(candidate) {
            return false;
        }
        for s in used_suffixes {
            if s.is_empty() {
                continue;
            }
            let derived = format!("{candidate}{s}");
            if self.has_plate_key_ci(&derived) {
                return false;
            }
        }
        true
    }

    fn reserve_modified_refs(&mut self, plate_key: &str, used_suffixes: &[String]) {
        for s in used_suffixes {
            if !s.is_empty() {
                self.forbid_literal_keys_lower
                    .insert(format!("{plate_key}{s}").to_ascii_lowercase());
            }
        }
    }

    fn merge_child_colormaps(
        &mut self,
        child: &FigureSpec,
        usage: &ChildCmapUsage,
    ) -> HashMap<String, String> {
        let mut renames = HashMap::new();
        if child.custom_colormaps.is_empty() {
            return renames;
        }
        // Process keys that have modified references (`_r`/`_s`/`_r_s`) BEFORE purely literal
        // keys within the same child so a child's modified `brand_r` reserves `"brand_r"`
        // before any literal key check, and sort deterministically within each bucket.
        let mut keys: Vec<&String> = child.custom_colormaps.keys().collect();
        keys.sort_by(|a, b| {
            let a_mod = usage
                .suffixes_by_key
                .get(*a)
                .is_some_and(|v| v.iter().any(|s| !s.is_empty()));
            let b_mod = usage
                .suffixes_by_key
                .get(*b)
                .is_some_and(|v| v.iter().any(|s| !s.is_empty()));
            b_mod.cmp(&a_mod).then_with(|| a.cmp(b))
        });

        for key in keys {
            let lut = &child.custom_colormaps[key];
            let used_suffixes: &[String] = usage
                .suffixes_by_key
                .get(key)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let key_lower = key.to_ascii_lowercase();

            // 1. Reuse an already-registered safe plate key with an identical LUT ONLY IF
            //    every suffix used by `(child, key)` resolves cleanly back to `(reused, s)`
            //    without being hijacked by an existing literal `reused + s` key or broken
            //    by suffix stripping on `reused`.
            let mut identical_matches: Vec<&String> = self
                .custom_colormaps
                .iter()
                .filter(|(ek, ev)| {
                    *ev == lut
                        && !self
                            .forbid_literal_keys_lower
                            .contains(&ek.to_ascii_lowercase())
                        && self.suffixes_safe_for_plate_key(ek, used_suffixes)
                })
                .map(|(ek, _)| ek)
                .collect();
            identical_matches.sort();
            if let Some(reused) = identical_matches
                .iter()
                .find(|ek| ek.as_str() == key.as_str())
                .or_else(|| {
                    identical_matches
                        .iter()
                        .find(|ek| ek.eq_ignore_ascii_case(key))
                })
                .or_else(|| identical_matches.first())
            {
                let reused_name = (*reused).clone();
                renames.insert(key.clone(), reused_name.clone());
                self.reserve_modified_refs(&reused_name, used_suffixes);
                continue;
            }

            // 2. Keep `key` verbatim if it is not forbidden as a literal key, not already
            //    registered on the plate, and all of its used modified references are safe.
            if !self.forbid_literal_keys_lower.contains(&key_lower)
                && !self.has_plate_key_ci(key)
                && self.suffixes_safe_for_plate_key(key, used_suffixes)
            {
                self.custom_colormaps.insert(key.clone(), lut.clone());
                self.reserve_modified_refs(key, used_suffixes);
                renames.insert(key.clone(), key.clone());
                continue;
            }

            // 3. Allocate a unique collision-free name `{key}__p{child_idx}` (with fallback suffix).
            let mut candidate = format!("{key}__p{}", self.child_idx);
            let mut suffix = 1usize;
            while self.has_plate_key_ci(&candidate)
                || self
                    .forbid_literal_keys_lower
                    .contains(&candidate.to_ascii_lowercase())
                || !self.suffixes_safe_for_plate_key(&candidate, used_suffixes)
            {
                candidate = format!("{key}__p{}_{suffix}", self.child_idx);
                suffix += 1;
            }
            self.custom_colormaps.insert(candidate.clone(), lut.clone());
            self.reserve_modified_refs(&candidate, used_suffixes);
            renames.insert(key.clone(), candidate);
        }
        renames
    }

    fn place_node(
        &mut self,
        node: &ResolvedNode<'_>,
        row_map: &[(usize, usize)],
        col_map: &[(usize, usize)],
    ) -> Result<(), CoreError> {
        match &node.kind {
            ResolvedKind::Empty => Ok(()),
            ResolvedKind::Figure(child) => {
                let child_r0 = row_map
                    .first()
                    .ok_or_else(|| CoreError::InvalidSpec("empty row map".to_string()))?
                    .0;
                let child_r1 = row_map
                    .get(child.grid.nrows.saturating_sub(1))
                    .ok_or_else(|| CoreError::InvalidSpec("row map out of bounds".to_string()))?
                    .1;
                let child_c0 = col_map
                    .first()
                    .ok_or_else(|| CoreError::InvalidSpec("empty col map".to_string()))?
                    .0;
                let child_c1 = col_map
                    .get(child.grid.ncols.saturating_sub(1))
                    .ok_or_else(|| CoreError::InvalidSpec("col map out of bounds".to_string()))?
                    .1;

                let (cmap_usage, _) = analyze_child_cmap_usage(child);
                let cmap_renames = self.merge_child_colormaps(child, &cmap_usage);
                let child_theme = child.effective_theme();

                // Assign per-axes share group IDs so `plotato-layout` preserves this child's
                // exact shared axis bounds inside an unshared plate without clipping or drift.
                let share_groups_x = if self.plate_share_x == ShareMode::None {
                    assign_child_share_groups(child, true, &mut self.next_share_group_x)
                } else {
                    vec![None; child.axes.len()]
                };
                let share_groups_y = if self.plate_share_y == ShareMode::None {
                    assign_child_share_groups(child, false, &mut self.next_share_group_y)
                } else {
                    vec![None; child.axes.len()]
                };

                if let Some(pre) = &child.typst_preamble {
                    let trimmed = pre.trim();
                    if !trimmed.is_empty()
                        && !self.typst_preambles.iter().any(|p| p.trim() == trimmed)
                    {
                        self.typst_preambles.push(pre.clone());
                    }
                }

                let mut id_map: HashMap<usize, usize> = HashMap::new();
                for (ax_idx, orig_ax) in child.axes.iter().enumerate() {
                    let r0 = row_map
                        .get(orig_ax.cell.row)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes row out of bounds".to_string())
                        })?
                        .0;
                    let r1 = row_map
                        .get(orig_ax.cell.row + orig_ax.cell.rowspan - 1)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes rowspan out of bounds".to_string())
                        })?
                        .1;
                    let c0 = col_map
                        .get(orig_ax.cell.col)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes col out of bounds".to_string())
                        })?
                        .0;
                    let c1 = col_map
                        .get(orig_ax.cell.col + orig_ax.cell.colspan - 1)
                        .ok_or_else(|| {
                            CoreError::InvalidSpec("axes colspan out of bounds".to_string())
                        })?
                        .1;
                    let new_cell = GridCell {
                        row: r0,
                        col: c0,
                        rowspan: r1 - r0,
                        colspan: c1 - c0,
                    };
                    let mut ax = orig_ax.clone();
                    ax.share_group_x = share_groups_x[ax_idx];
                    ax.share_group_y = share_groups_y[ax_idx];
                    remap_axes_recursive(&mut ax, new_cell, &mut self.next_axes_id, &mut id_map);
                    rewrite_axes_colormaps_recursive(
                        &mut ax,
                        &child.custom_colormaps,
                        &cmap_renames,
                    );
                    apply_child_theme_diff(&mut ax, &child_theme, &self.base_theme);
                    self.axes.push(ax);
                }

                // Remap child guides (and collect legends consistently when requested).
                let mut child_has_figure_legend = false;
                let mut child_legend_covered_ids: HashSet<usize> = HashSet::new();

                for orig_guide in &child.guides {
                    if self.collect_legends
                        && let GuideSpec::Legend {
                            target, entries, ..
                        } = orig_guide
                    {
                        match target {
                            GuideTarget::Axes(old_id) => {
                                child_legend_covered_ids.insert(*old_id);
                            }
                            GuideTarget::Figure => {
                                child_has_figure_legend = true;
                            }
                            GuideTarget::GridSpan {
                                row_start,
                                row_end,
                                col_start,
                                col_end,
                            } => {
                                for ax in &child.axes {
                                    if ax.cell.row >= *row_start
                                        && ax.cell.row <= *row_end
                                        && ax.cell.col >= *col_start
                                        && ax.cell.col <= *col_end
                                    {
                                        child_legend_covered_ids.insert(ax.id);
                                    }
                                }
                            }
                        }
                        let source_entries = if entries.is_empty() {
                            child.auto_legend_entries(target)
                        } else {
                            entries.clone()
                        };
                        for entry in source_entries {
                            push_unique_legend_entry(&mut self.collected_legend_entries, entry);
                        }
                        continue;
                    }

                    let mut guide = orig_guide.clone();
                    let target_mut = match &mut guide {
                        GuideSpec::Colorbar {
                            target,
                            colormap,
                            id,
                            ..
                        } => {
                            rewrite_colormap_name(colormap, &child.custom_colormaps, &cmap_renames);
                            if id.is_some() {
                                *id = Some(self.next_colorbar_id);
                                self.next_colorbar_id = self.next_colorbar_id.saturating_add(1);
                            }
                            target
                        }
                        GuideSpec::Legend {
                            target,
                            loc,
                            facecolor,
                            edgecolor,
                            ..
                        } => {
                            // Legend labels render using `base_theme.label_color`, so only carry
                            // child legend box colors when child & plate share light/dark polarity.
                            let same_polarity =
                                is_dark_theme(&child_theme) == is_dark_theme(&self.base_theme);
                            if !is_outer_legend_loc(*loc)
                                && same_polarity
                                && child_theme != self.base_theme
                            {
                                if facecolor.is_none()
                                    && child_theme.legend_facecolor
                                        != self.base_theme.legend_facecolor
                                {
                                    *facecolor = Some(child_theme.legend_facecolor);
                                }
                                if edgecolor.is_none()
                                    && child_theme.legend_edgecolor
                                        != self.base_theme.legend_edgecolor
                                {
                                    *edgecolor = Some(child_theme.legend_edgecolor);
                                }
                            }
                            target
                        }
                    };

                    *target_mut = match target_mut {
                        GuideTarget::Axes(old_id) => {
                            let new_id = *id_map.get(old_id).ok_or_else(|| {
                                CoreError::InvalidSpec(format!(
                                    "guide references unknown axes id {old_id} in composed child {}",
                                    self.child_idx
                                ))
                            })?;
                            GuideTarget::Axes(new_id)
                        }
                        GuideTarget::GridSpan {
                            row_start,
                            row_end,
                            col_start,
                            col_end,
                        } => GuideTarget::GridSpan {
                            row_start: row_map[*row_start].0,
                            row_end: row_map[*row_end].1 - 1,
                            col_start: col_map[*col_start].0,
                            col_end: col_map[*col_end].1 - 1,
                        },
                        GuideTarget::Figure => GuideTarget::GridSpan {
                            row_start: child_r0,
                            row_end: child_r1 - 1,
                            col_start: child_c0,
                            col_end: child_c1 - 1,
                        },
                    };

                    self.guides.push(guide);
                }

                // When collecting legends, also include labeled series from any child axes
                // that did not have an explicit legend targeting it.
                if self.collect_legends && !child_has_figure_legend {
                    for orig_ax in &child.axes {
                        if !child_legend_covered_ids.contains(&orig_ax.id) {
                            for entry in orig_ax.auto_legend_entries() {
                                push_unique_legend_entry(&mut self.collected_legend_entries, entry);
                            }
                        }
                    }
                }

                // Remap figure-level annotations from child [0,1]^2 (bottom-left origin)
                // into the child's fractional sub-rect inside the composed plate.
                if !child.annotations.is_empty() {
                    let fx0 = self.col_cum[child_c0];
                    let fx1 = self.col_cum[child_c1];
                    let top0 = self.row_cum[child_r0];
                    let top1 = self.row_cum[child_r1];
                    let fy_bot = 1.0 - top1;
                    let fy_top = 1.0 - top0;
                    for orig_ann in &child.annotations {
                        let mut ann = orig_ann.clone();
                        ann.x = fx0 + ann.x * (fx1 - fx0);
                        ann.y = fy_bot + ann.y * (fy_top - fy_bot);
                        self.annotations.push(ann);
                    }
                }

                self.child_idx += 1;
                Ok(())
            }
            ResolvedKind::HStack {
                children,
                child_row_maps,
                child_col_offsets,
            } => {
                for (i, child) in children.iter().enumerate() {
                    let mut c_row_map = Vec::with_capacity(child_row_maps[i].len());
                    for &(r0, r1) in &child_row_maps[i] {
                        let lo = row_map
                            .get(r0)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "HStack row mapping out of bounds".to_string(),
                                )
                            })?
                            .0;
                        let hi = row_map
                            .get(r1.checked_sub(1).ok_or_else(|| {
                                CoreError::InvalidSpec("HStack empty row span".to_string())
                            })?)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "HStack row span mapping out of bounds".to_string(),
                                )
                            })?
                            .1;
                        c_row_map.push((lo, hi));
                    }
                    let col_off = child_col_offsets[i];
                    let c_col_map =
                        col_map.get(col_off..col_off + child.ncols).ok_or_else(|| {
                            CoreError::InvalidSpec("HStack col slice out of bounds".to_string())
                        })?;
                    self.place_node(child, &c_row_map, c_col_map)?;
                }
                Ok(())
            }
            ResolvedKind::VStack {
                children,
                child_row_offsets,
                child_col_maps,
            } => {
                for (i, child) in children.iter().enumerate() {
                    let row_off = child_row_offsets[i];
                    let c_row_map =
                        row_map.get(row_off..row_off + child.nrows).ok_or_else(|| {
                            CoreError::InvalidSpec("VStack row slice out of bounds".to_string())
                        })?;
                    let mut c_col_map = Vec::with_capacity(child_col_maps[i].len());
                    for &(c0, c1) in &child_col_maps[i] {
                        let lo = col_map
                            .get(c0)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "VStack col mapping out of bounds".to_string(),
                                )
                            })?
                            .0;
                        let hi = col_map
                            .get(c1.checked_sub(1).ok_or_else(|| {
                                CoreError::InvalidSpec("VStack empty col span".to_string())
                            })?)
                            .ok_or_else(|| {
                                CoreError::InvalidSpec(
                                    "VStack col span mapping out of bounds".to_string(),
                                )
                            })?
                            .1;
                        c_col_map.push((lo, hi));
                    }
                    self.place_node(child, c_row_map, &c_col_map)?;
                }
                Ok(())
            }
        }
    }
}

/// Compose a [`ComposeNode`] tree into a single unified, validated [`FigureSpec`].
///
/// This operation is strictly non-destructive: all leaf [`FigureSpec`] values are cloned
/// and never mutated.
pub fn compose_specs(root: &ComposeNode, opts: &ComposeOptions) -> Result<FigureSpec, CoreError> {
    if let Some((w, h)) = opts.size_in
        && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "invalid ComposeOptions.size_in: ({w}, {h})"
        )));
    }
    if let Some(ws) = opts.wspace_pt
        && (!ws.is_finite() || ws < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "invalid ComposeOptions.wspace_pt: {ws}"
        )));
    }
    if let Some(hs) = opts.hspace_pt
        && (!hs.is_finite() || hs < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "invalid ComposeOptions.hspace_pt: {hs}"
        )));
    }

    let mut leaf_specs: Vec<&FigureSpec> = Vec::new();
    let resolved = resolve_tree(root, &mut leaf_specs)?;

    if leaf_specs.is_empty() {
        return Err(CoreError::InvalidSpec(
            "cannot compose layout containing no figures".to_string(),
        ));
    }

    let text_mode: TextMode = leaf_specs[0].text_mode;
    for (idx, leaf) in leaf_specs.iter().enumerate().skip(1) {
        if leaf.text_mode != text_mode {
            return Err(CoreError::InvalidSpec(format!(
                "cannot compose figures with incompatible text_mode: leaf 0 uses '{}' while leaf {idx} uses '{}'",
                text_mode.as_str(),
                leaf.text_mode.as_str()
            )));
        }
    }

    let first = leaf_specs[0];
    let base_theme = opts
        .theme
        .clone()
        .unwrap_or_else(|| first.effective_theme());
    let share_x = opts.share_x.unwrap_or(ShareMode::None);
    let share_y = opts.share_y.unwrap_or(ShareMode::None);

    let forbid_literal_keys_lower = collect_builtin_reserved_keys(&leaf_specs);
    let col_cum = normalized_boundaries(&resolved.col_weights)?;
    let row_cum = normalized_boundaries(&resolved.row_weights)?;

    let mut state = ComposeState {
        base_theme: base_theme.clone(),
        plate_share_x: share_x,
        plate_share_y: share_y,
        forbid_literal_keys_lower,
        col_cum,
        row_cum,
        next_axes_id: 0,
        next_colorbar_id: 1,
        next_share_group_x: 1,
        next_share_group_y: 1,
        child_idx: 0,
        axes: Vec::new(),
        guides: Vec::new(),
        annotations: Vec::new(),
        custom_colormaps: HashMap::new(),
        typst_preambles: Vec::new(),
        collect_legends: opts.collect_legends.is_some(),
        collected_legend_entries: Vec::new(),
    };

    let root_row_map: Vec<(usize, usize)> = (0..resolved.nrows).map(|r| (r, r + 1)).collect();
    let root_col_map: Vec<(usize, usize)> = (0..resolved.ncols).map(|c| (c, c + 1)).collect();
    state.place_node(&resolved, &root_row_map, &root_col_map)?;

    // Emit unified collected figure-level legend when requested.
    if let Some(side) = opts.collect_legends
        && !state.collected_legend_entries.is_empty()
    {
        state.guides.push(GuideSpec::Legend {
            target: GuideTarget::Figure,
            loc: side_to_outer_legend_loc(side),
            entries: state.collected_legend_entries,
            title: None,
            ncols: None,
            frameon: None,
            fontsize: None,
            order: None,
            center: false,
            alphabetize: false,
            reverse: false,
            facecolor: None,
            edgecolor: None,
            frame_alpha: None,
            align: GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        });
    }

    let mut grid = GridSpec::new(resolved.nrows, resolved.ncols, &base_theme);
    grid.width_ratios = resolved.col_weights;
    grid.height_ratios = resolved.row_weights;
    grid.ref_width_in = first.grid.ref_width_in;
    grid.ref_aspect = 1.0;
    grid.share_x = share_x;
    grid.share_y = share_y;
    grid.span_x = share_x != ShareMode::None;
    grid.span_y = share_y != ShareMode::None;
    grid.wspace_pt = opts.wspace_pt;
    grid.hspace_pt = opts.hspace_pt;
    grid.align_labels = opts.align_labels.unwrap_or(false);
    grid.align_row_titles = opts.align_row_titles.unwrap_or(false);

    let typst_preamble = if state.typst_preambles.is_empty() {
        None
    } else {
        Some(state.typst_preambles.join("\n"))
    };

    let spec = FigureSpec {
        schema_version: FIGURE_SPEC_SCHEMA_VERSION,
        theme: base_theme,
        size_in: opts.size_in,
        dpi: first.dpi,
        grid,
        axes: state.axes,
        guides: state.guides,
        suptitle: opts.suptitle.clone(),
        abc: opts.abc.clone(),
        annotations: state.annotations,
        custom_colormaps: state.custom_colormaps,
        theme_override: None,
        text_mode,
        typst_preamble,
    };

    spec.validate()?;
    Ok(spec)
}

/// Compose a horizontal row of [`FigureSpec`]s side-by-side (`specs[0] | specs[1] | ...`).
pub fn compose_h(
    specs: &[&FigureSpec],
    ratios: Option<&[f64]>,
    opts: &ComposeOptions,
) -> Result<FigureSpec, CoreError> {
    let children: Vec<ComposeNode> = specs
        .iter()
        .map(|s| ComposeNode::Figure(Box::new((*s).clone())))
        .collect();
    let root = ComposeNode::HStack {
        children,
        ratios: ratios.map(|r| r.to_vec()),
    };
    compose_specs(&root, opts)
}

/// Compose a vertical column of [`FigureSpec`]s top-to-bottom (`specs[0] / specs[1] / ...`).
pub fn compose_v(
    specs: &[&FigureSpec],
    ratios: Option<&[f64]>,
    opts: &ComposeOptions,
) -> Result<FigureSpec, CoreError> {
    let children: Vec<ComposeNode> = specs
        .iter()
        .map(|s| ComposeNode::Figure(Box::new((*s).clone())))
        .collect();
    let root = ComposeNode::VStack {
        children,
        ratios: ratios.map(|r| r.to_vec()),
    };
    compose_specs(&root, opts)
}

/// Compose a 2D grid (rectangular or jagged rows) of optional [`FigureSpec`]s where `None`
/// represents an empty spacer cell.
pub fn compose_grid(
    rows: &[Vec<Option<&FigureSpec>>],
    width_ratios: Option<&[f64]>,
    height_ratios: Option<&[f64]>,
    opts: &ComposeOptions,
) -> Result<FigureSpec, CoreError> {
    if rows.is_empty() {
        return Err(CoreError::InvalidSpec(
            "cannot compose an empty grid (0 rows)".to_string(),
        ));
    }
    let first_len = rows[0].len();
    let is_rectangular = rows.iter().all(|r| r.len() == first_len);
    if let Some(wr) = width_ratios
        && is_rectangular
    {
        validate_ratios(wr, first_len, "width_ratios")?;
    }
    if let Some(hr) = height_ratios {
        validate_ratios(hr, rows.len(), "height_ratios")?;
    }

    let mut row_nodes = Vec::with_capacity(rows.len());
    for (r_idx, row) in rows.iter().enumerate() {
        if row.is_empty() {
            return Err(CoreError::InvalidSpec(format!(
                "cannot compose grid with empty row {r_idx}"
            )));
        }
        let cells: Vec<ComposeNode> = row
            .iter()
            .map(|opt| match opt {
                Some(spec) => ComposeNode::Figure(Box::new((*spec).clone())),
                None => ComposeNode::Empty,
            })
            .collect();
        let row_ratios = match width_ratios {
            Some(wr) if wr.len() == cells.len() => Some(wr.to_vec()),
            Some(_) if cells.len() == 1 => None,
            Some(wr) => {
                return Err(CoreError::InvalidSpec(format!(
                    "width_ratios length ({}) does not match row {r_idx} length ({})",
                    wr.len(),
                    cells.len()
                )));
            }
            None => None,
        };
        if cells.len() == 1 && row_ratios.is_none() {
            row_nodes.push(cells.into_iter().next().expect("single cell"));
        } else {
            row_nodes.push(ComposeNode::HStack {
                children: cells,
                ratios: row_ratios,
            });
        }
    }

    if row_nodes.len() == 1 && height_ratios.is_none() {
        let single = row_nodes.into_iter().next().expect("single row");
        compose_specs(&single, opts)
    } else {
        let root = ComposeNode::VStack {
            children: row_nodes,
            ratios: height_ratios.map(|r| r.to_vec()),
        };
        compose_specs(&root, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{AnnotationSpec, AxesProjection, InsetSpec, PanelSpec};
    use plotato_style::{Color, FontWeight, MarkerShape, TextAlign, TextVAlign};

    fn line_fig_sized(title: &str, label: &str, color: Color, markersize: f64) -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].set_title(title);
        fig.axes[0].add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0],
            y: vec![1.0, 2.0, 1.5],
            label: Some(label.to_string()),
            color,
            linewidth: 1.5,
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Square,
            markersize,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: crate::spec::StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        fig
    }

    fn line_fig(title: &str, label: &str, color: Color) -> FigureSpec {
        line_fig_sized(title, label, color, 6.0)
    }

    #[test]
    fn nested_lcm_unification_and_non_destructive_semantics() {
        let a = line_fig("A", "a", Color::from_rgba8(31, 119, 180, 255));
        let b = line_fig("B", "b", Color::from_rgba8(255, 127, 14, 255));
        let c = line_fig("C", "c", Color::from_rgba8(44, 160, 44, 255));
        let d = line_fig("D", "d", Color::from_rgba8(214, 39, 40, 255));
        let e = line_fig("E", "e", Color::from_rgba8(148, 103, 189, 255));
        let f = line_fig("F", "f", Color::from_rgba8(140, 86, 75, 255));

        let a_snap = a.clone();
        // (a | (b / c)) / (d | e | f)
        let tree = (ComposeNode::from(&a) | (ComposeNode::from(&b) / ComposeNode::from(&c)))
            / (ComposeNode::from(&d) | ComposeNode::from(&e) | ComposeNode::from(&f));
        let opts = ComposeOptions::new()
            .with_abc("(a)")
            .with_suptitle("Nested Plate");
        let spec = compose_specs(&tree, &opts).expect("compose nested tree");

        assert_eq!(a, a_snap);
        assert_eq!(spec.grid.nrows, 3);
        assert_eq!(spec.grid.ncols, 6);
        assert_eq!(spec.axes.len(), 6);
        assert_eq!(spec.grid.share_x, ShareMode::None);
        assert_eq!(spec.grid.share_y, ShareMode::None);
        assert_eq!(spec.suptitle.as_deref(), Some("Nested Plate"));
        assert_eq!(spec.abc.as_ref().map(|x| x.style.as_str()), Some("(a)"));

        // Verify exact GridCells
        assert_eq!(
            spec.axes[0].cell,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 2,
                colspan: 3
            }
        );
        assert_eq!(
            spec.axes[1].cell,
            GridCell {
                row: 0,
                col: 3,
                rowspan: 1,
                colspan: 3
            }
        );
        assert_eq!(
            spec.axes[2].cell,
            GridCell {
                row: 1,
                col: 3,
                rowspan: 1,
                colspan: 3
            }
        );
        assert_eq!(
            spec.axes[3].cell,
            GridCell {
                row: 2,
                col: 0,
                rowspan: 1,
                colspan: 2
            }
        );
        assert_eq!(
            spec.axes[4].cell,
            GridCell {
                row: 2,
                col: 2,
                rowspan: 1,
                colspan: 2
            }
        );
        assert_eq!(
            spec.axes[5].cell,
            GridCell {
                row: 2,
                col: 4,
                rowspan: 1,
                colspan: 2
            }
        );
    }

    #[test]
    fn degenerate_extreme_ratios_return_clean_error_without_panic_or_overlap() {
        let a = FigureSpec::subplots(1, 1);
        let b = FigureSpec::subplots(1, 1);

        // Extreme horizontal ratios in jagged grid (both directions)
        for wr in [[1.0, 1e-12], [1e-12, 1.0]] {
            let err = compose_grid(
                &[vec![Some(&a), Some(&b)], vec![Some(&a)]],
                Some(&wr),
                None,
                &ComposeOptions::default(),
            )
            .expect_err("extreme width_ratios must return CoreError, not panic or overlap");
            assert!(err.to_string().contains("collapse"));
        }

        // Extreme vertical ratios in HStack of VStack
        for hr in [[1.0, 1e-12], [1e-12, 1.0]] {
            let left = ComposeNode::vstack_with_ratios(
                vec![ComposeNode::from(&a), ComposeNode::from(&b)],
                hr.to_vec(),
            );
            let root = left | ComposeNode::from(&a);
            let err = compose_specs(&root, &ComposeOptions::default())
                .expect_err("extreme height_ratios must return CoreError");
            assert!(err.to_string().contains("collapse"));
        }
    }

    #[test]
    fn custom_colormap_does_not_shadow_sibling_builtin_and_dedups_across_three_children() {
        let make_img = |cmap: &str, custom_lut: Option<Vec<[u8; 4]>>| -> FigureSpec {
            let mut f = FigureSpec::subplots(1, 1);
            if let Some(lut) = custom_lut {
                f.custom_colormaps.insert(cmap.to_string(), lut);
            }
            f.axes[0].add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0, 2.0, 3.0],
                nrows: 2,
                ncols: 2,
                extent: None,
                colormap: cmap.to_string(),
                vmin: None,
                vmax: None,
                origin_lower: true,
                interpolation: crate::spec::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
            f
        };

        // 1. Sibling uses built-in "Viridis"/"Viridis_r"/"Viridis_s"/"Viridis_r_s",
        //    other defines custom colormap under the exact same literal name (both orders)
        for name in ["Viridis", "Viridis_r", "Viridis_s", "Viridis_r_s"] {
            let builtin_v = make_img(name, None);
            let custom_v = make_img(name, Some(vec![[0, 0, 0, 255], [255, 0, 0, 255]]));

            for pair in [[&builtin_v, &custom_v], [&custom_v, &builtin_v]] {
                let comp = compose_h(&pair, None, &ComposeOptions::default()).expect("compose");
                assert!(
                    !comp
                        .custom_colormaps
                        .keys()
                        .any(|k| k.eq_ignore_ascii_case(name)),
                    "custom {name} must be renamed so built-in {name} is not shadowed"
                );
                let cm0 = match &comp.axes[0].series[0] {
                    SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                    _ => unreachable!(),
                };
                let cm1 = match &comp.axes[1].series[0] {
                    SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                    _ => unreachable!(),
                };
                assert_ne!(cm0, cm1);
                assert!(cm0 == name || cm1 == name);
            }
        }

        // 2. compose([red, blue, blue]) with same-name custom colormaps stores only 2 LUTs
        let red = make_img("brand", Some(vec![[0, 0, 0, 255], [255, 0, 0, 255]]));
        let blue = make_img("brand", Some(vec![[0, 0, 0, 255], [0, 0, 255, 255]]));
        let comp3 =
            compose_h(&[&red, &blue, &blue], None, &ComposeOptions::default()).expect("compose 3");
        assert_eq!(
            comp3.custom_colormaps.len(),
            2,
            "expected exactly 2 distinct LUTs, got {:?}",
            comp3.custom_colormaps.keys().collect::<Vec<_>>()
        );
        let cm1 = match &comp3.axes[1].series[0] {
            SeriesSpec::Image { colormap, .. } => colormap.as_str(),
            _ => unreachable!(),
        };
        let cm2 = match &comp3.axes[2].series[0] {
            SeriesSpec::Image { colormap, .. } => colormap.as_str(),
            _ => unreachable!(),
        };
        assert_eq!(cm1, cm2);

        // 3. Custom modified reference ("brand_r") vs sibling literal custom ("brand_r")
        let make_custom = |key: &str, ref_name: &str, lut: Vec<[u8; 4]>| -> FigureSpec {
            let mut f = FigureSpec::subplots(1, 1);
            f.custom_colormaps.insert(key.to_string(), lut);
            f.axes[0].add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0, 2.0, 3.0],
                nrows: 2,
                ncols: 2,
                extent: None,
                colormap: ref_name.to_string(),
                vmin: None,
                vmax: None,
                origin_lower: true,
                interpolation: crate::spec::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
            f.add_colorbar(GuideTarget::Axes(0), Side::Right, ref_name, 0.0, 3.0, None);
            f
        };

        let red_lut = vec![[0, 0, 0, 255], [255, 0, 0, 255]];
        let blue_lut = vec![[0, 0, 0, 255], [0, 0, 255, 255]];
        for suf in ["_r", "_s", "_r_s"] {
            let suffixed = format!("brand{suf}");
            let a = make_custom("brand", &suffixed, red_lut.clone());
            let b = make_custom(&suffixed, &suffixed, blue_lut.clone());
            for pair in [[&a, &b], [&b, &a]] {
                let comp = compose_h(&pair, None, &ComposeOptions::default())
                    .expect("compose custom modified vs literal");
                comp.validate().expect("composed validates");
                let r0 = match &comp.axes[0].series[0] {
                    SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                    _ => unreachable!(),
                };
                let r1 = match &comp.axes[1].series[0] {
                    SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                    _ => unreachable!(),
                };
                assert_ne!(r0, r1);
                let lut0 = comp.resolve_colormap(r0).unwrap().lut;
                let lut1 = comp.resolve_colormap(r1).unwrap().lut;
                let exp0 = pair[0].resolve_colormap(&suffixed).unwrap().lut;
                let exp1 = pair[1].resolve_colormap(&suffixed).unwrap().lut;
                assert_eq!(lut0, exp0);
                assert_eq!(lut1, exp1);
            }
        }

        // 4. Identical LUT under literal "brand_r" + unsuffixed "other" used via "other_r"
        let lit_r = make_custom("brand_r", "brand_r", red_lut.clone());
        let mod_other = make_custom("other", "other_r", red_lut.clone());
        let comp_reuse = compose_h(&[&lit_r, &mod_other], None, &ComposeOptions::default())
            .expect("must not produce invalid brand_r_r");
        comp_reuse.validate().expect("validates cleanly");
        let r0 = match &comp_reuse.axes[0].series[0] {
            SeriesSpec::Image { colormap, .. } => colormap.as_str(),
            _ => unreachable!(),
        };
        let r1 = match &comp_reuse.axes[1].series[0] {
            SeriesSpec::Image { colormap, .. } => colormap.as_str(),
            _ => unreachable!(),
        };
        assert_eq!(
            comp_reuse.resolve_colormap(r0).unwrap().lut,
            lit_r.resolve_colormap("brand_r").unwrap().lut
        );
        assert_eq!(
            comp_reuse.resolve_colormap(r1).unwrap().lut,
            mod_other.resolve_colormap("other_r").unwrap().lut
        );

        // 5. Round 4 invariance: dedup-induced alias (`brand` RED + literal `brand_r` BLUE
        //    + `other` RED referenced as `other_r`) in ALL orders & nested compositions
        let green_lut = vec![[0, 0, 0, 255], [0, 255, 0, 255]];
        let make_multi = |regs: &[(&str, Vec<[u8; 4]>)], ref_name: &str| -> FigureSpec {
            let mut f = FigureSpec::subplots(1, 1);
            for (k, lut) in regs {
                f.custom_colormaps.insert((*k).to_string(), lut.clone());
            }
            f.axes[0].add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0, 2.0, 3.0],
                nrows: 2,
                ncols: 2,
                extent: None,
                colormap: ref_name.to_string(),
                vmin: None,
                vmax: None,
                origin_lower: true,
                interpolation: crate::spec::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
            f.add_colorbar(GuideTarget::Axes(0), Side::Right, ref_name, 0.0, 3.0, None);
            f
        };
        let verify_invariance = |comp: &FigureSpec, leaves: &[(&FigureSpec, &str)]| {
            comp.validate().expect("composed validates");
            for (idx, (leaf, orig_ref)) in leaves.iter().enumerate() {
                let comp_ref = match &comp.axes[idx].series[0] {
                    SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                    _ => unreachable!(),
                };
                assert_eq!(
                    comp.resolve_colormap(comp_ref).unwrap().lut,
                    leaf.resolve_colormap(orig_ref).unwrap().lut,
                    "panel {idx} LUT mismatch (orig={orig_ref}, comp={comp_ref})"
                );
            }
        };

        for suf in ["_r", "_s", "_r_s"] {
            let bs = format!("brand{suf}");
            let os = format!("other{suf}");
            let a = make_multi(&[("brand", red_lut.clone())], "brand");
            let b = make_multi(&[(&bs, blue_lut.clone())], &bs);
            let c = make_multi(&[("other", red_lut.clone())], &os);

            // All orders: abc, acb, cab
            for order in [
                vec![(&a, "brand"), (&b, bs.as_str()), (&c, os.as_str())],
                vec![(&a, "brand"), (&c, os.as_str()), (&b, bs.as_str())],
                vec![(&c, os.as_str()), (&a, "brand"), (&b, bs.as_str())],
            ] {
                let specs: Vec<&FigureSpec> = order.iter().map(|(s, _)| *s).collect();
                let comp = compose_h(&specs, None, &ComposeOptions::default()).unwrap();
                verify_invariance(&comp, &order);
            }

            // Nested ((a | b) | c) and (a | (b | c))
            let ab = compose_h(&[&a, &b], None, &ComposeOptions::default()).unwrap();
            let ab_c = compose_h(&[&ab, &c], None, &ComposeOptions::default()).unwrap();
            verify_invariance(&ab_c, &[(&a, "brand"), (&b, &bs), (&c, &os)]);
            let bc = compose_h(&[&b, &c], None, &ComposeOptions::default()).unwrap();
            let a_bc = compose_h(&[&a, &bc], None, &ComposeOptions::default()).unwrap();
            verify_invariance(&a_bc, &[(&a, "brand"), (&b, &bs), (&c, &os)]);

            // Exact key in child whose base was renamed:
            // Child 0: {brand: RED} ref brand
            // Child 1: {brand: BLUE, brand+suf: GREEN} ref brand+suf
            let ex = make_multi(
                &[("brand", blue_lut.clone()), (&bs, green_lut.clone())],
                &bs,
            );
            let comp_ab = compose_h(&[&a, &ex], None, &ComposeOptions::default()).unwrap();
            verify_invariance(&comp_ab, &[(&a, "brand"), (&ex, &bs)]);
            let comp_ba = compose_h(&[&ex, &a], None, &ComposeOptions::default()).unwrap();
            verify_invariance(&comp_ba, &[(&ex, &bs), (&a, "brand")]);
        }
    }

    #[test]
    fn exhaustive_nested_id_guide_colormap_and_annotation_remapping() {
        let mut f1 = FigureSpec::subplots(1, 1);
        f1.custom_colormaps
            .insert("brand".to_string(), vec![[0, 0, 0, 255], [255, 0, 0, 255]]);
        f1.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: "brand".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: crate::spec::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        let twin = AxesSpec::new(1, f1.axes[0].cell);
        f1.axes[0].twin_x = Some(Box::new(twin));
        let panel_ax = AxesSpec::new(2, f1.axes[0].cell);
        f1.axes[0].panels.push(PanelSpec {
            side: Side::Top,
            width_pt: 24.0,
            pad_pt: 4.0,
            axes: Box::new(panel_ax),
            share: true,
        });
        let inset_ax = AxesSpec::new(3, f1.axes[0].cell);
        f1.axes[0].insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            indicate_zoom: false,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
        f1.add_colorbar(GuideTarget::Axes(1), Side::Right, "brand_r", 0.0, 3.0, None);
        f1.add_colorbar(GuideTarget::Figure, Side::Bottom, "brand", 0.0, 3.0, None);
        f1.annotations.push(AnnotationSpec {
            text: "TopNote".to_string(),
            x: 0.5,
            y: 0.5,
            color: None,
            font_size: None,
            align: TextAlign::Center,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
            italic: false,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
        });

        let mut f2 = FigureSpec::subplots(1, 1);
        f2.custom_colormaps
            .insert("brand".to_string(), vec![[0, 0, 0, 255], [0, 255, 0, 255]]);
        f2.axes[0].projection = AxesProjection::Polar;
        f2.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: "brand_r".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: crate::spec::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        f2.add_colorbar(GuideTarget::Axes(0), Side::Right, "brand", 0.0, 3.0, None);

        let composed = compose_v(&[&f1, &f2], None, &ComposeOptions::default())
            .expect("compose_v with collisions");
        composed.validate().expect("composed validates cleanly");

        let ids = composed.all_axes_ids();
        assert_eq!(ids, vec![0, 1, 2, 3, 4]);

        assert!(composed.custom_colormaps.contains_key("brand"));
        assert!(composed.custom_colormaps.contains_key("brand__p1"));
        if let SeriesSpec::Image { colormap, .. } = &composed.axes[1].series[0] {
            assert_eq!(colormap, "brand__p1_r");
        } else {
            panic!("expected Image series");
        }

        assert!(matches!(
            composed.guides[1],
            GuideSpec::Colorbar {
                target: GuideTarget::GridSpan {
                    row_start: 0,
                    row_end: 0,
                    col_start: 0,
                    col_end: 0
                },
                ..
            }
        ));
        match &composed.guides[2] {
            GuideSpec::Colorbar {
                target, colormap, ..
            } => {
                assert_eq!(*target, GuideTarget::Axes(4));
                assert_eq!(colormap, "brand__p1");
            }
            _ => panic!("expected Colorbar"),
        }

        assert!((composed.annotations[0].x - 0.5).abs() < 1e-9);
        assert!((composed.annotations[0].y - 0.75).abs() < 1e-9);
    }

    #[test]
    fn collect_legends_consistent_across_explicit_implicit_and_marker_sizes() {
        let c1 = Color::from_rgba8(31, 119, 180, 255);
        let c2 = Color::from_rgba8(214, 39, 40, 255);

        // Explicit legend on f1 + implicit labeled series on f2 -> both collected
        let mut f1 = line_fig("Left", "Model", c1);
        f1.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
        let f2 = line_fig("Right", "Control", c2);

        let opts = ComposeOptions::new().with_collect_legends(Side::Bottom);
        let comp = compose_h(&[&f1, &f2], None, &opts).expect("collect legends");
        assert_eq!(comp.guides.len(), 1);
        match &comp.guides[0] {
            GuideSpec::Legend {
                target,
                loc,
                entries,
                ..
            } => {
                assert_eq!(*target, GuideTarget::Figure);
                assert_eq!(*loc, LegendLocation::OuterBottom);
                let labels: Vec<&str> = entries.iter().map(|e| e.label.as_str()).collect();
                assert_eq!(labels, vec!["Model", "Control"]);
            }
            _ => panic!("expected collected Legend"),
        }

        // Different marker sizes with identical label+color+marker are NOT collapsed
        let mut s_small = line_fig_sized("S", "A", c1, 3.0);
        s_small.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
        let mut s_large = line_fig_sized("L", "A", c1, 12.0);
        s_large.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
        let comp_sz = compose_h(&[&s_small, &s_large], None, &opts).expect("collect sizes");
        match &comp_sz.guides[0] {
            GuideSpec::Legend { entries, .. } => {
                assert_eq!(entries.len(), 2);
                assert_eq!(entries[0].markersize, Some(3.0));
                assert_eq!(entries[1].markersize, Some(12.0));
            }
            _ => panic!("expected Legend"),
        }
    }

    #[test]
    fn preserves_child_shared_groups_when_plate_has_share_none() {
        let mut shared = FigureSpec::subplots(2, 1);
        shared.grid.share_x = ShareMode::Auto;
        shared
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        shared
            .add_line(1, vec![100.0, 200.0], vec![0.0, 1.0], None)
            .unwrap();

        let other = line_fig("Other", "O", Color::BLACK);
        let comp = compose_h(&[&shared, &other], None, &ComposeOptions::default())
            .expect("compose shared child");
        assert_eq!(comp.grid.share_x, ShareMode::None);
        // Both axes from `shared` share a non-None `share_group_x` ID; sibling `other` has None
        assert!(comp.axes[0].share_group_x.is_some());
        assert_eq!(comp.axes[0].share_group_x, comp.axes[1].share_group_x);
        assert_eq!(comp.axes[2].share_group_x, None);

        // Nested re-composition remaps pre-existing share_group_x without colliding with siblings
        let comp2 = compose_h(&[&comp, &comp], None, &ComposeOptions::default())
            .expect("nested compose preserves share_group_x");
        assert_eq!(comp2.axes[0].share_group_x, comp2.axes[1].share_group_x);
        assert_eq!(comp2.axes[3].share_group_x, comp2.axes[4].share_group_x);
        assert_ne!(comp2.axes[0].share_group_x, comp2.axes[3].share_group_x);
    }

    #[test]
    fn mixed_light_and_dark_theme_preserves_contrast_and_dark_axes_facecolor() {
        let a = FigureSpec::subplots(1, 1);
        let mut dark = FigureSpec::subplots(1, 1).with_theme(Theme::dark());
        dark.axes[0].set_title("DARKTITLE").set_xlabel("DARKLABEL");
        dark.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

        let comp = compose_h(&[&a, &dark], None, &ComposeOptions::default())
            .expect("compose light | dark");
        // Dark plot box interior preserved
        assert_eq!(
            comp.axes[1].config.facecolor,
            Some(Theme::dark().axes_facecolor)
        );
        // Outer title_color must NOT be forced to near-white on the light plate canvas
        assert_eq!(comp.axes[1].config.title_color, None);
        assert_eq!(comp.axes[1].config.xlabel_color, None);
        // Inner legend keeps plate facecolor polarity (None -> light frame for black plate text)
        match &comp.guides[0] {
            GuideSpec::Legend { facecolor, .. } => assert_eq!(*facecolor, None),
            _ => panic!("expected Legend"),
        }
    }

    #[test]
    fn validation_rejects_empty_bad_ratios_and_text_mode_mismatch() {
        assert!(compose_specs(&ComposeNode::Empty, &ComposeOptions::default()).is_err());
        assert!(compose_specs(&ComposeNode::hstack(vec![]), &ComposeOptions::default()).is_err());

        let a = FigureSpec::subplots(1, 1);
        let b = FigureSpec::subplots(1, 1);
        assert!(compose_h(&[&a, &b], Some(&[1.0]), &ComposeOptions::default()).is_err());
        assert!(compose_h(&[&a, &b], Some(&[1.0, 0.0]), &ComposeOptions::default()).is_err());
        assert!(
            compose_h(
                &[&a, &b],
                Some(&[1.0, f64::NAN]),
                &ComposeOptions::default()
            )
            .is_err()
        );

        let typ = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Typst);
        let err = compose_h(&[&a, &typ], None, &ComposeOptions::default()).unwrap_err();
        assert!(err.to_string().contains("incompatible text_mode"));
    }

    #[test]
    fn non_uniform_child_ratios_preserve_exact_proportions_across_vstack() {
        let mut top = FigureSpec::subplots(1, 2);
        top.grid.width_ratios = vec![1.0, 3.0];
        let bot = FigureSpec::subplots(1, 2);
        let composed =
            compose_v(&[&top, &bot], None, &ComposeOptions::default()).expect("vstack non-uniform");
        assert_eq!(composed.grid.ncols, 3);
        let sum: f64 = composed.grid.width_ratios.iter().sum();
        let fracs: Vec<f64> = composed.grid.width_ratios.iter().map(|w| w / sum).collect();
        assert!((fracs[0] - 0.25).abs() < 1e-9);
        assert!((fracs[1] - 0.25).abs() < 1e-9);
        assert!((fracs[2] - 0.50).abs() < 1e-9);
        assert_eq!(composed.axes[0].cell.colspan, 1);
        assert_eq!(composed.axes[1].cell.colspan, 2);
        assert_eq!(composed.axes[2].cell.colspan, 2);
        assert_eq!(composed.axes[3].cell.colspan, 1);
    }

    #[test]
    fn typst_preamble_merging_and_theme_preservation() {
        let a = FigureSpec::subplots(1, 1)
            .with_text_mode(TextMode::Typst)
            .with_typst_preamble("#let foo = 1");
        let b = FigureSpec::subplots(1, 1)
            .with_text_mode(TextMode::Typst)
            .with_typst_preamble("#let bar = 2")
            .with_theme(Theme::dark());
        let composed = compose_h(&[&a, &b], None, &ComposeOptions::default())
            .expect("compose typst + mixed theme");
        assert_eq!(composed.text_mode, TextMode::Typst);
        assert_eq!(
            composed.typst_preamble.as_deref(),
            Some("#let foo = 1\n#let bar = 2")
        );
        assert_eq!(
            composed.axes[1].config.facecolor,
            Some(Theme::dark().axes_facecolor)
        );
    }

    #[test]
    fn exact_case_custom_keys_stay_distinct_across_composition() {
        let red_lut = vec![[0, 0, 0, 255], [255, 0, 0, 255]];
        let blue_lut = vec![[0, 0, 0, 255], [0, 0, 255, 255]];
        for (k0, k1) in [("Brand", "brand"), ("Brand_r", "brand_r")] {
            let mut f = FigureSpec::subplots(1, 2);
            f.custom_colormaps.insert(k0.to_string(), red_lut.clone());
            f.custom_colormaps.insert(k1.to_string(), blue_lut.clone());
            for (idx, k) in [(0, k0), (1, k1)] {
                f.axes[idx].add_series(SeriesSpec::Image {
                    data: vec![0.0, 1.0],
                    nrows: 1,
                    ncols: 2,
                    extent: None,
                    colormap: k.to_string(),
                    vmin: Some(0.0),
                    vmax: Some(1.0),
                    origin_lower: false,
                    interpolation: crate::spec::Interpolation::Nearest,
                    alpha: 1.0,
                    label: None,
                    zorder: 0,
                });
            }
            let g = compose_h(&[&f, &f], None, &ComposeOptions::default()).unwrap();
            assert_eq!(g.axes.len(), 4);
            let extract = |spec: &FigureSpec, idx: usize| -> Vec<[u8; 4]> {
                match &spec.axes[idx].series[0] {
                    SeriesSpec::Image { colormap, .. } => {
                        spec.resolve_colormap(colormap).unwrap().lut
                    }
                    _ => unreachable!(),
                }
            };
            assert_eq!(extract(&g, 0), red_lut);
            assert_eq!(extract(&g, 1), blue_lut);
            assert_eq!(extract(&g, 2), red_lut);
            assert_eq!(extract(&g, 3), blue_lut);
        }
    }

    #[test]
    fn cancelled_modifier_suffixes_resolve_to_builtins_not_renamed_custom() {
        let red_lut = vec![[0, 0, 0, 255], [255, 0, 0, 255]];
        let blue_lut = vec![[0, 0, 0, 255], [0, 0, 255, 255]];
        for suffix in ["_r", "_s_r_s", "_r_r", "_s_s", "_r_s_R_S"] {
            let mut a = FigureSpec::subplots(1, 1);
            a.custom_colormaps
                .insert("Viridis".to_string(), blue_lut.clone());
            a.axes[0].add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0],
                nrows: 1,
                ncols: 2,
                extent: None,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                origin_lower: false,
                interpolation: crate::spec::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
            let mut b = FigureSpec::subplots(1, 1);
            b.custom_colormaps
                .insert("Viridis".to_string(), red_lut.clone());
            let ref_name = format!("Viridis{suffix}");
            b.axes[0].add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0],
                nrows: 1,
                ncols: 2,
                extent: None,
                colormap: ref_name.clone(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                origin_lower: false,
                interpolation: crate::spec::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
            let expected_a = a.resolve_colormap("Viridis").unwrap().lut;
            let expected_b = b.resolve_colormap(&ref_name).unwrap().lut;
            let comp = compose_h(&[&a, &b], None, &ComposeOptions::default()).unwrap();
            let cm_a = match &comp.axes[0].series[0] {
                SeriesSpec::Image { colormap, .. } => comp.resolve_colormap(colormap).unwrap().lut,
                _ => unreachable!(),
            };
            let cm_b = match &comp.axes[1].series[0] {
                SeriesSpec::Image { colormap, .. } => comp.resolve_colormap(colormap).unwrap().lut,
                _ => unreachable!(),
            };
            assert_eq!(cm_a, expected_a, "suffix={suffix}");
            assert_eq!(cm_b, expected_b, "suffix={suffix}");
        }
    }
}
