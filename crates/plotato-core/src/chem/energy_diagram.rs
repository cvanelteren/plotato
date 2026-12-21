//! Publication-ready reaction coordinate and potential energy surface (PES) diagrams in pure Rust.
//!
//! Emits standard [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`] primitives into
//! [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst, and interactive HTML render identically:
//! - Crisp thick horizontal level bars for reactants, intermediates, transition states, and products.
//! - Dashed, solid, or smooth zero-slope Hermite cubic spline connectors (textbook Gaussian / DFT
//!   PES look) with $C^1$ continuity at horizontal level endpoints.
//! - Auto-formatted numeric energy values and state labels with automatic deduplication for shared
//!   endpoints and 2D collision-avoidant vertical offsets when multiple pathways overlap.
//! - Optional double-headed vertical activation-barrier ($\Delta G^\ddagger$) and reaction-energy
//!   ($\Delta H$ / $\Delta G$) brackets with dashed witness lines.
//! - Clean left/bottom spines with hidden reaction-coordinate x-ticks and Plotato-standard math
//!   axis labels.

use super::{
    make_annotation, make_arrow, make_hline, make_line_series, trimmed_non_empty,
    validate_non_negative_finite, validate_positive_finite,
};
use crate::CoreError;
use crate::spec::AxesSpec;
use plotato_style::{Color, FontWeight, LineStyle, SpineVisibility, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};

fn default_pathway_linestyle() -> LineStyle {
    LineStyle::Solid
}

/// Connector geometry between consecutive states along an [`EnergyPathway`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConnectorStyle {
    /// Straight dashed segments linking adjacent level endpoints.
    #[default]
    Dashed,
    /// Straight solid segments linking adjacent level endpoints.
    Solid,
    /// Smooth Hermite cubic spline with zero slope at both level endpoints
    /// (textbook Gaussian / DFT potential energy surface profile).
    Smooth,
}

impl ConnectorStyle {
    /// Parse a connector style from a human-friendly name or shorthand.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "dashed" | "dash" | "--" => Ok(Self::Dashed),
            "solid" | "line" | "straight" | "-" => Ok(Self::Solid),
            "smooth" | "hermite" | "spline" | "cubic" | "pes" | "curve" => Ok(Self::Smooth),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid connector style {other:?}; expected 'dashed', 'solid', or 'smooth'"
            ))),
        }
    }
}

/// A single stationary point (reactant, intermediate, transition state, or product)
/// on a reaction coordinate energy diagram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyState {
    pub label: String,
    pub energy: f64,
    #[serde(default)]
    pub position: Option<f64>,
    #[serde(default)]
    pub color: Option<Color>,
    #[serde(default)]
    pub sublabel: Option<String>,
    #[serde(default)]
    pub is_transition_state: bool,
}

impl EnergyState {
    /// Construct a minimum/ground state with a label and energy value.
    pub fn new(label: impl Into<String>, energy: f64) -> Self {
        Self {
            label: label.into(),
            energy,
            position: None,
            color: None,
            sublabel: None,
            is_transition_state: false,
        }
    }

    /// Construct a transition state (`is_transition_state = true`) with a label and energy value.
    pub fn transition_state(label: impl Into<String>, energy: f64) -> Self {
        Self {
            label: label.into(),
            energy,
            position: None,
            color: None,
            sublabel: None,
            is_transition_state: true,
        }
    }

    /// Set an explicit reaction-coordinate x-position for this state.
    pub fn with_position(mut self, position: f64) -> Self {
        self.position = Some(position);
        self
    }

    /// Override the color of this individual energy level bar and its text.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Attach a secondary sublabel (rendered beneath the primary state label).
    pub fn with_sublabel(mut self, sublabel: impl Into<String>) -> Self {
        let s = sublabel.into();
        if !s.trim().is_empty() {
            self.sublabel = Some(s);
        }
        self
    }

    /// Explicitly mark or unmark this state as a transition state.
    pub fn as_transition_state(mut self, is_ts: bool) -> Self {
        self.is_transition_state = is_ts;
        self
    }
}

/// An ordered sequence of stationary states forming one reaction pathway
/// (e.g., uncatalyzed vs. catalyzed route).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyPathway {
    #[serde(default)]
    pub name: Option<String>,
    pub states: Vec<EnergyState>,
    #[serde(default)]
    pub color: Option<Color>,
    #[serde(default = "default_pathway_linestyle")]
    pub linestyle: LineStyle,
}

impl EnergyPathway {
    /// Construct an unnamed pathway with solid default line style.
    pub fn new(states: Vec<EnergyState>) -> Self {
        Self {
            name: None,
            states,
            color: None,
            linestyle: LineStyle::Solid,
        }
    }

    /// Attach a pathway legend name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        let s = name.into();
        if !s.trim().is_empty() {
            self.name = Some(s);
        }
        self
    }

    /// Override the color for all levels and connectors in this pathway.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Override the line style used for this pathway's connectors.
    pub fn with_linestyle(mut self, linestyle: LineStyle) -> Self {
        self.linestyle = linestyle;
        self
    }
}

/// Vertical double-headed bracket measuring the energy difference ($\Delta G^\ddagger$,
/// $\Delta H$, $\Delta G$) between two states of a pathway.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnergyBracket {
    pub from_state: usize,
    pub to_state: usize,
    #[serde(default)]
    pub pathway: usize,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub x_offset: f64,
}

impl EnergyBracket {
    /// Construct a vertical energy bracket on pathway `0` from `from_state` to `to_state`.
    pub fn new(from_state: usize, to_state: usize) -> Self {
        Self {
            from_state,
            to_state,
            pathway: 0,
            label: None,
            x_offset: 0.0,
        }
    }

    /// Target a specific pathway index.
    pub fn with_pathway(mut self, pathway: usize) -> Self {
        self.pathway = pathway;
        self
    }

    /// Attach a custom bracket label (overrides auto-formatted $\Delta G^\ddagger$ / $\Delta G$).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }

    /// Shift the bracket horizontally relative to `to_state`'s x-coordinate.
    pub fn with_x_offset(mut self, x_offset: f64) -> Self {
        self.x_offset = x_offset;
        self
    }
}

/// Configuration for [`apply_energy_diagram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnergyDiagramConfig {
    /// Connector geometry between consecutive states (default [`ConnectorStyle::Dashed`]).
    pub connector_style: ConnectorStyle,
    /// Horizontal width of each energy level bar in reaction-coordinate units (default `0.42`).
    pub level_width: f64,
    /// Stroke width in pt for horizontal energy level bars (default `3.2`).
    pub level_linewidth: f64,
    /// Stroke width in pt for connectors between consecutive states (default `1.35`).
    pub connector_linewidth: f64,
    /// Opacity in `[0.0, 1.0]` for connector lines (default `0.85`).
    pub connector_alpha: f32,
    /// Sample count per Hermite cubic spline when `connector_style == Smooth` (default `32`).
    pub smooth_samples: usize,
    /// Display auto-formatted numeric energy values near each level (default `true`).
    pub show_values: bool,
    /// Display state labels and optional sublabels (default `true`).
    pub show_labels: bool,
    /// Decimal places for auto-formatted energy values (default `1`).
    pub value_decimals: usize,
    /// Prefix positive non-zero values with `+` when `true` (default `false`).
    pub show_sign: bool,
    /// Optional energy unit string used in default y-axis and bracket labels (default `Some("kcal/mol")`).
    pub units: Option<String>,
    /// Quantity title for the default y-axis label (default `"Relative free energy"`).
    pub energy_label: String,
    /// Math symbol (without `$`) used inside parentheses in default y-axis and bracket labels
    /// (default `r"\Delta G"`).
    pub energy_symbol: String,
    /// Font size in pt for state labels (default `8.5`).
    pub label_fontsize: f64,
    /// Font size in pt for numeric energy values (default `8.0`).
    pub value_fontsize: f64,
    /// Font size in pt for vertical bracket annotations (default `8.0`).
    pub bracket_fontsize: f64,
    /// Optional activation-barrier and reaction-energy vertical brackets.
    pub brackets: Vec<EnergyBracket>,
    /// Optional override color for all brackets (defaults to the target pathway color).
    pub bracket_color: Option<Color>,
    /// Stroke width in pt for bracket shafts (default `1.0`).
    pub bracket_linewidth: f64,
    /// Arrowhead length in pt for bracket double-headed arrows (default `5.5`).
    pub bracket_head_size: f64,
    /// Draw a subtle dashed zero-energy reference line when `true` (default `false`).
    pub show_zero_line: bool,
    /// Automatically append `$^\ddagger$` to transition-state labels lacking a dagger (default `true`).
    pub show_transition_state_dagger: bool,
    /// Attach each named pathway once to the axes legend (default `true`).
    pub show_legend: bool,
    /// Apply clean left/bottom spines and hidden reaction-coordinate x-ticks (default `true`).
    pub clean_axes: bool,
    /// Base z-order for emitted level and connector series.
    pub zorder: Option<i32>,
}

impl Default for EnergyDiagramConfig {
    fn default() -> Self {
        Self {
            connector_style: ConnectorStyle::Dashed,
            level_width: 0.42,
            level_linewidth: 3.2,
            connector_linewidth: 1.35,
            connector_alpha: 0.85,
            smooth_samples: 32,
            show_values: true,
            show_labels: true,
            value_decimals: 1,
            show_sign: false,
            units: Some("kcal/mol".to_string()),
            energy_label: "Relative free energy".to_string(),
            energy_symbol: r"\Delta G".to_string(),
            label_fontsize: 8.5,
            value_fontsize: 8.0,
            bracket_fontsize: 8.0,
            brackets: Vec::new(),
            bracket_color: None,
            bracket_linewidth: 1.0,
            bracket_head_size: 5.5,
            show_zero_line: false,
            show_transition_state_dagger: true,
            show_legend: true,
            clean_axes: true,
            zorder: None,
        }
    }
}

/// Evaluate a cubic Hermite spline from `(x0, y0)` to `(x1, y1)` with zero slope
/// ($dy/dx = 0$) at both endpoints:
/// $$y(t) = y_0 + (y_1 - y_0)\,(3t^2 - 2t^3), \quad t \in [0, 1].$$
///
/// Guarantees exact endpoint interpolation, $C^1$ horizontal tangency at both level
/// bars, midpoint inflection symmetry, and strict monotonicity without overshoot.
/// Enforces at least 4 samples so the cubic S-curve curvature is always represented.
/// Returns empty vectors when any coordinate is non-finite or both endpoints coincide,
/// and a 2-point vertical segment when `x0 == x1` with `y0 != y1`.
pub fn hermite_connector(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    n_samples: usize,
) -> (Vec<f64>, Vec<f64>) {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return (Vec::new(), Vec::new());
    }
    let dx = x1 - x0;
    let dy = y1 - y0;
    if dx.abs() <= 1e-12 {
        if dy.abs() <= 1e-12 {
            return (Vec::new(), Vec::new());
        }
        return (vec![x0, x1], vec![y0, y1]);
    }
    let n = n_samples.max(4);
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let denom = (n - 1) as f64;
    for i in 0..n {
        let t = (i as f64) / denom;
        let s = t * t * (3.0 - 2.0 * t);
        xs.push(x0 + dx * t);
        ys.push(y0 + dy * s);
    }
    (xs, ys)
}

/// Format an energy value cleanly with `-0.0` normalization and optional `+` sign.
fn format_energy_value(val: f64, decimals: usize, show_sign: bool) -> String {
    let prec = decimals.min(8);
    let thresh = 0.5 * 10_f64.powi(-(prec as i32));
    let clean = if val.abs() < thresh { 0.0 } else { val };
    if show_sign && clean > 0.0 {
        format!("+{clean:.prec$}")
    } else {
        format!("{clean:.prec$}")
    }
}

/// Build the display text for a state's label (appending `$^\ddagger$` for transition
/// states when appropriate, and placing an optional sublabel on a second line).
fn format_state_label(state: &EnergyState, show_ts_dagger: bool) -> Option<String> {
    let main_raw = state.label.trim();
    let sub_raw = trimmed_non_empty(state.sublabel.as_deref());

    let main = if main_raw.is_empty() {
        String::new()
    } else if state.is_transition_state
        && show_ts_dagger
        && !main_raw.contains('‡')
        && !main_raw.contains(r"\ddagger")
    {
        format!(r"{main_raw}$^\ddagger$")
    } else {
        main_raw.to_string()
    };

    match (main.is_empty(), sub_raw) {
        (true, None) => None,
        (true, Some(sub)) => Some(sub.to_string()),
        (false, None) => Some(main),
        (false, Some(sub)) => Some(format!("{main}\n{sub}")),
    }
}

/// Resolved finite state coordinates and metadata for rendering and collision avoidance.
struct ResolvedState<'a> {
    pathway_idx: usize,
    state_idx: usize,
    x: f64,
    y: f64,
    color: Color,
    state: &'a EnergyState,
}

/// Axis-aligned data-space bounding box of a placed text annotation.
#[derive(Debug, Clone, Copy)]
struct PlacedBox {
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
}

impl PlacedBox {
    fn overlaps(&self, other: &Self, pad_x: f64, pad_y: f64) -> bool {
        self.x_lo - pad_x < other.x_hi
            && self.x_hi + pad_x > other.x_lo
            && self.y_lo - pad_y < other.y_hi
            && self.y_hi + pad_y > other.y_lo
    }

    fn overlap_area(&self, other: &Self, pad_x: f64, pad_y: f64) -> f64 {
        let ox =
            ((self.x_hi + pad_x).min(other.x_hi) - (self.x_lo - pad_x).max(other.x_lo)).max(0.0);
        let oy =
            ((self.y_hi + pad_y).min(other.y_hi) - (self.y_lo - pad_y).max(other.y_lo)).max(0.0);
        ox * oy
    }
}

/// Horizontal level bar footprint in data coordinates for collision avoidance.
#[derive(Debug, Clone, Copy)]
struct LevelBarBox {
    pathway_idx: usize,
    state_idx: usize,
    x_lo: f64,
    x_hi: f64,
    y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerticalSide {
    Above,
    Below,
}

/// Estimate the approximate data-coordinate width and height of an annotation string.
fn estimate_box_size(
    text: &str,
    font_size: f64,
    x_span: f64,
    y_span: f64,
    level_width: f64,
) -> (f64, f64) {
    let lines: Vec<&str> = text.lines().collect();
    let n_lines = lines.len().max(1);
    let max_chars = lines
        .iter()
        .map(|line| {
            // Count rough visible glyphs rather than raw LaTeX command characters.
            let stripped = line
                .replace(r"\ddagger", "‡")
                .replace(r"\Delta", "Δ")
                .replace(['$', '{', '}', '^', '_'], "");
            stripped.chars().count()
        })
        .max()
        .unwrap_or(1)
        .max(1);

    let est_w = ((max_chars as f64) * 0.015 * x_span * (font_size / 8.5))
        .max(0.55 * level_width)
        .min(0.45 * x_span.max(level_width * 2.5));
    let est_h = (n_lines as f64) * 0.052 * y_span * (font_size / 8.5);
    (est_w, est_h)
}

fn make_aligned_box(
    x: f64,
    anchor_y: f64,
    align: TextAlign,
    valign: TextVAlign,
    w: f64,
    h: f64,
) -> PlacedBox {
    let (x_lo, x_hi) = match align {
        TextAlign::Left => (x, x + w),
        TextAlign::Right => (x - w, x),
        TextAlign::Center => (x - 0.5 * w, x + 0.5 * w),
    };
    let (y_lo, y_hi) = match valign {
        TextVAlign::Bottom => (anchor_y, anchor_y + h),
        TextVAlign::Top => (anchor_y - h, anchor_y),
        TextVAlign::Center | TextVAlign::Baseline => (anchor_y - 0.5 * h, anchor_y + 0.5 * h),
    };
    PlacedBox {
        x_lo,
        x_hi,
        y_lo,
        y_hi,
    }
}

/// Evaluate whether `cand_box` collides with any placed text box or horizontal level bar,
/// returning `(collides, overlap_penalty)`.
fn evaluate_box_collision(
    cand_box: PlacedBox,
    skip_bar: Option<(usize, usize)>,
    pad_x: f64,
    pad_y: f64,
    bar_clearance: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> (bool, f64) {
    let mut text_overlap = 0.0;
    let mut collides = false;
    for prev in placed {
        if cand_box.overlaps(prev, pad_x, pad_y) {
            collides = true;
            text_overlap += cand_box.overlap_area(prev, pad_x, pad_y);
        }
    }

    let mut bar_penalty = 0.0;
    for bar in bars {
        if skip_bar == Some((bar.pathway_idx, bar.state_idx)) {
            continue;
        }
        if cand_box.x_lo - pad_x < bar.x_hi
            && cand_box.x_hi + pad_x > bar.x_lo
            && cand_box.y_lo - bar_clearance < bar.y
            && cand_box.y_hi + bar_clearance > bar.y
        {
            collides = true;
            bar_penalty += (cand_box.x_hi.min(bar.x_hi) - cand_box.x_lo.max(bar.x_lo)).max(0.0)
                * bar_clearance;
        }
    }

    (collides, text_overlap + bar_penalty)
}

/// Shared candidate evaluator for 2D collision-avoidant text placement.
/// Returns the first non-colliding candidate, or the minimum-overlap fallback.
#[allow(clippy::too_many_arguments)]
fn select_best_candidate<A: Copy>(
    candidates: &[(f64, f64, A)],
    to_box: impl Fn(f64, f64, A) -> PlacedBox,
    skip_bar: Option<(usize, usize)>,
    pad_x: f64,
    pad_y: f64,
    bar_clearance: f64,
    x_span: f64,
    y_span: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> Option<(f64, f64, A, PlacedBox)> {
    let mut best: Option<(f64, f64, f64, A, PlacedBox)> = None;
    for (idx, &(cand_x, cand_y, attr)) in candidates.iter().enumerate() {
        let cand_box = to_box(cand_x, cand_y, attr);
        let (collides, penalty) = evaluate_box_collision(
            cand_box,
            skip_bar,
            pad_x,
            pad_y,
            bar_clearance,
            placed,
            bars,
        );
        if !collides {
            return Some((cand_x, cand_y, attr, cand_box));
        }
        let score = penalty + (idx as f64) * 1e-6 * x_span * y_span;
        if best.is_none_or(|(best_score, _, _, _, _)| score < best_score) {
            best = Some((score, cand_x, cand_y, attr, cand_box));
        }
    }
    best.map(|(_, x, y, a, b)| (x, y, a, b))
}

/// Choose a collision-free `(x, y, valign, box)` near `(anchor_x, level_y)` preferring
/// `preferred_side` with side-specific base offsets.
#[allow(clippy::too_many_arguments)]
fn place_with_collision_avoidance(
    anchor_x: f64,
    level_y: f64,
    pathway_idx: usize,
    state_idx: usize,
    preferred_side: VerticalSide,
    preferred_offset_y: f64,
    alt_offset_y: f64,
    box_w: f64,
    box_h: f64,
    x_span: f64,
    y_span: f64,
    level_width: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> (f64, f64, TextVAlign, PlacedBox) {
    let pad_x = (0.01 * box_w).max(0.005 * level_width);
    let pad_y = 0.014 * y_span;
    let bar_clearance = 0.022 * y_span;
    let step_y = (box_h + pad_y * 1.2).max(0.055 * y_span);
    let step_x = (0.55 * box_w + pad_x).max(0.35 * level_width);

    let sides = [
        preferred_side,
        match preferred_side {
            VerticalSide::Above => VerticalSide::Below,
            VerticalSide::Below => VerticalSide::Above,
        },
    ];
    let side_y_va = |side: VerticalSide, k: usize| -> (f64, TextVAlign) {
        let base = if side == preferred_side {
            preferred_offset_y
        } else {
            alt_offset_y
        };
        let shift = base + (k as f64) * step_y;
        match side {
            VerticalSide::Above => (level_y + shift, TextVAlign::Bottom),
            VerticalSide::Below => (level_y - shift, TextVAlign::Top),
        }
    };

    let max_k = (placed.len() + bars.len()).clamp(8, 24);
    let mut candidates = Vec::with_capacity(64);
    let push_col =
        |cands: &mut Vec<(f64, f64, TextVAlign)>, cx: f64, ks: std::ops::RangeInclusive<usize>| {
            for k in ks {
                for side in sides {
                    let (y, va) = side_y_va(side, k);
                    cands.push((cx, y, va));
                }
            }
        };

    // Phase 1: Centered vertical slots near the bar.
    push_col(&mut candidates, anchor_x, 0..=4);
    // Phase 2: 2D horizontal nudges around anchor_x.
    for hx in 1..=3 {
        let dx = (hx as f64) * step_x;
        push_col(&mut candidates, anchor_x + dx, 0..=3);
        push_col(&mut candidates, anchor_x - dx, 0..=3);
    }
    // Phase 3: Extended vertical slots and wider horizontal nudges.
    push_col(&mut candidates, anchor_x, 5..=max_k);
    for hx in 4..=6 {
        let dx = (hx as f64) * step_x;
        push_col(&mut candidates, anchor_x + dx, 0..=4);
        push_col(&mut candidates, anchor_x - dx, 0..=4);
    }

    select_best_candidate(
        &candidates,
        |cx, cy, va| make_aligned_box(cx, cy, TextAlign::Center, va, box_w, box_h),
        Some((pathway_idx, state_idx)),
        pad_x,
        pad_y,
        bar_clearance,
        x_span,
        y_span,
        placed,
        bars,
    )
    .unwrap_or_else(|| {
        let (y, va) = side_y_va(preferred_side, 0);
        (
            anchor_x,
            y,
            va,
            make_aligned_box(anchor_x, y, TextAlign::Center, va, box_w, box_h),
        )
    })
}

/// Choose a collision-free `(x, y, align, box)` for a vertical [`EnergyBracket`] annotation
/// near `(x_bracket, y_mid)`, checking against all placed text boxes and level bars.
#[allow(clippy::too_many_arguments)]
fn place_bracket_label_with_collision_avoidance(
    x_bracket: f64,
    y_mid: f64,
    prefer_left: bool,
    box_w: f64,
    box_h: f64,
    x_span: f64,
    y_span: f64,
    level_width: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> (f64, f64, TextAlign, PlacedBox) {
    let dx_label = 0.032 * x_span;
    let pad_x = (0.01 * box_w).max(0.005 * level_width);
    let pad_y = 0.014 * y_span;
    let bar_clearance = 0.022 * y_span;
    let step_y = (box_h + pad_y * 1.2).max(0.055 * y_span);
    let step_x = (0.35 * box_w + pad_x).max(0.25 * level_width);

    let side_anchor = |on_left: bool, extra_dx: f64| -> (f64, TextAlign) {
        if on_left {
            (x_bracket - dx_label - extra_dx, TextAlign::Right)
        } else {
            (x_bracket + dx_label + extra_dx, TextAlign::Left)
        }
    };

    let sides = [prefer_left, !prefer_left];
    let max_k = (placed.len() + bars.len()).clamp(8, 20);
    let mut candidates = Vec::with_capacity(64);
    let push_band =
        |cands: &mut Vec<(f64, f64, TextAlign)>, cx: f64, align: TextAlign, max_step: usize| {
            cands.push((cx, y_mid, align));
            for k in 1..=max_step {
                let dy = (k as f64) * step_y;
                cands.push((cx, y_mid + dy, align));
                cands.push((cx, y_mid - dy, align));
            }
        };

    // Phase 1 & 2: Preferred side then opposite side at y_mid + vertical shifts.
    let (pref_x, pref_align) = side_anchor(prefer_left, 0.0);
    push_band(&mut candidates, pref_x, pref_align, 4);
    let (alt_x, alt_align) = side_anchor(!prefer_left, 0.0);
    push_band(&mut candidates, alt_x, alt_align, 4);

    // Phase 3: Horizontal outward nudges on preferred then opposite side.
    for hx in 1..=4 {
        let extra_dx = (hx as f64) * step_x;
        for on_left in sides {
            let (cx, align) = side_anchor(on_left, extra_dx);
            push_band(&mut candidates, cx, align, 3);
        }
    }

    // Phase 4: Extended vertical shifts on both sides.
    for k in 5..=max_k {
        let dy = (k as f64) * step_y;
        for on_left in sides {
            let (cx, align) = side_anchor(on_left, 0.0);
            candidates.push((cx, y_mid + dy, align));
            candidates.push((cx, y_mid - dy, align));
        }
    }

    select_best_candidate(
        &candidates,
        |cx, cy, align| make_aligned_box(cx, cy, align, TextVAlign::Center, box_w, box_h),
        None,
        pad_x,
        pad_y,
        bar_clearance,
        x_span,
        y_span,
        placed,
        bars,
    )
    .unwrap_or_else(|| {
        let b = make_aligned_box(pref_x, y_mid, pref_align, TextVAlign::Center, box_w, box_h);
        (pref_x, y_mid, pref_align, b)
    })
}

/// Validate [`EnergyDiagramConfig`] numeric parameters before emitting any primitives.
fn validate_config(cfg: &EnergyDiagramConfig) -> Result<(), CoreError> {
    validate_positive_finite("energy_diagram level_width", cfg.level_width)?;
    validate_positive_finite("energy_diagram level_linewidth", cfg.level_linewidth)?;
    validate_non_negative_finite(
        "energy_diagram connector_linewidth",
        cfg.connector_linewidth,
    )?;
    if !cfg.connector_alpha.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "energy_diagram connector_alpha must be finite, got {}",
            cfg.connector_alpha
        )));
    }
    if cfg.smooth_samples < 4 {
        return Err(CoreError::InvalidSpec(format!(
            "energy_diagram smooth_samples must be >= 4, got {}",
            cfg.smooth_samples
        )));
    }
    validate_non_negative_finite("energy_diagram bracket_linewidth", cfg.bracket_linewidth)?;
    validate_non_negative_finite("energy_diagram bracket_head_size", cfg.bracket_head_size)?;
    validate_positive_finite("energy_diagram label_fontsize", cfg.label_fontsize)?;
    validate_positive_finite("energy_diagram value_fontsize", cfg.value_fontsize)?;
    validate_positive_finite("energy_diagram bracket_fontsize", cfg.bracket_fontsize)?;
    Ok(())
}

/// Emit a publication-ready reaction coordinate / potential energy surface diagram into `ax`.
///
/// Draws thick horizontal level bars for each finite state, connects consecutive states within
/// each pathway using [`ConnectorStyle::Dashed`], [`ConnectorStyle::Solid`], or
/// [`ConnectorStyle::Smooth`] (zero-slope Hermite cubic spline), places auto-formatted energy
/// values and state labels with deduplication and collision-avoidant offsets, renders optional
/// double-headed vertical [`EnergyBracket`] annotations, and configures clean left/bottom spines
/// with hidden reaction-coordinate x-ticks.
pub fn apply_energy_diagram(
    ax: &mut AxesSpec,
    pathways: &[EnergyPathway],
    cfg: &EnergyDiagramConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    validate_config(cfg)?;

    // Validate all bracket indices and x-offsets up front before mutating `ax`.
    for (b_idx, br) in cfg.brackets.iter().enumerate() {
        if !br.x_offset.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "energy_diagram bracket[{b_idx}] x_offset must be finite, got {}",
                br.x_offset
            )));
        }
        let Some(pw) = pathways.get(br.pathway) else {
            return Err(CoreError::InvalidSpec(format!(
                "energy_diagram bracket[{b_idx}] references pathway {} out of bounds (len={})",
                br.pathway,
                pathways.len()
            )));
        };
        if br.from_state >= pw.states.len() || br.to_state >= pw.states.len() {
            return Err(CoreError::InvalidSpec(format!(
                "energy_diagram bracket[{b_idx}] state indices ({}, {}) out of bounds for pathway {} (len={})",
                br.from_state,
                br.to_state,
                br.pathway,
                pw.states.len()
            )));
        }
    }

    if pathways.is_empty() {
        return Ok(());
    }

    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle).clone();
    let base_cycle_idx = ax.series.len();
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let hw = 0.5 * cfg.level_width;
    let conn_alpha = cfg.connector_alpha.clamp(0.0, 1.0);

    // Resolve per-pathway colors and collect finite states while preserving original indices.
    let mut pathway_colors: Vec<Color> = Vec::with_capacity(pathways.len());
    let mut auto_color_idx = 0usize;
    let mut resolved_per_pathway: Vec<Vec<ResolvedState<'_>>> = Vec::with_capacity(pathways.len());
    let mut all_bars: Vec<LevelBarBox> = Vec::new();

    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;

    for (p_idx, pw) in pathways.iter().enumerate() {
        let p_col = pw.color.unwrap_or_else(|| {
            let c = cycle.color_at(base_cycle_idx + auto_color_idx);
            auto_color_idx += 1;
            c
        });
        pathway_colors.push(p_col);

        let mut states_out = Vec::with_capacity(pw.states.len());
        for (s_idx, st) in pw.states.iter().enumerate() {
            if !st.energy.is_finite() {
                continue;
            }
            let x = match st.position {
                Some(pos) if pos.is_finite() => pos,
                Some(_) => continue,
                None => s_idx as f64,
            };
            let y = st.energy;
            let st_col = st.color.unwrap_or(p_col);

            x_min = x_min.min(x - hw);
            x_max = x_max.max(x + hw);
            y_min = y_min.min(y);
            y_max = y_max.max(y);

            all_bars.push(LevelBarBox {
                pathway_idx: p_idx,
                state_idx: s_idx,
                x_lo: x - hw,
                x_hi: x + hw,
                y,
            });
            states_out.push(ResolvedState {
                pathway_idx: p_idx,
                state_idx: s_idx,
                x,
                y,
                color: st_col,
                state: st,
            });
        }
        resolved_per_pathway.push(states_out);
    }

    if all_bars.is_empty() {
        return Ok(());
    }

    let x_span = (x_max - x_min).max(1.0);
    let raw_y_span = y_max - y_min;
    let y_span = if raw_y_span > 1e-12 {
        raw_y_span.max(1e-6)
    } else {
        1.0
    };
    let y_dedup_tol = (1e-6 * y_span).clamp(1e-12, 1e-6);
    let y_eps = (1e-9 * y_span).clamp(1e-12, 1e-9);

    // Optional subtle zero-energy reference line.
    if cfg.show_zero_line {
        ax.patches.push(make_hline(
            0.0,
            theme.axes_edgecolor,
            0.8,
            LineStyle::Dashed,
            0.45,
            base_z - 1,
        ));
    }

    // 1. Emit connectors behind level bars so thick level bars cleanly cap connector endpoints.
    if cfg.connector_linewidth > 0.0 {
        for (p_idx, pw) in pathways.iter().enumerate() {
            let states = &resolved_per_pathway[p_idx];
            if states.len() < 2 {
                continue;
            }
            let p_col = pathway_colors[p_idx];
            let conn_style = match cfg.connector_style {
                ConnectorStyle::Dashed if pw.linestyle == LineStyle::Solid => LineStyle::Dashed,
                _ => pw.linestyle,
            };
            if conn_style == LineStyle::None {
                continue;
            }

            for pair in states.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                let dx_centers = b.x - a.x;
                let (cx, cy) = if dx_centers.abs() - 2.0 * hw > 1e-12 {
                    let (x0, x1) = if dx_centers > 0.0 {
                        (a.x + hw, b.x - hw)
                    } else {
                        (a.x - hw, b.x + hw)
                    };
                    match cfg.connector_style {
                        ConnectorStyle::Smooth => {
                            hermite_connector(x0, a.y, x1, b.y, cfg.smooth_samples)
                        }
                        ConnectorStyle::Dashed | ConnectorStyle::Solid => {
                            (vec![x0, x1], vec![a.y, b.y])
                        }
                    }
                } else {
                    if (b.y - a.y).abs() <= y_eps {
                        continue;
                    }
                    let x_join = 0.5 * (a.x + b.x);
                    (vec![x_join, x_join], vec![a.y, b.y])
                };

                if cx.len() >= 2 {
                    ax.series.push(make_line_series(
                        cx,
                        cy,
                        p_col,
                        cfg.connector_linewidth,
                        conn_style,
                        conn_alpha,
                        None,
                        base_z,
                    ));
                }
            }
        }
    }

    // 2. Emit crisp thick horizontal level bars for every finite state.
    for (p_idx, pw) in pathways.iter().enumerate() {
        let mut legend_name = cfg
            .show_legend
            .then(|| trimmed_non_empty(pw.name.as_deref()).map(ToString::to_string))
            .flatten();

        for st in &resolved_per_pathway[p_idx] {
            ax.series.push(make_line_series(
                vec![st.x - hw, st.x + hw],
                vec![st.y, st.y],
                st.color,
                cfg.level_linewidth,
                LineStyle::Solid,
                1.0,
                legend_name.take(),
                base_z + 2 + (p_idx as i32),
            ));
        }
    }

    // 3. Emit auto-formatted energy values and state labels with deduplication and collision avoidance.
    let mut placed_boxes: Vec<PlacedBox> = Vec::new();
    let mut seen_values: Vec<(f64, f64, String, VerticalSide)> = Vec::new();
    let mut seen_labels: Vec<(f64, f64, String)> = Vec::new();
    let mut bounds = (x_min, x_max, y_min, y_max);
    let record_box =
        |bounds: &mut (f64, f64, f64, f64), placed: &mut Vec<PlacedBox>, pbox: PlacedBox| {
            bounds.0 = bounds.0.min(pbox.x_lo);
            bounds.1 = bounds.1.max(pbox.x_hi);
            bounds.2 = bounds.2.min(pbox.y_lo);
            bounds.3 = bounds.3.max(pbox.y_hi);
            placed.push(pbox);
        };

    let base_val_offset = 0.028 * y_span;
    let base_lbl_offset = 0.032 * y_span;

    for states in &resolved_per_pathway {
        for (local_i, st) in states.iter().enumerate() {
            let prev_y = local_i.checked_sub(1).map(|i| states[i].y);
            let next_y = states.get(local_i + 1).map(|s| s.y);
            let is_peak = st.state.is_transition_state
                || matches!((prev_y, next_y), (Some(py), Some(ny)) if st.y > py && st.y > ny);

            let mut val_side: Option<VerticalSide> = None;
            if cfg.show_values {
                let val_text = format_energy_value(st.y, cfg.value_decimals, cfg.show_sign);
                if let Some((_, _, _, side)) = seen_values.iter().find(|(sx, sy, txt, _)| {
                    (sx - st.x).abs() < 1e-6 && (sy - st.y).abs() < y_dedup_tol && txt == &val_text
                }) {
                    val_side = Some(*side);
                } else {
                    let (bw, bh) = estimate_box_size(
                        &val_text,
                        cfg.value_fontsize,
                        x_span,
                        y_span,
                        cfg.level_width,
                    );
                    let (ax_pos, ay, valign, pbox) = place_with_collision_avoidance(
                        st.x,
                        st.y,
                        st.pathway_idx,
                        st.state_idx,
                        VerticalSide::Above,
                        base_val_offset,
                        base_val_offset,
                        bw,
                        bh,
                        x_span,
                        y_span,
                        cfg.level_width,
                        &placed_boxes,
                        &all_bars,
                    );
                    let placed_side = match valign {
                        TextVAlign::Top => VerticalSide::Below,
                        _ => VerticalSide::Above,
                    };
                    val_side = Some(placed_side);
                    seen_values.push((st.x, st.y, val_text.clone(), placed_side));
                    record_box(&mut bounds, &mut placed_boxes, pbox);
                    ax.annotations.push(make_annotation(
                        val_text,
                        (ax_pos, ay),
                        st.color,
                        cfg.value_fontsize,
                        TextAlign::Center,
                        valign,
                        FontWeight::Medium,
                        false,
                    ));
                }
            }

            if cfg.show_labels
                && let Some(lbl_text) =
                    format_state_label(st.state, cfg.show_transition_state_dagger)
                && !seen_labels.iter().any(|(sx, sy, txt)| {
                    (sx - st.x).abs() < 1e-6 && (sy - st.y).abs() < y_dedup_tol && txt == &lbl_text
                })
            {
                seen_labels.push((st.x, st.y, lbl_text.clone()));
                let (bw, bh) = estimate_box_size(
                    &lbl_text,
                    cfg.label_fontsize,
                    x_span,
                    y_span,
                    cfg.level_width,
                );
                let extra = if cfg.show_values {
                    0.062 * y_span * (cfg.value_fontsize / 8.0)
                } else {
                    0.0
                };
                let above_offset = base_lbl_offset
                    + if val_side == Some(VerticalSide::Above) {
                        extra
                    } else {
                        0.0
                    };
                let below_offset = base_lbl_offset
                    + if val_side == Some(VerticalSide::Below) {
                        extra
                    } else {
                        0.0
                    };
                let (pref_side, pref_offset, alt_offset) = if is_peak {
                    (VerticalSide::Above, above_offset, below_offset)
                } else {
                    (VerticalSide::Below, below_offset, above_offset)
                };
                let (ax_pos, ay, valign, pbox) = place_with_collision_avoidance(
                    st.x,
                    st.y,
                    st.pathway_idx,
                    st.state_idx,
                    pref_side,
                    pref_offset,
                    alt_offset,
                    bw,
                    bh,
                    x_span,
                    y_span,
                    cfg.level_width,
                    &placed_boxes,
                    &all_bars,
                );
                record_box(&mut bounds, &mut placed_boxes, pbox);
                let weight = if st.state.is_transition_state {
                    FontWeight::Bold
                } else {
                    FontWeight::Normal
                };
                ax.annotations.push(make_annotation(
                    lbl_text,
                    (ax_pos, ay),
                    theme.label_color,
                    cfg.label_fontsize,
                    TextAlign::Center,
                    valign,
                    weight,
                    false,
                ));
            }
        }
    }

    // 4. Emit vertical double-headed energy brackets (e.g. DeltaG‡, DeltaH).
    for br in &cfg.brackets {
        let states = &resolved_per_pathway[br.pathway];
        let (Some(from_st), Some(to_st)) = (
            states.iter().find(|s| s.state_idx == br.from_state),
            states.iter().find(|s| s.state_idx == br.to_state),
        ) else {
            continue;
        };

        let x_bracket = to_st.x + br.x_offset;
        let (y_from, y_to) = (from_st.y, to_st.y);
        let b_col = cfg.bracket_color.unwrap_or(pathway_colors[br.pathway]);

        // Emit subtle dashed horizontal witness lines from state level bars to x_bracket.
        let guide_lw = (cfg.bracket_linewidth * 0.75).max(0.55);
        for &(sx, sy) in &[(from_st.x, y_from), (to_st.x, y_to)] {
            let edge_x = if x_bracket > sx + hw {
                Some(sx + hw)
            } else if x_bracket < sx - hw {
                Some(sx - hw)
            } else {
                None
            };
            if let Some(ex) = edge_x {
                ax.series.push(make_line_series(
                    vec![ex, x_bracket],
                    vec![sy, sy],
                    b_col,
                    guide_lw,
                    LineStyle::Dashed,
                    0.55,
                    None,
                    base_z + 1,
                ));
            }
        }

        // Emit double-headed vertical arrow meeting seamlessly at the midpoint.
        let y_mid = 0.5 * (y_from + y_to);
        if (y_to - y_from).abs() > y_eps && cfg.bracket_head_size > 0.0 {
            let head_len = cfg.bracket_head_size;
            let head_width = head_len * 0.72;
            for tip_y in [y_to, y_from] {
                ax.patches.push(make_arrow(
                    (x_bracket, tip_y),
                    (x_bracket, y_mid),
                    b_col,
                    cfg.bracket_linewidth,
                    head_len,
                    head_width,
                ));
            }
        }

        let label_text = if let Some(custom) = trimmed_non_empty(br.label.as_deref()) {
            custom.to_string()
        } else {
            let sym = cfg.energy_symbol.trim();
            let base_sym = if sym.is_empty() { r"\Delta G" } else { sym };
            let math_sym = if to_st.state.is_transition_state {
                format!("${base_sym}^\\ddagger$")
            } else {
                format!("${base_sym}$")
            };
            let val_str = format_energy_value(y_to - y_from, cfg.value_decimals, false);
            match trimmed_non_empty(cfg.units.as_deref()) {
                Some(u) => format!("{math_sym} = {val_str} {u}"),
                None => format!("{math_sym} = {val_str}"),
            }
        };

        let (bw, bh) = estimate_box_size(
            &label_text,
            cfg.bracket_fontsize,
            x_span,
            y_span,
            cfg.level_width,
        );
        let (lbl_x, lbl_y, align, pbox) = place_bracket_label_with_collision_avoidance(
            x_bracket,
            y_mid,
            br.x_offset < 0.0,
            bw,
            bh,
            x_span,
            y_span,
            cfg.level_width,
            &placed_boxes,
            &all_bars,
        );
        bounds.0 = bounds.0.min(x_bracket);
        bounds.1 = bounds.1.max(x_bracket);
        record_box(&mut bounds, &mut placed_boxes, pbox);

        let mut ann = make_annotation(
            label_text,
            (lbl_x, lbl_y),
            b_col,
            cfg.bracket_fontsize,
            align,
            TextVAlign::Center,
            FontWeight::Medium,
            false,
        );
        ann.bbox_facecolor = Some(bg.with_alpha(0.85));
        ann.bbox_pad = 1.5;
        ax.annotations.push(ann);
    }

    // 5. Configure clean spines, hidden reaction-coordinate x-ticks, axis labels, and padded limits.
    if cfg.clean_axes {
        ax.config.spines.get_or_insert(SpineVisibility {
            left: true,
            right: false,
            top: false,
            bottom: true,
        });
        ax.config.xticks.get_or_insert_with(Vec::new);
        ax.config.xticklabels.get_or_insert_with(Vec::new);
        ax.config.minor_ticks_x.get_or_insert(false);
        ax.config.grid_x.get_or_insert(false);
    }

    ax.config
        .xlabel
        .get_or_insert_with(|| "Reaction coordinate".to_string());
    if ax.config.ylabel.is_none() {
        let title = match cfg.energy_label.trim() {
            "" => "Energy",
            t => t,
        };
        let sym = cfg.energy_symbol.trim();
        let unit = trimmed_non_empty(cfg.units.as_deref());
        let ylabel = match (sym.is_empty(), unit) {
            (false, Some(u)) => format!("{title} (${sym}$, {u})"),
            (false, None) => format!("{title} (${sym}$)"),
            (true, Some(u)) => format!("{title} ({u})"),
            (true, None) => title.to_string(),
        };
        ax.config.ylabel = Some(ylabel);
    }

    let (content_x_min, content_x_max, content_y_min, content_y_max) = bounds;
    if ax.config.xlim.is_none() {
        let x_pad = (0.10 * (content_x_max - content_x_min).max(1.0)).max(0.25 * cfg.level_width);
        let (lo, hi) = (content_x_min - x_pad, content_x_max + x_pad);
        if lo.is_finite() && hi.is_finite() && hi > lo {
            ax.config.xlim = Some((lo, hi));
        }
    }
    if ax.config.ylim.is_none() {
        let cy_span = (content_y_max - content_y_min).max(y_span);
        let (lo, hi) = (
            content_y_min - 0.12 * cy_span,
            content_y_max + 0.14 * cy_span,
        );
        if lo.is_finite() && hi.is_finite() && hi > lo {
            ax.config.ylim = Some((lo, hi));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::test_axes;
    use crate::spec::{PatchSpec, SeriesSpec};

    #[test]
    fn single_pathway_levels_connectors_labels_and_clean_axes() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let pathway = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_sublabel("Reactant"),
            EnergyState::transition_state("TS1", 18.4),
            EnergyState::new("P", -12.6).with_sublabel("Product"),
        ]);
        let cfg = EnergyDiagramConfig::default();

        apply_energy_diagram(&mut ax, &[pathway], &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        // 2 dashed connectors + 3 thick horizontal level bars = 5 Line series.
        assert_eq!(ax.series.len(), 5);

        let level_bars: Vec<_> = ax
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line {
                        linewidth,
                        linestyle: LineStyle::Solid,
                        ..
                    } if (*linewidth - cfg.level_linewidth).abs() < 1e-12
                )
            })
            .collect();
        assert_eq!(level_bars.len(), 3);

        let connectors: Vec<_> = ax
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line {
                        linestyle: LineStyle::Dashed,
                        ..
                    }
                )
            })
            .collect();
        assert_eq!(connectors.len(), 2);

        // Verify exact level coordinates and horizontal bar width.
        let expected_energies = [0.0, 18.4, -12.6];
        for (idx, (bar, &expected_e)) in level_bars.iter().zip(expected_energies.iter()).enumerate()
        {
            match bar {
                SeriesSpec::Line { x, y, .. } => {
                    assert_eq!(x.len(), 2);
                    assert_eq!(y.len(), 2);
                    assert!((y[0] - expected_e).abs() < 1e-12);
                    assert!((y[1] - expected_e).abs() < 1e-12);
                    assert!(((x[1] - x[0]) - cfg.level_width).abs() < 1e-12);
                    assert!((0.5 * (x[0] + x[1]) - idx as f64).abs() < 1e-12);
                }
                other => panic!("expected Line series for level bar, got {other:?}"),
            }
        }

        // Verify energy values and state labels (including TS dagger and sublabel).
        let texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(texts.contains(&"0.0"));
        assert!(texts.contains(&"18.4"));
        assert!(texts.contains(&"-12.6"));
        assert!(texts.contains(&r"TS1$^\ddagger$"));
        assert!(texts.contains(&"R\nReactant"));
        assert!(texts.contains(&"P\nProduct"));

        // Verify clean left/bottom spines, hidden x-ticks, and Plotato math axis labels.
        assert_eq!(
            ax.config.spines,
            Some(SpineVisibility {
                left: true,
                right: false,
                top: false,
                bottom: true,
            })
        );
        assert_eq!(ax.config.xticks, Some(Vec::new()));
        assert_eq!(ax.config.xticklabels, Some(Vec::new()));
        assert_eq!(ax.config.xlabel.as_deref(), Some("Reaction coordinate"));
        assert_eq!(
            ax.config.ylabel.as_deref(),
            Some(r"Relative free energy ($\Delta G$, kcal/mol)")
        );

        // Ensure no circular/middle dots anywhere in emitted text.
        for ann in &ax.annotations {
            assert!(!ann.text.contains('·'));
            assert!(!ann.text.contains('•'));
            assert!(!ann.text.contains('●'));
        }
    }

    #[test]
    fn catalytic_vs_uncatalyzed_multi_pathway_overlay_and_collision_avoidance() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        let uncatalyzed = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_position(0.0),
            EnergyState::transition_state("TS (uncat.)", 24.5).with_position(1.5),
            EnergyState::new("P", -10.0).with_position(3.0),
        ])
        .with_name("Uncatalyzed")
        .with_linestyle(LineStyle::Dashed);

        let catalyzed = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_position(0.0),
            EnergyState::transition_state("TS1", 11.2).with_position(1.0),
            EnergyState::new("Int", -2.4).with_position(1.5),
            EnergyState::transition_state("TS2", 9.8).with_position(2.0),
            EnergyState::new("P", -10.0).with_position(3.0),
        ])
        .with_name("Catalyzed")
        .with_linestyle(LineStyle::Solid);

        let cfg = EnergyDiagramConfig {
            connector_style: ConnectorStyle::Smooth,
            ..Default::default()
        };

        apply_energy_diagram(&mut ax, &[uncatalyzed, catalyzed], &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        // Legend labels appear exactly once per pathway with distinct automatic cycle colors.
        let labeled: Vec<(&str, Color)> = ax
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Line {
                    label: Some(lbl),
                    color,
                    ..
                } => Some((lbl.as_str(), *color)),
                _ => None,
            })
            .collect();
        assert_eq!(labeled.len(), 2);
        assert_eq!(labeled[0].0, "Uncatalyzed");
        assert_eq!(labeled[1].0, "Catalyzed");
        assert_ne!(labeled[0].1, labeled[1].1);

        // Shared R (0.0) and P (-10.0) labels/values are deduplicated rather than drawn twice.
        let r_count = ax.annotations.iter().filter(|a| a.text == "R").count();
        let zero_count = ax.annotations.iter().filter(|a| a.text == "0.0").count();
        let p_count = ax.annotations.iter().filter(|a| a.text == "P").count();
        assert_eq!(r_count, 1);
        assert_eq!(zero_count, 1);
        assert_eq!(p_count, 1);

        // Now test tightly overlapping pathways at the exact same x and nearly identical energy
        // to verify collision-avoidant vertical offset kicks in.
        let mut ax_overlap = test_axes();
        let pw_a = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_position(0.0),
            EnergyState::transition_state("TS-A", 15.2).with_position(1.0),
            EnergyState::new("P", -4.0).with_position(2.0),
        ]);
        let pw_b = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_position(0.0),
            EnergyState::transition_state("TS-B", 14.9).with_position(1.0),
            EnergyState::new("P", -4.0).with_position(2.0),
        ]);

        apply_energy_diagram(
            &mut ax_overlap,
            &[pw_a, pw_b],
            &EnergyDiagramConfig::default(),
            &theme,
        )
        .unwrap();
        assert!(ax_overlap.validate().is_ok());

        let val_a = ax_overlap
            .annotations
            .iter()
            .find(|a| a.text == "15.2")
            .expect("15.2 value annotation present");
        let val_b = ax_overlap
            .annotations
            .iter()
            .find(|a| a.text == "14.9")
            .expect("14.9 value annotation present");
        // Collision avoidance separates the two value annotations vertically far more than
        // their raw 0.3 kcal/mol difference (e.g., flipping the lower one below its bar).
        assert!(
            (val_a.y - val_b.y).abs() > 0.8,
            "expected collision-avoidant vertical separation, got val_a.y={} vs val_b.y={}",
            val_a.y,
            val_b.y
        );
    }

    #[test]
    fn smooth_hermite_connectors_have_zero_endpoint_slope_and_no_overshoot() {
        let (xs, ys) = hermite_connector(0.21, 0.0, 0.79, 20.0, 41);
        assert_eq!(xs.len(), 41);
        assert_eq!(ys.len(), 41);

        // Exact endpoints and midpoint symmetry.
        assert!((xs[0] - 0.21).abs() < 1e-12);
        assert!((ys[0] - 0.0).abs() < 1e-12);
        assert!((xs[40] - 0.79).abs() < 1e-12);
        assert!((ys[40] - 20.0).abs() < 1e-12);
        assert!((ys[20] - 10.0).abs() < 1e-12);

        // Zero slope at both endpoints: secant slope over first/last step is tiny relative to
        // overall chord slope.
        let chord_slope: f64 = (20.0 - 0.0) / (0.79 - 0.21);
        let start_slope = (ys[1] - ys[0]) / (xs[1] - xs[0]);
        let end_slope = (ys[40] - ys[39]) / (xs[40] - xs[39]);
        assert!(start_slope.abs() < 0.08 * chord_slope.abs());
        assert!(end_slope.abs() < 0.08 * chord_slope.abs());

        // Strict monotonicity without overshoot.
        for w in ys.windows(2) {
            assert!(w[1] >= w[0] - 1e-12);
            assert!(w[0] >= -1e-12 && w[1] <= 20.0 + 1e-12);
        }

        // Integration check through apply_energy_diagram with ConnectorStyle::Smooth.
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let pw = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0),
            EnergyState::transition_state("TS", 22.0),
            EnergyState::new("P", -6.0),
        ]);
        let cfg = EnergyDiagramConfig {
            connector_style: ConnectorStyle::Smooth,
            smooth_samples: 28,
            ..Default::default()
        };
        apply_energy_diagram(&mut ax, &[pw], &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        let smooth_curves: Vec<_> = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { x, .. } if x.len() == 28))
            .collect();
        assert_eq!(smooth_curves.len(), 2);
        match smooth_curves[0] {
            SeriesSpec::Line { x, y, .. } => {
                let hw = 0.5 * cfg.level_width;
                assert!((x[0] - hw).abs() < 1e-12);
                assert!((x[27] - (1.0 - hw)).abs() < 1e-12);
                assert!((y[0] - 0.0).abs() < 1e-12);
                assert!((y[27] - 22.0).abs() < 1e-12);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn delta_g_dagger_and_reaction_energy_brackets() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let pw = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0),
            EnergyState::transition_state("TS", 18.4),
            EnergyState::new("P", -12.6),
        ]);
        let cfg = EnergyDiagramConfig {
            brackets: vec![
                // Auto-formatted activation barrier bracket (DeltaG‡ = 18.4 kcal/mol)
                EnergyBracket::new(0, 1).with_pathway(0),
                // Custom reaction enthalpy bracket shifted right of P
                EnergyBracket::new(0, 2)
                    .with_pathway(0)
                    .with_label(r"$\Delta H$ = -12.6 kcal/mol")
                    .with_x_offset(0.35),
            ],
            ..Default::default()
        };

        apply_energy_diagram(&mut ax, &[pw], &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        // Each bracket emits two PatchSpec::Arrow heads meeting at y_mid (total = 4).
        let arrows: Vec<_> = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Arrow { .. }))
            .collect();
        assert_eq!(arrows.len(), 4);

        // Verify the DeltaG‡ bracket arrows span [0.0, 18.4] at x = 1.0 with midpoint 9.2.
        match (&arrows[0], &arrows[1]) {
            (
                PatchSpec::Arrow {
                    x: x1,
                    y: y1,
                    xytext: t1,
                    ..
                },
                PatchSpec::Arrow {
                    x: x2,
                    y: y2,
                    xytext: t2,
                    ..
                },
            ) => {
                assert!((*x1 - 1.0).abs() < 1e-12);
                assert!((*x2 - 1.0).abs() < 1e-12);
                assert!((*y1 - 18.4).abs() < 1e-12);
                assert!((*y2 - 0.0).abs() < 1e-12);
                assert!((t1[1] - 9.2).abs() < 1e-12);
                assert!((t2[1] - 9.2).abs() < 1e-12);
            }
            _ => panic!("expected vertical double-headed arrow pair"),
        }

        // Verify auto-generated DeltaG‡ label and custom DeltaH label exist.
        assert!(
            ax.annotations
                .iter()
                .any(|a| a.text == r"$\Delta G^\ddagger$ = 18.4 kcal/mol")
        );
        assert!(
            ax.annotations
                .iter()
                .any(|a| a.text == r"$\Delta H$ = -12.6 kcal/mol")
        );
    }

    #[test]
    fn handles_empty_nonfinite_and_invalid_inputs_gracefully() {
        let theme = Theme::ultraplot();

        // Empty pathways -> Ok(()) without panic.
        let mut ax_empty = test_axes();
        apply_energy_diagram(&mut ax_empty, &[], &EnergyDiagramConfig::default(), &theme).unwrap();
        assert!(ax_empty.series.is_empty());

        // NaN / Inf states are skipped cleanly without emitting invalid coordinates.
        let mut ax_nan = test_axes();
        let pw_nan = EnergyPathway::new(vec![
            EnergyState::new("R", -1e-9),
            EnergyState::new("BadE", f64::NAN),
            EnergyState::new("BadPos", 5.0).with_position(f64::INFINITY),
            EnergyState::new("P", -8.0).with_position(1.0),
        ]);
        apply_energy_diagram(
            &mut ax_nan,
            &[pw_nan],
            &EnergyDiagramConfig::default(),
            &theme,
        )
        .unwrap();
        assert!(ax_nan.validate().is_ok());
        // -1e-9 normalizes cleanly to "0.0", never "-0.0".
        assert!(ax_nan.annotations.iter().any(|a| a.text == "0.0"));
        assert!(!ax_nan.annotations.iter().any(|a| a.text == "-0.0"));

        // Invalid config parameters return Err(CoreError::InvalidSpec).
        let mut ax_bad = test_axes();
        let bad_cfg = EnergyDiagramConfig {
            level_width: -0.5,
            ..Default::default()
        };
        assert!(matches!(
            apply_energy_diagram(&mut ax_bad, &[], &bad_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));

        // Out-of-bounds bracket index returns Err(CoreError::InvalidSpec).
        let mut ax_bad_br = test_axes();
        let pw_small = EnergyPathway::new(vec![EnergyState::new("R", 0.0)]);
        let bad_br_cfg = EnergyDiagramConfig {
            brackets: vec![EnergyBracket::new(0, 5)],
            ..Default::default()
        };
        assert!(matches!(
            apply_energy_diagram(&mut ax_bad_br, &[pw_small], &bad_br_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));

        // ConnectorStyle parsing and serde round-trip.
        assert_eq!(
            ConnectorStyle::from_name("hermite").unwrap(),
            ConnectorStyle::Smooth
        );
        assert_eq!(
            ConnectorStyle::from_name("--").unwrap(),
            ConnectorStyle::Dashed
        );
        assert_eq!(
            ConnectorStyle::from_name("solid").unwrap(),
            ConnectorStyle::Solid
        );
        assert!(ConnectorStyle::from_name("zigzag").is_err());

        let json = serde_json::to_string(&EnergyDiagramConfig::default()).unwrap();
        let decoded: EnergyDiagramConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, EnergyDiagramConfig::default());
    }

    #[test]
    fn small_energy_scales_and_isoenergetic_diagrams_scale_proportionally() {
        let theme = Theme::ultraplot();

        // Hartree scale (~0.06 Ha total span) must not inflate to hardcoded 10.0 spans.
        let mut ax_ha = test_axes();
        let pw_ha = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0),
            EnergyState::transition_state("TS", 0.045),
            EnergyState::new("P", -0.015),
        ]);
        let cfg_ha = EnergyDiagramConfig {
            units: Some("Ha".to_string()),
            value_decimals: 3,
            ..Default::default()
        };
        apply_energy_diagram(&mut ax_ha, &[pw_ha], &cfg_ha, &theme).unwrap();
        assert!(ax_ha.validate().is_ok());

        let (ylo_ha, yhi_ha) = ax_ha.config.ylim.expect("ylim computed for Hartree scale");
        assert!(
            (yhi_ha - ylo_ha) < 0.20,
            "Hartree ylim span should stay proportional to 0.06 Ha, got ({ylo_ha}, {yhi_ha})"
        );
        let ts_val = ax_ha
            .annotations
            .iter()
            .find(|a| a.text == "0.045")
            .expect("TS energy annotation present");
        assert!(
            (ts_val.y - 0.045).abs() < 0.01,
            "Hartree value offset should be proportional to 0.06 Ha, got {}",
            ts_val.y - 0.045
        );

        // eV scale (~1.6 eV span) must frame tightly without 10.0 inflation.
        let mut ax_ev = test_axes();
        let pw_ev = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0),
            EnergyState::transition_state("TS", 1.2),
            EnergyState::new("P", -0.4),
        ]);
        let cfg_ev = EnergyDiagramConfig {
            units: Some("eV".to_string()),
            value_decimals: 2,
            ..Default::default()
        };
        apply_energy_diagram(&mut ax_ev, &[pw_ev], &cfg_ev, &theme).unwrap();
        assert!(ax_ev.validate().is_ok());
        let (ylo_ev, yhi_ev) = ax_ev.config.ylim.expect("ylim computed for eV scale");
        assert!(
            (yhi_ev - ylo_ev) < 3.5,
            "eV ylim span should stay proportional to 1.6 eV, got ({ylo_ev}, {yhi_ev})"
        );

        // Truly isoenergetic single-energy diagram remains finite and well-framed.
        let mut ax_iso = test_axes();
        let pw_iso =
            EnergyPathway::new(vec![EnergyState::new("A", 2.5), EnergyState::new("B", 2.5)]);
        apply_energy_diagram(
            &mut ax_iso,
            &[pw_iso],
            &EnergyDiagramConfig::default(),
            &theme,
        )
        .unwrap();
        assert!(ax_iso.validate().is_ok());
        let (ylo_iso, yhi_iso) = ax_iso.config.ylim.expect("ylim computed for isoenergetic");
        assert!(ylo_iso.is_finite() && yhi_iso.is_finite() && yhi_iso > ylo_iso);
        assert!(ylo_iso < 2.5 && yhi_iso > 2.5);
    }

    #[test]
    fn touching_overlapping_same_x_connectors_and_hermite_validation() {
        let theme = Theme::ultraplot();

        // Direct hermite_connector checks: minimum sample enforcement and non-finite handling.
        let (xs_min, ys_min) = hermite_connector(0.0, 0.0, 1.0, 10.0, 2);
        assert_eq!(xs_min.len(), 4);
        assert_eq!(ys_min.len(), 4);
        let chord = 10.0;
        let first_slope = (ys_min[1] - ys_min[0]) / (xs_min[1] - xs_min[0]);
        assert!(
            first_slope < chord,
            "enforced n_samples >= 4 must exhibit S-curve curvature, got first_slope={first_slope}"
        );

        let (xs_nan, ys_nan) = hermite_connector(0.0, f64::NAN, 1.0, 10.0, 16);
        assert!(xs_nan.is_empty() && ys_nan.is_empty());

        let (xs_vert, ys_vert) = hermite_connector(1.0, 0.0, 1.0, 10.0, 32);
        assert_eq!(xs_vert, vec![1.0, 1.0]);
        assert_eq!(ys_vert, vec![0.0, 10.0]);

        // validate_config rejects smooth_samples < 4 and non-finite connector_alpha.
        for bad_samples in [0, 1, 2, 3] {
            let mut ax_bad = test_axes();
            let bad_cfg = EnergyDiagramConfig {
                connector_style: ConnectorStyle::Smooth,
                smooth_samples: bad_samples,
                ..Default::default()
            };
            assert!(matches!(
                apply_energy_diagram(&mut ax_bad, &[], &bad_cfg, &theme),
                Err(CoreError::InvalidSpec(_))
            ));
        }
        let mut ax_nan_alpha = test_axes();
        let bad_alpha_cfg = EnergyDiagramConfig {
            connector_alpha: f32::NAN,
            ..Default::default()
        };
        assert!(matches!(
            apply_energy_diagram(&mut ax_nan_alpha, &[], &bad_alpha_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));

        // 1. Edge-to-edge touching bars (level_width = 0.5, x = 0.0 and x = 0.5):
        //    connect vertically at touching edge x = 0.25 without cutting across either bar.
        let mut ax_touch = test_axes();
        let pw_touch = EnergyPathway::new(vec![
            EnergyState::new("A", 0.0).with_position(0.0),
            EnergyState::new("B", 10.0).with_position(0.5),
        ]);
        let cfg_touch = EnergyDiagramConfig {
            connector_style: ConnectorStyle::Smooth,
            level_width: 0.5,
            ..Default::default()
        };
        apply_energy_diagram(&mut ax_touch, &[pw_touch], &cfg_touch, &theme).unwrap();
        assert!(ax_touch.validate().is_ok());
        let touch_conn: Vec<_> = ax_touch
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line { linewidth, .. }
                        if (*linewidth - cfg_touch.connector_linewidth).abs() < 1e-12
                )
            })
            .collect();
        assert_eq!(touch_conn.len(), 1);
        match touch_conn[0] {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.len(), 2);
                assert!((x[0] - 0.25).abs() < 1e-12);
                assert!((x[1] - 0.25).abs() < 1e-12);
                assert!((y[0] - 0.0).abs() < 1e-12);
                assert!((y[1] - 10.0).abs() < 1e-12);
            }
            _ => unreachable!(),
        }

        // 2. Overlapping bars (level_width = 0.6, x = 0.0 and x = 0.3) and same-x bars (x = 0.3):
        //    connect vertically at overlap midpoint x = 0.15 and at shared x = 0.3.
        let mut ax_ov = test_axes();
        let pw_ov = EnergyPathway::new(vec![
            EnergyState::new("A", 0.0).with_position(0.0),
            EnergyState::new("B", 10.0).with_position(0.3),
            EnergyState::new("C", 18.0).with_position(0.3),
            EnergyState::new("D", 18.0).with_position(0.3),
        ]);
        let cfg_ov = EnergyDiagramConfig {
            connector_style: ConnectorStyle::Smooth,
            level_width: 0.6,
            ..Default::default()
        };
        apply_energy_diagram(&mut ax_ov, &[pw_ov], &cfg_ov, &theme).unwrap();
        assert!(ax_ov.validate().is_ok());
        let ov_conns: Vec<_> = ax_ov
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line { linewidth, .. }
                        if (*linewidth - cfg_ov.connector_linewidth).abs() < 1e-12
                )
            })
            .collect();
        // C -> D has identical (x, y) so its zero-length connector is omitted (2 connectors emitted).
        assert_eq!(ov_conns.len(), 2);
        match ov_conns[0] {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.len(), 2);
                assert!((x[0] - 0.15).abs() < 1e-12 && (x[1] - 0.15).abs() < 1e-12);
                assert!((y[0] - 0.0).abs() < 1e-12 && (y[1] - 10.0).abs() < 1e-12);
            }
            _ => unreachable!(),
        }
        match ov_conns[1] {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.len(), 2);
                assert!((x[0] - 0.3).abs() < 1e-12 && (x[1] - 0.3).abs() < 1e-12);
                assert!((y[0] - 10.0).abs() < 1e-12 && (y[1] - 18.0).abs() < 1e-12);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn peak_label_fallback_below_uses_uninflated_offset() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        // Pathway 0 has a peak at (1.0, 10.0). Pathway 1 has a bar directly above it at (1.0, 12.2),
        // blocking the preferred Above slot for TS-Low's state label while Below is completely free.
        let pw_low = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_position(0.0),
            EnergyState::transition_state("TS-Low", 10.0).with_position(1.0),
            EnergyState::new("P", 0.0).with_position(2.0),
        ]);
        let pw_high = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_position(0.0),
            EnergyState::transition_state("TS-High", 12.2).with_position(1.0),
            EnergyState::new("P", 20.0).with_position(2.0),
        ]);
        let cfg = EnergyDiagramConfig::default();

        apply_energy_diagram(&mut ax, &[pw_low, pw_high], &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        let ts_low_lbl = ax
            .annotations
            .iter()
            .find(|a| a.text == r"TS-Low$^\ddagger$")
            .expect("TS-Low label present");
        let y_span = 20.0;
        let expected_below = 10.0 - 0.032 * y_span;
        let inflated_below = 10.0 - (0.032 + 0.062) * y_span;

        assert_eq!(ts_low_lbl.valign, TextVAlign::Top);
        assert!(
            (ts_low_lbl.y - expected_below).abs() < 1e-9,
            "expected uninflated Below offset y={expected_below}, got {} (inflated would be {inflated_below})",
            ts_low_lbl.y
        );
    }

    #[test]
    fn bracket_labels_avoid_intermediate_bars_and_other_brackets() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        // Intermediate state sits at x = 1.4, y = 10.0 right where bracket 0 (from 0.0 to 20.0
        // at x = 1.0, y_mid = 10.0) would place its rightward label without collision avoidance.
        let pw = EnergyPathway::new(vec![
            EnergyState::new("R", 0.0).with_position(0.0),
            EnergyState::transition_state("TS", 20.0).with_position(1.0),
            EnergyState::new("Int", 10.0).with_position(1.4),
            EnergyState::new("P", 0.0).with_position(2.5),
        ]);
        let cfg = EnergyDiagramConfig {
            brackets: vec![
                EnergyBracket::new(0, 1).with_label("Barrier A"),
                EnergyBracket::new(0, 1).with_label("Barrier B"),
            ],
            ..Default::default()
        };

        apply_energy_diagram(&mut ax, &[pw], &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        let br_a = ax
            .annotations
            .iter()
            .find(|a| a.text == "Barrier A")
            .expect("Barrier A present");
        let br_b = ax
            .annotations
            .iter()
            .find(|a| a.text == "Barrier B")
            .expect("Barrier B present");

        // Reconstruct estimated boxes for both bracket labels and check against the Int bar
        // (x in [1.19, 1.61], y = 10.0) and against each other.
        let x_span = (2.5 + 0.21) - (0.0 - 0.21);
        let y_span = 20.0;
        let (wa, ha) = estimate_box_size(
            &br_a.text,
            cfg.bracket_fontsize,
            x_span,
            y_span,
            cfg.level_width,
        );
        let (wb, hb) = estimate_box_size(
            &br_b.text,
            cfg.bracket_fontsize,
            x_span,
            y_span,
            cfg.level_width,
        );
        let box_a = make_aligned_box(br_a.x, br_a.y, br_a.align, br_a.valign, wa, ha);
        let box_b = make_aligned_box(br_b.x, br_b.y, br_b.align, br_b.valign, wb, hb);

        let int_bar = LevelBarBox {
            pathway_idx: 0,
            state_idx: 2,
            x_lo: 1.4 - 0.5 * cfg.level_width,
            x_hi: 1.4 + 0.5 * cfg.level_width,
            y: 10.0,
        };
        let bar_clearance = 0.022 * y_span;

        for (name, b) in [("Barrier A", box_a), ("Barrier B", box_b)] {
            let hits_int = b.x_lo < int_bar.x_hi
                && b.x_hi > int_bar.x_lo
                && b.y_lo - bar_clearance < int_bar.y
                && b.y_hi + bar_clearance > int_bar.y;
            assert!(
                !hits_int,
                "{name} box {b:?} should not collide with intermediate level bar {int_bar:?}"
            );
        }
        assert!(
            !box_a.overlaps(&box_b, 0.0, 0.0),
            "two brackets at the same midpoint must not overlap: {box_a:?} vs {box_b:?}"
        );
    }

    #[test]
    fn state_label_matching_formatted_energy_is_not_dropped() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        // State labels equal their formatted energy strings ("0.0" and "12.5").
        let pw1 = EnergyPathway::new(vec![
            EnergyState::new("0.0", 0.0).with_position(0.0),
            EnergyState::new("12.5", 12.5).with_position(1.0),
        ]);
        // Second pathway shares the exact same (0.0, 0.0) endpoint: deduplication should still
        // keep 1 value + 1 label (total 2), not 1 and not 4.
        let pw2 = EnergyPathway::new(vec![
            EnergyState::new("0.0", 0.0).with_position(0.0),
            EnergyState::new("P2", -5.0).with_position(1.0),
        ]);

        apply_energy_diagram(
            &mut ax,
            &[pw1, pw2],
            &EnergyDiagramConfig::default(),
            &theme,
        )
        .unwrap();
        assert!(ax.validate().is_ok());

        let zero_anns: Vec<_> = ax.annotations.iter().filter(|a| a.text == "0.0").collect();
        let twelve_anns: Vec<_> = ax.annotations.iter().filter(|a| a.text == "12.5").collect();
        assert_eq!(
            zero_anns.len(),
            2,
            "expected both energy value and state label for '0.0', deduplicated across pathways"
        );
        assert_eq!(
            twelve_anns.len(),
            2,
            "expected both energy value and state label for '12.5'"
        );
        assert!(
            (zero_anns[0].y - zero_anns[1].y).abs() > 0.1,
            "value and label for '0.0' should not overlap"
        );
    }

    #[test]
    fn dense_multi_pathway_collision_avoidance_uses_2d_search_without_overlap() {
        let mut ax = test_axes();
        let theme = Theme::ultraplot();

        // 5 overlapping pathways all passing through x = 1.0 with tight energies and multi-line labels.
        let pathways: Vec<EnergyPathway> = (0..5)
            .map(|i| {
                let e = 14.6 + 0.2 * (i as f64);
                EnergyPathway::new(vec![
                    EnergyState::new("R", 0.0).with_position(0.0),
                    EnergyState::transition_state(format!("TS{i}"), e)
                        .with_sublabel(format!("Route {i}"))
                        .with_position(1.0),
                    EnergyState::new("P", -5.0).with_position(2.0),
                ])
            })
            .collect();

        let cfg = EnergyDiagramConfig::default();
        apply_energy_diagram(&mut ax, &pathways, &cfg, &theme).unwrap();
        assert!(ax.validate().is_ok());

        // Collect all annotations belonging to the 5 states at x = 1.0 (5 values + 5 labels = 10).
        let cluster: Vec<_> = ax
            .annotations
            .iter()
            .filter(|a| {
                a.text.starts_with("14.") || a.text.starts_with("15.") || a.text.starts_with("TS")
            })
            .collect();
        assert_eq!(cluster.len(), 10);

        // Confirm 2D horizontal nudging engaged for the dense stack.
        assert!(
            cluster.iter().any(|a| (a.x - 1.0).abs() > 1e-6),
            "expected 2D horizontal nudges in dense 5-pathway stack"
        );

        // Verify all 10 annotation boxes in the dense stack are pairwise non-overlapping.
        let x_span = (2.0 + 0.21) - (0.0 - 0.21);
        let y_span = 15.4 - (-5.0);
        let boxes: Vec<PlacedBox> = cluster
            .iter()
            .map(|a| {
                let fs = a.font_size.unwrap_or(cfg.label_fontsize);
                let (w, h) = estimate_box_size(&a.text, fs, x_span, y_span, cfg.level_width);
                make_aligned_box(a.x, a.y, a.align, a.valign, w, h)
            })
            .collect();

        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                assert!(
                    !boxes[i].overlaps(&boxes[j], 0.0, 0.0),
                    "dense stack annotations {} ({:?}) and {} ({:?}) should not overlap",
                    cluster[i].text,
                    boxes[i],
                    cluster[j].text,
                    boxes[j]
                );
            }
        }
    }
}
