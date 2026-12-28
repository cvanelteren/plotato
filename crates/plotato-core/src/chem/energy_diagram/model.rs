use super::super::trimmed_non_empty;
use crate::CoreError;
use plotato_style::{Color, LineStyle};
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
pub(super) fn format_energy_value(val: f64, decimals: usize, show_sign: bool) -> String {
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
pub(super) fn format_state_label(state: &EnergyState, show_ts_dagger: bool) -> Option<String> {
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
