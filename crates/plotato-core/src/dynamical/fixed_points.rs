use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, SeriesSpec};
use plotato_style::{Color, MarkerShape, TextAlign, Theme};
use serde::{Deserialize, Serialize};

/// Default warm-copper accent color (`#d95f2b`) for bifurcation markers.
pub(super) const DEFAULT_BIFURCATION_COLOR: Color = Color {
    r: 0xd9 as f32 / 255.0,
    g: 0x5f as f32 / 255.0,
    b: 0x2b as f32 / 255.0,
    a: 1.0,
};

/// Stability classification of a fixed point or bifurcation point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StabilityKind {
    /// Attracting equilibrium / sink (solid filled circle).
    Stable,
    /// Repelling equilibrium / source (hollow open circle).
    Unstable,
    /// Saddle or half-stable equilibrium (left half-filled circle).
    Saddle,
    /// Bifurcation point (fold, pitchfork, transcritical, Hopf, etc. — diamond).
    Bifurcation,
}

impl StabilityKind {
    /// Parse a stability kind from a human-friendly name or code string.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "stable" | "sink" | "attractor" | "node" | "1" | "true" => Ok(Self::Stable),
            "unstable" | "source" | "repeller" | "-1" | "false" => Ok(Self::Unstable),
            "saddle" | "half" | "half-stable" | "half_stable" | "semi-stable" | "semistable"
            | "0" => Ok(Self::Saddle),
            "bifurcation" | "fold" | "saddle-node" | "saddle_node" | "sn" | "pitchfork" | "pf"
            | "hopf" | "transcritical" | "tc" | "2" => Ok(Self::Bifurcation),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid stability kind {other:?}; expected 'stable', 'unstable', 'saddle', or 'bifurcation'"
            ))),
        }
    }

    /// Parse a stability kind from an integer FFI code (`1=Stable, -1=Unstable, 0=Saddle, 2=Bifurcation`).
    pub fn from_code(code: i32) -> Result<Self, CoreError> {
        match code {
            1 => Ok(Self::Stable),
            -1 => Ok(Self::Unstable),
            0 => Ok(Self::Saddle),
            2 => Ok(Self::Bifurcation),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid stability code {other}; expected 1 (Stable), -1 (Unstable), 0 (Saddle), or 2 (Bifurcation)"
            ))),
        }
    }
}

/// A single equilibrium or bifurcation point on a phase portrait or bifurcation diagram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixedPoint {
    pub x: f64,
    pub y: f64,
    pub stability: StabilityKind,
    pub label: Option<String>,
}

impl FixedPoint {
    /// Construct an unlabeled fixed point.
    pub fn new(x: f64, y: f64, stability: StabilityKind) -> Self {
        Self {
            x,
            y,
            stability,
            label: None,
        }
    }

    /// Attach a text callout label to this fixed point.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

/// Configuration for [`apply_fixed_points`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixedPointsConfig {
    /// Primary marker color (defaults to `theme.label_color`).
    pub color: Option<Color>,
    /// Accent color for [`StabilityKind::Bifurcation`] diamonds (defaults to `#d95f2b`).
    pub bifurcation_color: Option<Color>,
    /// Marker area in pt^2 (default `48.0`).
    pub marker_size: f64,
    /// Outline stroke width in pt for rings and edges (default `1.6`).
    pub edge_width: f64,
    /// Font size in pt for per-point text labels (default `8.5`).
    pub label_fontsize: f64,
    /// Whether to attach legend labels to each present stability category (default `false`).
    pub show_legend: bool,
    pub stable_label: String,
    pub unstable_label: String,
    pub saddle_label: String,
    pub bifurcation_label: String,
    /// Base z-order (default `12` so fixed points render cleanly above branches & trajectories).
    pub zorder: Option<i32>,
}

impl Default for FixedPointsConfig {
    fn default() -> Self {
        Self {
            color: None,
            bifurcation_color: None,
            marker_size: 48.0,
            edge_width: 1.6,
            label_fontsize: 8.5,
            show_legend: false,
            stable_label: "Stable".to_string(),
            unstable_label: "Unstable".to_string(),
            saddle_label: "Saddle / half-stable".to_string(),
            bifurcation_label: "Bifurcation".to_string(),
            zorder: None,
        }
    }
}

/// Estimate finite `(x_span, y_span)` for subtle data-coordinate label offsets.
fn estimate_axes_span(ax: &AxesSpec, extra_pts: &[(f64, f64)]) -> (f64, f64) {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;

    let mut include = |xv: f64, yv: f64| {
        if xv.is_finite() {
            xmin = xmin.min(xv);
            xmax = xmax.max(xv);
        }
        if yv.is_finite() {
            ymin = ymin.min(yv);
            ymax = ymax.max(yv);
        }
    };

    for s in &ax.series {
        match s {
            SeriesSpec::Line { x, y, .. } | SeriesSpec::Scatter { x, y, .. } => {
                for (&xv, &yv) in x.iter().zip(y.iter()) {
                    include(xv, yv);
                }
            }
            _ => {}
        }
    }
    for &(xv, yv) in extra_pts {
        include(xv, yv);
    }

    let x_span = if let Some((lo, hi)) = ax.config.xlim
        && lo.is_finite()
        && hi.is_finite()
        && (hi - lo).abs() > 1e-12
    {
        (hi - lo).abs()
    } else if xmin.is_finite() && xmax.is_finite() && (xmax - xmin) > 1e-12 {
        xmax - xmin
    } else {
        1.0
    };

    let y_span = if let Some((lo, hi)) = ax.config.ylim
        && lo.is_finite()
        && hi.is_finite()
        && (hi - lo).abs() > 1e-12
    {
        (hi - lo).abs()
    } else if ymin.is_finite() && ymax.is_finite() && (ymax - ymin) > 1e-12 {
        ymax - ymin
    } else {
        1.0
    };

    (x_span, y_span)
}

/// Emit Strogatz-style equilibrium and bifurcation markers into `ax`.
pub fn apply_fixed_points(
    ax: &mut AxesSpec,
    points: &[FixedPoint],
    cfg: &FixedPointsConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if !cfg.marker_size.is_finite() || cfg.marker_size <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "fixed_points marker_size must be finite and > 0, got {}",
            cfg.marker_size
        )));
    }
    if !cfg.edge_width.is_finite() || cfg.edge_width < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "fixed_points edge_width must be finite and >= 0, got {}",
            cfg.edge_width
        )));
    }

    if points.is_empty() {
        return Ok(());
    }

    let col = cfg.color.unwrap_or(theme.label_color);
    let bif_col = cfg.bifurcation_color.unwrap_or(DEFAULT_BIFURCATION_COLOR);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let ms = cfg.marker_size;
    let ew = cfg.edge_width;
    let z = cfg.zorder.unwrap_or(12);
    let font_size = if cfg.label_fontsize.is_finite() && cfg.label_fontsize > 0.0 {
        cfg.label_fontsize
    } else {
        8.5
    };

    let mut stable_x = Vec::new();
    let mut stable_y = Vec::new();
    let mut unstable_x = Vec::new();
    let mut unstable_y = Vec::new();
    let mut saddle_x = Vec::new();
    let mut saddle_y = Vec::new();
    let mut bif_x = Vec::new();
    let mut bif_y = Vec::new();
    let mut finite_coords = Vec::with_capacity(points.len());

    for pt in points {
        if !pt.x.is_finite() || !pt.y.is_finite() {
            continue;
        }
        finite_coords.push((pt.x, pt.y));
        match pt.stability {
            StabilityKind::Stable => {
                stable_x.push(pt.x);
                stable_y.push(pt.y);
            }
            StabilityKind::Unstable => {
                unstable_x.push(pt.x);
                unstable_y.push(pt.y);
            }
            StabilityKind::Saddle => {
                saddle_x.push(pt.x);
                saddle_y.push(pt.y);
            }
            StabilityKind::Bifurcation => {
                bif_x.push(pt.x);
                bif_y.push(pt.y);
            }
        }
    }

    let (x_span, y_span) = estimate_axes_span(ax, &finite_coords);
    let dx_off = 0.025 * x_span;
    let dy_off = 0.035 * y_span;

    if !stable_x.is_empty() {
        let n = stable_x.len();
        ax.series.push(SeriesSpec::Scatter {
            x: stable_x,
            y: stable_y,
            sizes: vec![ms; n],
            color: col,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: Some(col),
            edgewidth: ew,
            alpha: 1.0,
            label: cfg.show_legend.then(|| cfg.stable_label.clone()),
            zorder: z,
            source_len: None,
            source_indices: None,
        });
    }

    if !unstable_x.is_empty() {
        let n = unstable_x.len();
        ax.series.push(SeriesSpec::Scatter {
            x: unstable_x,
            y: unstable_y,
            sizes: vec![ms; n],
            color: bg,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: Some(col),
            edgewidth: ew,
            alpha: 1.0,
            label: cfg.show_legend.then(|| cfg.unstable_label.clone()),
            zorder: z,
            source_len: None,
            source_indices: None,
        });
    }

    if !saddle_x.is_empty() {
        let n = saddle_x.len();
        // 1. Background opaque disk masks any underlying curves behind the open right half.
        ax.series.push(SeriesSpec::Scatter {
            x: saddle_x.clone(),
            y: saddle_y.clone(),
            sizes: vec![ms; n],
            color: bg,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: z,
            source_len: None,
            source_indices: None,
        });
        // 2. Left half-filled circle + full circular outline (aspect-independent across all backends).
        ax.series.push(SeriesSpec::Scatter {
            x: saddle_x,
            y: saddle_y,
            sizes: vec![ms; n],
            color: col,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::HalfCircleLeft,
            edgecolor: Some(col),
            edgewidth: ew,
            alpha: 1.0,
            label: cfg.show_legend.then(|| cfg.saddle_label.clone()),
            zorder: z + 1,
            source_len: None,
            source_indices: None,
        });
    }

    if !bif_x.is_empty() {
        let n = bif_x.len();
        ax.series.push(SeriesSpec::Scatter {
            x: bif_x,
            y: bif_y,
            sizes: vec![ms; n],
            color: bif_col,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: Some(bg),
            edgewidth: 1.0,
            alpha: 1.0,
            label: cfg.show_legend.then(|| cfg.bifurcation_label.clone()),
            zorder: z + 2,
            source_len: None,
            source_indices: None,
        });
    }

    for pt in points {
        if !pt.x.is_finite() || !pt.y.is_finite() {
            continue;
        }
        if let Some(lbl) = pt.label.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let lbl_col = if pt.stability == StabilityKind::Bifurcation {
                bif_col
            } else {
                col
            };
            ax.annotations.push(AnnotationSpec {
                text: lbl.to_string(),
                x: pt.x + dx_off,
                y: pt.y + dy_off,
                color: Some(lbl_col),
                font_size: Some(font_size),
                align: TextAlign::Left,
                valign: Default::default(),
                font_weight: Default::default(),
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
                italic: false,
                clip_on: None,
                font_family: None,
            });
        }
    }

    Ok(())
}
