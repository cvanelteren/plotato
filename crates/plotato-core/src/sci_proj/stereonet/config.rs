use crate::CoreError;
use plotato_style::{Color, LineStyle, MarkerShape};
use serde::{Deserialize, Serialize};

pub(super) const EPS: f64 = 1e-12;

/// Projection convention for lower-hemisphere stereonets and inverse pole figures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StereonetKind {
    /// Equal-angle stereographic projection (Wulff net): `r = tan((90 deg - plunge) / 2)`.
    Wulff,
    /// Lambert azimuthal equal-area projection (Schmidt net): `r = sqrt(2) * sin((90 deg - plunge) / 2)`.
    #[default]
    Schmidt,
}

impl StereonetKind {
    /// Parse a stereonet projection name from a human-friendly string.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "wulff" | "equal-angle" | "equal_angle" | "equalangle" | "stereographic" | "stereo" => {
                Ok(Self::Wulff)
            }
            "schmidt" | "equal-area" | "equal_area" | "equalarea" | "lambert" => Ok(Self::Schmidt),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid stereonet kind {other:?}; expected 'wulff' (equal-angle) or 'schmidt' (equal-area)"
            ))),
        }
    }
}

/// Configuration for [`apply_stereonet_grid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StereonetConfig {
    /// Projection type: [`StereonetKind::Wulff`] or [`StereonetKind::Schmidt`].
    pub kind: StereonetKind,
    /// Angular spacing in degrees between interior meridians and parallels (default `10.0`).
    pub grid_spacing_deg: f64,
    /// Optional major gridline interval in degrees drawn with slightly stronger contrast (default `Some(30.0)`).
    pub major_spacing_deg: Option<f64>,
    /// Whether to draw the interior meridian and parallel stereonet mesh (default `true`).
    pub show_grid: bool,
    /// Whether to draw N/E/S/W cardinal ticks and labels around the primitive circle (default `true`).
    pub show_cardinals: bool,
    /// Whether to draw degree azimuth ticks around the primitive circle (default `false`).
    pub show_azimuth_ticks: bool,
    /// Angular spacing in degrees for perimeter azimuth ticks when `show_azimuth_ticks` is enabled (default `30.0`).
    pub azimuth_tick_spacing_deg: f64,
    /// Number of sample points along each curved meridian or parallel (default `121`).
    pub n_pts: usize,
    /// Optional custom color for the primitive circle and cardinal ticks.
    pub primitive_color: Option<Color>,
    /// Line width in pt for the primitive unit circle (default `1.35`).
    pub primitive_linewidth: f64,
    /// Optional custom color for the interior stereonet gridlines.
    pub grid_color: Option<Color>,
    /// Line width in pt for minor gridlines (default `0.45`).
    pub grid_linewidth: f64,
    /// Opacity `[0.0, 1.0]` for minor gridlines (default `0.34`).
    pub grid_alpha: f32,
    /// Opacity `[0.0, 1.0]` for major gridlines and N-S/E-W axes (default `0.56`).
    pub major_grid_alpha: f32,
    /// Font size in pt for cardinal N/E/S/W labels (default `10.0`).
    pub cardinal_fontsize: f64,
    /// Optional background fill color inside the primitive unit circle.
    pub facecolor: Option<Color>,
    /// Base z-order for stereonet grid primitives (default `2`).
    pub zorder: i32,
}

impl Default for StereonetConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Schmidt,
            grid_spacing_deg: 10.0,
            major_spacing_deg: Some(30.0),
            show_grid: true,
            show_cardinals: true,
            show_azimuth_ticks: false,
            azimuth_tick_spacing_deg: 30.0,
            n_pts: 121,
            primitive_color: None,
            primitive_linewidth: 1.35,
            grid_color: None,
            grid_linewidth: 0.45,
            grid_alpha: 0.34,
            major_grid_alpha: 0.56,
            cardinal_fontsize: 10.0,
            facecolor: None,
            zorder: 2,
        }
    }
}

/// Configuration for [`apply_stereonet_planes`] and [`apply_stereonet_small_circle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StereonetPlanesConfig {
    /// Projection type matching the stereonet grid.
    pub kind: StereonetKind,
    /// Number of sample points along each great circle trace (default `121`).
    pub n_pts: usize,
    /// Explicit stroke color; when `None`, resolves from the axes or theme color cycle.
    pub color: Option<Color>,
    /// When `true` and `color` is `None`, cycle colors across individual planes (default `false`).
    pub cycle_colors: bool,
    /// Line width in pt (default `1.35`).
    pub linewidth: f64,
    /// Line dash style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Stroke opacity in `[0.0, 1.0]` (default `0.92`).
    pub alpha: f32,
    /// Optional legend label (attached once to the first emitted curve).
    pub label: Option<String>,
    /// If `true`, also plot the normal pole of each plane as a scatter marker (default `false`).
    pub show_poles: bool,
    /// Marker shape used when `show_poles` is `true` (default [`MarkerShape::Circle`]).
    pub pole_marker: MarkerShape,
    /// Marker area in pt^2 used when `show_poles` is `true` (default `30.0`).
    pub pole_markersize: f64,
    /// Base z-order for emitted plane curves (default `8`).
    pub zorder: i32,
}

impl Default for StereonetPlanesConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Schmidt,
            n_pts: 121,
            color: None,
            cycle_colors: false,
            linewidth: 1.35,
            linestyle: LineStyle::Solid,
            alpha: 0.92,
            label: None,
            show_poles: false,
            pole_marker: MarkerShape::Circle,
            pole_markersize: 30.0,
            zorder: 8,
        }
    }
}

/// Configuration for [`apply_stereonet_poles`] and [`apply_stereonet_plane_poles`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StereonetPolesConfig {
    /// Projection type matching the stereonet grid.
    pub kind: StereonetKind,
    /// Marker fill color; when `None`, resolves from the axes or theme color cycle.
    pub color: Option<Color>,
    /// Optional scalar values for colormap-encoded pole colors.
    pub c_values: Option<Vec<f64>>,
    /// Optional colormap name when `c_values` is provided.
    pub colormap: Option<String>,
    /// Optional lower color-scale bound for `c_values`.
    pub vmin: Option<f64>,
    /// Optional upper color-scale bound for `c_values`.
    pub vmax: Option<f64>,
    /// Marker shape (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Marker area in pt^2 (default `36.0`).
    pub markersize: f64,
    /// Optional marker outline color.
    pub edgecolor: Option<Color>,
    /// Marker outline width in pt (default `0.75`).
    pub edgewidth: f64,
    /// Marker opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the pole series.
    pub label: Option<String>,
    /// Optional per-point text annotations paired by index with the input poles.
    pub point_labels: Option<Vec<String>>,
    /// Font size in pt for `point_labels` (default `8.0`).
    pub label_fontsize: f64,
    /// Base z-order for emitted pole markers (default `10`).
    pub zorder: i32,
}

impl Default for StereonetPolesConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Schmidt,
            color: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            markersize: 36.0,
            edgecolor: None,
            edgewidth: 0.75,
            alpha: 0.95,
            label: None,
            point_labels: None,
            label_fontsize: 8.0,
            zorder: 10,
        }
    }
}

/// Configuration for [`apply_ipf_triangle`] (cubic `[001]-[101]-[111]` inverse pole figure).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpfTriangleConfig {
    /// Projection type (default [`StereonetKind::Wulff`], standard in crystallography).
    pub kind: StereonetKind,
    /// Whether to draw the interior polar and azimuthal crystallographic grid (default `true`).
    pub show_grid: bool,
    /// Angular grid spacing in degrees inside the fundamental triangle (default `15.0`).
    pub grid_spacing_deg: f64,
    /// Whether to draw vertex labels (`[001]`, `[101]`, `[111]`) (default `true`).
    pub show_vertex_labels: bool,
    /// Label for the `[001]` bottom-left vertex (default `"[001]"`).
    pub label_001: String,
    /// Label for the `[101]` bottom-right vertex (default `"[101]"`).
    pub label_101: String,
    /// Label for the `[111]` top-right vertex (default `"[111]"`).
    pub label_111: String,
    /// Number of sample points along the curved `[101]-[111]` zone boundary (default `96`).
    pub n_arc_pts: usize,
    /// Optional border color for the triangle frame.
    pub edge_color: Option<Color>,
    /// Line width in pt for the triangle border (default `1.35`).
    pub edge_linewidth: f64,
    /// Optional color for interior gridlines.
    pub grid_color: Option<Color>,
    /// Opacity `[0.0, 1.0]` for interior gridlines (default `0.34`).
    pub grid_alpha: f32,
    /// Optional background fill color inside the fundamental triangle.
    pub facecolor: Option<Color>,
    /// Font size in pt for vertex labels (default `10.0`).
    pub vertex_fontsize: f64,
    /// If `true` and `color` is `None`, color each crystal direction by the standard cubic EBSD IPF RGB key (default `true`).
    pub color_by_ipf: bool,
    /// Explicit uniform marker color for projected directions (overrides `color_by_ipf` when `Some`).
    pub color: Option<Color>,
    /// Marker shape for projected crystal directions (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Marker area in pt^2 for projected crystal directions (default `38.0`).
    pub markersize: f64,
    /// Optional marker outline color.
    pub edgecolor: Option<Color>,
    /// Marker outline width in pt (default `0.75`).
    pub edgewidth: f64,
    /// Marker opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the projected crystal directions.
    pub label: Option<String>,
    /// Optional per-direction text labels paired by index with `directions`.
    pub direction_labels: Option<Vec<String>>,
    /// Font size in pt for `direction_labels` (default `8.0`).
    pub label_fontsize: f64,
    /// Base z-order for the IPF triangle frame (default `4`).
    pub zorder: i32,
}

impl Default for IpfTriangleConfig {
    fn default() -> Self {
        Self {
            kind: StereonetKind::Wulff,
            show_grid: true,
            grid_spacing_deg: 15.0,
            show_vertex_labels: true,
            label_001: "[001]".to_string(),
            label_101: "[101]".to_string(),
            label_111: "[111]".to_string(),
            n_arc_pts: 96,
            edge_color: None,
            edge_linewidth: 1.35,
            grid_color: None,
            grid_alpha: 0.34,
            facecolor: None,
            vertex_fontsize: 10.0,
            color_by_ipf: true,
            color: None,
            marker: MarkerShape::Circle,
            markersize: 38.0,
            edgecolor: None,
            edgewidth: 0.75,
            alpha: 0.95,
            label: None,
            direction_labels: None,
            label_fontsize: 8.0,
            zorder: 4,
        }
    }
}
