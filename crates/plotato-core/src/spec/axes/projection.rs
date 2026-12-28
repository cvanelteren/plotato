use super::super::*;
use super::axes_config::is_false;

/// Coordinate system and projection mode for a single [`AxesSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
pub enum AxesProjection {
    Cartesian2D,
    ThreeD(Camera3D),
    Polar,
    Geo {
        projection: GeoProjection,
        show_coastlines: bool,
        show_graticules: bool,
        ocean_color: Option<Color>,
        land_color: Option<Color>,
        #[serde(default)]
        show_borders: bool,
        #[serde(default)]
        show_rivers: bool,
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        lonlim: Option<(f64, f64)>,
        #[serde(default)]
        latlim: Option<(f64, f64)>,
        #[serde(default)]
        boundinglat: Option<f64>,
        #[serde(default)]
        lon_step: Option<f64>,
        #[serde(default)]
        lat_step: Option<f64>,
        #[serde(default)]
        show_labels: bool,
        #[serde(default)]
        show_lon_labels: Option<bool>,
        #[serde(default)]
        show_lat_labels: Option<bool>,
        #[serde(default)]
        dms: bool,
        #[serde(default)]
        show_lakes: bool,
        #[serde(default = "default_true_flag")]
        round_boundary: bool,
        #[serde(default)]
        show_minor_graticules: Option<bool>,
        #[serde(default)]
        coast_color: Option<Color>,
        #[serde(default)]
        border_color: Option<Color>,
        #[serde(default)]
        river_color: Option<Color>,
        #[serde(default)]
        lake_color: Option<Color>,
        #[serde(default)]
        show_innerborders: bool,
        #[serde(default)]
        innerborders_color: Option<Color>,
        #[serde(default)]
        lon_label_sides: Option<GeoLabelSides>,
        #[serde(default)]
        lat_label_sides: Option<GeoLabelSides>,
        #[serde(default)]
        rotate_labels: bool,
        #[serde(default)]
        lon_lines: Option<Vec<f64>>,
        #[serde(default)]
        lat_lines: Option<Vec<f64>>,
    },
    Globe3D {
        camera: Camera3D,
        show_coastlines: bool,
        show_graticules: bool,
        ocean_color: Color,
        land_color: Color,
        #[serde(default)]
        show_borders: bool,
        #[serde(default)]
        show_rivers: bool,
    },
    /// Native pure-Rust FITS Celestial World Coordinate System (WCS) projection.
    Wcs(WcsSpec),
    /// Native pure-Rust Taylor diagram projection (`quadrant` in `1..=4`).
    Taylor {
        #[serde(default = "default_taylor_quadrant")]
        quadrant: u8,
        #[serde(default)]
        std_max: Option<f64>,
        #[serde(default)]
        ref_std: Option<f64>,
        #[serde(default = "default_true_flag")]
        show_rmsd: bool,
        #[serde(default)]
        corr_ticks: Vec<f64>,
        #[serde(default)]
        theta_unit: Option<String>,
        #[serde(default)]
        corr_label: Option<String>,
    },
}

/// Curated cartographic basemap color & feature presets for geographic axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BasemapPreset {
    /// Natural Earth-inspired physical atlas (warm parchment land, soft azure ocean, slate coastlines, crisp rivers & lakes).
    Physical,
    /// Modern dark-mode cartography (deep midnight ocean, charcoal land, cool steel coastlines & muted graticules).
    Dark,
    /// Clean Positron/minimal publication basemap (alabaster land, whisper-light ocean, delicate hairline borders).
    Minimal,
    /// CARTO Voyager-inspired editorial basemap (warm linen land, pastel marine ocean, warm taupe borders, clear hydrography).
    Voyager,
    /// Oceanographic/marine focus (rich pelagic cerulean ocean, muted neutral stone land, crisp nautical linework).
    Ocean,
    /// Architectural cyanotype / blueprint map (deep Prussian blue ocean, cobalt land, luminous ice-white linework).
    Blueprint,
}

/// Resolved palette and feature toggles for a [`BasemapPreset`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasemapStyle {
    /// Whether to fill continent and island land polygons.
    pub land: bool,
    /// Fill color applied to land polygons.
    pub land_color: Color,
    /// Whether to fill ocean background regions.
    pub ocean: bool,
    /// Fill color applied to ocean regions.
    pub ocean_color: Color,
    /// Whether to stroke Natural Earth coastlines.
    pub coastlines: bool,
    /// Stroke color for coastlines.
    pub coastlines_color: Color,
    /// Whether to stroke international country borders.
    pub borders: bool,
    /// Stroke color for international borders.
    pub borders_color: Color,
    /// Whether to draw major inland lakes.
    pub lakes: bool,
    /// Fill color for inland lakes.
    pub lakes_color: Color,
    /// Whether to stroke major river networks.
    pub rivers: bool,
    /// Stroke color for rivers.
    pub rivers_color: Color,
    /// Whether to display primary latitude/longitude graticule lines.
    pub gridlines: bool,
    /// Stroke color for graticules and gridlines.
    pub gridlines_color: Color,
    /// Whether to display minor graticule subdivisions.
    pub minor_gridlines: bool,
    /// Contrast stroke color applied to the map frame and tick labels.
    pub frame_color: Color,
}

impl BasemapPreset {
    /// Parse a basemap preset name (case-insensitive, supports common cartographic aliases).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "physical" | "natural" | "atlas" | "terrain" | "earth" => Ok(Self::Physical),
            "dark" | "darkmatter" | "dark_matter" | "dark-matter" | "night" => Ok(Self::Dark),
            "minimal" | "light" | "positron" | "clean" | "grayscale" | "greyscale" => {
                Ok(Self::Minimal)
            }
            "voyager" | "editorial" | "carto" | "streets" => Ok(Self::Voyager),
            "ocean" | "marine" | "bathymetry" | "sea" | "nautical" => Ok(Self::Ocean),
            "blueprint" | "cyanotype" | "technical" | "drafting" => Ok(Self::Blueprint),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid basemap preset {other:?}; expected 'physical', 'dark', 'minimal', 'voyager', 'ocean', or 'blueprint'"
            ))),
        }
    }
    /// Return the canonical lowercase preset name.
    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Physical => "physical",
            Self::Dark => "dark",
            Self::Minimal => "minimal",
            Self::Voyager => "voyager",
            Self::Ocean => "ocean",
            Self::Blueprint => "blueprint",
        }
    }

    /// Return all 6 built-in basemap presets.
    pub fn all() -> &'static [Self] {
        &[
            Self::Physical,
            Self::Dark,
            Self::Minimal,
            Self::Voyager,
            Self::Ocean,
            Self::Blueprint,
        ]
    }

    /// Resolve the coordinated cartographic palette and feature visibility for this preset.
    pub fn style(self) -> BasemapStyle {
        match self {
            Self::Physical => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(236, 232, 221, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(203, 227, 244, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(79, 98, 114, 255),
                borders: true,
                borders_color: Color::from_rgba8(141, 136, 124, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(183, 215, 238, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(108, 163, 204, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(109, 131, 150, 115),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(55, 65, 81, 255),
            },
            Self::Dark => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(31, 41, 55, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(17, 24, 39, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(75, 94, 116, 255),
                borders: true,
                borders_color: Color::from_rgba8(55, 70, 89, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(20, 33, 51, 255),
                rivers: false,
                rivers_color: Color::from_rgba8(45, 88, 120, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(100, 116, 139, 90),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(148, 163, 184, 255),
            },
            Self::Minimal => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(233, 237, 242, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(248, 250, 252, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(148, 163, 184, 255),
                borders: true,
                borders_color: Color::from_rgba8(203, 213, 225, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(241, 245, 249, 255),
                rivers: false,
                rivers_color: Color::from_rgba8(203, 213, 225, 255),
                gridlines: false,
                gridlines_color: Color::from_rgba8(148, 163, 184, 76),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(100, 116, 139, 255),
            },
            Self::Voyager => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(244, 241, 234, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(212, 233, 247, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(118, 147, 168, 255),
                borders: true,
                borders_color: Color::from_rgba8(184, 175, 162, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(196, 225, 245, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(126, 182, 220, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(138, 160, 178, 96),
                minor_gridlines: false,
                frame_color: Color::from_rgba8(71, 85, 105, 255),
            },
            Self::Ocean => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(220, 218, 211, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(184, 216, 238, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(56, 85, 110, 255),
                borders: false,
                borders_color: Color::from_rgba8(167, 164, 156, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(168, 205, 232, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(91, 148, 190, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(74, 115, 150, 102),
                minor_gridlines: true,
                frame_color: Color::from_rgba8(43, 69, 91, 255),
            },
            Self::Blueprint => BasemapStyle {
                land: true,
                land_color: Color::from_rgba8(22, 58, 102, 255),
                ocean: true,
                ocean_color: Color::from_rgba8(12, 36, 66, 255),
                coastlines: true,
                coastlines_color: Color::from_rgba8(216, 240, 255, 255),
                borders: true,
                borders_color: Color::from_rgba8(126, 180, 220, 255),
                lakes: true,
                lakes_color: Color::from_rgba8(14, 43, 77, 255),
                rivers: true,
                rivers_color: Color::from_rgba8(137, 196, 238, 255),
                gridlines: true,
                gridlines_color: Color::from_rgba8(147, 197, 253, 108),
                minor_gridlines: true,
                frame_color: Color::from_rgba8(219, 234, 254, 255),
            },
        }
    }
}

impl AxesProjection {
    /// Construct a default `AxesProjection::Geo` with standard defaults for the given projection.
    pub fn geo(projection: GeoProjection) -> Self {
        Self::Geo {
            projection,
            show_coastlines: false,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        }
    }

    /// Apply a curated [`BasemapPreset`] directly to a `Geo` or `Globe3D` projection.
    pub fn apply_basemap(&mut self, preset: BasemapPreset) {
        let s = preset.style();
        match self {
            Self::Geo {
                show_coastlines,
                show_graticules,
                ocean_color,
                land_color,
                show_borders,
                show_rivers,
                show_lakes,
                show_minor_graticules,
                coast_color,
                border_color,
                river_color,
                lake_color,
                ..
            } => {
                *land_color = s.land.then_some(s.land_color);
                *ocean_color = s.ocean.then_some(s.ocean_color);
                *show_coastlines = s.coastlines;
                *coast_color = Some(s.coastlines_color);
                *show_borders = s.borders;
                *border_color = Some(s.borders_color);
                *show_lakes = s.lakes;
                *lake_color = Some(s.lakes_color);
                *show_rivers = s.rivers;
                *river_color = Some(s.rivers_color);
                *show_graticules = s.gridlines;
                *show_minor_graticules = Some(s.minor_gridlines);
            }
            Self::Globe3D {
                show_coastlines,
                show_graticules,
                ocean_color,
                land_color,
                show_borders,
                show_rivers,
                ..
            } => {
                *land_color = s.land_color;
                *ocean_color = s.ocean_color;
                *show_coastlines = s.coastlines;
                *show_borders = s.borders;
                *show_rivers = s.rivers;
                *show_graticules = s.gridlines;
            }
            _ => {}
        }
    }
}

pub(in crate::spec) fn default_taylor_quadrant() -> u8 {
    1
}

pub(in crate::spec) fn default_true_flag() -> bool {
    true
}

pub(in crate::spec) fn default_theta_dir() -> f64 {
    1.0
}

pub(in crate::spec) fn default_r_label_pos_deg() -> f64 {
    22.5
}

/// Companion configuration for `AxesProjection::Polar` stored on [`AxesConfig`],
/// preserving 100% backward compatibility with the unit `AxesProjection::Polar` variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarConfig {
    /// Angular offset of zero azimuth in degrees (`0.0` = East, `90.0` = North).
    #[serde(default)]
    pub theta0_deg: f64,
    /// Angular sweep direction (`1.0` for counter-clockwise, `-1.0` for clockwise).
    #[serde(default = "default_theta_dir")]
    pub theta_dir: f64,
    /// Optional angular sector limits `(theta_min_deg, theta_max_deg)` in degrees.
    #[serde(default)]
    pub thetalim: Option<(f64, f64)>,
    /// Optional radial origin offset `r0` placed at the polar center.
    #[serde(default)]
    pub r0: Option<f64>,
    /// Azimuth angle in degrees where radial tick labels are positioned.
    #[serde(default = "default_r_label_pos_deg")]
    pub r_label_pos_deg: f64,
    /// Whether to draw the outer circular boundary border of the polar plot.
    #[serde(default = "default_true_flag")]
    pub show_r_border: bool,
    /// Whether to apply a logarithmic scale to the radial coordinate.
    #[serde(default)]
    pub r_scale_log: bool,
    /// Optional uniform angular grid spacing in degrees.
    #[serde(default)]
    pub theta_step_deg: Option<f64>,
    /// Optional label describing the angular (theta) coordinate.
    #[serde(default)]
    pub theta_label: Option<String>,
    /// Optional label describing the radial (`r`) coordinate.
    #[serde(default)]
    pub r_label: Option<String>,
}

impl Default for PolarConfig {
    fn default() -> Self {
        Self {
            theta0_deg: 0.0,
            theta_dir: 1.0,
            thetalim: None,
            r0: None,
            r_label_pos_deg: 22.5,
            show_r_border: true,
            r_scale_log: false,
            theta_step_deg: None,
            theta_label: None,
            r_label: None,
        }
    }
}

/// Layering policy controlling whether gridlines draw below or above data and patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AxisBelow {
    /// Gridlines drawn below both patches and data series (default).
    #[default]
    Below,
    /// Gridlines drawn above patches and below lines/data series (`"line"`).
    Line,
    /// Gridlines drawn above both patches and data series (`False`).
    Above,
}

impl AxisBelow {
    /// Return `true` if this value equals the default [`AxisBelow::Below`].
    pub fn is_default(&self) -> bool {
        *self == Self::Below
    }
}

pub(in crate::spec) fn is_true(v: &bool) -> bool {
    *v
}

/// Embedded inset or explicitly positioned child axes specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsetSpec {
    /// Normalized rectangle `[x, y, width, height]` within the host axes or figure.
    pub bounds_frac: [f64; 4],
    /// When `true`, `bounds_frac` is interpreted in figure coordinates instead of host axes coordinates.
    #[serde(default, skip_serializing_if = "is_false")]
    pub bounds_in_figure: bool,
    /// Internal marker for the hidden full-canvas figure artist overlay (`fig.patches`/`fig.lines`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_figure_artist_overlay: bool,
    /// Explicit marker distinguishing user-created `fig.add_axes(...)` positioned axes
    /// (exposed in public `Figure.axes`) from host-owned `ax.inset_axes(..., transform="figure")`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_positioned_axes: bool,
    /// Whether to draw a zoom-region rectangle and connecting lines from the host axes to the inset.
    pub indicate_zoom: bool,
    /// Stroke color for the zoom-indicator box and connector lines.
    pub indicator_color: Color,
    /// Optional stroke width in points for the zoom-indicator outline.
    #[serde(default)]
    pub indicator_linewidth: Option<f64>,
    /// Optional translucent fill color inside the highlighted host zoom box.
    #[serde(default)]
    pub indicator_facecolor: Option<Color>,
    /// Whether to draw zoom-indicator connector lines with a dashed stroke.
    #[serde(default)]
    pub indicator_dashed: bool,
    /// Embedded axes specification rendered inside the inset bounds.
    pub axes: Box<AxesSpec>,
}

pub(in crate::spec) fn default_external_alpha() -> f32 {
    1.0
}

/// Optional pre-rendered RGBA PNG overlay attached to an axes slot (e.g. embedded
/// Cartopy, Astropy WCSAxes, or Seaborn figures passed into the native GPU viewer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalImageOverlay {
    /// Base64-encoded PNG image payload composited over the axes area.
    pub png_base64: String,
    /// When `true`, align the overlay to the outer axes bounding box rather than the inner plot box.
    #[serde(default)]
    pub box_outer: bool,
    /// Composite opacity for the overlay image in `[0.0, 1.0]`.
    #[serde(default = "default_external_alpha")]
    pub alpha: f32,
}

/// Explicit offset position for a single axes spine (e.g., `('axes', 1.2)` or `('outward', 20.0)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpineOffset {
    /// Which cardinal spine (`Top`, `Bottom`, `Left`, or `Right`) is repositioned.
    pub side: Side,
    /// Optional normalized axes-fraction position along the perpendicular dimension.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axes_frac: Option<f64>,
    /// Optional outward displacement away from the plot box in typographic points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outward_pt: Option<f64>,
}

/// Distinguishes twin axes sharing host X (`TwinX`, independent Y axis) vs sharing host Y
/// (`TwinY`, independent X axis).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TwinKind {
    TwinX,
    TwinY,
}
