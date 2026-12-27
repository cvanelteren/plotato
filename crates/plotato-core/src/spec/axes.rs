use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    pub land: bool,
    pub land_color: Color,
    pub ocean: bool,
    pub ocean_color: Color,
    pub coastlines: bool,
    pub coastlines_color: Color,
    pub borders: bool,
    pub borders_color: Color,
    pub lakes: bool,
    pub lakes_color: Color,
    pub rivers: bool,
    pub rivers_color: Color,
    pub gridlines: bool,
    pub gridlines_color: Color,
    pub minor_gridlines: bool,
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

pub(super) fn default_taylor_quadrant() -> u8 {
    1
}

pub(super) fn default_true_flag() -> bool {
    true
}

pub(super) fn default_theta_dir() -> f64 {
    1.0
}

pub(super) fn default_r_label_pos_deg() -> f64 {
    22.5
}

/// Companion configuration for `AxesProjection::Polar` stored on [`AxesConfig`],
/// preserving 100% backward compatibility with the unit `AxesProjection::Polar` variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolarConfig {
    #[serde(default)]
    pub theta0_deg: f64,
    #[serde(default = "default_theta_dir")]
    pub theta_dir: f64,
    #[serde(default)]
    pub thetalim: Option<(f64, f64)>,
    #[serde(default)]
    pub r0: Option<f64>,
    #[serde(default = "default_r_label_pos_deg")]
    pub r_label_pos_deg: f64,
    #[serde(default = "default_true_flag")]
    pub show_r_border: bool,
    #[serde(default)]
    pub r_scale_log: bool,
    #[serde(default)]
    pub theta_step_deg: Option<f64>,
    #[serde(default)]
    pub theta_label: Option<String>,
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
    pub fn is_default(&self) -> bool {
        *self == Self::Below
    }
}

pub(super) fn is_true(v: &bool) -> bool {
    *v
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InsetSpec {
    pub bounds_frac: [f64; 4],
    #[serde(default, skip_serializing_if = "is_false")]
    pub bounds_in_figure: bool,
    /// Internal marker for the hidden full-canvas figure artist overlay (`fig.patches`/`fig.lines`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_figure_artist_overlay: bool,
    /// Explicit marker distinguishing user-created `fig.add_axes(...)` positioned axes
    /// (exposed in public `Figure.axes`) from host-owned `ax.inset_axes(..., transform="figure")`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_positioned_axes: bool,
    pub indicate_zoom: bool,
    pub indicator_color: Color,
    #[serde(default)]
    pub indicator_linewidth: Option<f64>,
    #[serde(default)]
    pub indicator_facecolor: Option<Color>,
    #[serde(default)]
    pub indicator_dashed: bool,
    pub axes: Box<AxesSpec>,
}

pub(super) fn default_external_alpha() -> f32 {
    1.0
}

/// Optional pre-rendered RGBA PNG overlay attached to an axes slot (e.g. embedded
/// Cartopy, Astropy WCSAxes, or Seaborn figures passed into the native GPU viewer).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalImageOverlay {
    pub png_base64: String,
    #[serde(default)]
    pub box_outer: bool,
    #[serde(default = "default_external_alpha")]
    pub alpha: f32,
}

/// Explicit offset position for a single axes spine (e.g., `('axes', 1.2)` or `('outward', 20.0)`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpineOffset {
    pub side: Side,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axes_frac: Option<f64>,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesSpec {
    pub id: usize,
    pub cell: GridCell,
    pub projection: AxesProjection,
    pub config: AxesConfig,
    pub series: Vec<SeriesSpec>,
    pub annotations: Vec<AnnotationSpec>,
    pub panels: Vec<PanelSpec>,
    #[serde(default)]
    pub twin_x: Option<Box<AxesSpec>>,
    #[serde(default)]
    pub twin_y: Option<Box<AxesSpec>>,
    #[serde(default)]
    pub extra_twins: Vec<AxesSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twin_kind: Option<TwinKind>,
    #[serde(default)]
    pub patches: Vec<PatchSpec>,
    #[serde(default)]
    pub insets: Vec<InsetSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_image: Option<ExternalImageOverlay>,
    /// Optional per-axes x-axis sharing group ID (assigned e.g. by patchwork composition to
    /// preserve a child figure's internal shared x-limits inside an unshared plate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_group_x: Option<u32>,
    /// Optional per-axes y-axis sharing group ID (assigned e.g. by patchwork composition to
    /// preserve a child figure's internal shared y-limits inside an unshared plate).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_group_y: Option<u32>,
}

impl AxesSpec {
    pub fn new(id: usize, cell: GridCell) -> Self {
        Self {
            id,
            cell,
            projection: AxesProjection::Cartesian2D,
            config: AxesConfig::default(),
            series: Vec::new(),
            annotations: Vec::new(),
            panels: Vec::new(),
            twin_x: None,
            twin_y: None,
            extra_twins: Vec::new(),
            twin_kind: None,
            patches: Vec::new(),
            insets: Vec::new(),
            external_image: None,
            share_group_x: None,
            share_group_y: None,
        }
    }

    pub fn next_cycle_color(&self, theme: &Theme) -> Color {
        let cycle = self.config.cycle.as_ref().unwrap_or(&theme.cycle);
        cycle.color_at(self.series.len())
    }

    pub fn add_series(&mut self, series: SeriesSpec) -> &mut Self {
        self.series.push(series);
        self
    }

    pub fn add_line(
        &mut self,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::Line {
            x,
            y,
            label: label.map(ToString::to_string),
            color,
            linewidth: theme.line_width,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: theme.marker_size,
            alpha: 1.0,
            step: StepMode::None,
            zorder,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        self
    }

    pub fn add_scatter(
        &mut self,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        let area = theme.marker_size * theme.marker_size;
        self.series.push(SeriesSpec::Scatter {
            x,
            y,
            sizes: vec![area],
            color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            zorder,
            source_len: None,
            source_indices: None,
        });
        self
    }

    pub fn add_bar(
        &mut self,
        positions: Vec<f64>,
        heights: Vec<f64>,
        width: f64,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::Bar {
            positions,
            heights,
            bottoms: None,
            width,
            horizontal: false,
            color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            category_labels: None,
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    pub fn add_histogram(
        &mut self,
        values: Vec<f64>,
        bins: usize,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::Histogram {
            values,
            bins,
            range: None,
            density: false,
            cumulative: false,
            horizontal: false,
            color,
            edgecolor: Some(theme.patch_edgecolor),
            alpha: 1.0,
            label: label.map(ToString::to_string),
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    pub fn add_fill_between(
        &mut self,
        x: Vec<f64>,
        y1: Vec<f64>,
        y2: Vec<f64>,
        label: Option<&str>,
        theme: &Theme,
    ) -> &mut Self {
        let color = self.next_cycle_color(theme);
        let zorder = self.series.len() as i32;
        self.series.push(SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha: 0.35,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            label: label.map(ToString::to_string),
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    pub fn add_annotation(&mut self, annotation: AnnotationSpec) -> &mut Self {
        self.annotations.push(annotation);
        self
    }

    pub fn add_patch(&mut self, patch: PatchSpec) -> &mut Self {
        self.patches.push(patch);
        self
    }

    pub fn add_display_list(
        &mut self,
        display_list: crate::display_list::DisplayList,
        label: Option<&str>,
        zorder: Option<i32>,
    ) -> &mut Self {
        let z = zorder.unwrap_or(self.series.len() as i32);
        self.series.push(SeriesSpec::DisplayList {
            display_list,
            label: label.map(ToString::to_string),
            legend_color: None,
            zorder: z,
        });
        self
    }

    pub fn auto_legend_entries(&self) -> Vec<LegendEntry> {
        let id = self.id;
        let stamp = |mut e: LegendEntry, key: String| {
            if e.source.is_none() {
                e.source = Some(key);
            }
            e
        };
        let mut out: Vec<LegendEntry> = self
            .series
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.legend_entry().map(|e| stamp(e, format!("s:{id}:{i}"))))
            .collect();
        out.extend(
            self.patches
                .iter()
                .enumerate()
                .filter_map(|(j, p)| p.legend_entry().map(|e| stamp(e, format!("p:{id}:{j}")))),
        );
        if let Some(tx) = &self.twin_x {
            out.extend(tx.auto_legend_entries());
        }
        if let Some(ty) = &self.twin_y {
            out.extend(ty.auto_legend_entries());
        }
        for twin in &self.extra_twins {
            out.extend(twin.auto_legend_entries());
        }
        for inset in &self.insets {
            out.extend(inset.axes.auto_legend_entries());
        }
        out
    }

    pub fn set_title(&mut self, title: impl Into<String>) -> &mut Self {
        self.config.title = Some(title.into());
        self
    }

    pub fn set_xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        self.config.xlabel = Some(xlabel.into());
        self
    }

    pub fn set_ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        self.config.ylabel = Some(ylabel.into());
        self
    }

    pub fn set_xlim(&mut self, min: f64, max: f64) -> &mut Self {
        self.config.xlim = Some((min, max));
        self
    }

    pub fn set_ylim(&mut self, min: f64, max: f64) -> &mut Self {
        self.config.ylim = Some((min, max));
        self
    }

    /// Apply a curated cartographic [`BasemapPreset`] to this axes in one ergonomic call,
    /// coordinating land, ocean, coastlines, borders, lakes, rivers, graticules, gridline color,
    /// canvas facecolor, and frame/tick contrast colors.
    pub fn apply_basemap(&mut self, preset: BasemapPreset) -> &mut Self {
        let s = preset.style();
        self.projection.apply_basemap(preset);
        self.config.facecolor = Some(s.ocean_color);
        self.config.grid_color = Some(s.gridlines_color);
        self.config.x_color = Some(s.frame_color);
        self.config.y_color = Some(s.frame_color);
        self
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.cell.rowspan == 0 || self.cell.colspan == 0 {
            return Err(CoreError::InvalidSpec(format!(
                "axes {} rowspan/colspan must be >= 1",
                self.id
            )));
        }
        if let AxesProjection::Taylor { quadrant, .. } = &self.projection
            && !(1..=4).contains(quadrant)
        {
            return Err(CoreError::InvalidSpec(format!(
                "axes {} Taylor quadrant must be in 1..=4, got {quadrant}",
                self.id
            )));
        }
        for (name, lim) in [
            ("xlim", self.config.xlim),
            ("ylim", self.config.ylim),
            ("zlim", self.config.zlim),
            ("x_bounds", self.config.x_bounds),
            ("y_bounds", self.config.y_bounds),
        ] {
            if let Some((a, b)) = lim
                && (!a.is_finite() || !b.is_finite())
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} {name} contains non-finite value ({a}, {b})",
                    self.id
                )));
            }
        }
        for (axis_name, scale, lim) in [
            ("x", &self.config.xscale, self.config.xlim),
            ("y", &self.config.yscale, self.config.ylim),
        ] {
            match scale {
                ScaleKind::Log { base } => {
                    if !base.is_finite() || *base <= 0.0 || (*base - 1.0).abs() <= 1e-12 {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} {axis_name}scale Log base must be finite, positive, and != 1, got {base}",
                            self.id
                        )));
                    }
                    if let Some((lo, hi)) = lim
                        && (lo <= 0.0 || hi <= 0.0)
                    {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} Log {axis_name}lim must be strictly positive, got ({lo}, {hi})",
                            self.id
                        )));
                    }
                }
                ScaleKind::Symlog {
                    linthresh,
                    linscale,
                    base,
                } => {
                    if !linthresh.is_finite()
                        || *linthresh <= 0.0
                        || !linscale.is_finite()
                        || *linscale <= 0.0
                        || !base.is_finite()
                        || *base <= 1.0
                    {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} invalid Symlog {axis_name}scale parameters (linthresh={linthresh}, linscale={linscale}, base={base})",
                            self.id
                        )));
                    }
                }
                ScaleKind::Power { gamma, .. } => {
                    if !gamma.is_finite() || *gamma <= 0.0 {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} Power {axis_name}scale gamma must be finite and positive, got {gamma}",
                            self.id
                        )));
                    }
                }
                ScaleKind::Asinh { linear_width } => {
                    if !linear_width.is_finite() || *linear_width <= 0.0 {
                        return Err(CoreError::InvalidSpec(format!(
                            "axes {} Asinh {axis_name}scale linear_width must be finite and positive, got {linear_width}",
                            self.id
                        )));
                    }
                }
                _ => {}
            }
        }
        for series in &self.series {
            validate_series(series)?;
        }
        if let Some(opts) = &self.config.scene3d {
            opts.validate()?;
            if opts.rasterize == RasterPolicy::Never
                && self
                    .series
                    .iter()
                    .any(|s| matches!(s, SeriesSpec::Layer(l) if matches!(l.as_ref(), LayerSpec::Volume(_))))
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} Scene3DOptions rasterize=Never is not supported for volume layers",
                    self.id
                )));
            }
        }
        for panel in &self.panels {
            panel.axes.validate()?;
        }
        if let Some(tx) = &self.twin_x {
            tx.validate()?;
        }
        if let Some(ty) = &self.twin_y {
            ty.validate()?;
        }
        for twin in &self.extra_twins {
            twin.validate()?;
        }
        for off in &self.config.spine_offsets {
            if let Some(f) = off.axes_frac
                && !f.is_finite()
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} spine_offset axes_frac must be finite",
                    self.id
                )));
            }
            if let Some(pt) = off.outward_pt
                && !pt.is_finite()
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} spine_offset outward_pt must be finite",
                    self.id
                )));
            }
        }
        for inset in &self.insets {
            if inset.bounds_frac.iter().any(|&v| !v.is_finite())
                || inset.bounds_frac[2] <= 0.0
                || inset.bounds_frac[3] <= 0.0
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} inset bounds_frac {:?} must be finite with positive width and height",
                    self.id, inset.bounds_frac
                )));
            }
            inset.axes.validate()?;
        }
        for sec in &self.config.secondary_axes {
            if !sec.tick_labels.is_empty() && sec.tick_labels.len() != sec.tick_values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "axes {} secondary axis tick_labels.len() ({}) != tick_values.len() ({})",
                    self.id,
                    sec.tick_labels.len(),
                    sec.tick_values.len()
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecondaryAxisSpec {
    pub side: Side,
    pub tick_values: Vec<f64>,
    pub tick_labels: Vec<String>,
    pub label: Option<String>,
}

/// Declarative tick or tick-label visibility/side specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TickLoc {
    Bottom,
    Top,
    Left,
    Right,
    Both,
    Neither,
}

impl TickLoc {
    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bottom" | "b" => Some(Self::Bottom),
            "top" | "t" => Some(Self::Top),
            "left" | "l" => Some(Self::Left),
            "right" | "r" => Some(Self::Right),
            "both" => Some(Self::Both),
            "neither" | "none" | "off" | "false" | "" => Some(Self::Neither),
            _ => None,
        }
    }
}

impl ScaleKind {
    /// Parse an axis scale name using its default parameters.
    ///
    /// Supports `"linear"`, `"log"` / `"log10"`, `"log2"`, `"ln"` / `"loge"`, `"symlog"`,
    /// `"datetime"` / `"date"`, `"logit"`, `"power"`, `"inverse"`,
    /// `"sine"` / `"sinelat"` / `"sine_lat"` / `"sin"`,
    /// `"mercator"` / `"merclat"` / `"mercator_lat"` / `"merc"`,
    /// `"exp"`, `"asinh"`, and `"logicle"` / `"biexponential"` / `"biexp"`.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "log" | "log10" => Some(Self::Log { base: 10.0 }),
            "log2" => Some(Self::Log { base: 2.0 }),
            "ln" | "loge" => Some(Self::Log {
                base: std::f64::consts::E,
            }),
            "symlog" => Some(Self::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            }),
            "datetime" | "date" => Some(Self::DateTime),
            "logit" => Some(Self::Logit),
            "power" => Some(Self::Power {
                gamma: 1.0,
                inverse: false,
            }),
            "inverse" => Some(Self::Inverse),
            "sine" | "sinelat" | "sine_lat" | "sin" => Some(Self::SineLat),
            "mercator" | "merclat" | "mercator_lat" | "merc" => {
                Some(Self::MercatorLat { thresh: 85.0 })
            }
            "exp" => Some(Self::Exp {
                a: std::f64::consts::E,
                b: 1.0,
                c: 1.0,
                inverse: false,
            }),
            "asinh" => Some(Self::Asinh { linear_width: 1.0 }),
            "logicle" | "biexponential" | "biexp" => Some(Self::logicle_default()),
            _ => None,
        }
    }
}

impl std::str::FromStr for ScaleKind {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s).ok_or_else(|| CoreError::InvalidSpec(format!("unknown scale kind: {s}")))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesConfig {
    pub title: Option<String>,
    pub title_align: TextAlign,
    #[serde(default)]
    pub ltitle: Option<String>,
    #[serde(default)]
    pub rtitle: Option<String>,
    #[serde(default)]
    pub ultitle: Option<String>,
    #[serde(default)]
    pub uctitle: Option<String>,
    #[serde(default)]
    pub urtitle: Option<String>,
    #[serde(default)]
    pub lltitle: Option<String>,
    #[serde(default)]
    pub lctitle: Option<String>,
    #[serde(default)]
    pub lrtitle: Option<String>,
    pub xlabel: Option<String>,
    pub ylabel: Option<String>,
    pub zlabel: Option<String>,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub zlim: Option<(f64, f64)>,
    pub xscale: ScaleKind,
    pub yscale: ScaleKind,
    pub zscale: ScaleKind,
    pub invert_x: bool,
    pub invert_y: bool,
    /// Optional fixed data aspect (`dy / dx` pixel ratio, e.g. `Some(1.0)` for equal aspect).
    pub aspect: Option<f64>,
    pub grid_x: Option<bool>,
    pub grid_y: Option<bool>,
    pub minor_ticks_x: Option<bool>,
    pub minor_ticks_y: Option<bool>,
    pub spines: Option<SpineVisibility>,
    pub xticks: Option<Vec<f64>>,
    pub yticks: Option<Vec<f64>>,
    pub xticklabels: Option<Vec<String>>,
    pub yticklabels: Option<Vec<String>>,
    pub tick_rotation_x: f64,
    pub facecolor: Option<Color>,
    pub margin_x: Option<f64>,
    pub margin_y: Option<f64>,
    pub cycle: Option<ColorCycle>,
    #[serde(default)]
    pub color_norm: ColorNorm,
    #[serde(default)]
    pub secondary_axes: Vec<SecondaryAxisSpec>,
    #[serde(default)]
    pub hatch: HatchPattern,
    #[serde(default)]
    pub grid_minor_x: Option<bool>,
    #[serde(default)]
    pub grid_minor_y: Option<bool>,
    #[serde(default)]
    pub tick_rotation_y: f64,
    #[serde(default)]
    pub x_tick_loc: Option<Side>,
    #[serde(default)]
    pub y_tick_loc: Option<Side>,
    #[serde(default)]
    pub xtick_loc: Option<TickLoc>,
    #[serde(default)]
    pub ytick_loc: Option<TickLoc>,
    #[serde(default)]
    pub xtick_label_loc: Option<TickLoc>,
    #[serde(default)]
    pub ytick_label_loc: Option<TickLoc>,
    #[serde(default)]
    pub tick_dir_x: Option<TickDirection>,
    #[serde(default)]
    pub tick_dir_y: Option<TickDirection>,
    /// Optional Tufte-style spine bounds `(lo, hi)` clipping only the drawn X spine line & X ticks
    /// without altering data `xlim`.
    #[serde(default, alias = "x_spine_bounds")]
    pub x_bounds: Option<(f64, f64)>,
    /// Optional Tufte-style spine bounds `(lo, hi)` clipping only the drawn Y spine line & Y ticks
    /// without altering data `ylim`.
    #[serde(default, alias = "y_spine_bounds")]
    pub y_bounds: Option<(f64, f64)>,
    #[serde(default)]
    pub x_spine_loc: Option<String>,
    #[serde(default)]
    pub y_spine_loc: Option<String>,
    #[serde(default)]
    pub xlabel_size: Option<f64>,
    #[serde(default)]
    pub ylabel_size: Option<f64>,
    #[serde(default)]
    pub xlabel_color: Option<Color>,
    #[serde(default)]
    pub ylabel_color: Option<Color>,
    #[serde(default)]
    pub xlabel_pos: Option<f64>,
    #[serde(default)]
    pub ylabel_pos: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xlabel_rotation: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ylabel_rotation: Option<f64>,
    #[serde(default)]
    pub x_color: Option<Color>,
    #[serde(default)]
    pub y_color: Option<Color>,
    #[serde(default)]
    pub tick_label_size_x: Option<f64>,
    #[serde(default)]
    pub tick_label_size_y: Option<f64>,
    #[serde(default)]
    pub tick_label_weight_x: Option<FontWeight>,
    #[serde(default)]
    pub tick_label_weight_y: Option<FontWeight>,
    #[serde(default)]
    pub abc_override: Option<String>,
    #[serde(default)]
    pub abc_loc_override: Option<AbcLocation>,
    #[serde(default)]
    pub polar: PolarConfig,
    #[serde(default)]
    pub x_locator: Option<LocatorSpec>,
    #[serde(default)]
    pub y_locator: Option<LocatorSpec>,
    #[serde(default)]
    pub x_formatter: Option<FormatterSpec>,
    #[serde(default)]
    pub y_formatter: Option<FormatterSpec>,
    #[serde(default)]
    pub xtick_len_pt: Option<f64>,
    #[serde(default)]
    pub ytick_len_pt: Option<f64>,
    #[serde(default)]
    pub xtick_minor_len_pt: Option<f64>,
    #[serde(default)]
    pub ytick_minor_len_pt: Option<f64>,
    #[serde(default)]
    pub xtick_width_pt: Option<f64>,
    #[serde(default)]
    pub ytick_width_pt: Option<f64>,
    #[serde(default)]
    pub title_pad_pt: Option<f64>,
    #[serde(default = "default_true_flag")]
    pub title_above: bool,
    #[serde(default)]
    pub title_border: bool,
    #[serde(default)]
    pub title_bbox: bool,
    #[serde(default)]
    pub abc_border: bool,
    #[serde(default)]
    pub abc_bbox: bool,
    #[serde(default)]
    pub spine_offsets: Vec<SpineOffset>,
    /// When `true` and one axis has explicit limits while the other is auto, compute auto bounds
    /// strictly from in-bounds data points.
    #[serde(default)]
    pub inbounds: bool,
    /// Optional per-axes gridline / graticule color override (set e.g. by [`BasemapPreset`]).
    #[serde(default)]
    pub grid_color: Option<Color>,
    #[serde(default)]
    pub grid_linestyle: Option<LineStyle>,
    #[serde(default)]
    pub grid_linewidth: Option<f64>,
    #[serde(default)]
    pub grid_alpha: Option<f64>,
    #[serde(default)]
    pub title_weight: Option<FontWeight>,
    #[serde(default)]
    pub title_color: Option<Color>,
    #[serde(default)]
    pub label_pad_x: Option<f64>,
    #[serde(default)]
    pub label_pad_y: Option<f64>,
    #[serde(default)]
    pub abc_size: Option<f64>,
    #[serde(default)]
    pub abc_color: Option<Color>,
    #[serde(default)]
    pub spine_linewidth: Option<f64>,
    #[serde(default)]
    pub spine_lw_bottom: Option<f64>,
    #[serde(default)]
    pub spine_lw_top: Option<f64>,
    #[serde(default)]
    pub spine_lw_left: Option<f64>,
    #[serde(default)]
    pub spine_lw_right: Option<f64>,
    #[serde(default)]
    pub grid_linestyle_x: Option<LineStyle>,
    #[serde(default)]
    pub grid_linestyle_y: Option<LineStyle>,
    #[serde(default)]
    pub grid_linewidth_x: Option<f64>,
    #[serde(default)]
    pub grid_linewidth_y: Option<f64>,
    #[serde(default)]
    pub grid_alpha_x: Option<f64>,
    #[serde(default)]
    pub grid_alpha_y: Option<f64>,
    #[serde(default)]
    pub grid_color_x: Option<Color>,
    #[serde(default)]
    pub grid_color_y: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_bottom: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_top: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_left: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spine_color_right: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_color_x: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_color_y: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_minor_color_x: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_minor_color_y: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_label_color_x: Option<Color>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_label_color_y: Option<Color>,
    /// Whether axis chrome (spines, ticks, tick labels, gridlines, xlabel/ylabel, and axes frame)
    /// is visible. Toggling `axis_on` preserves all underlying styling overrides.
    #[serde(default = "default_true_flag", skip_serializing_if = "is_true")]
    pub axis_on: bool,
    /// Whether the axes frame (spines and background patch) is visible.
    #[serde(default = "default_true_flag", skip_serializing_if = "is_true")]
    pub frame_on: bool,
    /// Controls gridline z-order relative to patches and series (`Below`, `Line`, or `Above`).
    #[serde(default, skip_serializing_if = "AxisBelow::is_default")]
    pub axisbelow: AxisBelow,
    /// Internal marker for a hidden implicit backing canvas created by `plt.figure()`
    /// or last-host `delaxes` (excluded from public `Figure.axes` on JSON round-trip).
    #[serde(default, skip_serializing_if = "is_false")]
    pub internal_backing_canvas: bool,
    /// Optional 3D layer lighting and static export rasterization options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene3d: Option<Scene3DOptions>,
}

impl Default for AxesConfig {
    fn default() -> Self {
        Self {
            title: None,
            title_align: TextAlign::Center,
            ltitle: None,
            rtitle: None,
            ultitle: None,
            uctitle: None,
            urtitle: None,
            lltitle: None,
            lctitle: None,
            lrtitle: None,
            xlabel: None,
            ylabel: None,
            zlabel: None,
            xlim: None,
            ylim: None,
            zlim: None,
            xscale: ScaleKind::Linear,
            yscale: ScaleKind::Linear,
            zscale: ScaleKind::Linear,
            invert_x: false,
            invert_y: false,
            aspect: None,
            grid_x: None,
            grid_y: None,
            minor_ticks_x: None,
            minor_ticks_y: None,
            spines: None,
            xticks: None,
            yticks: None,
            xticklabels: None,
            yticklabels: None,
            tick_rotation_x: 0.0,
            facecolor: None,
            margin_x: None,
            margin_y: None,
            cycle: None,
            color_norm: ColorNorm::Linear,
            secondary_axes: Vec::new(),
            hatch: HatchPattern::None,
            grid_minor_x: None,
            grid_minor_y: None,
            tick_rotation_y: 0.0,
            x_tick_loc: None,
            y_tick_loc: None,
            xtick_loc: None,
            ytick_loc: None,
            xtick_label_loc: None,
            ytick_label_loc: None,
            tick_dir_x: None,
            tick_dir_y: None,
            x_bounds: None,
            y_bounds: None,
            x_spine_loc: None,
            y_spine_loc: None,
            xlabel_size: None,
            ylabel_size: None,
            xlabel_color: None,
            ylabel_color: None,
            xlabel_pos: None,
            ylabel_pos: None,
            xlabel_rotation: None,
            ylabel_rotation: None,
            x_color: None,
            y_color: None,
            tick_label_size_x: None,
            tick_label_size_y: None,
            tick_label_weight_x: None,
            tick_label_weight_y: None,
            abc_override: None,
            abc_loc_override: None,
            polar: PolarConfig::default(),
            x_locator: None,
            y_locator: None,
            x_formatter: None,
            y_formatter: None,
            xtick_len_pt: None,
            ytick_len_pt: None,
            xtick_minor_len_pt: None,
            ytick_minor_len_pt: None,
            xtick_width_pt: None,
            ytick_width_pt: None,
            title_pad_pt: None,
            title_above: true,
            title_border: false,
            title_bbox: false,
            abc_border: false,
            abc_bbox: false,
            spine_offsets: Vec::new(),
            inbounds: false,
            grid_color: None,
            grid_linestyle: None,
            grid_linewidth: None,
            grid_alpha: None,
            title_weight: None,
            title_color: None,
            label_pad_x: None,
            label_pad_y: None,
            abc_size: None,
            abc_color: None,
            spine_linewidth: None,
            spine_lw_bottom: None,
            spine_lw_top: None,
            spine_lw_left: None,
            spine_lw_right: None,
            grid_linestyle_x: None,
            grid_linestyle_y: None,
            grid_linewidth_x: None,
            grid_linewidth_y: None,
            grid_alpha_x: None,
            grid_alpha_y: None,
            grid_color_x: None,
            grid_color_y: None,
            spine_color_bottom: None,
            spine_color_top: None,
            spine_color_left: None,
            spine_color_right: None,
            tick_color_x: None,
            tick_color_y: None,
            tick_minor_color_x: None,
            tick_minor_color_y: None,
            tick_label_color_x: None,
            tick_label_color_y: None,
            axis_on: true,
            frame_on: true,
            axisbelow: AxisBelow::Below,
            internal_backing_canvas: false,
            scene3d: None,
        }
    }
}

/// Geometric patch, reference line/span, or arrow annotation on an axes.
pub(super) fn is_false(v: &bool) -> bool {
    !*v
}
