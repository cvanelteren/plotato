use super::super::*;

/// Declarative specification for a single plot axes, its data series, annotations, and sub-axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesSpec {
    /// Unique numeric identifier for this axes within its parent [`FigureSpec`].
    pub id: usize,
    /// Grid row/column slot and span occupied by this axes.
    pub cell: GridCell,
    /// Coordinate projection (Cartesian 2D, 3D, Polar, Geo, Globe3D, WCS, or Taylor).
    pub projection: AxesProjection,
    /// Visual styling, limits, scales, ticks, labels, and chrome configuration.
    pub config: AxesConfig,
    /// Ordered list of plotted data series rendered inside this axes.
    pub series: Vec<SeriesSpec>,
    /// Text annotations anchored in data or axes-fraction coordinates.
    pub annotations: Vec<AnnotationSpec>,
    /// Marginal panel axes docked alongside this axes' edges.
    pub panels: Vec<PanelSpec>,
    /// Optional primary twin axes sharing this axes' x-axis with an independent y-axis.
    #[serde(default)]
    pub twin_x: Option<Box<AxesSpec>>,
    /// Optional primary twin axes sharing this axes' y-axis with an independent x-axis.
    #[serde(default)]
    pub twin_y: Option<Box<AxesSpec>>,
    /// Additional parasite twin axes beyond the primary `twin_x` / `twin_y` pair.
    #[serde(default)]
    pub extra_twins: Vec<AxesSpec>,
    /// Twin orientation metadata when this axes is stored inside `extra_twins`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twin_kind: Option<TwinKind>,
    /// Reference lines, spans, arrows, and geometric patches drawn on this axes.
    #[serde(default)]
    pub patches: Vec<PatchSpec>,
    /// Embedded zoom insets and explicitly positioned sub-axes owned by this axes.
    #[serde(default)]
    pub insets: Vec<InsetSpec>,
    /// Optional external pre-rendered PNG overlay composited onto this axes slot.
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
    /// Construct a new Cartesian 2D [`AxesSpec`] with the given `id` and grid `cell`.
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

    /// Return the next color in this axes' active color cycle (or the theme fallback cycle).
    pub fn next_cycle_color(&self, theme: &Theme) -> Color {
        let cycle = self.config.cycle.as_ref().unwrap_or(&theme.cycle);
        cycle.color_at(self.series.len())
    }

    /// Append a fully constructed [`SeriesSpec`] to this axes.
    pub fn add_series(&mut self, series: SeriesSpec) -> &mut Self {
        self.series.push(series);
        self
    }

    /// Append a themed 2D line series using the next cycle color.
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

    /// Append a themed 2D scatter series using the next cycle color.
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

    /// Append a themed vertical bar series using the next cycle color.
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

    /// Append a themed histogram series with `bins` equal-width bins.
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

    /// Append a themed shaded region between `y1` and `y2` along `x`.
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

    /// Append a text [`AnnotationSpec`] to this axes.
    pub fn add_annotation(&mut self, annotation: AnnotationSpec) -> &mut Self {
        self.annotations.push(annotation);
        self
    }

    /// Append a geometric or reference [`PatchSpec`] to this axes.
    pub fn add_patch(&mut self, patch: PatchSpec) -> &mut Self {
        self.patches.push(patch);
        self
    }

    /// Append a backend-agnostic 2D [`crate::display_list::DisplayList`] layer to this axes.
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

    /// Collect automatic [`LegendEntry`] items from all labeled series, patches, twins, and insets.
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

    /// Set the centered title displayed above this axes.
    pub fn set_title(&mut self, title: impl Into<String>) -> &mut Self {
        self.config.title = Some(title.into());
        self
    }

    /// Set the x-axis label text.
    pub fn set_xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        self.config.xlabel = Some(xlabel.into());
        self
    }

    /// Set the y-axis label text.
    pub fn set_ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        self.config.ylabel = Some(ylabel.into());
        self
    }

    /// Set explicit horizontal data limits `(min, max)`.
    pub fn set_xlim(&mut self, min: f64, max: f64) -> &mut Self {
        self.config.xlim = Some((min, max));
        self
    }

    /// Set explicit vertical data limits `(min, max)`.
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

    /// Validate cell spans, axis limits, scales, series payloads, panels, twins, and insets.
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
                ScaleKind::Asinh { linear_width }
                    if !linear_width.is_finite() || *linear_width <= 0.0 =>
                {
                    return Err(CoreError::InvalidSpec(format!(
                        "axes {} Asinh {axis_name}scale linear_width must be finite and positive, got {linear_width}",
                        self.id
                    )));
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

/// Secondary coordinate axis rendered on an opposite edge with explicit tick mapping.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecondaryAxisSpec {
    /// Axes edge where the secondary axis spine and labels are drawn.
    pub side: Side,
    /// Primary-axis data positions where secondary ticks are placed.
    pub tick_values: Vec<f64>,
    /// Formatted labels rendered at each corresponding entry of `tick_values`.
    pub tick_labels: Vec<String>,
    /// Optional axis label displayed alongside the secondary tick labels.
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
    /// Parse a tick location string (`"bottom"`, `"top"`, `"left"`, `"right"`, `"both"`, or `"neither"`).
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
