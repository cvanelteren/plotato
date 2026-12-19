use crate::CoreError;
use crate::camera::Camera3D;
use crate::norm::ColorNorm;
use crate::scale::ScaleKind;
use megaplot_style::{
    Color, ColorCycle, Colormap, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub use megaplot_geo::GeoProjection;

/// Top-level serializable figure specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FigureSpec {
    pub theme: Theme,
    /// Optional explicit figure size `(width_in, height_in)` in inches.
    /// When `None`, computed deterministically from `grid.ref_width_in` and ratios.
    pub size_in: Option<(f64, f64)>,
    pub dpi: f64,
    pub grid: GridSpec,
    pub axes: Vec<AxesSpec>,
    pub guides: Vec<GuideSpec>,
    pub suptitle: Option<String>,
    pub abc: Option<AbcConfig>,
}

impl Default for FigureSpec {
    fn default() -> Self {
        Self::subplots(1, 1)
    }
}

impl FigureSpec {
    /// Construct a `nrows x ncols` grid of 2D axes with UltraPlot defaults.
    pub fn subplots(nrows: usize, ncols: usize) -> Self {
        let nrows = nrows.max(1);
        let ncols = ncols.max(1);
        let theme = Theme::ultraplot();
        let grid = GridSpec::new(nrows, ncols, &theme);
        let mut axes = Vec::with_capacity(nrows * ncols);
        let mut id = 0;
        for row in 0..nrows {
            for col in 0..ncols {
                axes.push(AxesSpec::new(
                    id,
                    GridCell {
                        row,
                        col,
                        rowspan: 1,
                        colspan: 1,
                    },
                ));
                id += 1;
            }
        }
        Self {
            theme,
            size_in: None,
            dpi: 150.0,
            grid,
            axes,
            guides: Vec::new(),
            suptitle: None,
            abc: None,
        }
    }

    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    pub fn axes_mut(&mut self, id: usize) -> Option<&mut AxesSpec> {
        self.axes.iter_mut().find(|a| a.id == id)
    }

    pub fn axes_ref(&self, id: usize) -> Option<&AxesSpec> {
        self.axes.iter().find(|a| a.id == id)
    }

    /// Recursively search top-level axes, twin axes (`twin_x`/`twin_y`), and marginal panels for `id`.
    pub fn axes_ref_any(&self, id: usize) -> Option<&AxesSpec> {
        fn find_in(ax: &AxesSpec, id: usize) -> Option<&AxesSpec> {
            if ax.id == id {
                return Some(ax);
            }
            if let Some(tx) = &ax.twin_x
                && let Some(found) = find_in(tx, id)
            {
                return Some(found);
            }
            if let Some(ty) = &ax.twin_y
                && let Some(found) = find_in(ty, id)
            {
                return Some(found);
            }
            for panel in &ax.panels {
                if let Some(found) = find_in(&panel.axes, id) {
                    return Some(found);
                }
            }
            None
        }
        self.axes.iter().find_map(|ax| find_in(ax, id))
    }

    pub fn with_theme(mut self, theme: Theme) -> Self {
        self.theme = theme;
        self
    }

    pub fn with_size_in(mut self, width_in: f64, height_in: f64) -> Self {
        self.size_in = Some((width_in, height_in));
        self
    }

    pub fn with_dpi(mut self, dpi: f64) -> Self {
        self.dpi = dpi;
        self
    }

    pub fn with_suptitle(mut self, suptitle: impl Into<String>) -> Self {
        self.suptitle = Some(suptitle.into());
        self
    }

    pub fn with_abc(mut self, abc: AbcConfig) -> Self {
        self.abc = Some(abc);
        self
    }

    pub fn add_line(
        &mut self,
        axes_id: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
    ) -> Result<&mut Self, CoreError> {
        let theme = self.theme.clone();
        let ax = self
            .axes_mut(axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {axes_id}")))?;
        ax.add_line(x, y, label, &theme);
        Ok(self)
    }

    pub fn add_scatter(
        &mut self,
        axes_id: usize,
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<&str>,
    ) -> Result<&mut Self, CoreError> {
        let theme = self.theme.clone();
        let ax = self
            .axes_mut(axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {axes_id}")))?;
        ax.add_scatter(x, y, label, &theme);
        Ok(self)
    }

    pub fn add_bar(
        &mut self,
        axes_id: usize,
        positions: Vec<f64>,
        heights: Vec<f64>,
        width: f64,
        label: Option<&str>,
    ) -> Result<&mut Self, CoreError> {
        let theme = self.theme.clone();
        let ax = self
            .axes_mut(axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes id {axes_id}")))?;
        ax.add_bar(positions, heights, width, label, &theme);
        Ok(self)
    }

    pub fn add_colorbar(
        &mut self,
        target: GuideTarget,
        side: Side,
        colormap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        self.guides.push(GuideSpec::Colorbar {
            target,
            side,
            colormap: colormap.into(),
            vmin,
            vmax,
            label: label.map(ToString::to_string),
            ticks: None,
            width_pt: None,
            pad_pt: None,
        });
        self
    }

    pub fn add_legend(
        &mut self,
        target: GuideTarget,
        loc: LegendLocation,
        entries: Option<Vec<LegendEntry>>,
        title: Option<&str>,
    ) -> &mut Self {
        let resolved_entries = entries.unwrap_or_else(|| self.auto_legend_entries(&target));
        self.guides.push(GuideSpec::Legend {
            target,
            loc,
            entries: resolved_entries,
            title: title.map(ToString::to_string),
            ncols: None,
            frameon: None,
            fontsize: None,
        });
        self
    }

    pub fn auto_legend_entries(&self, target: &GuideTarget) -> Vec<LegendEntry> {
        let mut out = Vec::new();
        match target {
            GuideTarget::Axes(id) => {
                if let Some(ax) = self.axes_ref_any(*id) {
                    out.extend(ax.auto_legend_entries());
                }
            }
            GuideTarget::Figure => {
                for ax in &self.axes {
                    out.extend(ax.auto_legend_entries());
                }
            }
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => {
                for ax in &self.axes {
                    if ax.cell.row >= *row_start
                        && ax.cell.row <= *row_end
                        && ax.cell.col >= *col_start
                        && ax.cell.col <= *col_end
                    {
                        out.extend(ax.auto_legend_entries());
                    }
                }
            }
        }
        out
    }

    /// Resolve the effective [`ColorNorm`] for a colorbar target from the target axes' config.
    pub fn colorbar_norm(&self, target: &GuideTarget) -> ColorNorm {
        match target {
            GuideTarget::Axes(id) => self
                .axes_ref_any(*id)
                .map(|ax| ax.config.color_norm.clone())
                .unwrap_or_default(),
            GuideTarget::Figure => self
                .axes
                .first()
                .map(|ax| ax.config.color_norm.clone())
                .unwrap_or_default(),
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => self
                .axes
                .iter()
                .find(|ax| {
                    ax.cell.row >= *row_start
                        && ax.cell.row <= *row_end
                        && ax.cell.col >= *col_start
                        && ax.cell.col <= *col_end
                })
                .map(|ax| ax.config.color_norm.clone())
                .unwrap_or_default(),
        }
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if !self.dpi.is_finite() || self.dpi <= 0.0 {
            return Err(CoreError::InvalidSpec(format!("invalid dpi: {}", self.dpi)));
        }
        if let Some((w, h)) = self.size_in
            && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
        {
            return Err(CoreError::InvalidSpec(format!(
                "invalid size_in: ({w}, {h})"
            )));
        }
        if self.grid.nrows == 0 || self.grid.ncols == 0 {
            return Err(CoreError::InvalidSpec(
                "grid nrows and ncols must be >= 1".to_string(),
            ));
        }
        if self.grid.width_ratios.len() != self.grid.ncols {
            return Err(CoreError::DataLengthMismatch(format!(
                "grid.width_ratios length {} != grid.ncols {}",
                self.grid.width_ratios.len(),
                self.grid.ncols
            )));
        }
        if self.grid.height_ratios.len() != self.grid.nrows {
            return Err(CoreError::DataLengthMismatch(format!(
                "grid.height_ratios length {} != grid.nrows {}",
                self.grid.height_ratios.len(),
                self.grid.nrows
            )));
        }

        fn collect_nested_ids(ax: &AxesSpec, ids: &mut HashSet<usize>) {
            ids.insert(ax.id);
            if let Some(tx) = &ax.twin_x {
                collect_nested_ids(tx, ids);
            }
            if let Some(ty) = &ax.twin_y {
                collect_nested_ids(ty, ids);
            }
            for panel in &ax.panels {
                collect_nested_ids(&panel.axes, ids);
            }
        }

        let mut seen_top_ids = HashSet::with_capacity(self.axes.len());
        let mut valid_axes_ids = HashSet::with_capacity(self.axes.len());
        for ax in &self.axes {
            if !seen_top_ids.insert(ax.id) {
                return Err(CoreError::InvalidSpec(format!(
                    "duplicate axes id {}",
                    ax.id
                )));
            }
            collect_nested_ids(ax, &mut valid_axes_ids);
            if ax.cell.row + ax.cell.rowspan > self.grid.nrows
                || ax.cell.col + ax.cell.colspan > self.grid.ncols
            {
                return Err(CoreError::InvalidSpec(format!(
                    "axes {} cell {:?} exceeds {}x{} grid",
                    ax.id, ax.cell, self.grid.nrows, self.grid.ncols
                )));
            }
            ax.validate()?;
        }

        for guide in &self.guides {
            let target = match guide {
                GuideSpec::Colorbar {
                    target, vmin, vmax, ..
                } => {
                    if !vmin.is_finite() || !vmax.is_finite() {
                        return Err(CoreError::InvalidSpec(
                            "colorbar vmin/vmax must be finite".to_string(),
                        ));
                    }
                    target
                }
                GuideSpec::Legend { target, .. } => target,
            };
            if let GuideTarget::Axes(id) = target
                && !valid_axes_ids.contains(id)
            {
                return Err(CoreError::InvalidSpec(format!(
                    "guide references unknown axes id {id}"
                )));
            }
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShareMode {
    None,
    /// Hide interior ticks/labels on aligned columns (x) / rows (y) and synchronize limits.
    Auto,
    All,
    Row,
    Col,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    pub nrows: usize,
    pub ncols: usize,
    pub width_ratios: Vec<f64>,
    pub height_ratios: Vec<f64>,
    pub ref_width_in: f64,
    /// `width / height` aspect ratio for a single reference cell (default `4.0 / 3.0`).
    pub ref_aspect: f64,
    pub share_x: ShareMode,
    pub share_y: ShareMode,
    pub span_x: bool,
    pub span_y: bool,
    pub inner_pad_pt: f64,
    pub outer_pad_pt: f64,
}

impl GridSpec {
    pub fn new(nrows: usize, ncols: usize, theme: &Theme) -> Self {
        Self {
            nrows,
            ncols,
            width_ratios: vec![1.0; ncols],
            height_ratios: vec![1.0; nrows],
            ref_width_in: theme.ref_width_in,
            ref_aspect: 4.0 / 3.0,
            share_x: ShareMode::Auto,
            share_y: ShareMode::Auto,
            span_x: true,
            span_y: true,
            inner_pad_pt: theme.inner_pad_em * theme.font_size,
            outer_pad_pt: theme.outer_pad_em * theme.font_size,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridCell {
    pub row: usize,
    pub col: usize,
    pub rowspan: usize,
    pub colspan: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcConfig {
    pub style: String, // e.g. "a", "A", "(a)", "a."
    pub loc: AbcLocation,
}

impl Default for AbcConfig {
    fn default() -> Self {
        Self {
            style: "a".to_string(),
            loc: AbcLocation::UpperLeftOuter,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbcLocation {
    UpperLeftOuter,
    UpperLeftInner,
    UpperRightInner,
}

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
    },
    Globe3D {
        camera: Camera3D,
        show_coastlines: bool,
        show_graticules: bool,
        ocean_color: Color,
        land_color: Color,
    },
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
    pub patches: Vec<PatchSpec>,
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
            patches: Vec::new(),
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
            marker: MarkerShape::None,
            markersize: theme.marker_size,
            alpha: 1.0,
            step: StepMode::None,
            zorder,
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

    pub fn auto_legend_entries(&self) -> Vec<LegendEntry> {
        let mut out: Vec<LegendEntry> = self
            .series
            .iter()
            .filter_map(|s| s.legend_entry())
            .collect();
        out.extend(self.patches.iter().filter_map(|p| p.legend_entry()));
        if let Some(tx) = &self.twin_x {
            out.extend(tx.auto_legend_entries());
        }
        if let Some(ty) = &self.twin_y {
            out.extend(ty.auto_legend_entries());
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

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.cell.rowspan == 0 || self.cell.colspan == 0 {
            return Err(CoreError::InvalidSpec(format!(
                "axes {} rowspan/colspan must be >= 1",
                self.id
            )));
        }
        for (name, lim) in [
            ("xlim", self.config.xlim),
            ("ylim", self.config.ylim),
            ("zlim", self.config.zlim),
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
        for series in &self.series {
            validate_series(series)?;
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
        Ok(())
    }
}

fn validate_series(series: &SeriesSpec) -> Result<(), CoreError> {
    match series {
        SeriesSpec::Line { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Line: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Scatter {
            x, y, sizes, c_values, ..
        } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
            if !sizes.is_empty() && sizes.len() != 1 && sizes.len() != x.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: sizes.len() ({}) incompatible with x.len() ({})",
                    sizes.len(),
                    x.len()
                )));
            }
            if let Some(cv) = c_values
                && cv.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Scatter: c_values.len() ({}) != x.len() ({})",
                    cv.len(),
                    x.len()
                )));
            }
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            ..
        } => {
            if positions.len() != heights.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Bar: positions.len() ({}) != heights.len() ({})",
                    positions.len(),
                    heights.len()
                )));
            }
            if let Some(b) = bottoms
                && b.len() != heights.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Bar: bottoms.len() ({}) != heights.len() ({})",
                    b.len(),
                    heights.len()
                )));
            }
        }
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            if x.len() != y1.len() || x.len() != y2.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "FillBetween: lengths x={}, y1={}, y2={} do not match",
                    x.len(),
                    y1.len(),
                    y2.len()
                )));
            }
        }
        SeriesSpec::ErrorBar {
            x, y, xerr, yerr, ..
        } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
            if let Some(xe) = xerr
                && xe.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: xerr.len() ({}) != x.len() ({})",
                    xe.len(),
                    x.len()
                )));
            }
            if let Some(ye) = yerr
                && ye.len() != y.len()
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "ErrorBar: yerr.len() ({}) != y.len() ({})",
                    ye.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Image {
            data, nrows, ncols, ..
        } => {
            if data.len() != nrows * ncols {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Image: data.len() ({}) != nrows*ncols ({})",
                    data.len(),
                    nrows * ncols
                )));
            }
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            ..
        } => {
            if x_edges.len() != ncols + 1
                || y_edges.len() != nrows + 1
                || z.len() != nrows * ncols
            {
                return Err(CoreError::DataLengthMismatch(format!(
                    "QuadMesh: expected x_edges={}, y_edges={}, z={}",
                    ncols + 1,
                    nrows + 1,
                    nrows * ncols
                )));
            }
        }
        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            ..
        }
        | SeriesSpec::Surface3D {
            x,
            y,
            z,
            nrows,
            ncols,
            ..
        } => {
            let ok_1d = x.len() == *ncols && y.len() == *nrows;
            let ok_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
            if z.len() != nrows * ncols || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Grid series: incompatible x={}, y={}, z={} for {}x{}",
                    x.len(),
                    y.len(),
                    z.len(),
                    nrows,
                    ncols
                )));
            }
        }
        SeriesSpec::Quiver { x, y, u, v, .. } => {
            if x.len() != y.len() || x.len() != u.len() || x.len() != v.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Quiver: x, y, u, v must have equal lengths".to_string(),
                ));
            }
        }
        SeriesSpec::Scatter3D {
            x,
            y,
            z,
            sizes,
            c_values,
            ..
        } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: x, y, z must have equal lengths".to_string(),
                ));
            }
            if !sizes.is_empty() && sizes.len() != 1 && sizes.len() != x.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: incompatible sizes length".to_string(),
                ));
            }
            if let Some(cv) = c_values
                && cv.len() != x.len()
            {
                return Err(CoreError::DataLengthMismatch(
                    "Scatter3D: c_values length mismatch".to_string(),
                ));
            }
        }
        SeriesSpec::Line3D { x, y, z, .. } => {
            if x.len() != y.len() || x.len() != z.len() {
                return Err(CoreError::DataLengthMismatch(
                    "Line3D: x, y, z must have equal lengths".to_string(),
                ));
            }
        }
        SeriesSpec::Mesh3D {
            vertices,
            indices,
            vertex_colors,
            ..
        } => {
            if let Some(vc) = vertex_colors
                && vc.len() != vertices.len()
            {
                return Err(CoreError::DataLengthMismatch(
                    "Mesh3D: vertex_colors length != vertices length".to_string(),
                ));
            }
            let n = vertices.len();
            for tri in indices {
                if tri.iter().any(|&idx| idx as usize >= n) {
                    return Err(CoreError::InvalidSpec(format!(
                        "Mesh3D: triangle index out of bounds for {n} vertices"
                    )));
                }
            }
        }
        SeriesSpec::HexBin { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "HexBin: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Stem { x, y, .. } => {
            if x.len() != y.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Stem: x.len() ({}) != y.len() ({})",
                    x.len(),
                    y.len()
                )));
            }
        }
        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            ..
        } => {
            if !labels.is_empty() && labels.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: labels.len() ({}) != values.len() ({})",
                    labels.len(),
                    values.len()
                )));
            }
            if !colors.is_empty() && colors.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: colors.len() ({}) != values.len() ({})",
                    colors.len(),
                    values.len()
                )));
            }
            if !explode.is_empty() && explode.len() != values.len() {
                return Err(CoreError::DataLengthMismatch(format!(
                    "Pie: explode.len() ({}) != values.len() ({})",
                    explode.len(),
                    values.len()
                )));
            }
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            ..
        } => {
            let ok_1d = x.len() == *ncols && y.len() == *nrows;
            let ok_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
            if u.len() != nrows * ncols || v.len() != nrows * ncols || (!ok_1d && !ok_2d) {
                return Err(CoreError::DataLengthMismatch(format!(
                    "StreamPlot: incompatible x={}, y={}, u={}, v={} for {}x{}",
                    x.len(),
                    y.len(),
                    u.len(),
                    v.len(),
                    nrows,
                    ncols
                )));
            }
        }
        SeriesSpec::Histogram { .. }
        | SeriesSpec::BoxPlot { .. }
        | SeriesSpec::ViolinPlot { .. } => {}
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AxesConfig {
    pub title: Option<String>,
    pub title_align: TextAlign,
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
}

impl Default for AxesConfig {
    fn default() -> Self {
        Self {
            title: None,
            title_align: TextAlign::Center,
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
        }
    }
}

/// Geometric patch, reference line/span, or arrow annotation on an axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PatchSpec {
    HLine {
        y: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        alpha: f32,
        label: Option<String>,
    },
    VLine {
        x: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        alpha: f32,
        label: Option<String>,
    },
    HSpan {
        ymin: f64,
        ymax: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        label: Option<String>,
    },
    VSpan {
        xmin: f64,
        xmax: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        label: Option<String>,
    },
    Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
    },
    Circle {
        cx: f64,
        cy: f64,
        radius: f64,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
    },
    Polygon {
        points: Vec<[f64; 2]>,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
    },
    Arrow {
        x: f64,
        y: f64,
        xytext: [f64; 2],
        text: Option<String>,
        color: Color,
        linewidth: f64,
        head_length: f64,
        head_width: f64,
        font_size: Option<f64>,
    },
}

impl PatchSpec {
    pub fn legend_entry(&self) -> Option<LegendEntry> {
        match self {
            Self::HLine {
                color,
                linewidth,
                linestyle,
                label: Some(label),
                ..
            }
            | Self::VLine {
                color,
                linewidth,
                linestyle,
                label: Some(label),
                ..
            } => Some(LegendEntry {
                label: label.clone(),
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    marker: MarkerShape::None,
                },
            }),
            Self::HSpan {
                color,
                label: Some(label),
                ..
            }
            | Self::VSpan {
                color,
                label: Some(label),
                ..
            } => Some(LegendEntry {
                label: label.clone(),
                color: *color,
                kind: LegendSwatchKind::Patch,
            }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Top,
    Bottom,
    Left,
    Right,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelSpec {
    pub side: Side,
    pub width_pt: f64,
    pub pad_pt: f64,
    pub axes: Box<AxesSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotationSpec {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub color: Option<Color>,
    pub font_size: Option<f64>,
    pub align: TextAlign,
    pub in_axes_fraction: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepMode {
    None,
    Pre,
    Mid,
    Post,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxGroupData {
    pub label: Option<String>,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViolinGroupData {
    pub label: Option<String>,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Interpolation {
    Nearest,
    Bilinear,
}

/// Unified 2D + 3D scientific plot series specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SeriesSpec {
    Line {
        x: Vec<f64>,
        y: Vec<f64>,
        label: Option<String>,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        marker: MarkerShape,
        markersize: f64,
        alpha: f32,
        step: StepMode,
        zorder: i32,
    },
    Scatter {
        x: Vec<f64>,
        y: Vec<f64>,
        sizes: Vec<f64>,
        color: Color,
        c_values: Option<Vec<f64>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        marker: MarkerShape,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Bar {
        positions: Vec<f64>,
        heights: Vec<f64>,
        bottoms: Option<Vec<f64>>,
        width: f64,
        horizontal: bool,
        color: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        category_labels: Option<Vec<String>>,
        zorder: i32,
    },
    Histogram {
        values: Vec<f64>,
        bins: usize,
        range: Option<(f64, f64)>,
        density: bool,
        cumulative: bool,
        horizontal: bool,
        color: Color,
        edgecolor: Option<Color>,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    BoxPlot {
        groups: Vec<BoxGroupData>,
        positions: Vec<f64>,
        width: f64,
        horizontal: bool,
        show_fliers: bool,
        show_means: bool,
        color: Color,
        edgecolor: Color,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    ViolinPlot {
        groups: Vec<ViolinGroupData>,
        positions: Vec<f64>,
        width: f64,
        horizontal: bool,
        show_box: bool,
        show_median: bool,
        color: Color,
        edgecolor: Color,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    FillBetween {
        x: Vec<f64>,
        y1: Vec<f64>,
        y2: Vec<f64>,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        edgewidth: f64,
        label: Option<String>,
        zorder: i32,
    },
    ErrorBar {
        x: Vec<f64>,
        y: Vec<f64>,
        xerr: Option<Vec<f64>>,
        yerr: Option<Vec<f64>>,
        color: Color,
        linewidth: f64,
        capsize: f64,
        marker: MarkerShape,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Image {
        data: Vec<f64>,
        nrows: usize,
        ncols: usize,
        /// `[xmin, xmax, ymin, ymax]`
        extent: Option<[f64; 4]>,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        origin_lower: bool,
        interpolation: Interpolation,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    QuadMesh {
        /// Length `ncols + 1`
        x_edges: Vec<f64>,
        /// Length `nrows + 1`
        y_edges: Vec<f64>,
        /// Row-major `nrows * ncols`
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Contour {
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        levels: Vec<f64>,
        filled: bool,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Quiver {
        x: Vec<f64>,
        y: Vec<f64>,
        u: Vec<f64>,
        v: Vec<f64>,
        color: Color,
        scale: Option<f64>,
        linewidth: f64,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Surface3D {
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        wireframe: bool,
        alpha: f32,
        label: Option<String>,
    },
    Scatter3D {
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        sizes: Vec<f64>,
        color: Color,
        c_values: Option<Vec<f64>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
    },
    Line3D {
        x: Vec<f64>,
        y: Vec<f64>,
        z: Vec<f64>,
        color: Color,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
    },
    Mesh3D {
        vertices: Vec<[f64; 3]>,
        indices: Vec<[u32; 3]>,
        vertex_colors: Option<Vec<Color>>,
        face_color: Color,
        alpha: f32,
        label: Option<String>,
    },
    HexBin {
        x: Vec<f64>,
        y: Vec<f64>,
        gridsize: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        norm: ColorNorm,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Stem {
        x: Vec<f64>,
        y: Vec<f64>,
        baseline: f64,
        line_color: Color,
        marker_color: Color,
        linewidth: f64,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Pie {
        values: Vec<f64>,
        labels: Vec<String>,
        colors: Vec<Color>,
        explode: Vec<f64>,
        start_angle_deg: f64,
        show_pct: bool,
        alpha: f32,
        zorder: i32,
    },
    StreamPlot {
        x: Vec<f64>,
        y: Vec<f64>,
        u: Vec<f64>,
        v: Vec<f64>,
        nrows: usize,
        ncols: usize,
        density: f64,
        color: Option<Color>,
        colormap: Option<String>,
        linewidth: f64,
        arrow_size: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
}

impl SeriesSpec {
    pub fn label(&self) -> Option<&str> {
        match self {
            Self::Line { label, .. }
            | Self::Scatter { label, .. }
            | Self::Bar { label, .. }
            | Self::Histogram { label, .. }
            | Self::BoxPlot { label, .. }
            | Self::ViolinPlot { label, .. }
            | Self::FillBetween { label, .. }
            | Self::ErrorBar { label, .. }
            | Self::Image { label, .. }
            | Self::QuadMesh { label, .. }
            | Self::Contour { label, .. }
            | Self::Quiver { label, .. }
            | Self::Surface3D { label, .. }
            | Self::Scatter3D { label, .. }
            | Self::Line3D { label, .. }
            | Self::Mesh3D { label, .. }
            | Self::HexBin { label, .. }
            | Self::Stem { label, .. }
            | Self::StreamPlot { label, .. } => label.as_deref(),
            Self::Pie { .. } => None,
        }
    }

    pub fn legend_entry(&self) -> Option<LegendEntry> {
        let label = self.label()?.to_string();
        match self {
            Self::Line {
                color,
                linewidth,
                linestyle,
                marker,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    marker: *marker,
                },
            }),
            Self::Scatter { color, marker, .. } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker { marker: *marker },
            }),
            Self::Bar { color, .. }
            | Self::Histogram { color, .. }
            | Self::BoxPlot { color, .. }
            | Self::ViolinPlot { color, .. }
            | Self::FillBetween { color, .. } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
            }),
            Self::ErrorBar {
                color,
                linewidth,
                marker,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: *marker,
                },
            }),
            Self::Stem {
                line_color,
                linewidth,
                ..
            } => Some(LegendEntry {
                label,
                color: *line_color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::Circle,
                },
            }),
            Self::StreamPlot {
                color,
                colormap,
                linewidth,
                ..
            } => {
                let resolved_color = color.unwrap_or_else(|| {
                    colormap
                        .as_deref()
                        .and_then(|name| Colormap::by_name(name).ok())
                        .map(|cm| cm.sample(0.5))
                        .unwrap_or(Color::BLACK)
                });
                Some(LegendEntry {
                    label,
                    color: resolved_color,
                    kind: LegendSwatchKind::Line {
                        linewidth: *linewidth,
                        linestyle: LineStyle::Solid,
                        marker: MarkerShape::None,
                    },
                })
            }
            Self::Quiver { color, linewidth, .. } | Self::Line3D { color, linewidth, .. } => {
                Some(LegendEntry {
                    label,
                    color: *color,
                    kind: LegendSwatchKind::Line {
                        linewidth: *linewidth,
                        linestyle: LineStyle::Solid,
                        marker: MarkerShape::None,
                    },
                })
            }
            Self::Scatter3D { color, .. } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker {
                    marker: MarkerShape::Circle,
                },
            }),
            Self::Mesh3D { face_color, .. } => Some(LegendEntry {
                label,
                color: *face_color,
                kind: LegendSwatchKind::Patch,
            }),
            Self::Image { .. }
            | Self::QuadMesh { .. }
            | Self::Contour { .. }
            | Self::Surface3D { .. }
            | Self::HexBin { .. }
            | Self::Pie { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuideTarget {
    Axes(usize),
    Figure,
    GridSpan {
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LegendLocation {
    UpperRight,
    UpperLeft,
    LowerLeft,
    LowerRight,
    UpperCenter,
    LowerCenter,
    OuterTop,
    OuterBottom,
    OuterLeft,
    OuterRight,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LegendSwatchKind {
    Line {
        linewidth: f64,
        linestyle: LineStyle,
        marker: MarkerShape,
    },
    Marker {
        marker: MarkerShape,
    },
    Patch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegendEntry {
    pub label: String,
    pub color: Color,
    pub kind: LegendSwatchKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuideSpec {
    Colorbar {
        target: GuideTarget,
        side: Side,
        colormap: String,
        vmin: f64,
        vmax: f64,
        label: Option<String>,
        ticks: Option<Vec<f64>>,
        width_pt: Option<f64>,
        pad_pt: Option<f64>,
    },
    Legend {
        target: GuideTarget,
        loc: LegendLocation,
        entries: Vec<LegendEntry>,
        title: Option<String>,
        ncols: Option<usize>,
        frameon: Option<bool>,
        fontsize: Option<f64>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_helpers_and_json_round_trip() {
        let mut fig = FigureSpec::subplots(1, 2)
            .with_theme(Theme::ultraplot())
            .with_size_in(8.0, 3.5)
            .with_dpi(200.0)
            .with_suptitle("Experiment Summary");

        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], Some("Signal A"))
            .unwrap();
        fig.add_scatter(0, vec![0.5, 1.5], vec![1.5, 2.5], Some("Points"))
            .unwrap();
        fig.add_bar(1, vec![0.0, 1.0], vec![3.0, 5.0], 0.6, Some("Bars"))
            .unwrap();

        if let Some(ax0) = fig.axes_mut(0) {
            ax0.set_title("Left")
                .set_xlabel("Time (s)")
                .set_ylabel("Amplitude")
                .set_xlim(0.0, 2.0);
        }

        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            None,
            Some("Legend"),
        );
        fig.add_colorbar(
            GuideTarget::Axes(1),
            Side::Right,
            "Fire",
            0.0,
            10.0,
            Some("Intensity"),
        );

        assert!(fig.validate().is_ok());
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(0)).len(), 2);
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Figure).len(), 3);

        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert_eq!(fig, decoded);
    }

    #[test]
    fn validation_catches_bad_lengths_and_grid_bounds() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0], None).unwrap();
        assert!(matches!(
            fig.validate(),
            Err(CoreError::DataLengthMismatch(_))
        ));

        let mut fig2 = FigureSpec::subplots(1, 1);
        fig2.axes[0].cell.col = 1;
        assert!(matches!(fig2.validate(), Err(CoreError::InvalidSpec(_))));

        let mut fig3 = FigureSpec::subplots(1, 1);
        fig3.add_colorbar(GuideTarget::Axes(99), Side::Right, "Fire", 0.0, 1.0, None);
        assert!(matches!(fig3.validate(), Err(CoreError::InvalidSpec(_))));
    }

    #[test]
    fn v02_projections_patches_twins_and_series_round_trip() {
        let mut fig = FigureSpec::subplots(2, 2);

        // Polar axes with patches & Stem
        fig.axes[0].projection = AxesProjection::Polar;
        fig.axes[0].add_patch(PatchSpec::HLine {
            y: 1.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: Some("Threshold".to_string()),
        });
        fig.axes[0].add_patch(PatchSpec::VLine {
            x: 0.5,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Dotted,
            alpha: 0.8,
            label: None,
        });
        fig.axes[0].add_patch(PatchSpec::HSpan {
            ymin: 0.2,
            ymax: 0.8,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_rgba8(43, 91, 132, 64),
            alpha: 0.3,
            edgecolor: None,
            label: Some("Band".to_string()),
        });
        fig.axes[0].add_patch(PatchSpec::VSpan {
            xmin: 1.0,
            xmax: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_rgba8(200, 90, 50, 64),
            alpha: 0.3,
            edgecolor: Some(Color::BLACK),
            label: None,
        });
        fig.axes[0].add_patch(PatchSpec::Rect {
            x: 0.1,
            y: 0.2,
            width: 0.3,
            height: 0.4,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
        });
        fig.axes[0].add_patch(PatchSpec::Circle {
            cx: 0.5,
            cy: 0.5,
            radius: 0.25,
            facecolor: Color::WHITE,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.5,
        });
        fig.axes[0].add_patch(PatchSpec::Polygon {
            points: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            facecolor: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.5,
        });
        fig.axes[0].add_patch(PatchSpec::Arrow {
            x: 1.0,
            y: 2.0,
            xytext: [0.5, 1.5],
            text: Some("Peak".to_string()),
            color: Color::BLACK,
            linewidth: 1.0,
            head_length: 6.0,
            head_width: 4.0,
            font_size: Some(8.0),
        });
        fig.axes[0].add_series(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0],
            y: vec![1.0, 3.0, 2.0],
            baseline: 0.0,
            line_color: Color::BLACK,
            marker_color: Color::BLACK,
            linewidth: 1.2,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Stems".to_string()),
            zorder: 0,
        });

        // Geo axes with HexBin & twin_x
        fig.axes[1].projection = AxesProjection::Geo {
            projection: GeoProjection::Orthographic {
                center_lon: -20.0,
                center_lat: 35.0,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(220, 235, 248, 255)),
            land_color: Some(Color::from_rgba8(235, 230, 220, 255)),
        };
        fig.axes[1].config.color_norm = ColorNorm::TwoSlope { vcenter: 5.0 };
        fig.axes[1].add_series(SeriesSpec::HexBin {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            gridsize: 15,
            colormap: "Fire".to_string(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Log,
            alpha: 0.9,
            label: Some("Density".to_string()),
            zorder: 1,
        });
        let mut twin = AxesSpec::new(100, fig.axes[1].cell);
        twin.add_line(vec![0.0, 1.0], vec![10.0, 20.0], Some("Twin"), &fig.theme);
        fig.axes[1].twin_x = Some(Box::new(twin));

        // Globe3D axes with StreamPlot
        fig.axes[2].projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: false,
            ocean_color: Color::from_rgba8(30, 60, 120, 255),
            land_color: Color::from_rgba8(90, 130, 80, 255),
        };
        fig.axes[2].add_series(SeriesSpec::StreamPlot {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0; 4],
            v: vec![0.0; 4],
            nrows: 2,
            ncols: 2,
            density: 1.0,
            color: None,
            colormap: Some("Viridis".to_string()),
            linewidth: 1.0,
            arrow_size: 1.0,
            alpha: 1.0,
            label: Some("Flow".to_string()),
            zorder: 0,
        });

        // Pie chart
        fig.axes[3].add_series(SeriesSpec::Pie {
            values: vec![30.0, 50.0, 20.0],
            labels: vec!["A".into(), "B".into(), "C".into()],
            colors: vec![],
            explode: vec![0.0, 0.1, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 1.0,
            zorder: 0,
        });

        assert!(fig.validate().is_ok());
        assert_eq!(fig.axes[0].auto_legend_entries().len(), 3);
        assert_eq!(fig.axes[1].auto_legend_entries().len(), 1);
        assert_eq!(fig.axes[2].auto_legend_entries().len(), 1);
        assert_eq!(
            fig.colorbar_norm(&GuideTarget::Axes(1)),
            ColorNorm::TwoSlope { vcenter: 5.0 }
        );

        let json = fig.to_json().unwrap();
        let decoded = FigureSpec::from_json(&json).unwrap();
        assert_eq!(fig, decoded);
    }

    #[test]
    fn v02_series_validation_errors() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::HexBin {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            gridsize: 10,
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        assert!(matches!(fig.validate(), Err(CoreError::DataLengthMismatch(_))));

        fig.axes[0].series.clear();
        fig.axes[0].add_series(SeriesSpec::Pie {
            values: vec![1.0, 2.0],
            labels: vec!["only_one".into()],
            colors: vec![],
            explode: vec![],
            start_angle_deg: 0.0,
            show_pct: false,
            alpha: 1.0,
            zorder: 0,
        });
        assert!(matches!(fig.validate(), Err(CoreError::DataLengthMismatch(_))));

        fig.axes[0].series.clear();
        fig.axes[0].add_series(SeriesSpec::StreamPlot {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0, 2.0],
            v: vec![1.0, 2.0],
            nrows: 2,
            ncols: 2,
            density: 1.0,
            color: None,
            colormap: None,
            linewidth: 1.0,
            arrow_size: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        assert!(matches!(fig.validate(), Err(CoreError::DataLengthMismatch(_))));
    }

    #[test]
    fn v01_json_backward_compat_deserializes_with_defaults() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S")).unwrap();
        let mut val = serde_json::to_value(&fig).unwrap();
        // Strip v0.2.0 fields to simulate a v0.1.0 JSON payload
        let ax_obj = val["axes"][0].as_object_mut().unwrap();
        ax_obj.remove("twin_x");
        ax_obj.remove("twin_y");
        ax_obj.remove("patches");
        ax_obj["config"].as_object_mut().unwrap().remove("color_norm");

        let v01_json = serde_json::to_string(&val).unwrap();
        let decoded = FigureSpec::from_json(&v01_json).unwrap();
        assert_eq!(decoded, fig);
    }

    #[test]
    fn guides_targeting_twin_and_panel_axes_validate_and_resolve() {
        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.theme.clone();
        let mut tx = AxesSpec::new(10, fig.axes[0].cell);
        tx.config.color_norm = ColorNorm::Log;
        tx.add_line(vec![0.0, 1.0], vec![10.0, 20.0], Some("Right"), &theme);
        let mut panel_ax = AxesSpec::new(11, fig.axes[0].cell);
        panel_ax.add_line(vec![0.0, 1.0], vec![1.0, 2.0], Some("Panel"), &theme);

        fig.axes[0].twin_x = Some(Box::new(tx));
        fig.axes[0].panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 36.0,
            pad_pt: 4.0,
            axes: Box::new(panel_ax),
        });

        fig.add_legend(GuideTarget::Axes(10), LegendLocation::UpperRight, None, None);
        fig.add_colorbar(GuideTarget::Axes(10), Side::Right, "Fire", 1.0, 100.0, None);
        fig.add_legend(GuideTarget::Axes(11), LegendLocation::UpperLeft, None, None);

        assert!(fig.validate().is_ok());
        assert_eq!(fig.colorbar_norm(&GuideTarget::Axes(10)), ColorNorm::Log);
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(10)).len(), 1);
        assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(11)).len(), 1);

        // Unknown axes id must still fail validation
        fig.add_legend(GuideTarget::Axes(999), LegendLocation::UpperLeft, None, None);
        assert!(fig.validate().is_err());
    }
}
