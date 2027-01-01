//! Figure constructors, mosaic/subplot grids, theme overrides, and super labels.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
    #[new]
    #[pyo3(signature = (
        nrows = 1,
        ncols = 1,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    pub fn new(
        nrows: usize,
        ncols: usize,
        width_ratios: Option<Vec<f64>>,
        height_ratios: Option<Vec<f64>>,
        ref_width_in: Option<f64>,
        ref_aspect: Option<f64>,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
        span_x: bool,
        span_y: bool,
        size_in: Option<(f64, f64)>,
        dpi: f64,
        theme_name: Option<&str>,
        align_row_titles: Option<bool>,
        align_labels: Option<bool>,
        outer_pad_pt: Option<f64>,
        inner_pad_pt: Option<f64>,
        panel_pad_pt: Option<f64>,
    ) -> PyResult<Self> {
        Self::subplots(
            nrows,
            ncols,
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (
        nrows = 1,
        ncols = 1,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    pub fn subplots(
        nrows: usize,
        ncols: usize,
        width_ratios: Option<Vec<f64>>,
        height_ratios: Option<Vec<f64>>,
        ref_width_in: Option<f64>,
        ref_aspect: Option<f64>,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
        span_x: bool,
        span_y: bool,
        size_in: Option<(f64, f64)>,
        dpi: f64,
        theme_name: Option<&str>,
        align_row_titles: Option<bool>,
        align_labels: Option<bool>,
        outer_pad_pt: Option<f64>,
        inner_pad_pt: Option<f64>,
        panel_pad_pt: Option<f64>,
    ) -> PyResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(PyValueError::new_err("nrows and ncols must be >= 1"));
        }
        let spec = configure_figure_grid(
            FigureSpec::subplots(nrows, ncols),
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )?;
        Ok(Self::from_spec(spec))
    }

    #[staticmethod]
    #[pyo3(signature = (
        nrows,
        ncols,
        cells,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    pub fn from_mosaic(
        nrows: usize,
        ncols: usize,
        cells: Vec<(usize, usize, usize, usize)>,
        width_ratios: Option<Vec<f64>>,
        height_ratios: Option<Vec<f64>>,
        ref_width_in: Option<f64>,
        ref_aspect: Option<f64>,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
        span_x: bool,
        span_y: bool,
        size_in: Option<(f64, f64)>,
        dpi: f64,
        theme_name: Option<&str>,
        align_row_titles: Option<bool>,
        align_labels: Option<bool>,
        outer_pad_pt: Option<f64>,
        inner_pad_pt: Option<f64>,
        panel_pad_pt: Option<f64>,
    ) -> PyResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(PyValueError::new_err("nrows and ncols must be >= 1"));
        }
        if cells.is_empty() {
            return Err(PyValueError::new_err("mosaic cells must not be empty"));
        }
        let theme = Theme::ultraplot();
        let grid = GridSpec::new(nrows, ncols, &theme);
        let mut axes = Vec::with_capacity(cells.len());
        for (id, (row, col, rowspan, colspan)) in cells.into_iter().enumerate() {
            if rowspan == 0 || colspan == 0 {
                return Err(PyValueError::new_err(format!(
                    "mosaic cell {id} has zero rowspan or colspan"
                )));
            }
            if row + rowspan > nrows || col + colspan > ncols {
                return Err(PyValueError::new_err(format!(
                    "mosaic cell {id} ({row}, {col}, {rowspan}, {colspan}) exceeds {nrows}x{ncols} grid"
                )));
            }
            axes.push(AxesSpec::new(
                id,
                GridCell {
                    row,
                    col,
                    rowspan,
                    colspan,
                },
            ));
        }
        let base_spec = FigureSpec {
            spec_version: plotato_core::FIGURE_SPEC_VERSION.to_string(),
            schema_version: plotato_core::FIGURE_SPEC_SCHEMA_VERSION,
            theme,
            size_in: None,
            dpi,
            grid,
            axes,
            guides: Vec::new(),
            suptitle: None,
            suptitle_color: None,
            suptitle_x: None,
            suptitle_y: None,
            suptitle_ha: None,
            suptitle_va: None,
            abc: None,
            annotations: Vec::new(),
            custom_colormaps: Default::default(),
            theme_override: None,
            text_mode: plotato_core::TextMode::default(),
            typst_preamble: None,
            interactive: None,
        };
        let spec = configure_figure_grid(
            base_spec,
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )?;
        Ok(Self::from_spec(spec))
    }

    pub fn set_theme_override(&mut self, overrides: &Bound<'_, PyAny>) -> PyResult<()> {
        let ov = parse_theme_override(overrides)?;
        if let Some(existing) = &mut self.spec.theme_override {
            if let Some(v) = ov.font_size {
                existing.font_size = Some(v);
            }
            if let Some(v) = ov.title_size {
                existing.title_size = Some(v);
            }
            if let Some(v) = ov.label_size {
                existing.label_size = Some(v);
            }
            if let Some(v) = ov.tick_label_size {
                existing.tick_label_size = Some(v);
            }
            if let Some(v) = ov.axes_linewidth {
                existing.axes_linewidth = Some(v);
            }
            if let Some(v) = ov.axes_edgecolor {
                existing.axes_edgecolor = Some(v);
            }
            if let Some(v) = ov.axes_facecolor {
                existing.axes_facecolor = Some(v);
            }
            if let Some(v) = ov.figure_facecolor {
                existing.figure_facecolor = Some(v);
            }
            if let Some(v) = ov.grid_color {
                existing.grid_color = Some(v);
            }
            if let Some(v) = ov.grid_alpha {
                existing.grid_alpha = Some(v);
            }
            if let Some(v) = ov.grid_linewidth {
                existing.grid_linewidth = Some(v);
            }
            if let Some(v) = ov.grid_minor_alpha {
                existing.grid_minor_alpha = Some(v);
            }
            if let Some(v) = ov.grid_linestyle {
                existing.grid_linestyle = Some(v);
            }
            if let Some(v) = ov.title_weight {
                existing.title_weight = Some(v);
            }
            if let Some(v) = ov.title_color {
                existing.title_color = Some(v);
            }
            if let Some(v) = ov.label_color {
                existing.label_color = Some(v);
            }
            if let Some(v) = ov.label_pad {
                existing.label_pad = Some(v);
            }
            if let Some(v) = ov.suptitle_size {
                existing.suptitle_size = Some(v);
            }
            if let Some(v) = ov.suptitle_weight {
                existing.suptitle_weight = Some(v);
            }
            if let Some(v) = ov.suptitle_pad {
                existing.suptitle_pad = Some(v);
            }
            if let Some(v) = ov.suptitle_color {
                existing.suptitle_color = Some(v);
            }
            if let Some(v) = ov.abc_size {
                existing.abc_size = Some(v);
            }
            if let Some(v) = ov.abc_weight {
                existing.abc_weight = Some(v);
            }
            if let Some(v) = ov.abc_color {
                existing.abc_color = Some(v);
            }
            if let Some(v) = ov.line_width {
                existing.line_width = Some(v);
            }
            if let Some(v) = ov.tick_major_size {
                existing.tick_major_size = Some(v);
            }
            if let Some(v) = ov.tick_minor_size {
                existing.tick_minor_size = Some(v);
            }
            if let Some(v) = ov.tick_minor_visible {
                existing.tick_minor_visible = Some(v);
            }
            if let Some(v) = ov.tick_direction {
                existing.tick_direction = Some(v);
            }
            if let Some(v) = ov.legend_frameon {
                existing.legend_frameon = Some(v);
            }
            if let Some(v) = ov.legend_font_size {
                existing.legend_font_size = Some(v);
            }
            if let Some(v) = ov.legend_borderpad_em {
                existing.legend_borderpad_em = Some(v);
            }
            if let Some(v) = ov.legend_handlelength_em {
                existing.legend_handlelength_em = Some(v);
            }
            if let Some(v) = ov.legend_handletextpad_em {
                existing.legend_handletextpad_em = Some(v);
            }
            if let Some(v) = ov.legend_labelspacing_em {
                existing.legend_labelspacing_em = Some(v);
            }
            if let Some(v) = ov.legend_columnspacing_em {
                existing.legend_columnspacing_em = Some(v);
            }
            if let Some(v) = ov.colorbar_width_pt {
                existing.colorbar_width_pt = Some(v);
            }
            if let Some(v) = ov.colorbar_pad_em {
                existing.colorbar_pad_em = Some(v);
            }
            if let Some(v) = ov.font_family {
                existing.font_family = Some(v);
            }
            if let Some(v) = ov.spines_top {
                existing.spines_top = Some(v);
            }
            if let Some(v) = ov.spines_right {
                existing.spines_right = Some(v);
            }
            if let Some(v) = ov.spines_bottom {
                existing.spines_bottom = Some(v);
            }
            if let Some(v) = ov.spines_left {
                existing.spines_left = Some(v);
            }
            if let Some(v) = ov.axes_grid {
                existing.axes_grid = Some(v);
            }
            if let Some(v) = ov.axes_grid_minor {
                existing.axes_grid_minor = Some(v);
            }
            if let Some(v) = ov.cycle {
                existing.cycle = Some(v);
            }
            if let Some(v) = ov.cmap_sequential {
                existing.cmap_sequential = Some(v);
            }
            if let Some(v) = ov.cmap_diverging {
                existing.cmap_diverging = Some(v);
            }
        } else {
            self.spec.theme_override = Some(ov);
        }
        Ok(())
    }

    #[pyo3(signature = (
        wspace_pt = None,
        hspace_pt = None,
        left_pad_pt = None,
        right_pad_pt = None,
        top_pad_pt = None,
        bottom_pad_pt = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None,
        align_labels = None,
        clear_wspace = false,
        clear_hspace = false
    ))]
    pub fn set_grid_spacing(
        &mut self,
        wspace_pt: Option<f64>,
        hspace_pt: Option<f64>,
        left_pad_pt: Option<f64>,
        right_pad_pt: Option<f64>,
        top_pad_pt: Option<f64>,
        bottom_pad_pt: Option<f64>,
        outer_pad_pt: Option<f64>,
        inner_pad_pt: Option<f64>,
        panel_pad_pt: Option<f64>,
        align_labels: Option<bool>,
        clear_wspace: bool,
        clear_hspace: bool,
    ) -> PyResult<()> {
        if clear_wspace {
            self.spec.grid.wspace_pt = None;
        }
        if clear_hspace {
            self.spec.grid.hspace_pt = None;
        }
        if let Some(v) = wspace_pt {
            ensure_non_negative_finite(v, "wspace_pt")?;
            self.spec.grid.wspace_pt = Some(v);
        }
        if let Some(v) = hspace_pt {
            ensure_non_negative_finite(v, "hspace_pt")?;
            self.spec.grid.hspace_pt = Some(v);
        }
        if let Some(v) = left_pad_pt {
            ensure_non_negative_finite(v, "left_pad_pt")?;
            self.spec.grid.left_pad_pt = Some(v);
        }
        if let Some(v) = right_pad_pt {
            ensure_non_negative_finite(v, "right_pad_pt")?;
            self.spec.grid.right_pad_pt = Some(v);
        }
        if let Some(v) = top_pad_pt {
            ensure_non_negative_finite(v, "top_pad_pt")?;
            self.spec.grid.top_pad_pt = Some(v);
        }
        if let Some(v) = bottom_pad_pt {
            ensure_non_negative_finite(v, "bottom_pad_pt")?;
            self.spec.grid.bottom_pad_pt = Some(v);
        }
        if let Some(v) = outer_pad_pt {
            ensure_non_negative_finite(v, "outer_pad_pt")?;
            self.spec.grid.outer_pad_pt = v;
        }
        if let Some(v) = inner_pad_pt {
            ensure_non_negative_finite(v, "inner_pad_pt")?;
            self.spec.grid.inner_pad_pt = v;
        }
        if let Some(v) = panel_pad_pt {
            ensure_non_negative_finite(v, "panel_pad_pt")?;
            self.spec.grid.panel_pad_pt = Some(v);
        }
        if let Some(v) = align_labels {
            self.spec.grid.align_labels = v;
        }
        Ok(())
    }

    #[pyo3(signature = (left = None, right = None, top = None, bottom = None))]
    pub fn set_grid_super_labels(
        &mut self,
        left: Option<Vec<String>>,
        right: Option<Vec<String>>,
        top: Option<Vec<String>>,
        bottom: Option<Vec<String>>,
    ) {
        if let Some(v) = left {
            self.spec.grid.left_labels = v;
        }
        if let Some(v) = right {
            self.spec.grid.right_labels = v;
        }
        if let Some(v) = top {
            self.spec.grid.top_labels = v;
        }
        if let Some(v) = bottom {
            self.spec.grid.bottom_labels = v;
        }
    }

    #[pyo3(signature = (style = Some("a".to_string()), loc = None))]
    pub fn set_abc(&mut self, style: Option<String>, loc: Option<&str>) -> PyResult<()> {
        match style {
            None => self.spec.abc = None,
            Some(s) if s.is_empty() => self.spec.abc = None,
            Some(s) => {
                let abc_loc = match loc {
                    Some(l) => parse_abc_location(l)?,
                    None => self
                        .spec
                        .abc
                        .as_ref()
                        .map(|a| a.loc)
                        .unwrap_or(AbcLocation::UpperLeftOuter),
                };
                self.spec.abc = Some(AbcConfig {
                    style: s,
                    loc: abc_loc,
                });
            }
        }
        Ok(())
    }
}
