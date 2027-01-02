//! Reference lines and spans (`hline`, `vline`, `hspan`, `vspan`).

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        y,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        dash_pattern = None,
        dash_offset = None
    ))]
    pub fn add_hline(
        &mut self,
        axes_id: usize,
        y: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        dash_pattern: Option<Vec<f64>>,
        dash_offset: Option<f64>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
            zorder,
            dash_pattern,
            dash_offset,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        dash_pattern = None,
        dash_offset = None
    ))]
    pub fn add_vline(
        &mut self,
        axes_id: usize,
        x: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        dash_pattern: Option<Vec<f64>>,
        dash_offset: Option<f64>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
            zorder,
            dash_pattern,
            dash_offset,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        ymin,
        ymax,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    pub fn add_hspan(
        &mut self,
        axes_id: usize,
        ymin: f64,
        ymax: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            None => None,
            Some(c)
                if c.trim().eq_ignore_ascii_case("none")
                    || c.trim().eq_ignore_ascii_case("transparent") =>
            {
                Some(Color::TRANSPARENT)
            }
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            linewidth,
            label,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        xmin,
        xmax,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    pub fn add_vspan(
        &mut self,
        axes_id: usize,
        xmin: f64,
        xmax: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            None => None,
            Some(c)
                if c.trim().eq_ignore_ascii_case("none")
                    || c.trim().eq_ignore_ascii_case("transparent") =>
            {
                Some(Color::TRANSPARENT)
            }
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            linewidth,
            label,
            hatch: ht,
            zorder,
        });
        Ok(())
    }
}
