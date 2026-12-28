//! Geometric patches, arrows, cards, rounded rectangles, and curved arrows.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        cx,
        cy,
        radius,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_circle(
        &mut self,
        axes_id: usize,
        cx: f64,
        cy: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        points,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None,
        exclude_from_bounds = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_polygon(
        &mut self,
        axes_id: usize,
        points: &Bound<'_, PyAny>,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
        exclude_from_bounds: bool,
    ) -> PyResult<()> {
        let pts = extract_points_2d(points)?;
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Polygon {
            points: pts,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
            exclude_from_bounds,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        xytext,
        text = None,
        color = None,
        linewidth = None,
        head_length = 6.0,
        head_width = 4.0,
        font_size = None,
        clip_text = None,
        clip_ha = None,
        clip_va = None,
        clip_pad_pt = None,
        zorder = None,
        clip_rotation_deg = None,
        clip_bold = false,
        clip_italic = false,
        clip_linespacing = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_arrow(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        xytext: [f64; 2],
        text: Option<String>,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        font_size: Option<f64>,
        clip_text: Option<String>,
        clip_ha: Option<&str>,
        clip_va: Option<&str>,
        clip_pad_pt: Option<f64>,
        zorder: Option<i32>,
        clip_rotation_deg: Option<f64>,
        clip_bold: bool,
        clip_italic: bool,
        clip_linespacing: Option<f64>,
    ) -> PyResult<()> {
        let parsed_clip_ha = clip_ha.map(parse_text_align).transpose()?;
        let parsed_clip_va = clip_va.map(parse_text_valign).transpose()?;
        if let Some(pad) = clip_pad_pt {
            ensure_non_negative_finite(pad, "clip_pad_pt")?;
        }
        if let Some(ls) = clip_linespacing {
            ensure_positive_finite(ls, "clip_linespacing")?;
        }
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
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color: col,
            linewidth: lw,
            head_length,
            head_width,
            font_size,
            clip_text,
            clip_ha: parsed_clip_ha,
            clip_va: parsed_clip_va,
            clip_pad_pt,
            zorder,
            clip_rotation_deg,
            clip_bold,
            clip_italic,
            clip_linespacing,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        title = None,
        body = None,
        subtitle = None,
        footer = None,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        accent = None,
        accent_left = true,
        divider = true,
        shadow = true,
        alpha = 0.96,
        title_size = 10.5,
        body_size = 8.5
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_card(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        title: Option<String>,
        body: Option<String>,
        subtitle: Option<String>,
        footer: Option<String>,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        accent: Option<&str>,
        accent_left: bool,
        divider: bool,
        shadow: bool,
        alpha: f32,
        title_size: f32,
        body_size: f32,
    ) -> PyResult<()> {
        let theme = self.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let fc = facecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ac = accent
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let card = CardSpec {
            x,
            y,
            width,
            height,
            title,
            body,
            subtitle,
            footer,
            radius,
            facecolor: fc,
            edgecolor: ec,
            accent: ac,
            accent_left,
            divider,
            shadow,
            alpha,
            title_size,
            body_size,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_card(ax, &card, dark);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        n_arc = 12
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rounded_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        n_arc: usize,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ax = self.axes_mut(axes_id)?;
        add_rounded_rect(ax, x, y, width, height, radius, fc, ec, ew, alpha, n_arc);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        start,
        end,
        rad = 0.2,
        color = None,
        linewidth = None,
        head_length = 0.0,
        head_width = 0.0,
        alpha = 1.0,
        n_steps = 24
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_curved_arrow(
        &mut self,
        axes_id: usize,
        start: [f64; 2],
        end: [f64; 2],
        rad: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        n_steps: usize,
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
        let ax = self.axes_mut(axes_id)?;
        add_curved_arrow(
            ax,
            (start[0], start[1]),
            (end[0], end[1]),
            rad,
            col,
            lw,
            head_length,
            head_width,
            alpha,
            n_steps,
        );
        Ok(())
    }
}
