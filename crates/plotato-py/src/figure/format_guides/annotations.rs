//! Figure/axes annotations and legend/annotation removal.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false,
        font_family = None
    ))]
    pub fn add_figure_annotation(
        &mut self,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
        font_family: Option<&str>,
    ) -> PyResult<()> {
        let cycle = &self.spec.theme.cycle;
        let col = color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_border_color = border_color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_facecolor = bbox_facecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_edgecolor = bbox_edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ta = align
            .map(parse_text_align)
            .transpose()?
            .unwrap_or(plotato_style::TextAlign::Left);
        let tva = valign
            .map(parse_text_valign)
            .transpose()?
            .unwrap_or(plotato_style::TextVAlign::Baseline);
        let fw = font_weight
            .map(parse_font_weight)
            .transpose()?
            .unwrap_or(plotato_style::FontWeight::Normal);

        if let Some(ls) = linespacing {
            ensure_positive_finite(ls, "linespacing")?;
        }
        if let Some(bw) = border_width {
            ensure_non_negative_finite(bw, "border_width")?;
        }
        if let Some(bp) = bbox_pad {
            ensure_non_negative_finite(bp, "bbox_pad")?;
        }
        if let Some(br) = bbox_radius_pt {
            ensure_non_negative_finite(br, "bbox_radius_pt")?;
        }
        if let Some(blw) = bbox_linewidth {
            ensure_non_negative_finite(blw, "bbox_linewidth")?;
        }

        let eff_font_family = font_family
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        self.spec.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: col,
            font_size,
            align: ta,
            valign: tva,
            font_weight: fw,
            linespacing,
            in_axes_fraction: true,
            rotation_deg: rotation_deg.unwrap_or(0.0),
            border_color: parsed_border_color,
            border_width: border_width.unwrap_or(0.0),
            bbox_facecolor: parsed_bbox_facecolor,
            bbox_edgecolor: parsed_bbox_edgecolor,
            bbox_pad: bbox_pad.unwrap_or(0.0),
            bbox_radius_pt,
            bbox_linewidth,
            italic,
            clip_on: None,
            font_family: eff_font_family,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        in_axes_fraction = false,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false,
        clip_on = None,
        font_family = None
    ))]
    pub fn add_annotation(
        &mut self,
        axes_id: usize,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        in_axes_fraction: bool,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
        clip_on: Option<bool>,
        font_family: Option<&str>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_border_color = border_color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_facecolor = bbox_facecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_edgecolor = bbox_edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ta = align
            .map(parse_text_align)
            .transpose()?
            .unwrap_or(plotato_style::TextAlign::Left);
        let tva = valign
            .map(parse_text_valign)
            .transpose()?
            .unwrap_or(plotato_style::TextVAlign::Center);
        let fw = font_weight
            .map(parse_font_weight)
            .transpose()?
            .unwrap_or(plotato_style::FontWeight::Normal);

        if let Some(ls) = linespacing {
            ensure_positive_finite(ls, "linespacing")?;
        }
        if let Some(bw) = border_width {
            ensure_non_negative_finite(bw, "border_width")?;
        }
        if let Some(bp) = bbox_pad {
            ensure_non_negative_finite(bp, "bbox_pad")?;
        }
        if let Some(br) = bbox_radius_pt {
            ensure_non_negative_finite(br, "bbox_radius_pt")?;
        }
        if let Some(blw) = bbox_linewidth {
            ensure_non_negative_finite(blw, "bbox_linewidth")?;
        }

        let eff_font_family = font_family
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let ax = self.axes_mut(axes_id)?;
        ax.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: col,
            font_size,
            align: ta,
            valign: tva,
            font_weight: fw,
            linespacing,
            in_axes_fraction,
            rotation_deg: rotation_deg.unwrap_or(0.0),
            border_color: parsed_border_color,
            border_width: border_width.unwrap_or(0.0),
            bbox_facecolor: parsed_bbox_facecolor,
            bbox_edgecolor: parsed_bbox_edgecolor,
            bbox_pad: bbox_pad.unwrap_or(0.0),
            bbox_radius_pt,
            bbox_linewidth,
            italic,
            clip_on,
            font_family: eff_font_family,
        });
        Ok(())
    }

    /// Remove any existing `GuideSpec::Legend` attached to `GuideTarget::Axes(axes_id)`
    /// at the given location string without roundtripping the full spec through JSON.
    pub fn remove_axes_legend_at(&mut self, axes_id: usize, loc: &str) -> PyResult<bool> {
        let Ok(want_loc) = parse_legend_location(loc) else {
            return Ok(false);
        };
        let before = self.spec.guides.len();
        self.spec.guides.retain(|g| {
            !matches!(
                g,
                GuideSpec::Legend {
                    target: GuideTarget::Axes(id),
                    loc,
                    ..
                } if *id == axes_id && *loc == want_loc
            )
        });
        Ok(self.spec.guides.len() != before)
    }

    /// Remove annotations at the given 0-based indices on `axes_id` in place.
    pub fn remove_axes_annotations_at(
        &mut self,
        axes_id: usize,
        indices: Vec<usize>,
    ) -> PyResult<usize> {
        let ax = self.axes_mut(axes_id)?;
        let mut sorted = indices;
        sorted.sort_unstable();
        sorted.dedup();
        let mut removed = 0usize;
        for idx in sorted.into_iter().rev() {
            if idx < ax.annotations.len() {
                ax.annotations.remove(idx);
                removed += 1;
            }
        }
        Ok(removed)
    }
}
