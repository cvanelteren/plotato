//! Stripped metadata-only `FigureSpec` serialization and validation.

use super::strip_series_fields::strip_series_2d_3d;
use crate::figure::helpers::prelude::*;

pub(crate) const SPEC_META_ONLY_MARKER: &str = "__plotato_meta_only__";

pub(crate) fn reject_meta_only_spec(json: &str) -> Result<(), String> {
    if json.contains(SPEC_META_ONLY_MARKER)
        && let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(json)
        && map
            .get(SPEC_META_ONLY_MARKER)
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    {
        return Err(
            "cannot deserialize or restore a stripped spec_meta_json() payload; use to_json() for full figure serialization"
                .to_string(),
        );
    }
    Ok(())
}

fn strip_series_meta(ser: &SeriesSpec) -> SeriesSpec {
    match ser {
        SeriesSpec::Line {
            label,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            zorder,
            bounds_override,
            exclude_from_bounds,
            ..
        } => SeriesSpec::Line {
            x: Vec::new(),
            y: Vec::new(),
            label: label.clone(),
            color: *color,
            linewidth: *linewidth,
            linestyle: *linestyle,
            dash_pattern: dash_pattern.clone(),
            dash_offset: *dash_offset,
            capstyle: *capstyle,
            marker: *marker,
            markersize: *markersize,
            markerfacecolor: *markerfacecolor,
            markeredgecolor: *markeredgecolor,
            markeredgewidth: *markeredgewidth,
            alpha: *alpha,
            step: *step,
            zorder: *zorder,
            bounds_override: *bounds_override,
            exclude_from_bounds: *exclude_from_bounds,
        },
        SeriesSpec::Scatter {
            color,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            label,
            zorder,
            source_len,
            ..
        } => SeriesSpec::Scatter {
            x: Vec::new(),
            y: Vec::new(),
            sizes: Vec::new(),
            color: *color,
            c_values: None,
            colormap: colormap.clone(),
            vmin: *vmin,
            vmax: *vmax,
            marker: *marker,
            edgecolor: *edgecolor,
            edgewidth: *edgewidth,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
            source_len: *source_len,
            source_indices: None,
        },
        SeriesSpec::Bar {
            width,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            label,
            category_labels,
            hatch,
            zorder,
            ..
        } => SeriesSpec::Bar {
            positions: Vec::new(),
            heights: Vec::new(),
            bottoms: None,
            width: *width,
            horizontal: *horizontal,
            color: *color,
            edgecolor: *edgecolor,
            edgewidth: *edgewidth,
            alpha: *alpha,
            label: label.clone(),
            category_labels: category_labels.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::Histogram {
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            edgecolor,
            alpha,
            label,
            hatch,
            zorder,
            ..
        } => SeriesSpec::Histogram {
            values: Vec::new(),
            bins: *bins,
            range: *range,
            density: *density,
            cumulative: *cumulative,
            horizontal: *horizontal,
            color: *color,
            edgecolor: *edgecolor,
            alpha: *alpha,
            label: label.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::BoxPlot {
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            label,
            hatch,
            zorder,
            ..
        } => SeriesSpec::BoxPlot {
            groups: Vec::new(),
            positions: Vec::new(),
            width: *width,
            horizontal: *horizontal,
            show_fliers: *show_fliers,
            show_means: *show_means,
            color: *color,
            edgecolor: *edgecolor,
            alpha: *alpha,
            label: label.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::ViolinPlot {
            width,
            horizontal,
            side,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::ViolinPlot {
            groups: Vec::new(),
            positions: Vec::new(),
            width: *width,
            horizontal: *horizontal,
            side: *side,
            show_box: *show_box,
            show_median: *show_median,
            color: *color,
            edgecolor: *edgecolor,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        SeriesSpec::FillBetween {
            color,
            alpha,
            edgecolor,
            edgewidth,
            label,
            hatch,
            zorder,
            ..
        } => SeriesSpec::FillBetween {
            x: Vec::new(),
            y1: Vec::new(),
            y2: Vec::new(),
            color: *color,
            alpha: *alpha,
            edgecolor: *edgecolor,
            edgewidth: *edgewidth,
            label: label.clone(),
            hatch: *hatch,
            zorder: *zorder,
        },
        SeriesSpec::ErrorBar {
            color,
            ecolor,
            linewidth,
            elinewidth,
            capsize,
            capthick,
            marker,
            markersize,
            alpha,
            label,
            zorder,
            ..
        } => SeriesSpec::ErrorBar {
            x: Vec::new(),
            y: Vec::new(),
            xerr: None,
            yerr: None,
            xerr_low: None,
            yerr_low: None,
            color: *color,
            ecolor: *ecolor,
            linewidth: *linewidth,
            elinewidth: *elinewidth,
            capsize: *capsize,
            capthick: *capthick,
            marker: *marker,
            markersize: *markersize,
            alpha: *alpha,
            label: label.clone(),
            zorder: *zorder,
        },
        other => strip_series_2d_3d(other),
    }
}

fn strip_axes_meta(ax: &AxesSpec) -> AxesSpec {
    AxesSpec {
        id: ax.id,
        cell: ax.cell,
        projection: ax.projection.clone(),
        config: ax.config.clone(),
        series: ax.series.iter().map(strip_series_meta).collect(),
        annotations: ax.annotations.clone(),
        panels: ax
            .panels
            .iter()
            .map(|p| PanelSpec {
                side: p.side,
                width_pt: p.width_pt,
                pad_pt: p.pad_pt,
                axes: Box::new(strip_axes_meta(&p.axes)),
                share: p.share,
            })
            .collect(),
        twin_x: ax.twin_x.as_deref().map(|t| Box::new(strip_axes_meta(t))),
        twin_y: ax.twin_y.as_deref().map(|t| Box::new(strip_axes_meta(t))),
        extra_twins: ax.extra_twins.iter().map(strip_axes_meta).collect(),
        twin_kind: ax.twin_kind,
        patches: ax.patches.clone(),
        insets: ax
            .insets
            .iter()
            .map(|ins| InsetSpec {
                bounds_frac: ins.bounds_frac,
                bounds_in_figure: ins.bounds_in_figure,
                is_figure_artist_overlay: ins.is_figure_artist_overlay,
                is_positioned_axes: ins.is_positioned_axes,
                indicate_zoom: ins.indicate_zoom,
                indicator_color: ins.indicator_color,
                indicator_linewidth: ins.indicator_linewidth,
                indicator_facecolor: ins.indicator_facecolor,
                indicator_dashed: ins.indicator_dashed,
                axes: Box::new(strip_axes_meta(&ins.axes)),
            })
            .collect(),
        external_image: ax.external_image.clone(),
        share_group_x: ax.share_group_x,
        share_group_y: ax.share_group_y,
    }
}

fn strip_figure_spec_meta(spec: &FigureSpec) -> FigureSpec {
    FigureSpec {
        spec_version: spec.spec_version.clone(),
        schema_version: spec.schema_version,
        theme: spec.theme.clone(),
        size_in: spec.size_in,
        dpi: spec.dpi,
        grid: spec.grid.clone(),
        axes: spec.axes.iter().map(strip_axes_meta).collect(),
        guides: spec.guides.clone(),
        suptitle: spec.suptitle.clone(),
        suptitle_color: spec.suptitle_color,
        suptitle_x: spec.suptitle_x,
        suptitle_y: spec.suptitle_y,
        suptitle_ha: spec.suptitle_ha,
        suptitle_va: spec.suptitle_va,
        abc: spec.abc.clone(),
        annotations: spec.annotations.clone(),
        custom_colormaps: spec.custom_colormaps.clone(),
        theme_override: spec.theme_override.clone(),
        text_mode: spec.text_mode,
        typst_preamble: spec.typst_preamble.clone(),
        interactive: None,
    }
}

pub(super) fn serialize_spec_meta_json(spec: &FigureSpec) -> Result<String, String> {
    let stripped = strip_figure_spec_meta(spec);
    let raw = serde_json::to_string(&stripped).map_err(|e| e.to_string())?;
    let mut out = String::with_capacity(raw.len() + SPEC_META_ONLY_MARKER.len() + 12);
    if let Some(rest) = raw.strip_prefix('{') {
        out.push_str("{\"");
        out.push_str(SPEC_META_ONLY_MARKER);
        out.push_str("\":true");
        if !rest.starts_with('}') {
            out.push(',');
        }
        out.push_str(rest);
        Ok(out)
    } else {
        Err("serialized FigureSpec did not produce a JSON object".to_string())
    }
}
