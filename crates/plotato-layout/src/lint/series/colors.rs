use super::super::*;

pub(in super::super) fn extract_axes_series_colors(
    ax: &AxesSpec,
    bg_rgb: [u8; 3],
    theme: &plotato_style::Theme,
) -> Vec<SeriesColorItem> {
    let mut out = Vec::new();
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    for (idx, series) in ax.series.iter().enumerate() {
        let label_or_idx = series
            .label()
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("series[{idx}]"));
        match series {
            SeriesSpec::Line {
                color,
                linestyle,
                marker,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: Some(*linestyle),
                        marker: (*marker != MarkerShape::None).then_some(*marker),
                        hatch: None,
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::Scatter {
                color,
                c_values,
                marker,
                alpha,
                ..
            } => {
                if c_values.is_none() && *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: (*marker != MarkerShape::None).then_some(*marker),
                        hatch: None,
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::Bar {
                color,
                hatch,
                alpha,
                ..
            }
            | SeriesSpec::Histogram {
                color,
                hatch,
                alpha,
                ..
            }
            | SeriesSpec::BoxPlot {
                color,
                hatch,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: (!hatch.is_none()).then_some(*hatch),
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::FillBetween {
                color,
                hatch,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let eff_a = color.a * (*alpha);
                    let c = Color::rgba(color.r, color.g, color.b, eff_a);
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: (!hatch.is_none()).then_some(*hatch),
                        is_pie_slice: false,
                        is_translucent_band: eff_a < 0.5,
                    });
                }
            }
            SeriesSpec::ViolinPlot { color, alpha, .. }
            | SeriesSpec::Quiver { color, alpha, .. }
            | SeriesSpec::Line3D { color, alpha, .. }
            | SeriesSpec::Barbs { color, alpha, .. } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: None,
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::ErrorBar {
                color,
                marker,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: Some(LineStyle::Solid),
                        marker: (*marker != MarkerShape::None).then_some(*marker),
                        hatch: None,
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::Scatter3D {
                color,
                c_values,
                alpha,
                ..
            } => {
                if c_values.is_none() && *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: Some(MarkerShape::Circle),
                        hatch: None,
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::Stem {
                line_color, alpha, ..
            } => {
                if *alpha > 0.05 && line_color.a > 0.05 {
                    let c = Color::rgba(
                        line_color.r,
                        line_color.g,
                        line_color.b,
                        line_color.a * (*alpha),
                    );
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: None,
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::StreamPlot {
                color: Some(color),
                colormap: None,
                alpha,
                ..
            } => {
                if *alpha > 0.05 && color.a > 0.05 {
                    let c = Color::rgba(color.r, color.g, color.b, color.a * (*alpha));
                    out.push(SeriesColorItem {
                        name: label_or_idx,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: None,
                        is_pie_slice: false,
                        is_translucent_band: false,
                    });
                }
            }
            SeriesSpec::Pie {
                values,
                labels,
                colors,
                alpha,
                ..
            } if *alpha > 0.05 => {
                for (si, _) in values.iter().enumerate() {
                    let base_c = colors
                        .get(si)
                        .copied()
                        .unwrap_or_else(|| cycle.color_at(si));
                    let name = labels
                        .get(si)
                        .filter(|s| !s.trim().is_empty())
                        .cloned()
                        .unwrap_or_else(|| format!("slice[{si}]"));
                    let c = Color::rgba(base_c.r, base_c.g, base_c.b, base_c.a * (*alpha));
                    out.push(SeriesColorItem {
                        name,
                        rgb: composite_over(c, bg_rgb),
                        linestyle: None,
                        marker: None,
                        hatch: None,
                        is_pie_slice: true,
                        is_translucent_band: false,
                    });
                }
            }
            _ => {}
        }
    }
    out
}

pub(in super::super) fn has_redundant_encoding(a: &SeriesColorItem, b: &SeriesColorItem) -> bool {
    if let (Some(la), Some(lb)) = (a.linestyle, b.linestyle)
        && la != lb
    {
        return true;
    }
    if a.marker != b.marker {
        return true;
    }
    if let (Some(ha), Some(hb)) = (a.hatch, b.hatch)
        && ha != hb
    {
        return true;
    }
    false
}

pub(in super::super) fn is_risky_rainbow_colormap(name: &str) -> bool {
    let mut base = name.trim();
    loop {
        if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
            base = b;
        } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
            base = b;
        } else {
            break;
        }
    }
    matches!(
        base.to_ascii_lowercase().as_str(),
        "jet"
            | "rainbow"
            | "hsv"
            | "spectral"
            | "gist_rainbow"
            | "nipy_spectral"
            | "prism"
            | "gist_ncar"
            | "flag"
            | "brg"
            | "rdylgn"
            | "gnylrd"
    )
}

pub(in super::super) fn extract_series_colormaps(ax: &AxesSpec) -> Vec<String> {
    let mut out = Vec::new();
    for series in &ax.series {
        match series {
            SeriesSpec::Image { colormap, .. }
            | SeriesSpec::GeoRaster { colormap, .. }
            | SeriesSpec::QuadMesh { colormap, .. }
            | SeriesSpec::GeoMesh { colormap, .. }
            | SeriesSpec::Contour { colormap, .. }
            | SeriesSpec::Surface3D { colormap, .. }
            | SeriesSpec::HexBin { colormap, .. }
            | SeriesSpec::TriColor { colormap, .. }
            | SeriesSpec::TriContour { colormap, .. } => {
                if !colormap.trim().is_empty() {
                    out.push(colormap.clone());
                }
            }
            SeriesSpec::Scatter {
                c_values: Some(_),
                colormap: Some(cm),
                ..
            }
            | SeriesSpec::Scatter3D {
                c_values: Some(_),
                colormap: Some(cm),
                ..
            }
            | SeriesSpec::StreamPlot {
                colormap: Some(cm), ..
            } if !cm.trim().is_empty() => {
                out.push(cm.clone());
            }
            _ => {}
        }
    }
    out
}

pub(in super::super) fn axes_has_legend_or_colorbar(
    spec: &FigureSpec,
    ax: &AxesSpec,
) -> (bool, bool) {
    let mut has_legend = false;
    let mut has_colorbar = false;
    for g in &spec.guides {
        let (target, is_leg) = match g {
            GuideSpec::Legend { target, .. } => (target, true),
            GuideSpec::Colorbar { target, .. } => (target, false),
        };
        let matches = match target {
            GuideTarget::Axes(id) => *id == ax.id,
            GuideTarget::Figure => true,
            GuideTarget::GridSpan {
                row_start,
                row_end,
                col_start,
                col_end,
            } => {
                ax.cell.row >= *row_start
                    && ax.cell.row <= *row_end
                    && ax.cell.col >= *col_start
                    && ax.cell.col <= *col_end
            }
        };
        if matches {
            if is_leg {
                has_legend = true;
            } else {
                has_colorbar = true;
            }
        }
    }
    (has_legend, has_colorbar)
}
