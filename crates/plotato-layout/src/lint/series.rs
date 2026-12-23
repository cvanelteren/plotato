use super::*;

pub(super) fn extract_axes_series_colors(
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
            }
            | SeriesSpec::FillBetween {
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
                    });
                }
            }
            SeriesSpec::Pie {
                values,
                labels,
                colors,
                alpha,
                ..
            } => {
                if *alpha > 0.05 {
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
                        });
                    }
                }
            }
            _ => {}
        }
    }
    out
}

pub(super) fn has_redundant_encoding(a: &SeriesColorItem, b: &SeriesColorItem) -> bool {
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

fn finite_min_max(values: &[f64]) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if lo.is_finite() && hi.is_finite() {
        Some((lo, hi))
    } else {
        None
    }
}

fn find_edge_bin(edges: &[f64], coord: f64) -> Option<usize> {
    if edges.len() < 2 || !coord.is_finite() {
        return None;
    }
    for idx in 0..(edges.len() - 1) {
        let a = edges[idx];
        let b = edges[idx + 1];
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let lo = a.min(b);
        let hi = a.max(b);
        if coord >= lo && coord <= hi {
            return Some(idx);
        }
    }
    None
}

/// Resolve the actual rendered background RGB behind an annotation.
///
/// Respects explicit `bbox_facecolor` first, then samples the underlying 2D cell fill color
/// for data-coordinate annotations placed inside an `Image`, `QuadMesh`, or `GeoRaster`
/// (e.g. `ax.heatmap(..., annot=True)`), falling back to `ax_bg`.
pub(super) fn resolve_annotation_backdrop(
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    ann: &AnnotationSpec,
    ax_bg: [u8; 3],
) -> [u8; 3] {
    if let Some(c) = ann.bbox_facecolor {
        return composite_over(c, ax_bg);
    }
    if ann.in_axes_fraction || !ann.x.is_finite() || !ann.y.is_finite() {
        return ax_bg;
    }

    for series in ax_spec.series.iter().rev() {
        match series {
            SeriesSpec::Image {
                data,
                nrows,
                ncols,
                extent,
                colormap,
                vmin,
                vmax,
                origin_lower,
                alpha,
                ..
            } => {
                if *nrows == 0 || *ncols == 0 || *alpha <= 0.05 || data.len() != nrows * ncols {
                    continue;
                }
                let [x0, x1, y0, y1] =
                    extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
                let (xmin, xmax) = (x0.min(x1), x0.max(x1));
                let (ymin, ymax) = (y0.min(y1), y0.max(y1));
                if ann.x < xmin || ann.x > xmax || ann.y < ymin || ann.y > ymax {
                    continue;
                }
                if (x1 - x0).abs() <= 1e-12 || (y1 - y0).abs() <= 1e-12 {
                    continue;
                }
                let fx = ((ann.x - x0) / (x1 - x0)).clamp(0.0, 1.0);
                let fy = ((ann.y - y0) / (y1 - y0)).clamp(0.0, 1.0);
                let c =
                    ((fx * *ncols as f64).floor() as isize).clamp(0, *ncols as isize - 1) as usize;
                let r_raw =
                    ((fy * *nrows as f64).floor() as isize).clamp(0, *nrows as isize - 1) as usize;
                let r = if *origin_lower {
                    r_raw
                } else {
                    *nrows - 1 - r_raw
                };
                let val = data[r * *ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let (auto_lo, auto_hi) = finite_min_max(data).unwrap_or((0.0, 1.0));
                let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
                let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
                let t = ax_spec.config.color_norm.normalize(val, lo, hi);
                if let Ok(cmap) = spec.resolve_colormap(colormap) {
                    let sample = cmap.sample(t);
                    let eff = Color::rgba(sample.r, sample.g, sample.b, sample.a * (*alpha));
                    return composite_over(eff, ax_bg);
                }
            }
            SeriesSpec::QuadMesh {
                x_edges,
                y_edges,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                if *nrows == 0 || *ncols == 0 || *alpha <= 0.05 || z.len() != nrows * ncols {
                    continue;
                }
                let Some(c) = find_edge_bin(x_edges, ann.x) else {
                    continue;
                };
                let Some(r) = find_edge_bin(y_edges, ann.y) else {
                    continue;
                };
                if r >= *nrows || c >= *ncols {
                    continue;
                }
                let val = z[r * *ncols + c];
                if !val.is_finite() {
                    continue;
                }
                let (auto_lo, auto_hi) = finite_min_max(z).unwrap_or((0.0, 1.0));
                let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
                let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
                let t = ax_spec.config.color_norm.normalize(val, lo, hi);
                if let Ok(cmap) = spec.resolve_colormap(colormap) {
                    let sample = cmap.sample(t);
                    let eff = Color::rgba(sample.r, sample.g, sample.b, sample.a * (*alpha));
                    return composite_over(eff, ax_bg);
                }
            }
            SeriesSpec::GeoRaster {
                values,
                rgba,
                nrows,
                ncols,
                x_bounds,
                y_bounds,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                if *nrows == 0 || *ncols == 0 || *alpha <= 0.05 {
                    continue;
                }
                let (xmin, xmax) = (x_bounds.0.min(x_bounds.1), x_bounds.0.max(x_bounds.1));
                let (ymin, ymax) = (y_bounds.0.min(y_bounds.1), y_bounds.0.max(y_bounds.1));
                if ann.x < xmin || ann.x > xmax || ann.y < ymin || ann.y > ymax {
                    continue;
                }
                if (xmax - xmin) <= 1e-12 || (ymax - ymin) <= 1e-12 {
                    continue;
                }
                let fx = ((ann.x - xmin) / (xmax - xmin)).clamp(0.0, 1.0);
                let fy = ((ymax - ann.y) / (ymax - ymin)).clamp(0.0, 1.0);
                let c =
                    ((fx * *ncols as f64).floor() as isize).clamp(0, *ncols as isize - 1) as usize;
                let r =
                    ((fy * *nrows as f64).floor() as isize).clamp(0, *nrows as isize - 1) as usize;
                if let Some(buf) = rgba
                    && buf.len() == nrows * ncols * 4
                {
                    let base = (r * *ncols + c) * 4;
                    let col = Color::from_rgba8(
                        buf[base],
                        buf[base + 1],
                        buf[base + 2],
                        ((buf[base + 3] as f32) * (*alpha)).round() as u8,
                    );
                    if col.a > 0.05 {
                        return composite_over(col, ax_bg);
                    }
                } else if values.len() == nrows * ncols {
                    let val = values[r * *ncols + c];
                    if val.is_finite()
                        && let Ok(cmap) = spec.resolve_colormap(colormap)
                    {
                        let (auto_lo, auto_hi) = finite_min_max(values).unwrap_or((0.0, 1.0));
                        let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
                        let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
                        let t = ax_spec.config.color_norm.normalize(val, lo, hi);
                        let sample = cmap.sample(t);
                        let eff = Color::rgba(sample.r, sample.g, sample.b, sample.a * (*alpha));
                        return composite_over(eff, ax_bg);
                    }
                }
            }
            _ => {}
        }
    }
    ax_bg
}

pub(super) fn is_risky_rainbow_colormap(name: &str) -> bool {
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

pub(super) fn extract_series_colormaps(ax: &AxesSpec) -> Vec<String> {
    let mut out = Vec::new();
    for series in &ax.series {
        match series {
            SeriesSpec::Image { colormap, .. }
            | SeriesSpec::GeoRaster { colormap, .. }
            | SeriesSpec::QuadMesh { colormap, .. }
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
            } => {
                if !cm.trim().is_empty() {
                    out.push(cm.clone());
                }
            }
            _ => {}
        }
    }
    out
}

pub(super) fn axes_has_legend_or_colorbar(spec: &FigureSpec, ax: &AxesSpec) -> (bool, bool) {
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
