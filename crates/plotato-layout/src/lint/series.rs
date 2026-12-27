use super::*;
use plotato_core::PatchSpec;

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
                            is_translucent_band: false,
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

fn series_zorder(series: &SeriesSpec) -> i32 {
    match series {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::GeoMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. }
        | SeriesSpec::DisplayList { zorder, .. } => *zorder,
        SeriesSpec::Layer(l) => l.zorder(),
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 1,
    }
}

fn point_on_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> bool {
    let min_x = ax.min(bx) - 1e-12;
    let max_x = ax.max(bx) + 1e-12;
    let min_y = ay.min(by) - 1e-12;
    let max_y = ay.max(by) + 1e-12;
    if px < min_x || px > max_x || py < min_y || py > max_y {
        return false;
    }
    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-24 {
        return (px - ax).hypot(py - ay) <= 1e-12;
    }
    let cross = (px - ax) * dy - (py - ay) * dx;
    cross * cross <= 1e-20 * len_sq
}

fn point_in_polygon(px: f64, py: f64, points: &[[f64; 2]]) -> bool {
    if points.len() < 3 {
        return false;
    }
    let mut inside = false;
    let n = points.len();
    for i in 0..n {
        let [ax, ay] = points[i];
        let [bx, by] = points[(i + 1) % n];
        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            return false;
        }
        if point_on_segment(px, py, ax, ay, bx, by) {
            return true;
        }
        if (ay > py) != (by > py) {
            let x_intersect = ax + (py - ay) * (bx - ax) / (by - ay);
            if px <= x_intersect {
                inside = !inside;
            }
        }
    }
    inside
}

fn sample_series_fill_at(
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    series: &SeriesSpec,
    x: f64,
    y: f64,
) -> Option<Color> {
    match series {
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            color,
            alpha,
            ..
        } => {
            let eff_a = (color.a * (*alpha)).clamp(0.0, 1.0);
            if eff_a <= 0.05 || !width.is_finite() {
                return None;
            }
            let half_w = 0.5 * width.abs();
            let n = positions.len().min(heights.len());
            let mut hit = false;
            for i in 0..n {
                let pos = positions[i];
                let h = heights[i];
                let b = bottoms
                    .as_deref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
                    continue;
                }
                let (x0, x1, y0, y1) = if !horizontal {
                    (pos - half_w, pos + half_w, b.min(b + h), b.max(b + h))
                } else {
                    (b.min(b + h), b.max(b + h), pos - half_w, pos + half_w)
                };
                if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
                    hit = true;
                }
            }
            hit.then(|| Color::rgba(color.r, color.g, color.b, eff_a))
        }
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
                return None;
            }
            let [x0, x1, y0, y1] =
                extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
            let (xmin, xmax) = (x0.min(x1), x0.max(x1));
            let (ymin, ymax) = (y0.min(y1), y0.max(y1));
            if x < xmin || x > xmax || y < ymin || y > ymax {
                return None;
            }
            if (x1 - x0).abs() <= 1e-12 || (y1 - y0).abs() <= 1e-12 {
                return None;
            }
            let fx = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
            let fy = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0);
            let c = ((fx * *ncols as f64).floor() as isize).clamp(0, *ncols as isize - 1) as usize;
            let r_raw =
                ((fy * *nrows as f64).floor() as isize).clamp(0, *nrows as isize - 1) as usize;
            let r = if *origin_lower {
                r_raw
            } else {
                *nrows - 1 - r_raw
            };
            let val = data[r * *ncols + c];
            if !val.is_finite() {
                return None;
            }
            let (auto_lo, auto_hi) = finite_min_max(data).unwrap_or((0.0, 1.0));
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
            let t = ax_spec.config.color_norm.normalize(val, lo, hi);
            let cmap = spec.resolve_colormap(colormap).ok()?;
            let sample = cmap.sample(t);
            let eff_a = (sample.a * (*alpha)).clamp(0.0, 1.0);
            (eff_a > 0.05).then(|| Color::rgba(sample.r, sample.g, sample.b, eff_a))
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
            if *nrows == 0
                || *ncols == 0
                || *alpha <= 0.05
                || z.len() != nrows * ncols
                || x_edges.len() != *ncols + 1
                || y_edges.len() != *nrows + 1
            {
                return None;
            }
            let c = find_edge_bin(x_edges, x)?;
            let r = find_edge_bin(y_edges, y)?;
            if r >= *nrows || c >= *ncols {
                return None;
            }
            let val = z[r * *ncols + c];
            if !val.is_finite() {
                return None;
            }
            let (auto_lo, auto_hi) = finite_min_max(z).unwrap_or((0.0, 1.0));
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
            let t = ax_spec.config.color_norm.normalize(val, lo, hi);
            let cmap = spec.resolve_colormap(colormap).ok()?;
            let sample = cmap.sample(t);
            let eff_a = (sample.a * (*alpha)).clamp(0.0, 1.0);
            (eff_a > 0.05).then(|| Color::rgba(sample.r, sample.g, sample.b, eff_a))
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
                return None;
            }
            let (xmin, xmax) = (x_bounds.0.min(x_bounds.1), x_bounds.0.max(x_bounds.1));
            let (ymin, ymax) = (y_bounds.0.min(y_bounds.1), y_bounds.0.max(y_bounds.1));
            if x < xmin || x > xmax || y < ymin || y > ymax {
                return None;
            }
            if (xmax - xmin) <= 1e-12 || (ymax - ymin) <= 1e-12 {
                return None;
            }
            let fx = ((x - xmin) / (xmax - xmin)).clamp(0.0, 1.0);
            let fy = ((ymax - y) / (ymax - ymin)).clamp(0.0, 1.0);
            let c = ((fx * *ncols as f64).floor() as isize).clamp(0, *ncols as isize - 1) as usize;
            let r = ((fy * *nrows as f64).floor() as isize).clamp(0, *nrows as isize - 1) as usize;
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
                return (col.a > 0.05).then_some(col);
            }
            if values.len() == nrows * ncols {
                let val = values[r * *ncols + c];
                if val.is_finite()
                    && let Ok(cmap) = spec.resolve_colormap(colormap)
                {
                    let (auto_lo, auto_hi) = finite_min_max(values).unwrap_or((0.0, 1.0));
                    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(auto_lo);
                    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(auto_hi);
                    let t = ax_spec.config.color_norm.normalize(val, lo, hi);
                    let sample = cmap.sample(t);
                    let eff_a = (sample.a * (*alpha)).clamp(0.0, 1.0);
                    return (eff_a > 0.05)
                        .then(|| Color::rgba(sample.r, sample.g, sample.b, eff_a));
                }
            }
            None
        }
        _ => None,
    }
}

fn sample_patch_fill_at(
    ax_spec: &AxesSpec,
    patch: &PatchSpec,
    x: f64,
    y: f64,
    axes_bounds: Option<((f64, f64), (f64, f64))>,
) -> Option<Color> {
    match patch {
        PatchSpec::Rect {
            x: rx,
            y: ry,
            width,
            height,
            facecolor,
            alpha,
            ..
        } => {
            let eff_a = (facecolor.a * (*alpha)).clamp(0.0, 1.0);
            if eff_a <= 0.05
                || !rx.is_finite()
                || !ry.is_finite()
                || !width.is_finite()
                || !height.is_finite()
            {
                return None;
            }
            let x0 = rx.min(rx + width);
            let x1 = rx.max(rx + width);
            let y0 = ry.min(ry + height);
            let y1 = ry.max(ry + height);
            (x >= x0 && x <= x1 && y >= y0 && y <= y1)
                .then(|| Color::rgba(facecolor.r, facecolor.g, facecolor.b, eff_a))
        }
        PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            alpha,
            ..
        } => {
            let eff_a = (facecolor.a * (*alpha)).clamp(0.0, 1.0);
            if eff_a <= 0.05
                || !cx.is_finite()
                || !cy.is_finite()
                || !radius.is_finite()
                || *radius <= 0.0
            {
                return None;
            }
            let dx = x - cx;
            let dy = y - cy;
            (dx * dx + dy * dy <= radius * radius)
                .then(|| Color::rgba(facecolor.r, facecolor.g, facecolor.b, eff_a))
        }
        PatchSpec::Polygon {
            points,
            facecolor,
            alpha,
            ..
        } => {
            let eff_a = (facecolor.a * (*alpha)).clamp(0.0, 1.0);
            if eff_a <= 0.05 || points.len() < 3 {
                return None;
            }
            point_in_polygon(x, y, points)
                .then(|| Color::rgba(facecolor.r, facecolor.g, facecolor.b, eff_a))
        }
        PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color,
            alpha,
            ..
        } => {
            let eff_a = (color.a * (*alpha)).clamp(0.0, 1.0);
            if eff_a <= 0.05 || !ymin.is_finite() || !ymax.is_finite() {
                return None;
            }
            let (y0, y1) = (ymin.min(*ymax), ymin.max(*ymax));
            if y < y0 || y > y1 {
                return None;
            }
            let (f0, f1) = (xmin_frac.min(*xmax_frac), xmin_frac.max(*xmax_frac));
            let x_ok = if f0 <= 0.0 && f1 >= 1.0 {
                true
            } else if let Some(((xb0, xb1), _)) = axes_bounds
                && (xb1 - xb0).abs() > 1e-12
            {
                let mut fx = plotato_core::scale_normalize(x, xb0, xb1, &ax_spec.config.xscale);
                if ax_spec.config.invert_x {
                    fx = 1.0 - fx;
                }
                fx >= f0 && fx <= f1
            } else {
                true
            };
            x_ok.then(|| Color::rgba(color.r, color.g, color.b, eff_a))
        }
        PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color,
            alpha,
            ..
        } => {
            let eff_a = (color.a * (*alpha)).clamp(0.0, 1.0);
            if eff_a <= 0.05 || !xmin.is_finite() || !xmax.is_finite() {
                return None;
            }
            let (x0, x1) = (xmin.min(*xmax), xmin.max(*xmax));
            if x < x0 || x > x1 {
                return None;
            }
            let (f0, f1) = (ymin_frac.min(*ymax_frac), ymin_frac.max(*ymax_frac));
            let y_ok = if f0 <= 0.0 && f1 >= 1.0 {
                true
            } else if let Some((_, (yb0, yb1))) = axes_bounds
                && (yb1 - yb0).abs() > 1e-12
            {
                let mut fy = plotato_core::scale_normalize(y, yb0, yb1, &ax_spec.config.yscale);
                if ax_spec.config.invert_y {
                    fy = 1.0 - fy;
                }
                fy >= f0 && fy <= f1
            } else {
                true
            };
            y_ok.then(|| Color::rgba(color.r, color.g, color.b, eff_a))
        }
        _ => None,
    }
}

/// Resolve the actual rendered background RGB behind an annotation.
///
/// Respects explicit `bbox_facecolor` first, then hit-tests data-coordinate annotations
/// against `SeriesSpec::Bar`, `Image`, `QuadMesh`, `GeoRaster`, and filled `PatchSpec`
/// variants (`Rect`, `Polygon`, `Circle`, `HSpan`, `VSpan`) in draw z-order, compositing
/// matching fills over `ax_bg`.
pub(super) fn resolve_annotation_backdrop(
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    ann: &AnnotationSpec,
    ax_bg: [u8; 3],
    axes_bounds: Option<((f64, f64), (f64, f64))>,
) -> [u8; 3] {
    if let Some(c) = ann.bbox_facecolor {
        return composite_over(c, ax_bg);
    }
    if ann.in_axes_fraction || !ann.x.is_finite() || !ann.y.is_finite() {
        return ax_bg;
    }

    // Order candidates to match the renderer's draw order (bottom-to-top):
    // 0: reference span patches without explicit zorder
    // 1: series and explicit-zorder patches sorted by (zorder, kind: ref=0, series=1, shape=3)
    // 2: shape patches without explicit zorder
    #[derive(Clone, Copy)]
    enum Candidate {
        Series(usize),
        Patch(usize),
    }

    let mut draw_list: Vec<((u8, i32, u8, usize), Candidate)> =
        Vec::with_capacity(ax_spec.series.len() + ax_spec.patches.len());

    for (sidx, series) in ax_spec.series.iter().enumerate() {
        draw_list.push(((1, series_zorder(series), 1, sidx), Candidate::Series(sidx)));
    }
    for (pidx, patch) in ax_spec.patches.iter().enumerate() {
        let key = match patch.zorder() {
            Some(z) => {
                let kind = if patch.is_reference() { 0 } else { 3 };
                (1, z, kind, pidx)
            }
            None if patch.is_reference() => (0, 0, 0, pidx),
            None => (2, 0, 3, pidx),
        };
        draw_list.push((key, Candidate::Patch(pidx)));
    }
    draw_list.sort_by_key(|&(k, _)| k);

    let mut bg = ax_bg;
    for (_, cand) in draw_list {
        let hit = match cand {
            Candidate::Series(sidx) => {
                sample_series_fill_at(spec, ax_spec, &ax_spec.series[sidx], ann.x, ann.y)
            }
            Candidate::Patch(pidx) => {
                sample_patch_fill_at(ax_spec, &ax_spec.patches[pidx], ann.x, ann.y, axes_bounds)
            }
        };
        if let Some(col) = hit {
            bg = composite_over(col, bg);
        }
    }
    bg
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
