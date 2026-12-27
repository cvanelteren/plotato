use super::metadata::{is_pie_only_axes, map_x_pt, map_y_pt};
use super::write_escaped_attr;
use crate::WasmError;
use crate::hit_test::series_kind_name;
use plotato_core::{AxesProjection, AxesSpec, FigureSpec, SeriesSpec, TickLoc};
use plotato_export_svg::render_svg_with_layout;
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use plotato_style::LineStyle;
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// SVG Annotation & Scoped IDs
// ---------------------------------------------------------------------------

fn find_matching_g_end(s: &str, body_start: usize) -> Option<usize> {
    let mut pos = body_start;
    let mut depth: usize = 1;
    let bytes = s.as_bytes();
    while pos < bytes.len() {
        let rel_open = s[pos..].find("<g");
        let rel_close = s[pos..].find("</g>");
        match (rel_open, rel_close) {
            (_, None) => return None,
            (Some(o), Some(c)) if o < c => {
                // Confirm `<g` is `<g>` or `<g ` (not `<gradient` etc.)
                let after = bytes.get(pos + o + 2).copied();
                if matches!(after, Some(b' ' | b'>' | b'\n' | b'\r' | b'\t')) {
                    depth += 1;
                }
                pos += o + 2;
            }
            (_, Some(c)) => {
                depth -= 1;
                let close_pos = pos + c;
                if depth == 0 {
                    return Some(close_pos);
                }
                pos = close_pos + 4;
            }
        }
    }
    None
}

fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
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
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

fn render_per_series_groups(
    spec: &FigureSpec,
    layout: &LayoutResult,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<String, WasmError> {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    let mut out = String::new();
    let _ = writeln!(out, "<g data-mp-zoom-layer=\"{}\">", ax.id);

    let render_single =
        |single_ax: AxesSpec, single_al: AxesLayout| -> Result<Option<String>, WasmError> {
            let temp_spec = FigureSpec {
                spec_version: spec.spec_version.clone(),
                schema_version: spec.schema_version,
                theme: spec.theme.clone(),
                size_in: spec.size_in,
                dpi: spec.dpi,
                grid: spec.grid.clone(),
                axes: vec![single_ax],
                guides: Vec::new(),
                suptitle: None,
                suptitle_color: None,
                suptitle_x: None,
                suptitle_y: None,
                suptitle_ha: None,
                suptitle_va: None,
                abc: None,
                annotations: Vec::new(),
                custom_colormaps: spec.custom_colormaps.clone(),
                theme_override: spec.theme_override.clone(),
                text_mode: spec.text_mode,
                typst_preamble: spec.typst_preamble.clone(),
                interactive: None,
            };
            let raw_clip = format!("<g clip-path=\"url(#clip-ax-{})\">\n", single_al.axes_id);
            let temp_layout = LayoutResult {
                figure_width_pt: layout.figure_width_pt,
                figure_height_pt: layout.figure_height_pt,
                dpi: layout.dpi,
                theme: layout.theme.clone(),
                suptitle: None,
                axes: vec![single_al],
                span_labels: Vec::new(),
                colorbars: Vec::new(),
                legends: Vec::new(),
            };
            let single_svg = render_svg_with_layout(&temp_spec, &temp_layout)?;
            if let Some(start) = single_svg.find(&raw_clip) {
                let body_start = start + raw_clip.len();
                if let Some(body_end) = find_matching_g_end(&single_svg, body_start) {
                    return Ok(Some(single_svg[body_start..body_end].to_string()));
                }
            }
            Ok(None)
        };

    if !ax.patches.is_empty() {
        let mut p_ax = AxesSpec::new(ax.id, ax.cell);
        p_ax.projection = ax.projection.clone();
        p_ax.config = ax.config.clone();
        p_ax.config.grid_x = Some(false);
        p_ax.config.grid_y = Some(false);
        p_ax.config.grid_minor_x = Some(false);
        p_ax.config.grid_minor_y = Some(false);
        p_ax.patches = ax.patches.clone();

        let mut p_al = al.clone();
        p_al.grid_minor_x = false;
        p_al.grid_minor_y = false;
        p_al.twin_x = None;
        p_al.twin_y = None;
        p_al.panels.clear();
        if let Some(body) = render_single(p_ax, p_al)? {
            out.push_str(&body);
        }
    }

    for orig_idx in order {
        let mut single_ax = AxesSpec::new(ax.id, ax.cell);
        single_ax.projection = ax.projection.clone();
        single_ax.config = ax.config.clone();
        single_ax.config.grid_x = Some(false);
        single_ax.config.grid_y = Some(false);
        single_ax.config.grid_minor_x = Some(false);
        single_ax.config.grid_minor_y = Some(false);
        single_ax.series = vec![ax.series[orig_idx].clone()];

        let mut temp_al = al.clone();
        temp_al.grid_minor_x = false;
        temp_al.grid_minor_y = false;
        temp_al.twin_x = None;
        temp_al.twin_y = None;
        temp_al.panels.clear();

        if let Some(body) = render_single(single_ax, temp_al)? {
            let kind = series_kind_name(&ax.series[orig_idx]);
            let _ = write!(
                out,
                "<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"{orig_idx}\" data-plotato-axes=\"{}\" data-plotato-series=\"{orig_idx}\" data-plotato-kind=\"{kind}\"",
                ax.id, ax.id
            );
            if let Some(lbl) = ax.series[orig_idx].label() {
                out.push_str(" data-mp-label=\"");
                write_escaped_attr(&mut out, lbl);
                out.push('"');
            }
            out.push_str(">\n");
            out.push_str(&body);
            out.push_str("</g>\n");
        }
    }

    if let (Some(tx), Some(tx_l)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        for (t_idx, ts) in tx.series.iter().enumerate() {
            let mut single_tx = AxesSpec::new(tx.id, tx.cell);
            single_tx.config = tx.config.clone();
            single_tx.series = vec![ts.clone()];

            let mut host_ax = AxesSpec::new(ax.id, ax.cell);
            host_ax.projection = ax.projection.clone();
            host_ax.config = ax.config.clone();
            host_ax.config.grid_x = Some(false);
            host_ax.config.grid_y = Some(false);
            host_ax.config.grid_minor_x = Some(false);
            host_ax.config.grid_minor_y = Some(false);
            host_ax.twin_x = Some(Box::new(single_tx));

            let mut temp_al = al.clone();
            temp_al.grid_minor_x = false;
            temp_al.grid_minor_y = false;
            temp_al.twin_x = Some(Box::new(tx_l.clone()));
            temp_al.twin_y = None;
            temp_al.panels.clear();

            if let Some(body) = render_single(host_ax, temp_al)? {
                let kind = series_kind_name(ts);
                let _ = write!(
                    out,
                    "<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"{t_idx}\" data-plotato-axes=\"{}\" data-plotato-series=\"{t_idx}\" data-plotato-kind=\"{kind}\"",
                    tx.id, tx.id
                );
                if let Some(lbl) = ts.label() {
                    out.push_str(" data-mp-label=\"");
                    write_escaped_attr(&mut out, lbl);
                    out.push('"');
                }
                out.push_str(">\n");
                out.push_str(&body);
                out.push_str("</g>\n");
            }
        }
    }

    if let (Some(ty), Some(ty_l)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        for (t_idx, ts) in ty.series.iter().enumerate() {
            let mut single_ty = AxesSpec::new(ty.id, ty.cell);
            single_ty.config = ty.config.clone();
            single_ty.series = vec![ts.clone()];

            let mut host_ax = AxesSpec::new(ax.id, ax.cell);
            host_ax.projection = ax.projection.clone();
            host_ax.config = ax.config.clone();
            host_ax.config.grid_x = Some(false);
            host_ax.config.grid_y = Some(false);
            host_ax.config.grid_minor_x = Some(false);
            host_ax.config.grid_minor_y = Some(false);
            host_ax.twin_y = Some(Box::new(single_ty));

            let mut temp_al = al.clone();
            temp_al.grid_minor_x = false;
            temp_al.grid_minor_y = false;
            temp_al.twin_x = None;
            temp_al.twin_y = Some(Box::new(ty_l.clone()));
            temp_al.panels.clear();

            if let Some(body) = render_single(host_ax, temp_al)? {
                let kind = series_kind_name(ts);
                let _ = write!(
                    out,
                    "<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"{t_idx}\" data-plotato-axes=\"{}\" data-plotato-series=\"{t_idx}\" data-plotato-kind=\"{kind}\"",
                    ty.id, ty.id
                );
                if let Some(lbl) = ts.label() {
                    out.push_str(" data-mp-label=\"");
                    write_escaped_attr(&mut out, lbl);
                    out.push('"');
                }
                out.push_str(">\n");
                out.push_str(&body);
                out.push_str("</g>\n");
            }
        }
    }

    out.push_str("</g>\n");
    Ok(out)
}

struct SvgEdit {
    start: usize,
    end: usize,
    order: usize,
    replacement: String,
}

fn push_edit(edits: &mut Vec<SvgEdit>, start: usize, end: usize, replacement: String) {
    let order = edits.len();
    edits.push(SvgEdit {
        start,
        end,
        order,
        replacement,
    });
}

fn compute_axes_limit(
    svg: &str,
    scan_from: usize,
    al: &AxesLayout,
    next_al: Option<&AxesLayout>,
) -> usize {
    let mut limit = svg.len();
    let mut clamp_to_box = |pb: Rect| {
        let pat = format!(
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
            pb.x, pb.y, pb.width, pb.height
        );
        if let Some(r) = svg[scan_from..].find(&pat) {
            limit = limit.min(scan_from + r);
        }
    };
    if let Some(first_panel) = al.panels.first() {
        clamp_to_box(first_panel.axes.plot_box);
    }
    if let Some(first_inset) = al.insets.first() {
        clamp_to_box(first_inset.axes.plot_box);
    }
    if let Some(nxt) = next_al {
        clamp_to_box(nxt.plot_box);
    }
    if let Some(r) = svg[scan_from..].find("fill=\"url(#cb-grad-") {
        limit = limit.min(scan_from + r);
    }
    limit
}

pub(super) fn find_clip_open_in(
    svg: &str,
    start: usize,
    limit: usize,
    preferred_clip_id: &str,
    ax_id: usize,
) -> Option<(usize, usize)> {
    if start >= limit || limit > svg.len() {
        return None;
    }
    let slice = &svg[start..limit];
    let preferred = format!("<g clip-path=\"url(#{preferred_clip_id})\">\n");
    if let Some(rel) = slice.find(&preferred) {
        let abs = start + rel;
        return Some((abs, abs + preferred.len()));
    }
    let by_id = format!("<g clip-path=\"url(#clip-ax-{ax_id})\">\n");
    if by_id != preferred
        && let Some(rel) = slice.find(&by_id)
    {
        let abs = start + rel;
        return Some((abs, abs + by_id.len()));
    }
    None
}

fn consume_tick_line(svg: &str, pos: usize, limit: usize) -> Option<usize> {
    if pos >= limit || !svg[pos..limit].starts_with("<line ") {
        return None;
    }
    let rel = svg[pos..limit].find("/>\n")?;
    let end = pos + rel + "/>\n".len();
    if svg[pos..end].contains("stroke-linecap=\"square\"") {
        return None;
    }
    Some(end)
}

fn consume_tick_text(svg: &str, pos: usize, limit: usize) -> Option<usize> {
    if pos >= limit || !svg[pos..limit].starts_with("<text ") {
        return None;
    }
    let rel = svg[pos..limit].find("</text>\n")?;
    Some(pos + rel + "</text>\n".len())
}

fn skip_spine_lines(svg: &str, mut pos: usize, limit: usize) -> usize {
    while pos < limit && svg[pos..limit].starts_with("<line ") {
        let Some(rel) = svg[pos..limit].find("/>\n") else {
            break;
        };
        let end = pos + rel + "/>\n".len();
        if svg[pos..end].contains("stroke-linecap=\"square\"") {
            pos = end;
        } else {
            break;
        }
    }
    pos
}

#[allow(clippy::too_many_arguments)]
fn annotate_cartesian_static_ticks(
    raw_svg: &str,
    cursor: &mut usize,
    limit: usize,
    edits: &mut Vec<SvgEdit>,
    layout: &LayoutResult,
    ax: &AxesSpec,
    al: &AxesLayout,
) {
    let pb = al.plot_box;
    let theme = &layout.theme;
    let x_tick_col = ax.config.x_color.unwrap_or(theme.tick_color);
    let y_tick_col = ax.config.y_color.unwrap_or(theme.tick_color);
    let hide_x_ticks = al.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = al.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        al.xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        al.ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = al
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = al
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let has_x_major_line = major_len_x > 0.0 && raw_major_w_x > 0.0 && x_tick_col.a > 0.0;
    let has_y_major_line = major_len_y > 0.0 && raw_major_w_y > 0.0 && y_tick_col.a > 0.0;

    let minor_len_x = if hide_x_ticks || raw_major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = al.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || raw_major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = al.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if al.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if raw_major_w_x <= 0.0 {
        0.0
    } else if al.xtick_width_pt.is_some() {
        (raw_major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if raw_major_w_y <= 0.0 {
        0.0
    } else if al.ytick_width_pt.is_some() {
        (raw_major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let has_x_minor_line = ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && raw_minor_w_x > 0.0
        && x_tick_col.a > 0.0;
    let has_y_minor_line = ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && raw_minor_w_y > 0.0
        && y_tick_col.a > 0.0;

    let x_ticks_start = skip_spine_lines(raw_svg, *cursor, limit);
    let mut pos = x_ticks_start;

    for t in &al.x_ticks.major {
        let px = map_x_pt(
            t.value,
            pb,
            al.x_bounds,
            &ax.config.xscale,
            ax.config.invert_x,
        );
        if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
            continue;
        }
        if has_x_major_line && let Some(next) = consume_tick_line(raw_svg, pos, limit) {
            pos = next;
        }
        if al.show_x_ticklabels
            && !t.label.is_empty()
            && let Some(next) = consume_tick_text(raw_svg, pos, limit)
        {
            pos = next;
        }
    }
    if has_x_minor_line {
        for &mv in &al.x_ticks.minor {
            let px = map_x_pt(mv, pb, al.x_bounds, &ax.config.xscale, ax.config.invert_x);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            if let Some(next) = consume_tick_line(raw_svg, pos, limit) {
                pos = next;
            }
        }
    }
    let x_ticks_end = pos;

    for t in &al.y_ticks.major {
        let py = map_y_pt(
            t.value,
            pb,
            al.y_bounds,
            &ax.config.yscale,
            ax.config.invert_y,
        );
        if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
            continue;
        }
        if has_y_major_line && let Some(next) = consume_tick_line(raw_svg, pos, limit) {
            pos = next;
        }
        if al.show_y_ticklabels
            && !t.label.is_empty()
            && let Some(next) = consume_tick_text(raw_svg, pos, limit)
        {
            pos = next;
        }
    }
    if has_y_minor_line {
        for &mv in &al.y_ticks.minor {
            let py = map_y_pt(mv, pb, al.y_bounds, &ax.config.yscale, ax.config.invert_y);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            if let Some(next) = consume_tick_line(raw_svg, pos, limit) {
                pos = next;
            }
        }
    }
    let y_ticks_end = pos;

    if x_ticks_end > x_ticks_start {
        push_edit(
            edits,
            x_ticks_start,
            x_ticks_start,
            format!("<g data-mp-static-ticks-x=\"{}\">\n", ax.id),
        );
        push_edit(edits, x_ticks_end, x_ticks_end, "</g>\n".to_string());
    }
    if y_ticks_end > x_ticks_end {
        push_edit(
            edits,
            x_ticks_end,
            x_ticks_end,
            format!("<g data-mp-static-ticks-y=\"{}\">\n", ax.id),
        );
        push_edit(edits, y_ticks_end, y_ticks_end, "</g>\n".to_string());
    }
    push_edit(
        edits,
        y_ticks_end,
        y_ticks_end,
        format!(
            "<g class=\"mp-dyn-ticks\" data-mp-dyn-ax=\"{}\"></g>\n",
            ax.id
        ),
    );
    *cursor = y_ticks_end;
}

#[allow(clippy::too_many_arguments)]
fn annotate_single_axes_svg(
    raw_svg: &str,
    cursor: &mut usize,
    edits: &mut Vec<SvgEdit>,
    spec: &FigureSpec,
    layout: &LayoutResult,
    ax: &AxesSpec,
    al: &AxesLayout,
    clip_id: &str,
    next_al: Option<&AxesLayout>,
) -> Result<(), WasmError> {
    let pb = al.plot_box;
    let bg_prefix = format!(
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
        pb.x, pb.y, pb.width, pb.height
    );
    let (ax_start, limit_from) = match raw_svg[*cursor..].find(&bg_prefix) {
        Some(rel_bg) => {
            let pos = *cursor + rel_bg;
            *cursor = pos;
            (pos, pos + bg_prefix.len())
        }
        None => {
            if matches!(
                ax.projection,
                AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Taylor { .. }
            ) {
                (*cursor, *cursor)
            } else {
                return Ok(());
            }
        }
    };

    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            if is_pie_only_axes(ax) {
                return Ok(());
            }

            let limit = compute_axes_limit(raw_svg, limit_from, al, next_al);
            let bg_end = raw_svg[ax_start..limit]
                .find("/>\n")
                .map(|r| ax_start + r + "/>\n".len())
                .unwrap_or(limit_from);

            let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
            let show_grid_x = !is_wcs && ax.config.grid_x.unwrap_or(layout.theme.axes_grid);
            let show_grid_y = !is_wcs && ax.config.grid_y.unwrap_or(layout.theme.axes_grid);
            let has_grid =
                (show_grid_x || show_grid_y || (!is_wcs && (al.grid_minor_x || al.grid_minor_y)))
                    && layout.theme.grid_linestyle != LineStyle::None
                    && layout.theme.grid_alpha > 0.0
                    && layout.theme.grid_linewidth > 0.0;

            if has_grid
                && let Some((g_open_start, g_body)) =
                    find_clip_open_in(raw_svg, *cursor, limit, clip_id, ax.id)
                && let Some(g_end) = find_matching_g_end(raw_svg, g_body)
                && g_end <= limit
            {
                let g_close_end = g_end + "</g>\n".len();
                if !is_wcs {
                    let open_tag = &raw_svg[g_open_start..g_body];
                    let attrs = open_tag.strip_prefix("<g").unwrap_or(">\n");
                    let dyn_open = attrs.strip_suffix(">\n").unwrap_or(attrs);
                    push_edit(
                        edits,
                        g_open_start,
                        g_body,
                        format!("<g data-mp-static-grid=\"{}\"{attrs}", ax.id),
                    );
                    push_edit(
                        edits,
                        g_close_end,
                        g_close_end,
                        format!(
                            "<g class=\"mp-dyn-grid\" data-mp-dyn-grid=\"{}\"{dyn_open}></g>\n",
                            ax.id
                        ),
                    );
                }
                *cursor = g_close_end;
            }

            let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
            let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
            let has_extra_twins = !ax.extra_twins.is_empty() && !al.extra_twins.is_empty();
            let has_content = !ax.series.is_empty()
                || !ax.patches.is_empty()
                || has_twin_x
                || has_twin_y
                || has_extra_twins;
            if has_content
                && let Some((_, s_body_start)) =
                    find_clip_open_in(raw_svg, *cursor, limit, clip_id, ax.id)
                && let Some(s_body_end) = find_matching_g_end(raw_svg, s_body_start)
                && s_body_end <= limit
            {
                let simple_single = ax.series.len() == 1
                    && ax.patches.is_empty()
                    && !has_twin_x
                    && !has_twin_y
                    && !has_extra_twins;
                if simple_single {
                    let kind = series_kind_name(&ax.series[0]);
                    let mut open = String::with_capacity(144);
                    let _ = write!(
                        open,
                        "<g data-mp-zoom-layer=\"{}\">\n<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"0\" data-plotato-axes=\"{}\" data-plotato-series=\"0\" data-plotato-kind=\"{kind}\"",
                        ax.id, ax.id, ax.id
                    );
                    if let Some(lbl) = ax.series[0].label() {
                        open.push_str(" data-mp-label=\"");
                        write_escaped_attr(&mut open, lbl);
                        open.push('"');
                    }
                    open.push_str(">\n");
                    push_edit(edits, s_body_start, s_body_start, open);
                    push_edit(edits, s_body_end, s_body_end, "</g>\n</g>\n".to_string());
                } else if has_extra_twins {
                    push_edit(
                        edits,
                        s_body_start,
                        s_body_start,
                        format!("<g data-mp-zoom-layer=\"{}\">\n", ax.id),
                    );
                    push_edit(edits, s_body_end, s_body_end, "</g>\n".to_string());
                } else {
                    let replacement = render_per_series_groups(spec, layout, ax, al)?;
                    push_edit(edits, s_body_start, s_body_end, replacement);
                }
                *cursor = s_body_end + "</g>\n".len();
            }

            if !is_wcs {
                if *cursor < bg_end {
                    *cursor = bg_end;
                }
                annotate_cartesian_static_ticks(raw_svg, cursor, limit, edits, layout, ax, al);
            }
        }
        AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => {
            let limit = compute_axes_limit(raw_svg, limit_from, al, next_al);
            let suffix = match &ax.projection {
                AxesProjection::Polar => "polar",
                AxesProjection::Taylor { .. } => "taylor",
                _ => "geo",
            };
            let clip_open = format!("<g clip-path=\"url(#{clip_id}-{suffix})\">\n");
            if let Some(rel) = raw_svg[*cursor..limit].find(&clip_open) {
                let body_start = *cursor + rel + clip_open.len();
                if let Some(body_end) = find_matching_g_end(raw_svg, body_start)
                    && body_end <= limit
                {
                    push_edit(
                        edits,
                        body_start,
                        body_start,
                        format!("<g data-mp-zoom-layer=\"{}\">\n", ax.id),
                    );
                    push_edit(edits, body_end, body_end, "</g>\n".to_string());
                    *cursor = body_end + "</g>\n".len();
                }
            }
        }
        AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => {
            let limit = compute_axes_limit(raw_svg, limit_from, al, next_al);
            let clip_open = format!("<g clip-path=\"url(#{clip_id})\">\n");
            let mut scan_from = ax_start;
            if let Some(rel_c) = raw_svg[ax_start..limit].find(&clip_open) {
                let c_body = ax_start + rel_c + clip_open.len();
                if let Some(c_end) = find_matching_g_end(raw_svg, c_body)
                    && c_end <= limit
                {
                    scan_from = c_end + "</g>\n".len();
                }
            }

            let eff_theme = spec.effective_theme();
            let mut end_candidates: Vec<usize> = Vec::new();
            for ann in &ax.annotations {
                let (px, py) = if ann.in_axes_fraction {
                    (pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height)
                } else {
                    continue;
                };
                let fs = ann.font_size.unwrap_or(eff_theme.font_size);
                let pat = format!("<text x=\"{px:.2}\" y=\"{:.2}\"", py + 0.34 * fs);
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            let extra_labels = [
                al.twin_x.as_ref().and_then(|t| t.label.as_ref()),
                al.twin_y.as_ref().and_then(|t| t.label.as_ref()),
            ];
            for pt in [
                al.title.as_ref(),
                al.abc_label.as_ref(),
                al.xlabel.as_ref(),
                al.ylabel.as_ref(),
            ]
            .into_iter()
            .chain(al.extra_titles.iter().map(Some))
            .chain(extra_labels)
            .chain(al.secondary_axes.iter().map(|s| s.label.as_ref()))
            .flatten()
            {
                if !pt.text.is_empty() {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        pt.x,
                        pt.y + 0.34 * pt.font_size
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                }
            }
            if let Some(first_panel) = al.panels.first() {
                let np = first_panel.axes.plot_box;
                let pat = format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                    np.x, np.y, np.width, np.height
                );
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            if let Some(first_inset) = al.insets.first() {
                let np = first_inset.axes.plot_box;
                let pat = format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                    np.x, np.y, np.width, np.height
                );
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            if let Some(nxt) = next_al {
                let np = nxt.plot_box;
                let pat = format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                    np.x, np.y, np.width, np.height
                );
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            if let Some(r) = raw_svg[scan_from..].find("fill=\"url(#cb-grad-")
                && let Some(rect_start) = raw_svg[scan_from..scan_from + r].rfind("<rect ")
            {
                end_candidates.push(scan_from + rect_start);
            }
            if let Some(leg0) = layout.legends.first() {
                if leg0.frameon {
                    let pat = format!(
                        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                        leg0.box_rect.x, leg0.box_rect.y, leg0.box_rect.width, leg0.box_rect.height
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                } else if let Some(lt) = &leg0.title {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        lt.x,
                        lt.y + 0.34 * lt.font_size
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                } else if let Some(item0) = leg0.items.first() {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        item0.label_x,
                        item0.label_y + 0.34 * leg0.fontsize
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        let swatch_start = raw_svg[scan_from..scan_from + r]
                            .rfind("</text>\n")
                            .map(|p| scan_from + p + "</text>\n".len())
                            .unwrap_or(scan_from + r);
                        end_candidates.push(swatch_start);
                    }
                }
            }
            for pt in layout.span_labels.iter().chain(layout.suptitle.iter()) {
                if !pt.text.is_empty() {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        pt.x,
                        pt.y + 0.34 * pt.font_size
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                }
            }
            if let Some(r) = raw_svg[scan_from..].rfind("</g>\n</svg>") {
                end_candidates.push(scan_from + r);
            }

            if let Some(&ax_3d_end) = end_candidates.iter().min()
                && ax_3d_end > ax_start
            {
                push_edit(
                    edits,
                    ax_start,
                    ax_start,
                    format!("<g data-mp-3d-svg=\"{}\">\n", ax.id),
                );
                push_edit(edits, ax_3d_end, ax_3d_end, "</g>\n".to_string());
                *cursor = ax_3d_end;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn annotate_axes_tree_svg(
    raw_svg: &str,
    cursor: &mut usize,
    edits: &mut Vec<SvgEdit>,
    spec: &FigureSpec,
    layout: &LayoutResult,
    ax: &AxesSpec,
    al: &AxesLayout,
    clip_id: &str,
    next_al: Option<&AxesLayout>,
) -> Result<(), WasmError> {
    let host_start = *cursor;
    annotate_single_axes_svg(
        raw_svg, cursor, edits, spec, layout, ax, al, clip_id, next_al,
    )?;

    for (p_idx, (p_spec, p_layout)) in ax.panels.iter().zip(al.panels.iter()).enumerate() {
        let panel_clip_id = format!("{clip_id}-p{p_idx}");
        let panel_next = al
            .panels
            .get(p_idx + 1)
            .map(|p| p.axes.as_ref())
            .or_else(|| al.insets.first().map(|i| i.axes.as_ref()))
            .or(next_al);
        annotate_axes_tree_svg(
            raw_svg,
            cursor,
            edits,
            spec,
            layout,
            &p_spec.axes,
            &p_layout.axes,
            &panel_clip_id,
            panel_next,
        )?;
    }

    for (i_idx, (i_spec, i_layout)) in ax.insets.iter().zip(al.insets.iter()).enumerate() {
        let inset_clip_id = format!("{clip_id}-i{i_idx}");
        let pb = i_layout.axes.plot_box;
        let bg_prefix = format!(
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
            pb.x, pb.y, pb.width, pb.height
        );
        if raw_svg[*cursor..].find(&bg_prefix).is_none()
            && let Some(rel) = raw_svg[host_start..].find(&bg_prefix)
        {
            *cursor = host_start + rel;
        }
        let inset_next = al
            .insets
            .get(i_idx + 1)
            .map(|i| i.axes.as_ref())
            .or(next_al);
        annotate_axes_tree_svg(
            raw_svg,
            cursor,
            edits,
            spec,
            layout,
            &i_spec.axes,
            &i_layout.axes,
            &inset_clip_id,
            inset_next,
        )?;
    }

    Ok(())
}

#[inline]
fn is_already_scoped(val: &str, uid: &str) -> bool {
    val.starts_with(uid) && val.as_bytes().get(uid.len()) == Some(&b'-')
}

#[inline]
fn is_url_ref_attr(name: &str) -> bool {
    matches!(
        name,
        "clip-path"
            | "fill"
            | "stroke"
            | "mask"
            | "filter"
            | "marker-start"
            | "marker-mid"
            | "marker-end"
    )
}

/// Rewrite all SVG `id="..."`, `url(#...)`, and `href="#..."` references in a single
/// linear forward pass, prefixing each local ID with `{uid}-` without touching text nodes
/// or unrelated attributes such as `data-mp-label`.
pub(super) fn write_scoped_svg_fragment(out: &mut String, s: &str, uid: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut flush_start = 0usize;

    while i < len {
        if bytes[i] != b'<' {
            if let Some(rel) = bytes[i..].iter().position(|&b| b == b'<') {
                i += rel;
            } else {
                break;
            }
        }
        if i + 1 >= len || matches!(bytes[i + 1], b'/' | b'!' | b'?') {
            i += 1;
            continue;
        }
        i += 1;
        while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' && bytes[i] != b'/' {
            i += 1;
        }
        while i < len && bytes[i] != b'>' {
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= len || bytes[i] == b'>' || bytes[i] == b'/' {
                break;
            }
            let attr_start = i;
            while i < len
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'='
                && bytes[i] != b'>'
                && bytes[i] != b'/'
            {
                i += 1;
            }
            let attr_name = &s[attr_start..i];
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= len || bytes[i] != b'=' {
                continue;
            }
            i += 1;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= len || (bytes[i] != b'"' && bytes[i] != b'\'') {
                continue;
            }
            let quote = bytes[i];
            i += 1;
            let val_start = i;
            while i < len && bytes[i] != quote {
                i += 1;
            }
            let val_end = i;
            if i < len {
                i += 1;
            }
            let val = &s[val_start..val_end];

            if attr_name == "id" && !val.is_empty() && !is_already_scoped(val, uid) {
                out.push_str(&s[flush_start..val_start]);
                out.push_str(uid);
                out.push('-');
                out.push_str(val);
                flush_start = val_end;
            } else if is_url_ref_attr(attr_name)
                && let Some(inner) = val.strip_prefix("url(#").and_then(|v| v.strip_suffix(')'))
                && !inner.is_empty()
                && !is_already_scoped(inner, uid)
            {
                let hash_after = val_start + "url(#".len();
                out.push_str(&s[flush_start..hash_after]);
                out.push_str(uid);
                out.push('-');
                out.push_str(inner);
                flush_start = val_end - 1;
            } else if matches!(attr_name, "href" | "xlink:href")
                && let Some(inner) = val.strip_prefix('#')
                && !inner.is_empty()
                && !is_already_scoped(inner, uid)
            {
                let hash_after = val_start + 1;
                out.push_str(&s[flush_start..hash_after]);
                out.push_str(uid);
                out.push('-');
                out.push_str(inner);
                flush_start = val_end;
            }
        }
        if i < len {
            i += 1;
        }
    }
    if flush_start < len {
        out.push_str(&s[flush_start..]);
    }
}

fn apply_edits_and_scope_svg(raw_svg: &str, mut edits: Vec<SvgEdit>, uid: &str) -> String {
    edits.sort_by_key(|e| (e.start, e.end, e.order));

    let extra_bytes: usize = edits.iter().map(|e| e.replacement.len()).sum::<usize>() + 2048;
    let mut out = String::with_capacity(raw_svg.len() + extra_bytes);
    let mut pos = 0usize;

    for edit in edits {
        if edit.start < pos || edit.end < edit.start || edit.end > raw_svg.len() {
            continue;
        }
        if edit.start > pos {
            write_scoped_svg_fragment(&mut out, &raw_svg[pos..edit.start], uid);
        }
        if !edit.replacement.is_empty() {
            write_scoped_svg_fragment(&mut out, &edit.replacement, uid);
        }
        pos = edit.end;
    }
    if pos < raw_svg.len() {
        write_scoped_svg_fragment(&mut out, &raw_svg[pos..], uid);
    }
    out
}

pub(super) fn annotate_and_scope_svg(
    spec: &FigureSpec,
    layout: &LayoutResult,
    raw_svg: &str,
    uid: &str,
) -> Result<String, WasmError> {
    let mut edits: Vec<SvgEdit> = Vec::with_capacity(layout.axes.len() * 4 + 8);

    // 0. Make root <svg> responsive inside the container while preserving aspect ratio
    if let Some(svg_tag_end) = raw_svg.find('>') {
        let tag = &raw_svg[..svg_tag_end];
        if !tag.contains("data-mp-svg=") {
            push_edit(
                &mut edits,
                0,
                svg_tag_end + 1,
                format!("{tag} data-mp-svg=\"1\" style=\"width:100%;height:auto;display:block;\">"),
            );
        }
    }

    // Advance past the root font group and the (optional) figure background rect. Transparent
    // figures (explicit `facecolor="none"` or adaptive embeds) emit no background rect, so only
    // skip a rect that actually starts right after the font group.
    let mut cursor = raw_svg
        .find("<g font-family=")
        .and_then(|p| raw_svg[p..].find(">\n").map(|e| p + e + 2))
        .unwrap_or(0);
    let fig_bg_prefix = format!(
        "<rect x=\"0.00\" y=\"0.00\" width=\"{:.2}\" height=\"{:.2}\" ",
        layout.figure_width_pt, layout.figure_height_pt
    );
    if raw_svg[cursor..].starts_with(&fig_bg_prefix)
        && let Some(e) = raw_svg[cursor..].find("/>\n")
    {
        cursor += e + 3;
    }

    // 1. Annotate 2D zoom/series layers and 3D SVG wrappers per axes (panels and insets recursively)
    for (al_idx, al) in layout.axes.iter().enumerate() {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        let host_clip_id = format!("clip-ax-{}", al.axes_id);
        annotate_axes_tree_svg(
            raw_svg,
            &mut cursor,
            &mut edits,
            spec,
            layout,
            ax,
            al,
            &host_clip_id,
            layout.axes.get(al_idx + 1),
        )?;
    }

    // 2. Advance past colorbars before matching legends
    for idx in 0..layout.colorbars.len() {
        let pat = format!("fill=\"url(#cb-grad-{idx})\"");
        if let Some(r) = raw_svg[cursor..].find(&pat) {
            cursor += r + pat.len();
        }
    }

    // 3. Wrap each legend item in `<g data-mp-legend-item="{leg_idx}:{item_idx}">`
    for (leg_idx, leg) in layout.legends.iter().enumerate() {
        if leg.items.is_empty() {
            continue;
        }
        if leg.frameon {
            let r = leg.box_rect;
            let frame_pat = format!(
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                r.x, r.y, r.width, r.height
            );
            if let Some(rel) = raw_svg[cursor..].find(&frame_pat)
                && let Some(nl) = raw_svg[cursor + rel..].find("/>\n")
            {
                cursor += rel + nl + 3;
            }
        }
        if let Some(title) = &leg.title
            && !title.text.is_empty()
        {
            let t_pat = format!(
                "<text x=\"{:.2}\" y=\"{:.2}\"",
                title.x,
                title.y + 0.34 * title.font_size
            );
            if let Some(rel) = raw_svg[cursor..].find(&t_pat)
                && let Some(end) = raw_svg[cursor + rel..].find("</text>\n")
            {
                cursor += rel + end + "</text>\n".len();
            }
        }
        for (item_idx, item) in leg.items.iter().enumerate() {
            let item_start = cursor;
            let lbl_pat = format!(
                "<text x=\"{:.2}\" y=\"{:.2}\"",
                item.label_x,
                item.label_y + 0.34 * leg.fontsize
            );
            if let Some(rel) = raw_svg[item_start..].find(&lbl_pat)
                && let Some(end) = raw_svg[item_start + rel..].find("</text>\n")
            {
                let item_end = item_start + rel + end + "</text>\n".len();
                let mut open = String::with_capacity(96);
                let _ = write!(
                    open,
                    "<g data-mp-legend-item=\"{leg_idx}:{item_idx}\" class=\"mp-leg-item\" data-mp-label=\""
                );
                write_escaped_attr(&mut open, &item.entry.label);
                open.push_str("\">\n");
                push_edit(&mut edits, item_start, item_start, open);
                push_edit(&mut edits, item_end, item_end, "</g>\n".to_string());
                cursor = item_end;
            }
        }
    }

    // 4. Apply all edits and scope every SVG <defs> ID & reference in a single forward pass
    Ok(apply_edits_and_scope_svg(raw_svg, edits, uid))
}
