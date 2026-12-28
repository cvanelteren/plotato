use super::super::metadata::{map_x_pt, map_y_pt};
use super::super::write_escaped_attr;
use crate::WasmError;
use crate::hit_test::series_kind_name;
use plotato_core::render_math::series_zorder;
use plotato_core::{AxesSpec, FigureSpec, TickLoc};
use plotato_export_svg::render_svg_with_layout;
use plotato_layout::{AxesLayout, LayoutResult, Rect};
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// SVG Annotation & Scoped IDs
// ---------------------------------------------------------------------------

pub(super) fn find_matching_g_end(s: &str, body_start: usize) -> Option<usize> {
    let mut pos = body_start;
    let mut depth: usize = 1;
    let bytes = s.as_bytes();
    while pos < bytes.len() {
        let rel_close = s[pos..].find("</g>")?;
        let close_pos = pos + rel_close;
        if let Some(o) = s[pos..close_pos].find("<g") {
            // Confirm `<g` is `<g>` or `<g ` (not `<gradient` etc.)
            let after = bytes.get(pos + o + 2).copied();
            if matches!(after, Some(b' ' | b'>' | b'\n' | b'\r' | b'\t')) {
                depth += 1;
            }
            pos += o + 2;
        } else {
            depth -= 1;
            if depth == 0 {
                return Some(close_pos);
            }
            pos = close_pos + 4;
        }
    }
    None
}

fn stripped_series_layout(al: &AxesLayout) -> AxesLayout {
    let mut base = al.clone();
    base.x_ticks.major.clear();
    base.x_ticks.minor.clear();
    base.y_ticks.major.clear();
    base.y_ticks.minor.clear();
    base.z_ticks = None;
    base.title = None;
    base.extra_titles.clear();
    base.abc_label = None;
    base.xlabel = None;
    base.ylabel = None;
    base.show_x_ticklabels = false;
    base.show_y_ticklabels = false;
    base.grid_minor_x = false;
    base.grid_minor_y = false;
    base.twin_x = None;
    base.twin_y = None;
    base.extra_twins.clear();
    base.secondary_axes.clear();
    base.spine_offsets.clear();
    base.panels.clear();
    base.insets.clear();
    base
}

fn make_series_only_axes(ax: &AxesSpec) -> AxesSpec {
    let mut single_ax = AxesSpec::new(ax.id, ax.cell);
    single_ax.projection = ax.projection.clone();
    single_ax.config = ax.config.clone();
    single_ax.config.axis_on = false;
    single_ax.config.frame_on = false;
    single_ax.config.grid_x = Some(false);
    single_ax.config.grid_y = Some(false);
    single_ax.config.grid_minor_x = Some(false);
    single_ax.config.grid_minor_y = Some(false);
    single_ax
}

pub(super) fn render_per_series_groups(
    spec: &FigureSpec,
    layout: &LayoutResult,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<String, WasmError> {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    let mut out = String::new();
    let _ = writeln!(out, "<g data-mp-zoom-layer=\"{}\">", ax.id);

    let raw_clip = format!("<g clip-path=\"url(#clip-ax-{})\">\n", al.axes_id);
    let base_ax = make_series_only_axes(ax);
    let base_al = stripped_series_layout(al);
    let mut temp_spec = FigureSpec {
        spec_version: spec.spec_version.clone(),
        schema_version: spec.schema_version,
        theme: spec.theme.clone(),
        size_in: spec.size_in,
        dpi: spec.dpi,
        grid: spec.grid.clone(),
        axes: vec![base_ax.clone()],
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
    let mut temp_layout = LayoutResult {
        figure_width_pt: layout.figure_width_pt,
        figure_height_pt: layout.figure_height_pt,
        dpi: layout.dpi,
        theme: layout.theme.clone(),
        suptitle: None,
        axes: vec![base_al.clone()],
        span_labels: Vec::new(),
        colorbars: Vec::new(),
        legends: Vec::new(),
    };

    let render_single = |ts: &FigureSpec, tl: &LayoutResult| -> Result<Option<String>, WasmError> {
        let single_svg = render_svg_with_layout(ts, tl)?;
        if let Some(start) = single_svg.find(&raw_clip) {
            let body_start = start + raw_clip.len();
            if let Some(body_end) = find_matching_g_end(&single_svg, body_start) {
                return Ok(Some(single_svg[body_start..body_end].to_string()));
            }
        }
        Ok(None)
    };

    if !ax.patches.is_empty() {
        temp_spec.axes[0].patches = ax.patches.clone();
        if let Some(body) = render_single(&temp_spec, &temp_layout)? {
            out.push_str(&body);
        }
        temp_spec.axes[0].patches.clear();
    }

    for orig_idx in order {
        temp_spec.axes[0].series.clear();
        temp_spec.axes[0].series.push(ax.series[orig_idx].clone());
        if let Some(body) = render_single(&temp_spec, &temp_layout)? {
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
    temp_spec.axes[0].series.clear();

    if let (Some(tx), Some(tx_l)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let mut stripped_tx_l = tx_l.clone();
        stripped_tx_l.ticks.major.clear();
        stripped_tx_l.ticks.minor.clear();
        stripped_tx_l.label = None;
        temp_layout.axes[0].twin_x = Some(Box::new(stripped_tx_l));
        for (t_idx, ts) in tx.series.iter().enumerate() {
            let mut single_tx = AxesSpec::new(tx.id, tx.cell);
            single_tx.config = tx.config.clone();
            single_tx.config.axis_on = false;
            single_tx.series = vec![ts.clone()];
            temp_spec.axes[0].twin_x = Some(Box::new(single_tx));

            if let Some(body) = render_single(&temp_spec, &temp_layout)? {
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
        temp_spec.axes[0].twin_x = None;
        temp_layout.axes[0].twin_x = None;
    }

    if let (Some(ty), Some(ty_l)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let mut stripped_ty_l = ty_l.clone();
        stripped_ty_l.ticks.major.clear();
        stripped_ty_l.ticks.minor.clear();
        stripped_ty_l.label = None;
        temp_layout.axes[0].twin_y = Some(Box::new(stripped_ty_l));
        for (t_idx, ts) in ty.series.iter().enumerate() {
            let mut single_ty = AxesSpec::new(ty.id, ty.cell);
            single_ty.config = ty.config.clone();
            single_ty.config.axis_on = false;
            single_ty.series = vec![ts.clone()];
            temp_spec.axes[0].twin_y = Some(Box::new(single_ty));

            if let Some(body) = render_single(&temp_spec, &temp_layout)? {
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

pub(super) struct SvgEdit {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) order: usize,
    pub(super) replacement: String,
}

pub(super) fn push_edit(edits: &mut Vec<SvgEdit>, start: usize, end: usize, replacement: String) {
    let order = edits.len();
    edits.push(SvgEdit {
        start,
        end,
        order,
        replacement,
    });
}

pub(super) fn compute_axes_limit(
    svg: &str,
    scan_from: usize,
    al: &AxesLayout,
    next_al: Option<&AxesLayout>,
    has_colorbars: bool,
) -> usize {
    let mut limit = svg.len();
    let mut clamp_to_box = |pb: Rect| {
        if scan_from >= limit {
            return;
        }
        let pat = format!(
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
            pb.x, pb.y, pb.width, pb.height
        );
        if let Some(r) = svg[scan_from..limit].find(&pat) {
            limit = scan_from + r;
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
    if has_colorbars
        && scan_from < limit
        && let Some(r) = svg[scan_from..limit].find("fill=\"url(#cb-grad-")
    {
        limit = scan_from + r;
    }
    limit
}

pub(in super::super) fn find_clip_open_in(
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

pub(super) fn consume_tick_line(svg: &str, pos: usize, limit: usize) -> Option<usize> {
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

pub(super) fn consume_tick_text(svg: &str, pos: usize, limit: usize) -> Option<usize> {
    if pos >= limit || !svg[pos..limit].starts_with("<text ") {
        return None;
    }
    let rel = svg[pos..limit].find("</text>\n")?;
    Some(pos + rel + "</text>\n".len())
}

pub(super) fn skip_spine_lines(svg: &str, mut pos: usize, limit: usize) -> usize {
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

pub(super) fn annotate_cartesian_static_ticks(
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
