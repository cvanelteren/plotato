use super::super::write_escaped_attr;
use super::axes::{SvgAnnotateCtx, annotate_axes_tree_svg};
use super::groups::{SvgEdit, push_edit};
use crate::WasmError;
use plotato_core::FigureSpec;
use plotato_layout::LayoutResult;
use std::fmt::Write as _;

#[inline]
pub(super) fn is_already_scoped(val: &str, uid: &str) -> bool {
    val.starts_with(uid) && val.as_bytes().get(uid.len()) == Some(&b'-')
}

#[inline]
pub(super) fn is_url_ref_attr(name: &str) -> bool {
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

#[inline]
fn has_scope_target(s: &str) -> bool {
    if s.contains("url(#") || s.contains("href") {
        return true;
    }
    let bytes = s.as_bytes();
    let mut off = 0usize;
    while let Some(rel) = s[off..].find("id") {
        let pos = off + rel;
        let prev_ok = pos == 0 || bytes[pos - 1].is_ascii_whitespace();
        let next = bytes.get(pos + 2).copied();
        let next_ok = matches!(next, Some(b'=' | b' ' | b'\t' | b'\n' | b'\r' | b'\x0c'));
        if prev_ok && next_ok {
            return true;
        }
        off = pos + 2;
    }
    false
}

/// Rewrite all SVG `id="..."`, `url(#...)`, and `href="#..."` references in a single
/// linear forward pass, prefixing each local ID with `{uid}-` without touching text nodes
/// or unrelated attributes such as `data-mp-label`.
pub(in super::super) fn write_scoped_svg_fragment(out: &mut String, s: &str, uid: &str) {
    if !has_scope_target(s) {
        out.push_str(s);
        return;
    }
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut flush_start = 0usize;

    while i < len {
        if bytes[i] != b'<' {
            if let Some(rel) = s[i..].find('<') {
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
            if let Some(rel) = s[i..].find(quote as char) {
                i += rel;
            } else {
                i = len;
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

pub(super) fn apply_edits_and_scope_svg_into(
    out: &mut String,
    raw_svg: &str,
    mut edits: Vec<SvgEdit>,
    uid: &str,
) {
    edits.sort_by_key(|e| (e.start, e.end, e.order));

    let extra_bytes: usize = edits.iter().map(|e| e.replacement.len()).sum::<usize>() + 2048;
    out.reserve(raw_svg.len() + extra_bytes);
    let mut pos = 0usize;

    for edit in edits {
        if edit.start < pos || edit.end < edit.start || edit.end > raw_svg.len() {
            continue;
        }
        if edit.start > pos {
            write_scoped_svg_fragment(out, &raw_svg[pos..edit.start], uid);
        }
        if !edit.replacement.is_empty() {
            write_scoped_svg_fragment(out, &edit.replacement, uid);
        }
        pos = edit.end;
    }
    if pos < raw_svg.len() {
        write_scoped_svg_fragment(out, &raw_svg[pos..], uid);
    }
}

pub(in super::super) fn annotate_and_scope_svg(
    spec: &FigureSpec,
    layout: &LayoutResult,
    raw_svg: &str,
    uid: &str,
) -> Result<String, WasmError> {
    let mut out = String::with_capacity(raw_svg.len() + 2048);
    annotate_and_scope_svg_into(&mut out, spec, layout, raw_svg, uid)?;
    Ok(out)
}

pub(in super::super) fn annotate_and_scope_svg_into(
    out: &mut String,
    spec: &FigureSpec,
    layout: &LayoutResult,
    raw_svg: &str,
    uid: &str,
) -> Result<(), WasmError> {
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
    {
        let mut ctx = SvgAnnotateCtx {
            raw_svg,
            cursor: &mut cursor,
            edits: &mut edits,
            spec,
            layout,
        };
        for (al_idx, al) in layout.axes.iter().enumerate() {
            let Some(ax) = spec.axes_ref(al.axes_id) else {
                continue;
            };
            let host_clip_id = format!("clip-ax-{}", al.axes_id);
            annotate_axes_tree_svg(&mut ctx, ax, al, &host_clip_id, layout.axes.get(al_idx + 1))?;
        }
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
    apply_edits_and_scope_svg_into(out, raw_svg, edits, uid);
    Ok(())
}
