//! Compiles sanitized SVG DOM trees into backend-agnostic [`DisplayList`] vector commands.

use super::color::{PaintVal, parse_svg_color, resolve_paint_color};
use super::path_data::{
    Affine2D, ellipse_path, parse_length, parse_number_list, parse_svg_path_d, parse_svg_transform,
    rect_path, transform_segments,
};
use super::xml::{SvgNode, parse_and_sanitize_svg};
use super::{SvgAnchorSpace, SvgOptions, SvgPlacement};
use crate::CoreError;
use crate::display_list::{
    CoordSpace, DisplayList, DisplayRect, FillStyle, GroupPivot, LineJoin, PaintCmd, PathFillRule,
    PathSeg, StrokeStyle,
};
use plotato_style::{Color, LineCap};
use std::collections::HashMap;

const MAX_USE_DEPTH: usize = 8;

#[derive(Debug, Clone)]
struct StyleState {
    fill: PaintVal,
    stroke: PaintVal,
    stroke_width: f64,
    stroke_cap: LineCap,
    stroke_join: LineJoin,
    stroke_dashes: Vec<f64>,
    fill_rule: PathFillRule,
    fill_opacity: f32,
    stroke_opacity: f32,
    current_color: Color,
    visible: bool,
}

impl Default for StyleState {
    fn default() -> Self {
        Self {
            fill: PaintVal::Color(Color::BLACK),
            stroke: PaintVal::None,
            stroke_width: 1.0,
            stroke_cap: LineCap::Butt,
            stroke_join: LineJoin::Miter,
            stroke_dashes: Vec::new(),
            fill_rule: PathFillRule::NonZero,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
            current_color: Color::BLACK,
            visible: true,
        }
    }
}

struct CollectedShape {
    segments: Vec<PathSeg>,
    transform: Affine2D,
    style: StyleState,
    local_opacity: f32,
}

enum CollectedItem {
    Shape(CollectedShape),
    Group {
        opacity: f32,
        children: Vec<CollectedItem>,
    },
}

fn apply_style_prop(state: &mut StyleState, local_opacity: &mut f32, key: &str, val: &str) {
    let k = key.trim().to_ascii_lowercase();
    let v = val.trim();
    if v.eq_ignore_ascii_case("inherit") {
        return;
    }
    match k.as_str() {
        "fill" => {
            if let Some(p) = parse_svg_color(v) {
                state.fill = p;
            }
        }
        "stroke" => {
            if let Some(p) = parse_svg_color(v) {
                state.stroke = p;
            }
        }
        "color" => {
            if let Some(PaintVal::Color(c)) = parse_svg_color(v) {
                state.current_color = c;
            }
        }
        "stroke-width" => {
            if let Some(w) = parse_length(v)
                && w >= 0.0
            {
                state.stroke_width = w;
            }
        }
        "stroke-linecap" => {
            state.stroke_cap = match v.to_ascii_lowercase().as_str() {
                "round" => LineCap::Round,
                "square" => LineCap::Square,
                _ => LineCap::Butt,
            };
        }
        "stroke-linejoin" => {
            state.stroke_join = match v.to_ascii_lowercase().as_str() {
                "round" => LineJoin::Round,
                "bevel" => LineJoin::Bevel,
                _ => LineJoin::Miter,
            };
        }
        "stroke-dasharray" => {
            if v.eq_ignore_ascii_case("none") {
                state.stroke_dashes.clear();
            } else {
                state.stroke_dashes = parse_number_list(v);
            }
        }
        "fill-rule" => {
            state.fill_rule = if v.eq_ignore_ascii_case("evenodd") {
                PathFillRule::EvenOdd
            } else {
                PathFillRule::NonZero
            };
        }
        "opacity" => {
            if let Ok(o) = v.parse::<f32>()
                && o.is_finite()
            {
                *local_opacity = o.clamp(0.0, 1.0);
            }
        }
        "fill-opacity" => {
            if let Ok(o) = v.parse::<f32>()
                && o.is_finite()
            {
                state.fill_opacity = o.clamp(0.0, 1.0);
            }
        }
        "stroke-opacity" => {
            if let Ok(o) = v.parse::<f32>()
                && o.is_finite()
            {
                state.stroke_opacity = o.clamp(0.0, 1.0);
            }
        }
        "display" => {
            if v.eq_ignore_ascii_case("none") {
                state.visible = false;
            }
        }
        "visibility" => {
            if v.eq_ignore_ascii_case("hidden") || v.eq_ignore_ascii_case("collapse") {
                state.visible = false;
            } else if v.eq_ignore_ascii_case("visible") {
                state.visible = true;
            }
        }
        _ => {}
    }
}

fn derive_style(parent: &StyleState, node: &SvgNode) -> (StyleState, f32) {
    let mut st = parent.clone();
    let mut local_opacity = 1.0_f32;
    for (k, v) in &node.attrs {
        if k != "style" {
            apply_style_prop(&mut st, &mut local_opacity, k, v);
        }
    }
    if let Some(style_str) = node.attr("style") {
        for decl in style_str.split(';') {
            if let Some((k, v)) = decl.split_once(':') {
                apply_style_prop(&mut st, &mut local_opacity, k, v);
            }
        }
    }
    (st, local_opacity)
}

fn index_ids<'a>(node: &'a SvgNode, map: &mut HashMap<&'a str, &'a SvgNode>) {
    if let Some(id) = node.attr("id")
        && !id.is_empty()
    {
        map.entry(id).or_insert(node);
    }
    for ch in &node.children {
        index_ids(ch, map);
    }
}

fn extract_node_segments(node: &SvgNode) -> Option<Vec<PathSeg>> {
    match node.tag.to_ascii_lowercase().as_str() {
        "path" => {
            let d = node.attr("d")?;
            let segs = parse_svg_path_d(d);
            (!segs.is_empty()).then_some(segs)
        }
        "circle" => {
            let cx = node.attr("cx").and_then(parse_length).unwrap_or(0.0);
            let cy = node.attr("cy").and_then(parse_length).unwrap_or(0.0);
            let r = node.attr("r").and_then(parse_length).unwrap_or(0.0);
            let segs = ellipse_path(cx, cy, r, r);
            (!segs.is_empty()).then_some(segs)
        }
        "ellipse" => {
            let cx = node.attr("cx").and_then(parse_length).unwrap_or(0.0);
            let cy = node.attr("cy").and_then(parse_length).unwrap_or(0.0);
            let rx = node.attr("rx").and_then(parse_length).unwrap_or(0.0);
            let ry = node.attr("ry").and_then(parse_length).unwrap_or(0.0);
            let segs = ellipse_path(cx, cy, rx, ry);
            (!segs.is_empty()).then_some(segs)
        }
        "rect" => {
            let x = node.attr("x").and_then(parse_length).unwrap_or(0.0);
            let y = node.attr("y").and_then(parse_length).unwrap_or(0.0);
            let w = node.attr("width").and_then(parse_length).unwrap_or(0.0);
            let h = node.attr("height").and_then(parse_length).unwrap_or(0.0);
            let rx_opt = node.attr("rx").and_then(parse_length);
            let ry_opt = node.attr("ry").and_then(parse_length);
            let rx = rx_opt.or(ry_opt).unwrap_or(0.0);
            let ry = ry_opt.or(rx_opt).unwrap_or(0.0);
            let segs = rect_path(x, y, w, h, rx, ry);
            (!segs.is_empty()).then_some(segs)
        }
        "line" => {
            let x1 = node.attr("x1").and_then(parse_length).unwrap_or(0.0);
            let y1 = node.attr("y1").and_then(parse_length).unwrap_or(0.0);
            let x2 = node.attr("x2").and_then(parse_length).unwrap_or(0.0);
            let y2 = node.attr("y2").and_then(parse_length).unwrap_or(0.0);
            Some(vec![PathSeg::MoveTo([x1, y1]), PathSeg::LineTo([x2, y2])])
        }
        "polyline" | "polygon" => {
            let nums = parse_number_list(node.attr("points")?);
            if nums.len() < 4 {
                return None;
            }
            let mut segs = Vec::with_capacity(nums.len() / 2 + 1);
            segs.push(PathSeg::MoveTo([nums[0], nums[1]]));
            for &[x, y] in nums[2..].as_chunks::<2>().0 {
                segs.push(PathSeg::LineTo([x, y]));
            }
            if node.tag.eq_ignore_ascii_case("polygon") {
                segs.push(PathSeg::Close);
            }
            Some(segs)
        }
        _ => None,
    }
}

fn collect_items<'a>(
    node: &'a SvgNode,
    parent_xf: Affine2D,
    parent_style: &StyleState,
    id_map: &HashMap<&'a str, &'a SvgNode>,
    use_depth: usize,
    out: &mut Vec<CollectedItem>,
) {
    let tag_lower = node.tag.to_ascii_lowercase();
    if matches!(
        tag_lower.as_str(),
        "defs"
            | "style"
            | "title"
            | "desc"
            | "metadata"
            | "clippath"
            | "mask"
            | "lineargradient"
            | "radialgradient"
    ) {
        return;
    }

    let (style, local_opacity) = derive_style(parent_style, node);
    if !style.visible || local_opacity <= 0.0 {
        return;
    }
    let local_xf = node
        .attr("transform")
        .map(parse_svg_transform)
        .unwrap_or_else(Affine2D::identity);
    let xf = parent_xf.concat(local_xf);

    if tag_lower == "use" {
        if use_depth < MAX_USE_DEPTH {
            let href = node.attr("href").or_else(|| node.attr("xlink:href"));
            if let Some(target_id) = href.and_then(|h| h.trim().strip_prefix('#'))
                && let Some(&target) = id_map.get(target_id)
            {
                let ux = node.attr("x").and_then(parse_length).unwrap_or(0.0);
                let uy = node.attr("y").and_then(parse_length).unwrap_or(0.0);
                let use_xf = xf.concat(Affine2D::translate(ux, uy));
                if local_opacity < 0.9999 {
                    let mut group_children = Vec::new();
                    collect_items(
                        target,
                        use_xf,
                        &style,
                        id_map,
                        use_depth + 1,
                        &mut group_children,
                    );
                    if !group_children.is_empty() {
                        out.push(CollectedItem::Group {
                            opacity: local_opacity,
                            children: group_children,
                        });
                    }
                } else {
                    collect_items(target, use_xf, &style, id_map, use_depth + 1, out);
                }
            }
        }
        return;
    }

    if let Some(segs) = extract_node_segments(node) {
        out.push(CollectedItem::Shape(CollectedShape {
            segments: segs,
            transform: xf,
            style: style.clone(),
            local_opacity,
        }));
        return;
    }

    if local_opacity < 0.9999 {
        let mut group_children = Vec::new();
        for ch in &node.children {
            collect_items(ch, xf, &style, id_map, use_depth, &mut group_children);
        }
        if !group_children.is_empty() {
            out.push(CollectedItem::Group {
                opacity: local_opacity,
                children: group_children,
            });
        }
    } else {
        for ch in &node.children {
            collect_items(ch, xf, &style, id_map, use_depth, out);
        }
    }
}

fn extend_bounds(items: &[CollectedItem], bounds: &mut [f64; 4]) {
    for item in items {
        match item {
            CollectedItem::Shape(sh) => {
                for seg in &sh.segments {
                    let mut push = |p: [f64; 2]| {
                        let q = sh.transform.apply(p);
                        bounds[0] = bounds[0].min(q[0]);
                        bounds[1] = bounds[1].min(q[1]);
                        bounds[2] = bounds[2].max(q[0]);
                        bounds[3] = bounds[3].max(q[1]);
                    };
                    match *seg {
                        PathSeg::MoveTo(p) | PathSeg::LineTo(p) => push(p),
                        PathSeg::QuadTo(c, p) => {
                            push(c);
                            push(p);
                        }
                        PathSeg::CubicTo(c1, c2, p) => {
                            push(c1);
                            push(c2);
                            push(p);
                        }
                        PathSeg::Close => {}
                    }
                }
            }
            CollectedItem::Group { children, .. } => extend_bounds(children, bounds),
        }
    }
}

/// Resolve the SVG viewport `(x, y, w, h)`. Returns `None` when an explicit zero/negative
/// `viewBox`, `width`, or `height` disables rendering per the SVG specification.
fn resolve_viewbox(root: &SvgNode, items: &[CollectedItem]) -> Option<(f64, f64, f64, f64)> {
    if let Some(vb) = root.attr("viewBox").or_else(|| root.attr("viewbox")) {
        let nums = parse_number_list(vb);
        if nums.len() >= 4 && nums[2].is_finite() && nums[3].is_finite() {
            if nums[2] <= 0.0 || nums[3] <= 0.0 {
                return None;
            }
            return Some((nums[0], nums[1], nums[2], nums[3]));
        }
    }
    let attr_w = root.attr("width").and_then(parse_length);
    let attr_h = root.attr("height").and_then(parse_length);
    if attr_w.is_some_and(|w| w <= 0.0) || attr_h.is_some_and(|h| h <= 0.0) {
        return None;
    }
    if let (Some(w), Some(h)) = (attr_w, attr_h) {
        return Some((0.0, 0.0, w, h));
    }
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    extend_bounds(items, &mut bounds);
    if bounds[0].is_finite() && bounds[2] > bounds[0] && bounds[3] > bounds[1] {
        Some((
            bounds[0],
            bounds[1],
            bounds[2] - bounds[0],
            bounds[3] - bounds[1],
        ))
    } else {
        Some((0.0, 0.0, 24.0, 24.0))
    }
}

fn emit_items(
    items: &[CollectedItem],
    viewbox_to_target: Affine2D,
    stroke_pt_scale: f64,
    coord_space: CoordSpace,
    tint: Option<Color>,
    out: &mut Vec<PaintCmd>,
) {
    for item in items {
        match item {
            CollectedItem::Shape(sh) => {
                let op = sh.local_opacity.clamp(0.0, 1.0);
                if op <= 0.0 {
                    continue;
                }
                let raw_fill = resolve_paint_color(sh.style.fill, sh.style.current_color, tint)
                    .map(|c| FillStyle::solid(c).with_alpha(sh.style.fill_opacity))
                    .filter(|f| f.effective_alpha() > 0.0);

                let local_scale = sh.transform.uniform_scale().max(1e-6);
                let stroke_width_pt = sh.style.stroke_width * local_scale * stroke_pt_scale;
                let dashes_pt: Vec<f64> = sh
                    .style
                    .stroke_dashes
                    .iter()
                    .map(|&d| d * local_scale * stroke_pt_scale)
                    .collect();
                let raw_stroke = resolve_paint_color(sh.style.stroke, sh.style.current_color, tint)
                    .map(|c| {
                        StrokeStyle::solid(c, stroke_width_pt)
                            .with_alpha(sh.style.stroke_opacity)
                            .with_cap(sh.style.stroke_cap)
                            .with_join(sh.style.stroke_join)
                            .with_dashes(dashes_pt)
                    })
                    .filter(StrokeStyle::is_visible);

                if raw_fill.is_none() && raw_stroke.is_none() {
                    continue;
                }
                let full_xf = viewbox_to_target.concat(sh.transform);
                let segs = transform_segments(&sh.segments, full_xf);
                // When a shape has shape-level opacity < 1 and both fill and stroke,
                // composite fill+stroke together in an isolated group before applying opacity
                // so the fill/stroke overlap is not double-darkened.
                if op < 0.9999 && raw_fill.is_some() && raw_stroke.is_some() {
                    let path_cmd = PaintCmd::Path {
                        segments: segs,
                        fill: raw_fill,
                        fill_rule: sh.style.fill_rule,
                        stroke: raw_stroke,
                        space: coord_space,
                    };
                    out.push(PaintCmd::Group {
                        id: None,
                        zorder: None,
                        clip_on: true,
                        opacity: op,
                        rotation_deg: 0.0,
                        pivot: None,
                        commands: vec![path_cmd],
                    });
                } else {
                    let fill = raw_fill
                        .map(|f| {
                            let a = f.alpha * op;
                            f.with_alpha(a)
                        })
                        .filter(|f| f.effective_alpha() > 0.0);
                    let stroke = raw_stroke
                        .map(|s| {
                            let a = s.alpha * op;
                            s.with_alpha(a)
                        })
                        .filter(StrokeStyle::is_visible);
                    if fill.is_none() && stroke.is_none() {
                        continue;
                    }
                    out.push(PaintCmd::Path {
                        segments: segs,
                        fill,
                        fill_rule: sh.style.fill_rule,
                        stroke,
                        space: coord_space,
                    });
                }
            }
            CollectedItem::Group { opacity, children } => {
                let mut child_cmds = Vec::new();
                emit_items(
                    children,
                    viewbox_to_target,
                    stroke_pt_scale,
                    coord_space,
                    tint,
                    &mut child_cmds,
                );
                if child_cmds.is_empty() {
                    continue;
                }
                if *opacity < 0.9999 {
                    out.push(PaintCmd::Group {
                        id: None,
                        zorder: None,
                        clip_on: true,
                        opacity: opacity.clamp(0.0, 1.0),
                        rotation_deg: 0.0,
                        pivot: None,
                        commands: child_cmds,
                    });
                } else {
                    out.extend(child_cmds);
                }
            }
        }
    }
}

/// Compile an SVG XML string into a validated, backend-agnostic vector [`DisplayList`].
pub fn compile_svg_to_display_list(
    svg_xml: &str,
    opts: &SvgOptions,
) -> Result<DisplayList, CoreError> {
    if !opts.alpha.is_finite() || !(0.0..=1.0).contains(&opts.alpha) {
        return Err(CoreError::InvalidSpec(format!(
            "SVG alpha must be finite and in [0, 1], got {}",
            opts.alpha
        )));
    }
    if !opts.rotation_deg.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "SVG rotation_deg must be finite, got {}",
            opts.rotation_deg
        )));
    }

    let parsed = parse_and_sanitize_svg(svg_xml)?;
    let mut id_map = HashMap::new();
    index_ids(&parsed.root, &mut id_map);

    let mut items = Vec::new();
    let base_style = StyleState::default();
    collect_items(
        &parsed.root,
        Affine2D::identity(),
        &base_style,
        &id_map,
        0,
        &mut items,
    );

    let empty_dl = || DisplayList {
        commands: Vec::new(),
        bounds_override: None,
        exclude_from_bounds: opts.exclude_from_bounds,
        clip_on: opts.clip_on,
        tight_bounds: false,
    };

    if opts.alpha <= 0.0 {
        return Ok(empty_dl());
    }
    let Some((vb_x, vb_y, vb_w, vb_h)) = resolve_viewbox(&parsed.root, &items) else {
        return Ok(empty_dl());
    };
    let aspect = (vb_w / vb_h).max(1e-6);

    let mut extent_rot_pivot: Option<GroupPivot> = None;
    let (coord_space, viewbox_to_target, stroke_pt_scale) = match opts.placement {
        SvgPlacement::Anchored {
            x,
            y,
            space,
            size_pt,
            width_pt,
            height_pt,
            anchor,
        } => {
            if !x.is_finite() || !y.is_finite() {
                return Err(CoreError::InvalidSpec(
                    "SVG anchor (x, y) must be finite".to_string(),
                ));
            }
            let (dest_w, dest_h) = match (width_pt, height_pt) {
                (Some(w), Some(h)) => (w, h),
                (Some(w), None) => (w, w / aspect),
                (None, Some(h)) => (h * aspect, h),
                (None, None) => {
                    let s = size_pt.unwrap_or(16.0);
                    if aspect >= 1.0 {
                        (s, s / aspect)
                    } else {
                        (s * aspect, s)
                    }
                }
            };
            if !dest_w.is_finite() || !dest_h.is_finite() || dest_w <= 0.0 || dest_h <= 0.0 {
                return Err(CoreError::InvalidSpec(format!(
                    "SVG size must be finite and positive, got ({dest_w}, {dest_h})"
                )));
            }
            let (ax_f, ay_f) = anchor.fractions();
            let x_left = -ax_f * dest_w;
            let y_bottom = -ay_f * dest_h;
            let cx = x_left + 0.5 * dest_w;
            let cy = y_bottom + 0.5 * dest_h;

            let sx = dest_w / vb_w;
            let sy = -dest_h / vb_h;
            let base = Affine2D {
                a: sx,
                b: 0.0,
                c: 0.0,
                d: sy,
                e: x_left - vb_x * sx,
                f: (y_bottom + dest_h) - vb_y * sy,
            };
            let mapped = if opts.rotation_deg.abs() > 1e-6 {
                Affine2D::translate(cx, cy)
                    .concat(Affine2D::rotate_deg(opts.rotation_deg))
                    .concat(Affine2D::translate(-cx, -cy))
                    .concat(base)
            } else {
                base
            };
            let cs = match space {
                SvgAnchorSpace::Data => CoordSpace::PointsOffsetFromData { x, y },
                SvgAnchorSpace::AxesFraction => CoordSpace::PointsOffsetFromAxesFraction { x, y },
            };
            (cs, mapped, (sx.abs() * sy.abs()).sqrt())
        }
        SvgPlacement::Extent {
            xmin,
            xmax,
            ymin,
            ymax,
            space,
            reference_size_pt,
        } => {
            if ![xmin, xmax, ymin, ymax].iter().all(|v| v.is_finite()) {
                return Err(CoreError::InvalidSpec(
                    "SVG extent coordinates must be finite".to_string(),
                ));
            }
            let dx = xmax - xmin;
            let dy = ymax - ymin;
            if dx.abs() < 1e-12 || dy.abs() < 1e-12 {
                return Err(CoreError::InvalidSpec(
                    "SVG extent must have non-zero width and height".to_string(),
                ));
            }
            // Map viewBox directly onto extent; apply rotation in display points via Group pivot.
            let to_uv = Affine2D {
                a: 1.0 / vb_w,
                b: 0.0,
                c: 0.0,
                d: -1.0 / vb_h,
                e: -vb_x / vb_w,
                f: 1.0 + vb_y / vb_h,
            };
            let uv_to_ext = Affine2D {
                a: dx,
                b: 0.0,
                c: 0.0,
                d: dy,
                e: xmin,
                f: ymin,
            };
            if opts.rotation_deg.abs() > 1e-6 {
                extent_rot_pivot = Some(GroupPivot::RectCenter(
                    DisplayRect::new(xmin, ymin, dx, dy),
                    space,
                ));
            }
            let ref_pt = if reference_size_pt.is_finite() && reference_size_pt > 0.0 {
                reference_size_pt
            } else {
                24.0
            };
            (space, uv_to_ext.concat(to_uv), ref_pt / vb_w.max(vb_h))
        }
    };

    let mut commands = Vec::new();
    emit_items(
        &items,
        viewbox_to_target,
        stroke_pt_scale,
        coord_space,
        opts.color,
        &mut commands,
    );

    if !commands.is_empty() && (opts.alpha < 0.9999 || extent_rot_pivot.is_some()) {
        commands = vec![PaintCmd::Group {
            id: None,
            zorder: None,
            clip_on: true,
            opacity: opts.alpha.clamp(0.0, 1.0),
            rotation_deg: if extent_rot_pivot.is_some() {
                opts.rotation_deg
            } else {
                0.0
            },
            pivot: extent_rot_pivot,
            commands,
        }];
    }

    let dl = DisplayList {
        commands,
        bounds_override: None,
        exclude_from_bounds: opts.exclude_from_bounds,
        clip_on: opts.clip_on,
        tight_bounds: false,
    };
    dl.validate()?;
    Ok(dl)
}
