//! Zero-dependency standalone interactive HTML5 exporter for Plotato.
//!
//! Generates a single self-contained HTML document with:
//! - Scoped unique container IDs (safe for Jupyter `_repr_html_()` and multi-plot pages)
//! - Crisp embedded UltraPlot vector SVG from `plotato-export-svg`
//! - Safely escaped `<script type="application/json">` interaction payload
//! - Inline CSS + vanilla JS controller for:
//!   1. Live hover tooltips & hairline crosshair
//!   2. Cursor-centered scroll-wheel zoom & click-and-drag pan on 2D axes
//!   3. Interactive legend item toggling
//!   4. HiDPI 60 FPS `<canvas>` 3D orbit & zoom with Lambert shading & bounding cube
//!   5. Minimal UltraPlot toolbar (Reset View, Toggle Crosshair, Download SVG)

use crate::WasmError;
use plotato_core::{
    AxesProjection, AxesSpec, Camera3D, FigureSpec, FormatterSpec, GuideSpec, GuideTarget,
    ScaleKind, SeriesSpec, Side, compute_box_stats, compute_hexbin, compute_histogram,
    compute_streamlines, compute_violin_stats, delaunay_triangulate, is_dark_theme,
    scale_normalize,
};
use plotato_export_svg::render_svg_with_layout;
use plotato_geo::{
    GeoProjection, build_globe_mesh, lonlat_to_sphere3d, point_in_land, project_lonlat_shifted,
    world_borders, world_coastlines, world_rivers,
};
use plotato_layout::{AxesLayout, LayoutResult, Rect, resolve_spine_coord, solve_layout};
use plotato_style::{Color, LineStyle, Theme, TickDirection};
use serde::Serialize;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_HOVER_POINTS: usize = 2000;
const MAX_SURFACE_CELLS: usize = 10_000;
const MAX_SCATTER_3D_POINTS: usize = 4000;

static INSTANCE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Serialize)]
struct InteractionPayload {
    container_id: String,
    figure_width_pt: f64,
    figure_height_pt: f64,
    figure_facecolor: String,
    axes: Vec<AxesMeta>,
    legends: Vec<LegendMeta>,
}

#[derive(Debug, Serialize)]
struct RectMeta {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

impl From<Rect> for RectMeta {
    fn from(r: Rect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ScaleMeta {
    Linear,
    Log {
        base: f64,
    },
    Symlog {
        linthresh: f64,
        linscale: f64,
        base: f64,
    },
    Categorical {
        labels: Vec<String>,
    },
    #[serde(rename = "datetime")]
    DateTime,
    Logit,
    Power {
        gamma: f64,
        inverse: bool,
    },
    Inverse,
    SineLat,
    MercatorLat {
        thresh: f64,
    },
    Exp {
        a: f64,
        b: f64,
        c: f64,
        inverse: bool,
    },
    Cutoff {
        ts: Vec<f64>,
        pre: f64,
        segs: Vec<f64>,
        post: f64,
        ys: Vec<f64>,
    },
    Asinh {
        linear_width: f64,
    },
    Logicle {
        t: f64,
        w: f64,
        m: f64,
        a: f64,
    },
}

fn build_cutoff_meta(thresholds: &[f64], scales: &[f64]) -> ScaleMeta {
    let mut ts: Vec<f64> = thresholds
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if ts.is_empty() {
        return ScaleMeta::Cutoff {
            ts: Vec::new(),
            pre: 1.0,
            segs: Vec::new(),
            post: 1.0,
            ys: Vec::new(),
        };
    }
    if !ts.windows(2).all(|w| w[0] <= w[1]) {
        ts.sort_by(|a, b| a.total_cmp(b));
    }
    let m = ts.len();
    let finite_pos = |s: f64| if s.is_finite() && s > 0.0 { s } else { 1.0 };
    let seg_slope = |s: f64| {
        if s.is_infinite() {
            0.0
        } else if s.is_finite() && s > 0.0 {
            s
        } else {
            1.0
        }
    };
    let (pre, segs, post): (f64, Vec<f64>, f64) = if scales.len() == m + 1 {
        (
            finite_pos(scales[0]),
            (0..m.saturating_sub(1))
                .map(|i| seg_slope(scales[i + 1]))
                .collect(),
            finite_pos(scales[m]),
        )
    } else {
        (
            1.0,
            (0..m.saturating_sub(1))
                .map(|i| seg_slope(scales.get(i).copied().unwrap_or(1.0)))
                .collect(),
            finite_pos(scales.get(m.saturating_sub(1)).copied().unwrap_or(1.0)),
        )
    };
    let mut ys = Vec::with_capacity(m);
    ys.push(ts[0]);
    for i in 0..m.saturating_sub(1) {
        let prev = ys[i];
        ys.push(prev + (ts[i + 1] - ts[i]) * segs[i]);
    }
    ScaleMeta::Cutoff {
        ts,
        pre,
        segs,
        post,
        ys,
    }
}

impl From<&ScaleKind> for ScaleMeta {
    fn from(s: &ScaleKind) -> Self {
        match s {
            ScaleKind::Linear => Self::Linear,
            ScaleKind::Log { base } => Self::Log { base: *base },
            ScaleKind::Symlog {
                linthresh,
                linscale,
                base,
            } => Self::Symlog {
                linthresh: *linthresh,
                linscale: *linscale,
                base: *base,
            },
            ScaleKind::Categorical(labels) => Self::Categorical {
                labels: labels.clone(),
            },
            ScaleKind::DateTime => Self::DateTime,
            ScaleKind::Logit => Self::Logit,
            ScaleKind::Power { gamma, inverse } => Self::Power {
                gamma: *gamma,
                inverse: *inverse,
            },
            ScaleKind::Inverse => Self::Inverse,
            ScaleKind::SineLat => Self::SineLat,
            ScaleKind::MercatorLat { thresh } => Self::MercatorLat { thresh: *thresh },
            ScaleKind::Exp { a, b, c, inverse } => Self::Exp {
                a: *a,
                b: *b,
                c: *c,
                inverse: *inverse,
            },
            ScaleKind::Cutoff { thresholds, scales } => build_cutoff_meta(thresholds, scales),
            ScaleKind::Asinh { linear_width } => Self::Asinh {
                linear_width: *linear_width,
            },
            ScaleKind::Logicle { t, w, m, a } => Self::Logicle {
                t: *t,
                w: *w,
                m: *m,
                a: *a,
            },
        }
    }
}

#[derive(Debug, Serialize)]
struct CameraMeta {
    elev_deg: f64,
    azim_deg: f64,
    distance: f64,
    fov_deg: f64,
    orthographic: bool,
}

impl From<&Camera3D> for CameraMeta {
    fn from(c: &Camera3D) -> Self {
        Self {
            elev_deg: c.elev_deg,
            azim_deg: c.azim_deg,
            distance: c.distance,
            fov_deg: c.fov_deg,
            orthographic: c.orthographic,
        }
    }
}

#[derive(Debug, Serialize)]
struct SeriesHoverMeta {
    series_idx: usize,
    label: Option<String>,
    color: String,
    points: Vec<[f64; 2]>,
}

#[derive(Debug, Serialize)]
struct TickEntryMeta {
    norm: f32,
    label: String,
}

#[derive(Debug, Serialize)]
struct Ticks3DMeta {
    x: Vec<TickEntryMeta>,
    y: Vec<TickEntryMeta>,
    z: Vec<TickEntryMeta>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    zlabel: Option<String>,
    facecolor: String,
    edgecolor: String,
    grid_color: String,
    grid_alpha: f32,
}

#[derive(Debug, Serialize)]
struct Quad3DMeta {
    i: [u32; 4],
    c: String,
}

#[derive(Debug, Serialize)]
struct Tri3DMeta {
    i: [u32; 3],
    c: String,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Series3DKind {
    Surface {
        vertices: Vec<[f32; 3]>,
        quads: Vec<Quad3DMeta>,
        wireframe: bool,
    },
    Mesh {
        vertices: Vec<[f32; 3]>,
        tris: Vec<Tri3DMeta>,
    },
    Scatter {
        points: Vec<[f32; 3]>,
        radii: Vec<f32>,
        colors: Vec<String>,
    },
    Line {
        points: Vec<[f32; 3]>,
        segments: Vec<[u32; 2]>,
        color: String,
        linewidth: f64,
    },
}

#[inline]
fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum ProjectionKindMeta {
    Cartesian,
    Polar,
    Geo,
    ThreeD,
    Globe3d,
}

#[derive(Debug, Serialize)]
struct TwinAxisMeta {
    axes_id: usize,
    bounds: [f64; 2],
    scale: ScaleMeta,
    invert: bool,
    label: Option<String>,
    series_2d: Vec<SeriesHoverMeta>,
}

#[derive(Debug, Serialize)]
struct SecondaryAxisMeta {
    side: Side,
    ticks: Vec<(f64, String)>,
    label: Option<String>,
}

#[derive(Debug, Serialize)]
struct Series3DMeta {
    series_idx: usize,
    alpha: f32,
    #[serde(skip_serializing_if = "is_false")]
    basemap: bool,
    #[serde(skip_serializing_if = "is_false")]
    cull_backface: bool,
    #[serde(skip_serializing_if = "is_false")]
    hemisphere_cull: bool,
    #[serde(flatten)]
    data: Series3DKind,
}

#[derive(Debug, Serialize)]
struct TickGeomMeta {
    x_tick_y: f64,
    y_tick_x: f64,
    x_tick_len: f64,
    y_tick_len: f64,
    x_tick_width: f64,
    y_tick_width: f64,
    x_tick_dir: &'static str,
    y_tick_dir: &'static str,
    tick_pad: f64,
    tick_rotation_x: f64,
    tick_rotation_y: f64,
    grid_x: bool,
    grid_y: bool,
    grid_color: String,
    grid_alpha: f32,
    grid_linewidth: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    grid_dasharray: Option<String>,
}

#[derive(Debug, Serialize)]
struct AxesMeta {
    axes_id: usize,
    projection: ProjectionKindMeta,
    plot_box: RectMeta,
    x_bounds: [f64; 2],
    y_bounds: [f64; 2],
    z_bounds: Option<[f64; 2]>,
    xscale: ScaleMeta,
    yscale: ScaleMeta,
    #[serde(skip_serializing_if = "Option::is_none")]
    x_date_fmt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    y_date_fmt: Option<String>,
    x_tz_offset: i32,
    y_tz_offset: i32,
    x_tick_color: String,
    y_tick_color: String,
    x_tick_font_size: f64,
    y_tick_font_size: f64,
    x_tick_font_family: String,
    x_tick_side: &'static str,
    y_tick_side: &'static str,
    show_x_ticklabels: bool,
    show_y_ticklabels: bool,
    #[serde(skip_serializing_if = "is_false")]
    dynamic_ticks: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tick_geom: Option<TickGeomMeta>,
    invert_x: bool,
    invert_y: bool,
    is_3d: bool,
    #[serde(skip_serializing_if = "is_false")]
    is_globe: bool,
    camera: Option<CameraMeta>,
    series_2d: Vec<SeriesHoverMeta>,
    ticks_3d: Option<Ticks3DMeta>,
    series_3d: Vec<Series3DMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    twin_x: Option<TwinAxisMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    twin_y: Option<TwinAxisMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    panels: Vec<AxesMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    insets: Vec<AxesMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    secondary_axes: Vec<SecondaryAxisMeta>,
}

#[derive(Debug, Serialize)]
struct SeriesTargetMeta {
    axes_id: usize,
    series_idx: usize,
}

#[derive(Debug, Serialize)]
struct LegendItemMeta {
    item_idx: usize,
    label: String,
    color: String,
    targets: Vec<SeriesTargetMeta>,
}

#[derive(Debug, Serialize)]
struct LegendMeta {
    legend_idx: usize,
    items: Vec<LegendItemMeta>,
}

/// Render a `FigureSpec` into a self-contained, collision-free embeddable HTML fragment
/// (`<div class="plotato-embed" ...>...</div>`) with no `<!doctype html>`/`<html>`/`<body>`.
pub fn render_embed_html_impl(spec: &FigureSpec) -> Result<String, WasmError> {
    let layout = solve_layout(spec)?;
    render_embed_html_with_layout_impl(spec, &layout)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` into a self-contained, collision-free
/// embeddable HTML fragment.
pub fn render_embed_html_with_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, WasmError> {
    let raw_svg = render_svg_with_layout(spec, layout)?;
    let uid = make_unique_container_id(spec, layout);

    let payload = extract_metadata(spec, layout, &uid)?;
    let annotated_svg = annotate_and_scope_svg(spec, layout, &raw_svg, &uid)?;

    let raw_json = serde_json::to_string(&payload)?;
    let safe_json = escape_json_for_html_script(&raw_json);

    let has_2d = payload.axes.iter().any(|a| !a.is_3d);
    let has_3d = payload.axes.iter().any(|a| a.is_3d);

    Ok(build_embed_fragment(
        &uid,
        spec,
        layout,
        &annotated_svg,
        &safe_json,
        has_2d,
        has_3d,
    ))
}

/// Render a `FigureSpec` into a self-contained zero-dependency interactive HTML5 document.
pub fn render_interactive_html_impl(spec: &FigureSpec) -> Result<String, WasmError> {
    let layout = solve_layout(spec)?;
    render_interactive_html_with_layout_impl(spec, &layout)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` into a standalone interactive HTML5 document.
pub fn render_interactive_html_with_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, WasmError> {
    let fragment = render_embed_html_with_layout_impl(spec, layout)?;
    Ok(wrap_html_document(spec, layout, &fragment))
}

fn make_unique_container_id(spec: &FigureSpec, layout: &LayoutResult) -> String {
    let seq = INSTANCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut hash, &layout.figure_width_pt.to_bits().to_le_bytes());
    mix(&mut hash, &layout.figure_height_pt.to_bits().to_le_bytes());
    mix(&mut hash, &spec.axes.len().to_le_bytes());
    if let Some(title) = &spec.suptitle {
        mix(&mut hash, title.as_bytes());
    }
    for ax in &spec.axes {
        mix(&mut hash, &ax.id.to_le_bytes());
        mix(&mut hash, &ax.series.len().to_le_bytes());
        if let Some(t) = &ax.config.title {
            mix(&mut hash, t.as_bytes());
        }
    }
    format!("mp-fig-{seq:x}-{:08x}", (hash & 0xffff_ffff) as u32)
}

/// Escape `<`, `>`, `&`, and line/paragraph separators so JSON embedded inside
/// `<script type="application/json">` can never break out via `</script>`.
pub(crate) fn escape_json_for_html_script(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 16);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out
}

fn write_escaped_attr(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
}

fn escape_html_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Metadata Extraction
// ---------------------------------------------------------------------------

fn extract_metadata(
    spec: &FigureSpec,
    layout: &LayoutResult,
    uid: &str,
) -> Result<InteractionPayload, WasmError> {
    let mut axes_meta = Vec::with_capacity(layout.axes.len());

    for al in &layout.axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        axes_meta.push(extract_axes_meta(spec, ax, al, &layout.theme)?);
    }

    let legends = extract_legend_bindings(spec, layout);

    Ok(InteractionPayload {
        container_id: uid.to_string(),
        figure_width_pt: layout.figure_width_pt,
        figure_height_pt: layout.figure_height_pt,
        figure_facecolor: layout.theme.figure_facecolor.to_svg_rgb(),
        axes: axes_meta,
        legends,
    })
}

fn is_pie_only_axes(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

fn extract_datetime_fmt(fmt: Option<&FormatterSpec>) -> (Option<String>, i32) {
    match fmt {
        Some(FormatterSpec::DateTime {
            format,
            tz_offset_secs,
        }) => (format.clone(), *tz_offset_secs),
        _ => (None, 0),
    }
}

fn tick_dir_str(dir: TickDirection) -> &'static str {
    match dir {
        TickDirection::In => "in",
        TickDirection::Out => "out",
        TickDirection::InOut => "inout",
    }
}

fn map_x_pt(x: f64, pb: Rect, bounds: (f64, f64), scale: &ScaleKind, invert: bool) -> f64 {
    let mut tx = scale_normalize(x, bounds.0, bounds.1, scale);
    if invert {
        tx = 1.0 - tx;
    }
    pb.x + tx * pb.width
}

fn map_y_pt(y: f64, pb: Rect, bounds: (f64, f64), scale: &ScaleKind, invert: bool) -> f64 {
    let mut ty = scale_normalize(y, bounds.0, bounds.1, scale);
    if invert {
        ty = 1.0 - ty;
    }
    pb.y + (1.0 - ty) * pb.height
}

fn resolve_font_family(theme: &Theme) -> String {
    if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    }
}

fn extract_tick_geom(ax: &AxesSpec, al: &AxesLayout, theme: &Theme) -> TickGeomMeta {
    let pb = al.plot_box;
    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let y_on_right = al.y_tick_loc == Some(Side::Right);
    let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
    let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
    let x_spine_centered = al.x_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = al.y_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match al.x_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = map_y_pt(0.0, pb, al.y_bounds, &ax.config.yscale, ax.config.invert_y);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_y()
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match al.y_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = map_x_pt(0.0, pb, al.x_bounds, &ax.config.xscale, ax.config.invert_x);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_x()
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };
    let left_spine_x = if has_left_offset {
        resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
    } else if y_spine_centered {
        y_spine_x
    } else {
        pb.x
    };
    let right_spine_x = resolve_spine_coord(pb, Side::Right, &al.spine_offsets);
    let bottom_spine_y = if has_bottom_offset {
        resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
    } else if x_spine_centered {
        x_spine_y
    } else {
        pb.bottom()
    };
    let top_spine_y = resolve_spine_coord(pb, Side::Top, &al.spine_offsets);

    let x_tick_y = if al.x_tick_loc.is_none() && x_spine_centered && !has_bottom_offset {
        x_spine_y
    } else if x_on_top {
        top_spine_y
    } else {
        bottom_spine_y
    };
    let y_tick_x = if al.y_tick_loc.is_none() && y_spine_centered && !has_left_offset {
        y_spine_x
    } else if y_on_right {
        right_spine_x
    } else {
        left_spine_x
    };

    let x_tick_col = ax.config.x_color.unwrap_or(theme.tick_color);
    let y_tick_col = ax.config.y_color.unwrap_or(theme.tick_color);
    let x_tick_len = al
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let y_tick_len = al
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let x_tick_width = if x_tick_col.a > 0.0 {
        al.xtick_width_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_width)
            .min(8.0)
    } else {
        0.0
    };
    let y_tick_width = if y_tick_col.a > 0.0 {
        al.ytick_width_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_width)
            .min(8.0)
    } else {
        0.0
    };

    let grid_visible = theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0;
    let grid_x = grid_visible && ax.config.grid_x.unwrap_or(theme.axes_grid);
    let grid_y = grid_visible && ax.config.grid_y.unwrap_or(theme.axes_grid);
    let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
    let dashes = theme.grid_linestyle.dash_array(theme.grid_linewidth);
    let grid_dasharray = if dashes.is_empty() {
        None
    } else {
        let mut s = String::new();
        for (i, d) in dashes.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{d:.2}");
        }
        Some(s)
    };

    TickGeomMeta {
        x_tick_y,
        y_tick_x,
        x_tick_len,
        y_tick_len,
        x_tick_width,
        y_tick_width,
        x_tick_dir: tick_dir_str(al.tick_dir_x.unwrap_or(theme.tick_direction)),
        y_tick_dir: tick_dir_str(al.tick_dir_y.unwrap_or(theme.tick_direction)),
        tick_pad: theme.tick_major_pad,
        tick_rotation_x: al.tick_rotation_x,
        tick_rotation_y: al.tick_rotation_y,
        grid_x,
        grid_y,
        grid_color: theme.grid_color.to_svg_rgb(),
        grid_alpha,
        grid_linewidth: theme.grid_linewidth,
        grid_dasharray,
    }
}

fn extract_axes_meta(
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
) -> Result<AxesMeta, WasmError> {
    let (x_date_fmt, x_tz_offset) = extract_datetime_fmt(ax.config.x_formatter.as_ref());
    let (y_date_fmt, y_tz_offset) = extract_datetime_fmt(ax.config.y_formatter.as_ref());
    let x_tick_color = ax.config.x_color.unwrap_or(theme.tick_color).to_svg_rgb();
    let y_tick_color = ax.config.y_color.unwrap_or(theme.tick_color).to_svg_rgb();
    let x_tick_font_size = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let y_tick_font_size = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let x_tick_font_family = resolve_font_family(theme);
    let x_tick_side = if al.x_tick_loc == Some(Side::Top) {
        "top"
    } else {
        "bottom"
    };
    let y_tick_side = if al.y_tick_loc == Some(Side::Right) {
        "right"
    } else {
        "left"
    };
    let show_x_ticklabels = al.show_x_ticklabels;
    let show_y_ticklabels = al.show_y_ticklabels;
    let twin_x = match (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        (Some(tx), Some(tx_l)) => {
            let mut s2d = Vec::new();
            for (idx, s) in tx.series.iter().enumerate() {
                if let Some(m) = extract_2d_hover_series(spec, idx, s, theme)? {
                    s2d.push(m);
                }
            }
            Some(TwinAxisMeta {
                axes_id: tx.id,
                bounds: [tx_l.bounds.0, tx_l.bounds.1],
                scale: ScaleMeta::from(&tx.config.yscale),
                invert: tx.config.invert_y,
                label: tx.config.ylabel.clone(),
                series_2d: s2d,
            })
        }
        _ => None,
    };

    let twin_y = match (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        (Some(ty), Some(ty_l)) => {
            let mut s2d = Vec::new();
            for (idx, s) in ty.series.iter().enumerate() {
                if let Some(m) = extract_2d_hover_series(spec, idx, s, theme)? {
                    s2d.push(m);
                }
            }
            Some(TwinAxisMeta {
                axes_id: ty.id,
                bounds: [ty_l.bounds.0, ty_l.bounds.1],
                scale: ScaleMeta::from(&ty.config.xscale),
                invert: ty.config.invert_x,
                label: ty.config.xlabel.clone(),
                series_2d: s2d,
            })
        }
        _ => None,
    };

    let mut panels = Vec::with_capacity(al.panels.len());
    for (p_ax, p_al) in ax.panels.iter().zip(al.panels.iter()) {
        panels.push(extract_axes_meta(spec, &p_ax.axes, &p_al.axes, theme)?);
    }

    let mut insets = Vec::with_capacity(al.insets.len());
    for (i_spec, i_al) in ax.insets.iter().zip(al.insets.iter()) {
        insets.push(extract_axes_meta(spec, &i_spec.axes, &i_al.axes, theme)?);
    }

    let secondary_axes: Vec<SecondaryAxisMeta> = al
        .secondary_axes
        .iter()
        .map(|sec| SecondaryAxisMeta {
            side: sec.side,
            ticks: sec.ticks.clone(),
            label: sec.label.as_ref().map(|l| l.text.clone()),
        })
        .collect();

    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    series_2d.push(meta);
                }
            }
            let dynamic_ticks =
                matches!(ax.projection, AxesProjection::Cartesian2D) && !is_pie_only_axes(ax);
            let tick_geom = dynamic_ticks.then(|| extract_tick_geom(ax, al, theme));
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Cartesian,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: None,
                xscale: ScaleMeta::from(&ax.config.xscale),
                yscale: ScaleMeta::from(&ax.config.yscale),
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                x_tick_color,
                y_tick_color,
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks,
                tick_geom,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: false,
                is_globe: false,
                camera: None,
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Polar => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    series_2d.push(meta);
                }
            }
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Polar,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: None,
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::from(&ax.config.yscale),
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                x_tick_color,
                y_tick_color,
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: false,
                is_globe: false,
                camera: None,
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Taylor { quadrant, .. } => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    series_2d.push(meta);
                }
            }
            let diagram_rect = plotato_export_svg::taylor_diagram_rect(al.plot_box, *quadrant);
            let smax = al.y_bounds.1.abs().max(1e-9);
            let x_bounds = if *quadrant == 1 {
                [0.0, smax]
            } else {
                [-smax, smax]
            };
            let y_bounds = if *quadrant >= 3 {
                [-smax, smax]
            } else {
                [0.0, smax]
            };
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Cartesian,
                plot_box: diagram_rect.into(),
                x_bounds,
                y_bounds,
                z_bounds: None,
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::Linear,
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                x_tick_color,
                y_tick_color,
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: false,
                invert_y: false,
                is_3d: false,
                is_globe: false,
                camera: None,
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } => {
            let mut series_2d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(mut meta) = extract_2d_hover_series(spec, series_idx, s, theme)? {
                    meta.points = project_geo_hover_points(&meta.points, *projection, *center_lon);
                    series_2d.push(meta);
                }
            }
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Geo,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: None,
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::Linear,
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                x_tick_color,
                y_tick_color,
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: false,
                is_globe: false,
                camera: None,
                series_2d,
                ticks_3d: None,
                series_3d: Vec::new(),
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::ThreeD(cam) => {
            let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
            let ticks_3d = extract_ticks_3d(ax, al, z_bounds, theme);
            let mut series_3d = Vec::new();
            for (series_idx, s) in ax.series.iter().enumerate() {
                if let Some(meta) = extract_3d_series(spec, series_idx, s, ax, al, z_bounds, theme)?
                {
                    series_3d.push(meta);
                }
            }
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::ThreeD,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: Some([z_bounds.0, z_bounds.1]),
                xscale: ScaleMeta::from(&ax.config.xscale),
                yscale: ScaleMeta::from(&ax.config.yscale),
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                x_tick_color,
                y_tick_color,
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: true,
                is_globe: false,
                camera: Some(CameraMeta::from(cam)),
                series_2d: Vec::new(),
                ticks_3d: Some(ticks_3d),
                series_3d,
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
        } => {
            let z_bounds = al.z_bounds.unwrap_or((-1.0, 1.0));
            let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
            let ticks_3d = Ticks3DMeta {
                x: Vec::new(),
                y: Vec::new(),
                z: Vec::new(),
                xlabel: ax.config.xlabel.clone(),
                ylabel: ax.config.ylabel.clone(),
                zlabel: ax.config.zlabel.clone(),
                facecolor: bg.to_svg_rgb(),
                edgecolor: theme.axes_edgecolor.to_svg_rgb(),
                grid_color: theme.grid_color.to_svg_rgb(),
                grid_alpha: theme.grid_alpha.max(0.08),
            };
            let series_3d = extract_globe_3d_scene(
                spec,
                ax,
                al,
                z_bounds,
                *show_coastlines,
                *show_graticules,
                *show_borders,
                *show_rivers,
                *ocean_color,
                *land_color,
                theme,
            )?;
            Ok(AxesMeta {
                axes_id: al.axes_id,
                projection: ProjectionKindMeta::Globe3d,
                plot_box: al.plot_box.into(),
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                z_bounds: Some([z_bounds.0, z_bounds.1]),
                xscale: ScaleMeta::Linear,
                yscale: ScaleMeta::Linear,
                x_date_fmt,
                y_date_fmt,
                x_tz_offset,
                y_tz_offset,
                x_tick_color,
                y_tick_color,
                x_tick_font_size,
                y_tick_font_size,
                x_tick_font_family,
                x_tick_side,
                y_tick_side,
                show_x_ticklabels,
                show_y_ticklabels,
                dynamic_ticks: false,
                tick_geom: None,
                invert_x: ax.config.invert_x,
                invert_y: ax.config.invert_y,
                is_3d: true,
                is_globe: true,
                camera: Some(CameraMeta::from(camera)),
                series_2d: Vec::new(),
                ticks_3d: Some(ticks_3d),
                series_3d,
                twin_x,
                twin_y,
                panels,
                insets,
                secondary_axes,
            })
        }
    }
}

fn project_geo_hover_points(
    points: &[[f64; 2]],
    proj: GeoProjection,
    center_lon: f64,
) -> Vec<[f64; 2]> {
    points
        .iter()
        .filter_map(|&[lon, lat]| project_lonlat_shifted(lon, lat, proj, center_lon))
        .collect()
}

fn sample_xy_pairs(x: &[f64], y: &[f64], max_pts: usize) -> Vec<[f64; 2]> {
    let n = x.len().min(y.len());
    if n == 0 || max_pts == 0 {
        return Vec::new();
    }
    let mut finite = Vec::with_capacity(n.min(max_pts));
    if n <= max_pts {
        for i in 0..n {
            if x[i].is_finite() && y[i].is_finite() {
                finite.push([x[i], y[i]]);
            }
        }
        return finite;
    }
    for idx in sampled_indices(n, max_pts) {
        if x[idx].is_finite() && y[idx].is_finite() {
            finite.push([x[idx], y[idx]]);
        }
    }
    finite
}

fn extract_2d_hover_series(
    spec: &FigureSpec,
    series_idx: usize,
    series: &SeriesSpec,
    theme: &Theme,
) -> Result<Option<SeriesHoverMeta>, WasmError> {
    let meta = match series {
        SeriesSpec::Line {
            x, y, label, color, ..
        } => Some(SeriesHoverMeta {
            series_idx,
            label: label.clone(),
            color: color.to_svg_rgb(),
            points: sample_xy_pairs(x, y, MAX_HOVER_POINTS),
        }),
        SeriesSpec::Scatter {
            x, y, label, color, ..
        } => Some(SeriesHoverMeta {
            series_idx,
            label: label.clone(),
            color: color.to_svg_rgb(),
            points: sample_xy_pairs(x, y, MAX_HOVER_POINTS),
        }),
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            horizontal,
            color,
            label,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let mut pts = Vec::with_capacity(n.min(MAX_HOVER_POINTS));
            let step = (n / MAX_HOVER_POINTS).max(1);
            for i in (0..n).step_by(step) {
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + heights[i];
                let p = positions[i];
                if p.is_finite() && top.is_finite() {
                    pts.push(if *horizontal { [top, p] } else { [p, top] });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
            })
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            label,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            let mut pts = Vec::with_capacity(hist.counts.len());
            for (i, &v) in hist.counts.iter().enumerate() {
                let c = 0.5 * (hist.edges[i] + hist.edges[i + 1]);
                if c.is_finite() && v.is_finite() {
                    pts.push(if *horizontal { [v, c] } else { [c, v] });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
            })
        }
        SeriesSpec::BoxPlot {
            groups,
            positions,
            horizontal,
            color,
            label,
            ..
        } => {
            let mut pts = Vec::with_capacity(groups.len());
            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let stats = compute_box_stats(&g.values);
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                if pos.is_finite() && stats.median.is_finite() {
                    pts.push(if *horizontal {
                        [stats.median, pos]
                    } else {
                        [pos, stats.median]
                    });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
            })
        }
        SeriesSpec::ViolinPlot {
            groups,
            positions,
            horizontal,
            color,
            label,
            ..
        } => {
            let mut pts = Vec::with_capacity(groups.len());
            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let stats = compute_violin_stats(&g.values, 64);
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                if pos.is_finite() && stats.box_stats.median.is_finite() {
                    pts.push(if *horizontal {
                        [stats.box_stats.median, pos]
                    } else {
                        [pos, stats.box_stats.median]
                    });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
            })
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            label,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let mut ym = Vec::with_capacity(n);
            for i in 0..n {
                ym.push(0.5 * (y1[i] + y2[i]));
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: sample_xy_pairs(x, &ym, MAX_HOVER_POINTS),
            })
        }
        SeriesSpec::ErrorBar {
            x, y, color, label, ..
        }
        | SeriesSpec::Quiver {
            x, y, color, label, ..
        }
        | SeriesSpec::Barbs {
            x, y, color, label, ..
        } => Some(SeriesHoverMeta {
            series_idx,
            label: label.clone(),
            color: color.to_svg_rgb(),
            points: sample_xy_pairs(x, y, MAX_HOVER_POINTS),
        }),
        SeriesSpec::TriColor {
            x,
            y,
            colormap,
            label,
            ..
        }
        | SeriesSpec::TriContour {
            x,
            y,
            colormap,
            label,
            ..
        } => {
            let col = spec.resolve_colormap(colormap)?.sample(0.6);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: col.to_svg_rgb(),
                points: sample_xy_pairs(x, y, MAX_HOVER_POINTS),
            })
        }
        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            label,
            ..
        } => {
            let cells = compute_hexbin(x, y, *gridsize);
            let ids = sampled_indices(cells.len(), MAX_HOVER_POINTS);
            let pts = ids
                .into_iter()
                .filter_map(|i| {
                    let c = &cells[i];
                    (c.cx.is_finite() && c.cy.is_finite()).then_some([c.cx, c.cy])
                })
                .collect();
            let col = spec.resolve_colormap(colormap)?.sample(0.6);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: col.to_svg_rgb(),
                points: pts,
            })
        }
        SeriesSpec::Stem {
            x,
            y,
            line_color,
            marker_color,
            label,
            ..
        } => {
            let col = if marker_color.a > 0.0 {
                *marker_color
            } else {
                *line_color
            };
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: col.to_svg_rgb(),
                points: sample_xy_pairs(x, y, MAX_HOVER_POINTS),
            })
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            label,
            ..
        } => {
            let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
            let total_pts: usize = streamlines.iter().map(|s| s.points.len()).sum();
            let mut all_pts = Vec::with_capacity(total_pts.min(MAX_HOVER_POINTS));
            if total_pts <= MAX_HOVER_POINTS {
                for sl in &streamlines {
                    for &[px, py] in &sl.points {
                        if px.is_finite() && py.is_finite() {
                            all_pts.push([px, py]);
                        }
                    }
                }
            } else {
                let mut flat = Vec::with_capacity(total_pts);
                for sl in &streamlines {
                    flat.extend_from_slice(&sl.points);
                }
                for idx in sampled_indices(flat.len(), MAX_HOVER_POINTS) {
                    let [px, py] = flat[idx];
                    if px.is_finite() && py.is_finite() {
                        all_pts.push([px, py]);
                    }
                }
            }
            let resolved_color = if let Some(c) = color {
                *c
            } else if let Some(name) = colormap.as_deref() {
                spec.resolve_colormap(name)?.sample(0.5)
            } else {
                theme.cycle.color_at(0)
            };
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: resolved_color.to_svg_rgb(),
                points: all_pts,
            })
        }
        SeriesSpec::Pie { .. }
        | SeriesSpec::Image { .. }
        | SeriesSpec::QuadMesh { .. }
        | SeriesSpec::Contour { .. }
        | SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => None,
    };
    Ok(meta)
}

fn norm_coord(v: f64, bounds: (f64, f64), scale: &ScaleKind, invert: bool) -> Option<f32> {
    let mut t = scale_normalize(v, bounds.0, bounds.1, scale);
    if !t.is_finite() {
        return None;
    }
    if invert {
        t = 1.0 - t;
    }
    Some((t - 0.5) as f32)
}

fn extract_ticks_3d(
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    theme: &Theme,
) -> Ticks3DMeta {
    let x = al
        .x_ticks
        .major
        .iter()
        .filter_map(|t| {
            let nx = norm_coord(t.value, al.x_bounds, &ax.config.xscale, ax.config.invert_x)?;
            if (-0.501..=0.501).contains(&nx) {
                Some(TickEntryMeta {
                    norm: nx,
                    label: t.label.clone(),
                })
            } else {
                None
            }
        })
        .collect();
    let y = al
        .y_ticks
        .major
        .iter()
        .filter_map(|t| {
            let ny = norm_coord(t.value, al.y_bounds, &ax.config.yscale, ax.config.invert_y)?;
            if (-0.501..=0.501).contains(&ny) {
                Some(TickEntryMeta {
                    norm: ny,
                    label: t.label.clone(),
                })
            } else {
                None
            }
        })
        .collect();
    let z = al
        .z_ticks
        .as_ref()
        .map(|zt| {
            zt.major
                .iter()
                .filter_map(|t| {
                    let nz = norm_coord(t.value, z_bounds, &ax.config.zscale, false)?;
                    if (-0.501..=0.501).contains(&nz) {
                        Some(TickEntryMeta {
                            norm: nz,
                            label: t.label.clone(),
                        })
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    Ticks3DMeta {
        x,
        y,
        z,
        xlabel: ax.config.xlabel.clone(),
        ylabel: ax.config.ylabel.clone(),
        zlabel: ax.config.zlabel.clone(),
        facecolor: bg.to_svg_rgb(),
        edgecolor: theme.axes_edgecolor.to_svg_rgb(),
        grid_color: theme.grid_color.to_svg_rgb(),
        grid_alpha: theme.grid_alpha.max(0.08),
    }
}

fn resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    (
        vmin.filter(|v| v.is_finite()).unwrap_or(lo),
        vmax.filter(|v| v.is_finite()).unwrap_or(hi),
    )
}

fn normalize_scalar(v: f64, vmin: f64, vmax: f64) -> f64 {
    let span = vmax - vmin;
    if !v.is_finite() || !span.is_finite() || span.abs() < 1e-30 {
        0.5
    } else {
        ((v - vmin) / span).clamp(0.0, 1.0)
    }
}

fn sampled_indices(len: usize, max_count: usize) -> Vec<usize> {
    if len <= max_count {
        return (0..len).collect();
    }
    let mut out = Vec::with_capacity(max_count);
    let step = (len - 1) as f64 / (max_count - 1).max(1) as f64;
    let mut prev = usize::MAX;
    for k in 0..max_count {
        let idx = ((k as f64) * step).round() as usize;
        let idx = idx.min(len - 1);
        if idx != prev {
            out.push(idx);
            prev = idx;
        }
    }
    if out.last().copied() != Some(len - 1) {
        out.push(len - 1);
    }
    out
}

fn extract_3d_series(
    spec: &FigureSpec,
    series_idx: usize,
    series: &SeriesSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    theme: &Theme,
) -> Result<Option<Series3DMeta>, WasmError> {
    let to_norm = |x: f64, y: f64, z: f64| -> Option<[f32; 3]> {
        Some([
            norm_coord(x, al.x_bounds, &ax.config.xscale, ax.config.invert_x)?,
            norm_coord(y, al.y_bounds, &ax.config.yscale, ax.config.invert_y)?,
            norm_coord(z, z_bounds, &ax.config.zscale, false)?,
        ])
    };

    match series {
        SeriesSpec::Surface3D {
            x,
            y,
            z,
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            wireframe,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || nrows.checked_mul(*ncols) != Some(z.len()) {
                return Ok(None);
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == z.len() && y.len() == z.len();
            if !is_1d && !is_2d {
                return Ok(None);
            }
            let cmap = spec.resolve_colormap(colormap)?;
            let (lo, hi) = resolve_vmin_vmax(z, *vmin, *vmax);

            let total_cells = (nrows - 1) * (ncols - 1);
            let max_dim = if total_cells > MAX_SURFACE_CELLS {
                ((MAX_SURFACE_CELLS as f64).sqrt().floor() as usize).max(2)
            } else {
                usize::MAX
            };
            let row_ids = sampled_indices(*nrows, max_dim);
            let col_ids = sampled_indices(*ncols, max_dim);
            let sr = row_ids.len();
            let sc = col_ids.len();

            let mut vertices = Vec::with_capacity(sr * sc);
            let mut v_idx_grid = vec![u32::MAX; sr * sc];
            let mut raw_z_grid = vec![f64::NAN; sr * sc];

            for (ri, &r) in row_ids.iter().enumerate() {
                for (ci, &c) in col_ids.iter().enumerate() {
                    let src_idx = r * ncols + c;
                    let (vx, vy, vz) = if is_1d {
                        (x[c], y[r], z[src_idx])
                    } else {
                        (x[src_idx], y[src_idx], z[src_idx])
                    };
                    if let Some(p) = to_norm(vx, vy, vz) {
                        let vi = vertices.len() as u32;
                        vertices.push(p);
                        v_idx_grid[ri * sc + ci] = vi;
                        raw_z_grid[ri * sc + ci] = vz;
                    }
                }
            }

            let mut quads = Vec::with_capacity((sr - 1) * (sc - 1));
            for ri in 0..(sr - 1) {
                for ci in 0..(sc - 1) {
                    let i0 = v_idx_grid[ri * sc + ci];
                    let i1 = v_idx_grid[ri * sc + (ci + 1)];
                    let i2 = v_idx_grid[(ri + 1) * sc + (ci + 1)];
                    let i3 = v_idx_grid[(ri + 1) * sc + ci];
                    if i0 == u32::MAX || i1 == u32::MAX || i2 == u32::MAX || i3 == u32::MAX {
                        continue;
                    }
                    let mean_z = 0.25
                        * (raw_z_grid[ri * sc + ci]
                            + raw_z_grid[ri * sc + (ci + 1)]
                            + raw_z_grid[(ri + 1) * sc + (ci + 1)]
                            + raw_z_grid[(ri + 1) * sc + ci]);
                    let col = cmap.sample(normalize_scalar(mean_z, lo, hi));
                    quads.push(Quad3DMeta {
                        i: [i0, i1, i2, i3],
                        c: col.to_svg_rgb(),
                    });
                }
            }

            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Surface {
                    vertices,
                    quads,
                    wireframe: *wireframe,
                },
            }))
        }
        SeriesSpec::Mesh3D {
            vertices: src_verts,
            indices,
            vertex_colors,
            face_color,
            alpha,
            ..
        } => {
            let mut vertices = Vec::with_capacity(src_verts.len());
            let mut idx_map = vec![u32::MAX; src_verts.len()];
            for (k, v) in src_verts.iter().enumerate() {
                if let Some(p) = to_norm(v[0], v[1], v[2]) {
                    idx_map[k] = vertices.len() as u32;
                    vertices.push(p);
                }
            }
            let mut tris = Vec::with_capacity(indices.len());
            for &[a, b, c] in indices {
                let Some(&ia) = idx_map.get(a as usize) else {
                    continue;
                };
                let Some(&ib) = idx_map.get(b as usize) else {
                    continue;
                };
                let Some(&ic) = idx_map.get(c as usize) else {
                    continue;
                };
                if ia == u32::MAX || ib == u32::MAX || ic == u32::MAX {
                    continue;
                }
                let base_col = if let Some(vc) = vertex_colors
                    && let (Some(c0), Some(c1), Some(c2)) =
                        (vc.get(a as usize), vc.get(b as usize), vc.get(c as usize))
                {
                    Color::rgba(
                        (c0.r + c1.r + c2.r) / 3.0,
                        (c0.g + c1.g + c2.g) / 3.0,
                        (c0.b + c1.b + c2.b) / 3.0,
                        (c0.a + c1.a + c2.a) / 3.0,
                    )
                } else {
                    *face_color
                };
                tris.push(Tri3DMeta {
                    i: [ia, ib, ic],
                    c: base_col.to_svg_rgb(),
                });
            }
            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Mesh { vertices, tris },
            }))
        }
        SeriesSpec::Scatter3D {
            x,
            y,
            z,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n == 0 {
                return Ok(None);
            }
            let cmap_ctx = if let Some(cv) = c_values {
                let cmap =
                    spec.resolve_colormap(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                Some((cv, cmap, lo, hi))
            } else {
                None
            };
            let default_area = theme.marker_size * theme.marker_size;
            let ids = sampled_indices(n, MAX_SCATTER_3D_POINTS);
            let mut points = Vec::with_capacity(ids.len());
            let mut radii = Vec::with_capacity(ids.len());
            let mut colors = Vec::with_capacity(ids.len());

            for i in ids {
                let Some(p) = to_norm(x[i], y[i], z[i]) else {
                    continue;
                };
                let area = if sizes.is_empty() {
                    default_area
                } else if sizes.len() == 1 {
                    sizes[0]
                } else {
                    sizes.get(i).copied().unwrap_or(default_area)
                };
                if !area.is_finite() || area <= 0.0 {
                    continue;
                }
                let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                    let v = cv.get(i).copied().unwrap_or(f64::NAN);
                    if !v.is_finite() {
                        continue;
                    }
                    cmap.sample(normalize_scalar(v, lo, hi))
                } else {
                    *color
                };
                points.push(p);
                radii.push((0.5 * area.sqrt()) as f32);
                colors.push(pt_col.to_svg_rgb());
            }
            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Scatter {
                    points,
                    radii,
                    colors,
                },
            }))
        }
        SeriesSpec::Line3D {
            x,
            y,
            z,
            color,
            linewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(z.len());
            if n < 2 || *linewidth <= 0.0 {
                return Ok(None);
            }
            let mut points = Vec::with_capacity(n);
            let mut segments = Vec::new();
            let mut prev_idx: Option<u32> = None;
            for i in 0..n {
                if let Some(p) = to_norm(x[i], y[i], z[i]) {
                    let cur_idx = points.len() as u32;
                    points.push(p);
                    if let Some(p_idx) = prev_idx {
                        segments.push([p_idx, cur_idx]);
                    }
                    prev_idx = Some(cur_idx);
                } else {
                    prev_idx = None;
                }
            }
            Ok(Some(Series3DMeta {
                series_idx,
                alpha: *alpha,
                basemap: false,
                cull_backface: false,
                hemisphere_cull: false,
                data: Series3DKind::Line {
                    points,
                    segments,
                    color: color.to_svg_rgb(),
                    linewidth: *linewidth,
                },
            }))
        }
        _ => Ok(None),
    }
}

fn build_globe_polyline_layer(
    polylines: &[&[(f64, f64)]],
    radius: f64,
    color: String,
    linewidth: f64,
    alpha: f32,
) -> Series3DMeta {
    let mut pts = Vec::new();
    let mut segs = Vec::new();
    for poly in polylines {
        for edge in poly.windows(2) {
            let (lon1, lat1) = edge[0];
            let (lon2, lat2) = edge[1];
            if (lon2 - lon1).abs() > 180.0 && lat1.abs() < 89.0 && lat2.abs() < 89.0 {
                continue;
            }
            let max_delta = (lon2 - lon1).abs().max((lat2 - lat1).abs());
            let steps = (max_delta / 6.0).ceil().max(1.0) as usize;
            let mut prev: Option<u32> = None;
            for s in 0..=steps {
                let t = (s as f64) / (steps as f64);
                let lon = lon1 + t * (lon2 - lon1);
                let lat = lat1 + t * (lat2 - lat1);
                let p = lonlat_to_sphere3d(lon, lat, radius);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
    }
    Series3DMeta {
        series_idx: 0,
        alpha,
        basemap: true,
        cull_backface: false,
        hemisphere_cull: true,
        data: Series3DKind::Line {
            points: pts,
            segments: segs,
            color,
            linewidth,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_globe_3d_scene(
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    z_bounds: (f64, f64),
    show_coastlines: bool,
    show_graticules: bool,
    show_borders: bool,
    show_rivers: bool,
    ocean_color: Color,
    land_color: Color,
    theme: &Theme,
) -> Result<Vec<Series3DMeta>, WasmError> {
    let mut out = Vec::new();

    // 1. Lightweight 3D Earth UV-sphere mesh (radius 0.45 inside [-0.5, 0.5]^3)
    let mesh = build_globe_mesh(20, 40, 0.45);
    let vertices: Vec<[f32; 3]> = mesh
        .vertices
        .iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
        .collect();
    let ocean_rgb = ocean_color.to_svg_rgb();
    let land_rgb = land_color.to_svg_rgb();
    let mut tris = Vec::with_capacity(mesh.indices.len());
    for &[ia, ib, ic] in &mesh.indices {
        let va = mesh.vertices[ia as usize];
        let vb = mesh.vertices[ib as usize];
        let vc = mesh.vertices[ic as usize];
        let cx = (va[0] + vb[0] + vc[0]) / 3.0;
        let cy = (va[1] + vb[1] + vc[1]) / 3.0;
        let cz = (va[2] + vb[2] + vc[2]) / 3.0;
        let r = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-12);
        let lat_deg = (cz / r).clamp(-1.0, 1.0).asin().to_degrees();
        let lon_deg = cy.atan2(cx).to_degrees();
        let col = if point_in_land(lon_deg, lat_deg) {
            land_rgb.clone()
        } else {
            ocean_rgb.clone()
        };
        tris.push(Tri3DMeta {
            i: [ia, ib, ic],
            c: col,
        });
    }
    out.push(Series3DMeta {
        series_idx: 0,
        alpha: ocean_color.a.max(land_color.a),
        basemap: true,
        cull_backface: true,
        hemisphere_cull: false,
        data: Series3DKind::Mesh { vertices, tris },
    });

    // 2. Optional 3D spherical graticules (every 30 deg)
    if show_graticules {
        let mut pts = Vec::new();
        let mut segs = Vec::new();
        let r_grat = 0.4515;
        for lat in [-60, -30, 0, 30, 60] {
            let mut prev: Option<u32> = None;
            for lon in (-180..=180).step_by(6) {
                let p = lonlat_to_sphere3d(f64::from(lon), f64::from(lat), r_grat);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
        for lon in (-180..180).step_by(30) {
            let mut prev: Option<u32> = None;
            for lat in (-90..=90).step_by(6) {
                let p = lonlat_to_sphere3d(f64::from(lon), f64::from(lat), r_grat);
                let idx = pts.len() as u32;
                pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                if let Some(p_idx) = prev {
                    segs.push([p_idx, idx]);
                }
                prev = Some(idx);
            }
        }
        out.push(Series3DMeta {
            series_idx: 0,
            alpha: 0.32,
            basemap: true,
            cull_backface: false,
            hemisphere_cull: true,
            data: Series3DKind::Line {
                points: pts,
                segments: segs,
                color: theme.grid_color.to_svg_rgb(),
                linewidth: 0.65,
            },
        });
    }

    // 3. Optional 3D coastline, border, and river line segments (subdivided <= 6 deg)
    if show_coastlines {
        out.push(build_globe_polyline_layer(
            world_coastlines(),
            0.453,
            theme.axes_edgecolor.to_svg_rgb(),
            0.9,
            0.92,
        ));
    }
    if show_borders {
        out.push(build_globe_polyline_layer(
            world_borders(),
            0.4525,
            theme.axes_edgecolor.to_svg_rgb(),
            0.55,
            0.55,
        ));
    }
    if show_rivers {
        out.push(build_globe_polyline_layer(
            world_rivers(),
            0.4525,
            Color::from_rgba8(65, 130, 195, 255).to_svg_rgb(),
            0.65,
            0.85,
        ));
    }

    // 4. User series on Globe3D (3D Cartesian or lon/lat spherical overlays)
    for (series_idx, s) in ax.series.iter().enumerate() {
        match s {
            SeriesSpec::Surface3D { .. }
            | SeriesSpec::Scatter3D { .. }
            | SeriesSpec::Line3D { .. }
            | SeriesSpec::Mesh3D { .. } => {
                if let Some(meta) = extract_3d_series(spec, series_idx, s, ax, al, z_bounds, theme)?
                {
                    out.push(meta);
                }
            }
            SeriesSpec::Line {
                x,
                y,
                color,
                linewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                if n < 2 || *linewidth <= 0.0 {
                    continue;
                }
                let mut pts = Vec::with_capacity(n);
                let mut segs = Vec::new();
                let mut prev: Option<u32> = None;
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        let p = lonlat_to_sphere3d(x[i], y[i], 0.454);
                        let idx = pts.len() as u32;
                        pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                        if let Some(p_idx) = prev {
                            segs.push([p_idx, idx]);
                        }
                        prev = Some(idx);
                    } else {
                        prev = None;
                    }
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: color.to_svg_rgb(),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                if n == 0 {
                    continue;
                }
                let cmap_ctx = if let Some(cv) = c_values {
                    let cmap = spec
                        .resolve_colormap(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                let ids = sampled_indices(n, MAX_SCATTER_3D_POINTS);
                let mut pts = Vec::with_capacity(ids.len());
                let mut radii = Vec::with_capacity(ids.len());
                let mut colors = Vec::with_capacity(ids.len());
                for i in ids {
                    if !x[i].is_finite() || !y[i].is_finite() {
                        continue;
                    }
                    let area = if sizes.is_empty() {
                        default_area
                    } else if sizes.len() == 1 {
                        sizes[0]
                    } else {
                        sizes.get(i).copied().unwrap_or(default_area)
                    };
                    if !area.is_finite() || area <= 0.0 {
                        continue;
                    }
                    let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                        let v = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !v.is_finite() {
                            continue;
                        }
                        cmap.sample(normalize_scalar(v, lo, hi))
                    } else {
                        *color
                    };
                    let p = lonlat_to_sphere3d(x[i], y[i], 0.455);
                    pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    radii.push((0.5 * area.sqrt()) as f32);
                    colors.push(pt_col.to_svg_rgb());
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Scatter {
                        points: pts,
                        radii,
                        colors,
                    },
                });
            }
            SeriesSpec::StreamPlot {
                x,
                y,
                u,
                v,
                nrows,
                ncols,
                density,
                color,
                colormap,
                linewidth,
                alpha,
                ..
            } => {
                let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
                if streamlines.is_empty() {
                    continue;
                }
                let resolved_color = if let Some(c) = color {
                    *c
                } else if let Some(name) = colormap.as_deref() {
                    spec.resolve_colormap(name)?.sample(0.5)
                } else {
                    theme.cycle.color_at(0)
                };
                let mut pts = Vec::new();
                let mut segs = Vec::new();
                for sl in &streamlines {
                    let mut prev: Option<u32> = None;
                    for &[lon, lat] in &sl.points {
                        if lon.is_finite() && lat.is_finite() {
                            let p = lonlat_to_sphere3d(lon, lat, 0.454);
                            let idx = pts.len() as u32;
                            pts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                            if let Some(p_idx) = prev {
                                segs.push([p_idx, idx]);
                            }
                            prev = Some(idx);
                        } else {
                            prev = None;
                        }
                    }
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: resolved_color.to_svg_rgb(),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::Barbs {
                x,
                y,
                u,
                v,
                color,
                linewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(u.len()).min(v.len());
                if n == 0 || *linewidth <= 0.0 {
                    continue;
                }
                let mut pts = Vec::with_capacity(n * 2);
                let mut segs = Vec::with_capacity(n);
                for i in 0..n {
                    let (lon, lat, uu, vv) = (x[i], y[i], u[i], v[i]);
                    if !lon.is_finite() || !lat.is_finite() || !uu.is_finite() || !vv.is_finite() {
                        continue;
                    }
                    let p0 = lonlat_to_sphere3d(lon, lat, 0.455);
                    let mag = uu.hypot(vv);
                    let lon_r = lon.to_radians();
                    let lat_r = lat.to_radians();
                    let east = [-lon_r.sin(), lon_r.cos(), 0.0];
                    let north = [
                        -lat_r.sin() * lon_r.cos(),
                        -lat_r.sin() * lon_r.sin(),
                        lat_r.cos(),
                    ];
                    let p1 = if mag > 1e-9 {
                        let eu = uu / mag;
                        let nv = vv / mag;
                        let scale = 0.035;
                        [
                            p0[0] + scale * (eu * east[0] + nv * north[0]),
                            p0[1] + scale * (eu * east[1] + nv * north[1]),
                            p0[2] + scale * (eu * east[2] + nv * north[2]),
                        ]
                    } else {
                        p0
                    };
                    let idx0 = pts.len() as u32;
                    pts.push([p0[0] as f32, p0[1] as f32, p0[2] as f32]);
                    pts.push([p1[0] as f32, p1[1] as f32, p1[2] as f32]);
                    segs.push([idx0, idx0 + 1]);
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: true,
                    data: Series3DKind::Line {
                        points: pts,
                        segments: segs,
                        color: color.to_svg_rgb(),
                        linewidth: *linewidth,
                    },
                });
            }
            SeriesSpec::TriColor {
                x,
                y,
                z,
                triangles,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(z.len());
                if n < 3 {
                    continue;
                }
                let cmap = spec.resolve_colormap(colormap)?;
                let (lo, hi) = resolve_vmin_vmax(&z[..n], *vmin, *vmax);
                let tris_idx = match triangles {
                    Some(t) => t.clone(),
                    None => delaunay_triangulate(&x[..n], &y[..n]),
                };
                let mut vertices = Vec::with_capacity(n);
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        let p = lonlat_to_sphere3d(x[i], y[i], 0.454);
                        vertices.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    } else {
                        vertices.push([0.0, 0.0, 0.0]);
                    }
                }
                let mut tris = Vec::with_capacity(tris_idx.len());
                for &[a, b, c] in &tris_idx {
                    let (ia, ib, ic) = (a as usize, b as usize, c as usize);
                    if ia >= n || ib >= n || ic >= n {
                        continue;
                    }
                    let mean_z = (z[ia] + z[ib] + z[ic]) / 3.0;
                    let col = cmap.sample(normalize_scalar(mean_z, lo, hi));
                    tris.push(Tri3DMeta {
                        i: [a, b, c],
                        c: col.to_svg_rgb(),
                    });
                }
                out.push(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: true,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh { vertices, tris },
                });
            }
            _ => {}
        }
    }

    Ok(out)
}

fn extract_legend_bindings(spec: &FigureSpec, layout: &LayoutResult) -> Vec<LegendMeta> {
    let non_empty_legend_guides: Vec<&GuideSpec> = spec
        .guides
        .iter()
        .filter(|g| match g {
            GuideSpec::Legend { entries, title, .. } => !entries.is_empty() || title.is_some(),
            GuideSpec::Colorbar { .. } => false,
        })
        .collect();

    layout
        .legends
        .iter()
        .enumerate()
        .map(|(legend_idx, leg)| {
            let target = non_empty_legend_guides
                .get(legend_idx)
                .and_then(|g| match g {
                    GuideSpec::Legend { target, .. } => Some(target),
                    GuideSpec::Colorbar { .. } => None,
                });

            let items = leg
                .items
                .iter()
                .enumerate()
                .map(|(item_idx, item)| {
                    let targets =
                        find_matching_series(spec, target, &item.entry.label, item.entry.color);
                    LegendItemMeta {
                        item_idx,
                        label: item.entry.label.clone(),
                        color: item.entry.color.to_svg_rgb(),
                        targets,
                    }
                })
                .collect();

            LegendMeta { legend_idx, items }
        })
        .collect()
}

fn collect_search_axes<'a>(ax: &'a AxesSpec, out: &mut Vec<&'a AxesSpec>) {
    out.push(ax);
    if let Some(tx) = ax.twin_x.as_deref() {
        out.push(tx);
    }
    if let Some(ty) = ax.twin_y.as_deref() {
        out.push(ty);
    }
    for p in &ax.panels {
        collect_search_axes(&p.axes, out);
    }
    for ins in &ax.insets {
        collect_search_axes(&ins.axes, out);
    }
}

fn find_matching_series(
    spec: &FigureSpec,
    target: Option<&GuideTarget>,
    label: &str,
    color: Color,
) -> Vec<SeriesTargetMeta> {
    let mut candidate_axes: Vec<&AxesSpec> = Vec::new();
    match target {
        Some(GuideTarget::Axes(id)) => {
            if let Some(ax) = spec.axes_ref(*id) {
                candidate_axes.push(ax);
            }
        }
        Some(GuideTarget::GridSpan {
            row_start,
            row_end,
            col_start,
            col_end,
        }) => {
            for ax in &spec.axes {
                if ax.cell.row >= *row_start
                    && ax.cell.row <= *row_end
                    && ax.cell.col >= *col_start
                    && ax.cell.col <= *col_end
                {
                    candidate_axes.push(ax);
                }
            }
        }
        Some(GuideTarget::Figure) | None => {
            candidate_axes.extend(spec.axes.iter());
        }
    }

    let target_rgb = color.to_svg_rgb();
    let mut exact = Vec::new();
    let mut label_only = Vec::new();

    for ax in candidate_axes {
        let mut search_axes: Vec<&AxesSpec> = Vec::new();
        collect_search_axes(ax, &mut search_axes);
        for sax in search_axes {
            for (series_idx, s) in sax.series.iter().enumerate() {
                if s.label() == Some(label) {
                    let st = SeriesTargetMeta {
                        axes_id: sax.id,
                        series_idx,
                    };
                    if let Some(entry) = s.legend_entry()
                        && entry.color.to_svg_rgb() == target_rgb
                    {
                        exact.push(st);
                    } else {
                        label_only.push(SeriesTargetMeta {
                            axes_id: sax.id,
                            series_idx,
                        });
                    }
                }
            }
        }
    }

    if !exact.is_empty() { exact } else { label_only }
}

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
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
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
                theme: spec.theme.clone(),
                size_in: spec.size_in,
                dpi: spec.dpi,
                grid: spec.grid.clone(),
                axes: vec![single_ax],
                guides: Vec::new(),
                suptitle: None,
                abc: None,
                annotations: Vec::new(),
                custom_colormaps: spec.custom_colormaps.clone(),
                theme_override: spec.theme_override.clone(),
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
            let _ = write!(
                out,
                "<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"{orig_idx}\"",
                ax.id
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
                let _ = write!(
                    out,
                    "<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"{t_idx}\"",
                    tx.id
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
                let _ = write!(
                    out,
                    "<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"{t_idx}\"",
                    ty.id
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

fn find_clip_open_in(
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
    let major_len_x = al
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_len_y = al
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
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

    let minor_len_x = if raw_major_w_x <= 0.0 {
        0.0
    } else if al.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if raw_major_w_y <= 0.0 {
        0.0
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
                    let mut open = String::with_capacity(96);
                    let _ = write!(
                        open,
                        "<g data-mp-zoom-layer=\"{}\">\n<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"0\"",
                        ax.id, ax.id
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

            let mut end_candidates: Vec<usize> = Vec::new();
            for ann in &ax.annotations {
                let (px, py) = if ann.in_axes_fraction {
                    (pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height)
                } else {
                    continue;
                };
                let pat = format!("<text x=\"{px:.2}\" y=\"{py:.2}\"");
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
                    let pat = format!("<text x=\"{:.2}\" y=\"{:.2}\"", pt.x, pt.y);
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
                    let pat = format!("<text x=\"{:.2}\" y=\"{:.2}\"", lt.x, lt.y);
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                } else if let Some(item0) = leg0.items.first() {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        item0.label_x, item0.label_y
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
                    let pat = format!("<text x=\"{:.2}\" y=\"{:.2}\"", pt.x, pt.y);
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
fn write_scoped_svg_fragment(out: &mut String, s: &str, uid: &str) {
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

fn annotate_and_scope_svg(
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

    // Advance past figure background rect
    let mut cursor = raw_svg
        .find("<g font-family=")
        .and_then(|p| raw_svg[p..].find("/>\n").map(|e| p + e + 3))
        .unwrap_or(0);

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
            let t_pat = format!("<text x=\"{:.2}\" y=\"{:.2}\"", title.x, title.y);
            if let Some(rel) = raw_svg[cursor..].find(&t_pat)
                && let Some(end) = raw_svg[cursor + rel..].find("</text>\n")
            {
                cursor += rel + end + "</text>\n".len();
            }
        }
        for (item_idx, item) in leg.items.iter().enumerate() {
            let item_start = cursor;
            let lbl_pat = format!("<text x=\"{:.2}\" y=\"{:.2}\"", item.label_x, item.label_y);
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

// ---------------------------------------------------------------------------
// Portable Embed Fragment & Standalone Zero-Dependency HTML5 Builder
// ---------------------------------------------------------------------------

fn wrap_html_document(spec: &FigureSpec, layout: &LayoutResult, fragment: &str) -> String {
    let title = spec
        .suptitle
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Plotato Interactive Figure");
    let escaped_title = escape_html_text(title);
    let bg_hex = layout.theme.figure_facecolor.to_svg_rgb();

    let mut out = String::with_capacity(fragment.len() + 256);
    let _ = writeln!(
        out,
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{escaped_title}</title>\n</head>\n<body style=\"margin:0;padding:12px;background:{bg_hex};\">"
    );
    out.push_str(fragment);
    if !fragment.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("</body>\n</html>\n");
    out
}

fn build_embed_fragment(
    uid: &str,
    spec: &FigureSpec,
    layout: &LayoutResult,
    annotated_svg: &str,
    safe_json: &str,
    has_2d: bool,
    has_3d: bool,
) -> String {
    let embed_id = format!("plotato-embed-{uid}");
    let fig_w = layout.figure_width_pt;
    let fig_h = layout.figure_height_pt;
    let max_w_px = (fig_w * 96.0 / 72.0).max(320.0);
    let bg_hex = layout.theme.figure_facecolor.to_svg_rgb();
    let edge_hex = layout.theme.axes_edgecolor.to_svg_rgb();
    let dark = is_dark_theme(&spec.effective_theme());
    let theme_mode = if dark { "dark" } else { "light" };
    let ui_bg = if dark { "#1b1f27" } else { "#f7f8fa" };
    let ui_text = if dark { "#e6edf3" } else { "#1f2328" };
    let ui_border = if dark { "#343b46" } else { "#d0d7de" };
    let ui_btn_bg = if dark { "#242a35" } else { "#ffffff" };
    let ui_btn_hover = if dark { "#2e3644" } else { "#eef2f6" };
    let ui_accent = if dark { "#58a6ff" } else { "#2b5b84" };
    let ui_accent_text = if dark { "#0d1117" } else { "#ffffff" };
    let tooltip_bg = if dark {
        "rgba(22, 27, 34, 0.95)"
    } else {
        "rgba(255, 255, 255, 0.96)"
    };
    let tooltip_shadow = if dark {
        "0 4px 12px rgba(0, 0, 0, 0.45)"
    } else {
        "0 2px 8px rgba(0, 0, 0, 0.14)"
    };
    let zoom_fill = if dark {
        "rgba(88, 166, 255, 0.18)"
    } else {
        "rgba(43, 91, 132, 0.14)"
    };

    let mut out = String::with_capacity(annotated_svg.len() + safe_json.len() + 28_672);

    // Self-contained embeddable fragment root (safe for Jupyter, Marimo, Quarto, Astro, dashboards)
    let _ = writeln!(
        out,
        "<div class=\"plotato-embed\" id=\"{embed_id}\" data-plotato-uid=\"{uid}\" data-plotato-theme=\"{theme_mode}\" data-mp-root=\"1\" tabindex=\"0\" style=\"max-width:{max_w_px:.1}px;\">"
    );

    // Strictly scoped CSS — every rule is anchored to #{embed_id} so host pages are never affected
    let _ = write!(
        out,
        r#"<style>
#{embed_id} {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, "DejaVu Sans", sans-serif;
  color: {ui_text};
  position: relative;
  margin: 0 auto;
  box-sizing: border-box;
  user-select: none;
  -webkit-user-select: none;
  outline: none;
}}
#{embed_id} * {{ box-sizing: border-box; }}
#{embed_id} .mp-toolbar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 4px 8px;
  margin-bottom: 4px;
  background: {ui_bg};
  border: 1px solid {ui_border};
  border-radius: 5px;
  font-size: 11px;
  line-height: 1.3;
  @media (pointer: coarse), (max-width: 640px) {{
    flex-direction: column;
    align-items: stretch;
    gap: 6px;
    padding: 6px 8px;
  }}
}}
#{embed_id} .mp-status {{
  color: {ui_text};
  opacity: 0.82;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  @media (pointer: coarse), (max-width: 640px) {{
    font-size: 12px;
  }}
}}
#{embed_id} .mp-actions {{
  display: flex;
  align-items: center;
  gap: 4px;
  flex-shrink: 0;
  flex-wrap: wrap;
  @media (pointer: coarse), (max-width: 640px) {{
    gap: 6px;
    justify-content: flex-start;
  }}
}}
#{embed_id} .mp-btn {{
  appearance: none;
  border: 1px solid {ui_border};
  background: {ui_btn_bg};
  color: {ui_text};
  border-radius: 4px;
  padding: 2px 7px;
  font-size: 11px;
  font-weight: 500;
  line-height: 1.4;
  cursor: pointer;
  -webkit-tap-highlight-color: transparent;
  transition: border-color 0.12s, background-color 0.12s, color 0.12s, transform 0.08s;
  @media (pointer: coarse), (max-width: 640px) {{
    min-height: 36px;
    min-width: 36px;
    padding: 6px 10px;
    font-size: 13px;
  }}
}}
#{embed_id} .mp-btn:hover {{
  background: {ui_btn_hover};
  border-color: {ui_accent};
}}
#{embed_id} .mp-btn:active {{
  transform: scale(0.96);
}}
#{embed_id} .mp-btn[aria-pressed="true"] {{
  background: {ui_accent};
  color: {ui_accent_text};
  border-color: {ui_accent};
}}
#{embed_id} .mp-btn-icon {{
  min-width: 24px;
  padding: 2px 6px;
  font-weight: 600;
  text-align: center;
  @media (pointer: coarse), (max-width: 640px) {{
    min-width: 38px;
    font-size: 16px;
    font-weight: 600;
  }}
}}
#{embed_id} .mp-stage {{
  position: relative;
  width: 100%;
  aspect-ratio: {fig_w:.4} / {fig_h:.4};
  background: {bg_hex};
  overflow: hidden;
  border-radius: 3px;
  touch-action: none;
}}
#{embed_id} svg[data-mp-svg="1"] {{
  touch-action: none;
}}
#{embed_id} svg .mp-leg-item {{
  cursor: pointer;
  transition: opacity 0.15s ease;
}}
#{embed_id} svg .mp-leg-item[data-mp-hidden="true"] {{
  opacity: 0.35;
}}
#{embed_id} .mp-crosshair-v, #{embed_id} .mp-crosshair-h {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 5;
}}
#{embed_id} .mp-crosshair-v {{
  top: 0; bottom: 0; width: 0;
  border-left: 1px dashed {edge_hex};
  opacity: 0.42;
}}
#{embed_id} .mp-crosshair-h {{
  left: 0; right: 0; height: 0;
  border-top: 1px dashed {edge_hex};
  opacity: 0.42;
}}
#{embed_id} .mp-snap-dot {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 7;
  width: 9px;
  height: 9px;
  margin-left: -4.5px;
  margin-top: -4.5px;
  border-radius: 50%;
  border: 2px solid {ui_accent};
  background: {bg_hex};
  box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.18);
}}
#{embed_id} .mp-zoom-box {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 8;
  background: {zoom_fill};
  border: 1px dashed {ui_accent};
}}
#{embed_id} .mp-tooltip {{
  position: absolute;
  pointer-events: none;
  display: none;
  z-index: 10;
  background: {tooltip_bg};
  color: {ui_text};
  border: 1px solid {ui_border};
  border-radius: 4px;
  padding: 5px 8px;
  font-size: 11px;
  line-height: 1.38;
  font-variant-numeric: tabular-nums;
  box-shadow: {tooltip_shadow};
  white-space: nowrap;
  @media (pointer: coarse), (max-width: 640px) {{
    font-size: 12px;
    padding: 6px 10px;
  }}
}}
#{embed_id} .mp-swatch-dot {{
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-right: 5px;
  vertical-align: middle;
}}
#{embed_id} .mp-3d-canvas {{
  position: absolute;
  z-index: 4;
  cursor: grab;
  touch-action: none;
}}
#{embed_id} .mp-3d-canvas:active {{
  cursor: grabbing;
}}
#{embed_id} [data-mp-zoom-layer] path,
#{embed_id} [data-mp-zoom-layer] line {{
  vector-effect: non-scaling-stroke;
}}
#{embed_id} .mp-dyn-ticks,
#{embed_id} .mp-dyn-grid {{
  pointer-events: none;
}}
</style>
"#
    );

    // Toolbar
    let hint = match (has_2d, has_3d) {
        (true, true) => "Scroll/Shift+drag: zoom · Drag: pan (2D) / orbit (3D) · R: reset",
        (false, true) => "Drag: orbit 3D · Scroll: zoom · R / Double-click: reset",
        _ => "Drag: pan · Scroll/Shift+drag: zoom · Click legend: toggle · R: reset",
    };
    let zoom_step_btns = if has_2d || has_3d {
        "<button type=\"button\" class=\"mp-btn mp-btn-icon\" data-mp-action=\"zoom-in\" aria-label=\"Zoom in\" title=\"Zoom in (+)\">+</button>\
         <button type=\"button\" class=\"mp-btn mp-btn-icon\" data-mp-action=\"zoom-out\" aria-label=\"Zoom out\" title=\"Zoom out (−)\">−</button>"
    } else {
        ""
    };
    let zoom_btn = if has_2d {
        "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"box-zoom\" aria-pressed=\"false\" title=\"Box zoom (or Shift+drag)\">Box Zoom</button>"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "<div class=\"mp-toolbar\">\
         <span class=\"mp-status\" data-mp-status=\"1\">{hint}</span>\
         <div class=\"mp-actions\">\
           {zoom_step_btns}\
           {zoom_btn}\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"crosshair\" aria-pressed=\"true\" title=\"Toggle hover crosshair\">Crosshair</button>\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"reset\" title=\"Reset view (R)\">Reset</button>\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"download-svg\" title=\"Download vector SVG\">SVG</button>\
           <button type=\"button\" class=\"mp-btn\" data-mp-action=\"download-png\" title=\"Download PNG image\">PNG</button>\
         </div>\
         </div>"
    );

    // Interactive Stage
    let _ = writeln!(out, "<div class=\"mp-stage\" data-mp-stage=\"1\">");
    out.push_str(annotated_svg);
    out.push_str("<div class=\"mp-crosshair-v\" data-mp-xhair-v=\"1\"></div>");
    out.push_str("<div class=\"mp-crosshair-h\" data-mp-xhair-h=\"1\"></div>");
    out.push_str("<div class=\"mp-snap-dot\" data-mp-snap-dot=\"1\"></div>");
    out.push_str("<div class=\"mp-zoom-box\" data-mp-zoom-box=\"1\"></div>");
    out.push_str("<div class=\"mp-tooltip\" data-mp-tooltip=\"1\"></div>");
    out.push_str("</div>\n");

    // Safely escaped interaction metadata JSON
    let _ = writeln!(
        out,
        "<script type=\"application/json\" id=\"{embed_id}-data\">{safe_json}</script>"
    );

    // Self-contained zero-dependency vanilla JS controller
    out.push_str("<script>\n(function() {\n");
    let _ = writeln!(out, "  const rootId = \"{embed_id}\";");
    out.push_str(INTERACTIVE_JS);
    out.push_str("\n})();\n</script>\n");

    out.push_str("</div>\n");
    out
}

const INTERACTIVE_JS: &str = r###"  const root = document.getElementById(rootId);
  const dataEl = document.getElementById(rootId + "-data");
  if (!root || !dataEl) return;
  let meta;
  try { meta = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }

  const stage = root.querySelector('[data-mp-stage="1"]');
  const svg = stage ? stage.querySelector('svg[data-mp-svg="1"]') : null;
  const statusEl = root.querySelector('[data-mp-status="1"]');
  const tooltip = root.querySelector('[data-mp-tooltip="1"]');
  const xhairV = root.querySelector('[data-mp-xhair-v="1"]');
  const xhairH = root.querySelector('[data-mp-xhair-h="1"]');
  const snapDot = root.querySelector('[data-mp-snap-dot="1"]');
  const zoomBox = root.querySelector('[data-mp-zoom-box="1"]');
  if (!stage || !svg) return;

  const figW = meta.figure_width_pt || 1;
  const figH = meta.figure_height_pt || 1;
  const isCoarsePointer = typeof window !== "undefined" && window.matchMedia && window.matchMedia("(pointer: coarse)").matches;

  let crosshairEnabled = true;
  let boxZoomMode = false;
  let pointerInside = false;
  let lastActive2dId = null;
  const hiddenSeries = new Set(); // "axId:seriesIdx"

  // Collect all 2D/3D axes (main axes + attached panels + nested insets)
  const all2dAxes = [];
  const all3dAxes = [];
  function collectAxes(ax) {
    if (ax.is_3d) all3dAxes.push(ax); else all2dAxes.push(ax);
    for (const p of (ax.panels || [])) collectAxes(p);
    for (const ins of (ax.insets || [])) collectAxes(ins);
  }
  for (const ax of (meta.axes || [])) collectAxes(ax);

  let defaultHint = statusEl ? statusEl.textContent : "";
  if (isCoarsePointer) {
    const has2d = all2dAxes.length > 0;
    const has3d = all3dAxes.length > 0;
    if (has2d && has3d) {
      defaultHint = "Pinch: zoom · Drag: pan/orbit · Tap: inspect · Double-tap: reset";
    } else if (has3d) {
      defaultHint = "Drag: orbit 3D · Pinch: zoom · Double-tap: reset";
    } else if (has2d) {
      defaultHint = "Pinch: zoom · Drag: pan · Tap: inspect · Double-tap: reset";
    }
    if (statusEl && defaultHint) statusEl.textContent = defaultHint;
  }

  // Per-2D-axes zoom/pan state: svg' = t + z * svg0
  const view2d = new Map();
  const axes2dById = new Map();
  for (const ax of all2dAxes) {
    view2d.set(ax.axes_id, { zx: 1, zy: 1, tx: 0, ty: 0 });
    axes2dById.set(ax.axes_id, ax);
  }

  function clientToSvg(clientX, clientY) {
    const ctm = svg.getScreenCTM && svg.getScreenCTM();
    if (ctm) {
      const pt = svg.createSVGPoint();
      pt.x = clientX;
      pt.y = clientY;
      const p = pt.matrixTransform(ctm.inverse());
      return { x: p.x, y: p.y };
    }
    const r = svg.getBoundingClientRect();
    return {
      x: ((clientX - r.left) / Math.max(1, r.width)) * figW,
      y: ((clientY - r.top) / Math.max(1, r.height)) * figH
    };
  }

  function expParams(s) {
    const a = (Number.isFinite(s.a) && s.a > 0 && Math.abs(s.a - 1) > 1e-12) ? s.a : Math.E;
    const b = (Number.isFinite(s.b) && Math.abs(s.b) > 1e-12) ? s.b : 1;
    const c = (Number.isFinite(s.c) && Math.abs(s.c) > 1e-12) ? s.c : 1;
    return [a, b, c];
  }
  function expFwdDirect(v, a, b, c) {
    if (!Number.isFinite(v)) return NaN;
    const xc = v === 0 ? 0 : Math.sign(v) * Math.pow(Math.abs(v), c);
    return Math.pow(a, b * xc);
  }
  function expInvDirect(t, a, b, c) {
    if (!Number.isFinite(t) || t <= 0) return NaN;
    const u = (Math.log(t) / Math.log(a)) / b;
    return u === 0 ? 0 : Math.sign(u) * Math.pow(Math.abs(u), 1 / c);
  }
  function logicleCoeffs(s) {
    const t = (Number.isFinite(s.t) && s.t > 0) ? s.t : 262144;
    const m = (Number.isFinite(s.m) && s.m > 0) ? s.m : 4.5;
    const w = (Number.isFinite(s.w) && s.w >= 0) ? s.w : 0.5;
    const a = Number.isFinite(s.a) ? s.a : 0;
    const mPlusA = m + a;
    if (mPlusA <= 0 || a < -w || w >= m || (2 * w) >= mPlusA) return null;
    const wNorm = w / mPlusA;
    const x1 = (w + a) / mPlusA;
    const b = mPlusA * Math.LN10;
    let d = b;
    if (wNorm > 0) {
      let lo = 0, hi = b;
      d = 0.5 * b;
      const lnB = Math.log(b);
      for (let i = 0; i < 80; i++) {
        const f = 2 * (Math.log(d) - lnB) + wNorm * (b + d);
        if (Math.abs(f) <= 1e-15) break;
        if (f < 0) lo = d; else hi = d;
        const cand = d - f / (2 / d + wNorm);
        d = (cand > lo && cand < hi && Number.isFinite(cand)) ? cand : 0.5 * (lo + hi);
        if ((hi - lo) <= 1e-15 * b) break;
      }
    }
    const ratio = Math.exp(wNorm * (b + d));
    const uTop = 1 - x1;
    const denom = Math.expm1(b * uTop) - ratio * Math.expm1(-d * uTop);
    if (!Number.isFinite(denom) || denom <= 0) return null;
    const a0 = t / denom;
    const c0 = a0 * ratio;
    if (!Number.isFinite(a0) || !Number.isFinite(c0) || a0 <= 0 || c0 <= 0) return null;
    return { x1, b, d, a0, c0, w, m, a, t };
  }
  function logicleEvalU(c, u) {
    const bu = c.b * u;
    const negDu = -c.d * u;
    if (bu > 709) return [Infinity, Infinity];
    if (negDu > 709) return [-Infinity, Infinity];
    const val = c.a0 * Math.expm1(bu) - c.c0 * Math.expm1(negDu);
    const deriv = c.a0 * c.b * Math.exp(bu) + c.c0 * c.d * Math.exp(negDu);
    return [val, deriv];
  }
  function logicleFwd(x, s) {
    if (!Number.isFinite(x)) return NaN;
    const c = logicleCoeffs(s);
    if (!c) return x;
    if (x === 0) return c.x1;
    const slope0 = c.a0 * c.b + c.c0 * c.d;
    let lo, hi, u;
    if (x > 0) {
      const ratio = x / c.a0;
      const uAsym = Number.isFinite(ratio) ? Math.log1p(ratio) / c.b : (Math.log(x) - Math.log(c.a0)) / c.b;
      if (c.b * uAsym > 690) return c.x1 + (Math.log(x) - Math.log(c.a0)) / c.b;
      let upper = Math.max(1e-15, Math.min(x / slope0, uAsym));
      while (logicleEvalU(c, upper)[0] < x && upper < 700 / c.b) upper *= 2;
      lo = 0; hi = upper; u = Math.min(upper, uAsym);
    } else {
      const nx = -x;
      const ratio = nx / c.c0;
      const uAsym = Number.isFinite(ratio) ? -Math.log1p(ratio) / c.d : -(Math.log(nx) - Math.log(c.c0)) / c.d;
      if (-c.d * uAsym > 690) return c.x1 - (Math.log(nx) - Math.log(c.c0)) / c.d;
      let lower = Math.min(-1e-15, Math.max(-nx / slope0, uAsym));
      while (logicleEvalU(c, lower)[0] > x && -lower < 700 / c.d) lower *= 2;
      lo = lower; hi = 0; u = Math.max(lower, uAsym);
    }
    const tolX = 1e-13 * (1 + Math.abs(x));
    for (let i = 0; i < 80; i++) {
      const [val, deriv] = logicleEvalU(c, u);
      const err = val - x;
      if (Math.abs(err) <= tolX) break;
      if (err < 0) lo = u; else hi = u;
      let next = 0.5 * (lo + hi);
      if (Number.isFinite(deriv) && deriv > 0) {
        const cand = u - err / deriv;
        if (cand > lo && cand < hi && Number.isFinite(cand)) next = cand;
      }
      if (Math.abs(next - u) <= 1e-14 * (1 + Math.abs(u))) { u = next; break; }
      u = next;
    }
    return c.x1 + u;
  }
  function logicleInv(y, s) {
    if (!Number.isFinite(y)) return NaN;
    const c = logicleCoeffs(s);
    if (!c) return y;
    return logicleEvalU(c, y - c.x1)[0];
  }

  function scaleFwd(v, s) {
    if (!s || s.kind === "linear" || s.kind === "categorical" || s.kind === "datetime") return v;
    if (s.kind === "log") return v > 0 ? Math.log(v) / Math.log(s.base || 10) : NaN;
    if (s.kind === "symlog") {
      if (!Number.isFinite(v)) return NaN;
      const lt = Math.max(1e-12, Math.abs(s.linthresh || 1));
      const ls = (Number.isFinite(s.linscale) && s.linscale > 0) ? s.linscale : 1;
      const base = (Number.isFinite(s.base) && s.base > 1 + 1e-9) ? s.base : 10;
      return Math.abs(v) <= lt ? (v / lt) * ls : Math.sign(v) * (ls + Math.log(Math.abs(v) / lt) / Math.log(base));
    }
    if (s.kind === "logit") {
      if (!Number.isFinite(v)) return NaN;
      const p = Math.min(1 - 1e-7, Math.max(1e-7, v));
      return Math.log(p / (1 - p));
    }
    if (s.kind === "power") {
      if (!Number.isFinite(v)) return NaN;
      if (v === 0) return 0;
      const g = (Number.isFinite(s.gamma) && s.gamma > 0) ? s.gamma : 1;
      const eff = s.inverse ? (1 / g) : g;
      return Math.sign(v) * Math.pow(Math.abs(v), eff);
    }
    if (s.kind === "inverse") {
      return (Number.isFinite(v) && v > 0) ? -1 / v : NaN;
    }
    if (s.kind === "sine_lat") {
      if (!Number.isFinite(v)) return NaN;
      const cl = Math.min(90, Math.max(-90, v));
      return Math.sin(cl * Math.PI / 180);
    }
    if (s.kind === "mercator_lat") {
      if (!Number.isFinite(v)) return NaN;
      const bound = Number.isFinite(s.thresh) ? Math.min(89.999, Math.max(1, Math.abs(s.thresh))) : 85;
      const cl = Math.min(bound, Math.max(-bound, v)) * Math.PI / 180;
      return Math.log(Math.tan(Math.PI / 4 + 0.5 * cl));
    }
    if (s.kind === "exp") {
      const [a, b, c] = expParams(s);
      return s.inverse ? expInvDirect(v, a, b, c) : expFwdDirect(v, a, b, c);
    }
    if (s.kind === "cutoff") {
      if (!Number.isFinite(v)) return NaN;
      const ts = s.ts;
      if (!ts || !ts.length) return v;
      const m = ts.length;
      if (v <= ts[0]) return s.ys[0] + (v - ts[0]) * s.pre;
      if (v >= ts[m - 1]) return s.ys[m - 1] + (v - ts[m - 1]) * s.post;
      let idx = 0;
      while (idx + 1 < m - 1 && ts[idx + 1] <= v) idx++;
      return s.ys[idx] + (v - ts[idx]) * s.segs[idx];
    }
    if (s.kind === "asinh") {
      if (!Number.isFinite(v)) return NaN;
      const w = (Number.isFinite(s.linear_width) && s.linear_width > 0) ? s.linear_width : 1;
      return Math.asinh(v / w);
    }
    if (s.kind === "logicle") {
      return logicleFwd(v, s);
    }
    return v;
  }

  function scaleInv(t, s) {
    if (!s || s.kind === "linear" || s.kind === "categorical" || s.kind === "datetime") return t;
    if (s.kind === "log") return Math.pow(s.base || 10, t);
    if (s.kind === "symlog") {
      if (!Number.isFinite(t)) return NaN;
      const lt = Math.max(1e-12, Math.abs(s.linthresh || 1));
      const ls = (Number.isFinite(s.linscale) && s.linscale > 0) ? s.linscale : 1;
      const base = (Number.isFinite(s.base) && s.base > 1 + 1e-9) ? s.base : 10;
      return Math.abs(t) <= ls ? (t / ls) * lt : Math.sign(t) * lt * Math.pow(base, Math.abs(t) - ls);
    }
    if (s.kind === "logit") {
      if (!Number.isFinite(t)) return NaN;
      return 1 / (1 + Math.exp(-t));
    }
    if (s.kind === "power") {
      if (!Number.isFinite(t)) return NaN;
      if (t === 0) return 0;
      const g = (Number.isFinite(s.gamma) && s.gamma > 0) ? s.gamma : 1;
      const eff = s.inverse ? (1 / g) : g;
      return Math.sign(t) * Math.pow(Math.abs(t), 1 / eff);
    }
    if (s.kind === "inverse") {
      return (Number.isFinite(t) && t < 0) ? -1 / t : NaN;
    }
    if (s.kind === "sine_lat") {
      if (!Number.isFinite(t)) return NaN;
      return Math.asin(Math.min(1, Math.max(-1, t))) * 180 / Math.PI;
    }
    if (s.kind === "mercator_lat") {
      if (!Number.isFinite(t)) return NaN;
      return (2 * Math.atan(Math.exp(t)) - Math.PI / 2) * 180 / Math.PI;
    }
    if (s.kind === "exp") {
      const [a, b, c] = expParams(s);
      return s.inverse ? expFwdDirect(t, a, b, c) : expInvDirect(t, a, b, c);
    }
    if (s.kind === "cutoff") {
      if (!Number.isFinite(t)) return NaN;
      const ts = s.ts;
      if (!ts || !ts.length) return t;
      const m = ts.length;
      if (t <= s.ys[0]) return ts[0] + (t - s.ys[0]) / s.pre;
      if (t >= s.ys[m - 1]) return ts[m - 1] + (t - s.ys[m - 1]) / s.post;
      for (let i = 0; i < m - 1; i++) {
        if (s.ys[i + 1] > s.ys[i] && t >= s.ys[i] && t <= s.ys[i + 1]) {
          return ts[i] + (t - s.ys[i]) / s.segs[i];
        }
      }
      return ts[m - 1];
    }
    if (s.kind === "asinh") {
      if (!Number.isFinite(t)) return NaN;
      const w = (Number.isFinite(s.linear_width) && s.linear_width > 0) ? s.linear_width : 1;
      return w * Math.sinh(t);
    }
    if (s.kind === "logicle") {
      return logicleInv(t, s);
    }
    return t;
  }

  function dataToSvg0(ax, dx, dy) {
    const pb = ax.plot_box;
    if (ax.projection === "polar") {
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const minDim = Math.min(pb.width, pb.height);
      const labelMargin = Math.max(12, Math.min(20, minDim * 0.14));
      const maxR = Math.max(8, 0.5 * minDim - labelMargin);
      const r0 = ax.y_bounds[0];
      const r1 = ax.y_bounds[1];
      const span = Math.abs(r1 - r0) < 1e-30 ? 1 : (r1 - r0);
      const frac = (dy - r0) / span;
      return { x: cx + frac * maxR * Math.cos(dx), y: cy - frac * maxR * Math.sin(dx) };
    }
    const fx0 = scaleFwd(ax.x_bounds[0], ax.xscale);
    const fx1 = scaleFwd(ax.x_bounds[1], ax.xscale);
    const fx = scaleFwd(dx, ax.xscale);
    let tx = Math.abs(fx1 - fx0) < 1e-30 ? 0.5 : (fx - fx0) / (fx1 - fx0);
    if (ax.invert_x) tx = 1 - tx;

    const fy0 = scaleFwd(ax.y_bounds[0], ax.yscale);
    const fy1 = scaleFwd(ax.y_bounds[1], ax.yscale);
    const fy = scaleFwd(dy, ax.yscale);
    let ty = Math.abs(fy1 - fy0) < 1e-30 ? 0.5 : (fy - fy0) / (fy1 - fy0);
    if (ax.invert_y) ty = 1 - ty;

    return { x: pb.x + tx * pb.width, y: pb.y + (1 - ty) * pb.height };
  }

  function svg0ToData(ax, sx0, sy0) {
    const pb = ax.plot_box;
    if (ax.projection === "polar") {
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const minDim = Math.min(pb.width, pb.height);
      const labelMargin = Math.max(12, Math.min(20, minDim * 0.14));
      const maxR = Math.max(8, 0.5 * minDim - labelMargin);
      const dx = sx0 - cx;
      const dy = cy - sy0;
      let theta = Math.atan2(dy, dx);
      if (theta < 0) theta += 2 * Math.PI;
      const r = ax.y_bounds[0] + (Math.hypot(dx, dy) / maxR) * (ax.y_bounds[1] - ax.y_bounds[0]);
      return { x: theta, y: r };
    }
    let tx = (sx0 - pb.x) / Math.max(1e-9, pb.width);
    if (ax.invert_x) tx = 1 - tx;
    const fx0 = scaleFwd(ax.x_bounds[0], ax.xscale);
    const fx1 = scaleFwd(ax.x_bounds[1], ax.xscale);
    const dx = scaleInv(fx0 + tx * (fx1 - fx0), ax.xscale);

    let ty = 1 - (sy0 - pb.y) / Math.max(1e-9, pb.height);
    if (ax.invert_y) ty = 1 - ty;
    const fy0 = scaleFwd(ax.y_bounds[0], ax.yscale);
    const fy1 = scaleFwd(ax.y_bounds[1], ax.yscale);
    const dy = scaleInv(fy0 + ty * (fy1 - fy0), ax.yscale);
    return { x: dx, y: dy };
  }

  function twinValueAt(ax, twin, sx0, sy0, isTwinX) {
    const pb = ax.plot_box;
    let t = isTwinX ? (1 - (sy0 - pb.y) / Math.max(1e-9, pb.height)) : ((sx0 - pb.x) / Math.max(1e-9, pb.width));
    if (twin.invert) t = 1 - t;
    const f0 = scaleFwd(twin.bounds[0], twin.scale);
    const f1 = scaleFwd(twin.bounds[1], twin.scale);
    return scaleInv(f0 + t * (f1 - f0), twin.scale);
  }

  function twinToSvg0(ax, twin, dx, dy, isTwinX) {
    if (!isTwinX) {
      const twinAx = { plot_box: ax.plot_box, x_bounds: twin.bounds, y_bounds: ax.y_bounds, xscale: twin.scale, yscale: ax.yscale, invert_x: twin.invert, invert_y: ax.invert_y };
      return dataToSvg0(twinAx, dx, dy);
    }
    const twinAx = { plot_box: ax.plot_box, x_bounds: ax.x_bounds, y_bounds: twin.bounds, xscale: ax.xscale, yscale: twin.scale, invert_x: ax.invert_x, invert_y: twin.invert };
    return dataToSvg0(twinAx, dx, dy);
  }

  const SVG_NS = svg.namespaceURI;
  const MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const MONTHS_FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  const DAYS_SHORT = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const SUP_MAP = { "0": "\u2070", "1": "\u00b9", "2": "\u00b2", "3": "\u00b3", "4": "\u2074", "5": "\u2075", "6": "\u2076", "7": "\u2077", "8": "\u2078", "9": "\u2079", "-": "\u207b" };

  function toSuperscript(n) {
    return String(n).replace(/[0-9-]/g, function(ch) { return SUP_MAP[ch] || ch; });
  }

  function pad2(n) {
    return n < 10 ? ("0" + n) : String(n);
  }

  function pad3(n) {
    return n < 10 ? ("00" + n) : (n < 100 ? ("0" + n) : String(n));
  }

  function niceStep(span, targetTicks) {
    if (!Number.isFinite(span) || span <= 0) return 1;
    const n = Math.max(2, targetTicks || 5);
    const raw = span / n;
    const exp = Math.floor(Math.log10(raw));
    const mag = Math.pow(10, exp);
    const frac = raw / mag;
    let mult;
    if (frac <= 1.4) mult = 1;
    else if (frac <= 3.0) mult = 2;
    else if (frac <= 7.0) mult = 5;
    else mult = 10;
    return mult * mag;
  }

  function fmtNum(v, step) {
    if (!Number.isFinite(v)) return "";
    const tol = 1e-12 * Math.max(1, Math.abs(step || 1));
    if (Math.abs(v) < tol) return "0";
    const av = Math.abs(v);
    if (av >= 1e5 || (av > 0 && av < 1e-3)) {
      const expStr = v.toExponential(2);
      const parts = expStr.split("e");
      let mant = parts[0];
      if (mant.indexOf(".") !== -1) mant = mant.replace(/0+$/, "").replace(/\.$/, "");
      const expNum = parseInt(parts[1], 10);
      return mant + "e" + expNum;
    }
    const dec = (Number.isFinite(step) && step > 0 && step < 1)
      ? Math.min(10, Math.max(0, Math.ceil(-Math.log10(step) - 1e-9)))
      : 0;
    let out = v.toFixed(dec);
    if (out.indexOf(".") !== -1) out = out.replace(/0+$/, "").replace(/\.$/, "");
    if (out === "-0") out = "0";
    return out;
  }

  function formatStrftime(dateObj, fmt) {
    if (!dateObj || isNaN(dateObj.getTime())) return "";
    const y = dateObj.getUTCFullYear();
    const m = dateObj.getUTCMonth();
    const d = dateObj.getUTCDate();
    const H = dateObj.getUTCHours();
    const M = dateObj.getUTCMinutes();
    const S = dateObj.getUTCSeconds();
    const w = dateObj.getUTCDay();
    return String(fmt).replace(/%([YymbBdeHMSaFT%])/g, function(_, code) {
      if (code === "Y") return String(y);
      if (code === "y") return pad2(((y % 100) + 100) % 100);
      if (code === "m") return pad2(m + 1);
      if (code === "b") return MONTHS_SHORT[m] || "";
      if (code === "B") return MONTHS_FULL[m] || "";
      if (code === "d") return pad2(d);
      if (code === "e") return String(d);
      if (code === "H") return pad2(H);
      if (code === "M") return pad2(M);
      if (code === "S") return pad2(S);
      if (code === "a") return DAYS_SHORT[w] || "";
      if (code === "F") return String(y) + "-" + pad2(m + 1) + "-" + pad2(d);
      if (code === "T") return pad2(H) + ":" + pad2(M) + ":" + pad2(S);
      if (code === "%") return "%";
      return "%" + code;
    });
  }

  function computeDateTicks(lo, hi, targetTicks, tzOffset, fmt) {
    const tMin = Math.min(lo, hi);
    const tMax = Math.max(lo, hi);
    const span = tMax - tMin;
    if (!Number.isFinite(span) || span <= 0) return [];
    const n = Math.max(2, targetTicks || 5);
    const tz = Number.isFinite(tzOffset) ? tzOffset : 0;
    const sMin = tMin + tz;
    const sMax = tMax + tz;
    const approx = span / n;
    const out = [];
    const maxTicks = 40;

    if (approx >= 180 * 86400) {
      const yStep = Math.max(1, Math.round(niceStep(span / (365.2425 * 86400), n)));
      const d0 = new Date(sMin * 1000);
      if (isNaN(d0.getTime())) return [];
      const y0 = Math.floor(d0.getUTCFullYear() / yStep) * yStep;
      for (let i = 0; i < maxTicks; i++) {
        const yr = y0 + i * yStep;
        const sec = Date.UTC(yr, 0, 1) / 1000;
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : String(yr) });
        }
      }
      return out;
    }

    if (approx >= 20 * 86400) {
      const mSpan = span / (30.4375 * 86400);
      const mSteps = [1, 2, 3, 4, 6];
      let mStep = 6;
      for (let i = 0; i < mSteps.length; i++) {
        if (mSpan / mSteps[i] <= n * 1.45) { mStep = mSteps[i]; break; }
      }
      const d0 = new Date(sMin * 1000);
      if (isNaN(d0.getTime())) return [];
      let yr = d0.getUTCFullYear();
      let mo = Math.floor(d0.getUTCMonth() / mStep) * mStep;
      for (let i = 0; i < maxTicks; i++) {
        const sec = Date.UTC(yr, mo, 1) / 1000;
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : formatStrftime(dt, "%b %Y") });
        }
        mo += mStep;
        while (mo >= 12) { mo -= 12; yr += 1; }
      }
      return out;
    }

    if (approx >= 12 * 3600) {
      const dSpan = span / 86400;
      const dSteps = [1, 2, 5, 7, 10, 14];
      let dStep = 14;
      for (let i = 0; i < dSteps.length; i++) {
        if (dSpan / dSteps[i] <= n * 1.45) { dStep = dSteps[i]; break; }
      }
      const stepSec = dStep * 86400;
      const startDay = Math.floor(sMin / 86400);
      let sec = Math.floor(startDay / dStep) * stepSec;
      for (let i = 0; i < maxTicks; i++) {
        if (sec > sMax + 1) break;
        if (sec >= sMin - 1) {
          const dt = new Date(sec * 1000);
          out.push({ value: sec - tz, label: fmt ? formatStrftime(dt, fmt) : formatStrftime(dt, "%b %e") });
        }
        sec += stepSec;
      }
      return out;
    }

    let stepSec;
    let autoFmt;
    let subSec = false;
    if (approx >= 1800) {
      const hSteps = [1, 2, 3, 4, 6, 12];
      let hStep = 12;
      for (let i = 0; i < hSteps.length; i++) {
        if ((span / 3600) / hSteps[i] <= n * 1.45) { hStep = hSteps[i]; break; }
      }
      stepSec = hStep * 3600;
      autoFmt = "%H:%M";
    } else if (approx >= 30) {
      const minSteps = [1, 2, 5, 10, 15, 30];
      let minStep = 30;
      for (let i = 0; i < minSteps.length; i++) {
        if ((span / 60) / minSteps[i] <= n * 1.45) { minStep = minSteps[i]; break; }
      }
      stepSec = minStep * 60;
      autoFmt = "%H:%M";
    } else if (approx >= 0.5) {
      const secSteps = [1, 2, 5, 10, 15, 30];
      let sStep = 30;
      for (let i = 0; i < secSteps.length; i++) {
        if (span / secSteps[i] <= n * 1.45) { sStep = secSteps[i]; break; }
      }
      stepSec = sStep;
      autoFmt = "%H:%M:%S";
    } else {
      stepSec = niceStep(span, n);
      autoFmt = "%H:%M:%S";
      subSec = true;
    }

    let sec = Math.ceil((sMin - 1e-6 * stepSec) / stepSec) * stepSec;
    for (let i = 0; i < maxTicks; i++) {
      if (sec > sMax + 1e-6 * stepSec) break;
      if (sec >= sMin - 1e-6 * stepSec) {
        const dt = new Date(sec * 1000);
        let lbl;
        if (fmt) {
          lbl = formatStrftime(dt, fmt);
        } else if (subSec) {
          lbl = formatStrftime(dt, autoFmt) + "." + pad3(dt.getUTCMilliseconds());
        } else {
          lbl = formatStrftime(dt, autoFmt);
        }
        out.push({ value: sec - tz, label: lbl });
      }
      sec += stepSec;
    }
    return out;
  }

  function computeNiceTicks(lo, hi, scale, targetTicks, tzOffset, dateFmt) {
    const kind = (scale && scale.kind) ? scale.kind : "linear";
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];

    if (kind === "datetime") {
      return computeDateTicks(lo, hi, targetTicks, tzOffset, dateFmt);
    }

    if (kind === "categorical" && scale && Array.isArray(scale.labels)) {
      const iMin = Math.max(0, Math.ceil(Math.min(lo, hi) - 1e-6));
      const iMax = Math.min(scale.labels.length - 1, Math.floor(Math.max(lo, hi) + 1e-6));
      if (iMin > iMax) return [];
      const stride = Math.max(1, Math.ceil((iMax - iMin + 1) / Math.max(2, targetTicks || 6)));
      const out = [];
      for (let i = iMin; i <= iMax; i += stride) {
        out.push({ value: i, label: String(scale.labels[i]) });
      }
      return out;
    }

    if (kind === "log") {
      const base = (scale && Number.isFinite(scale.base) && scale.base > 1) ? scale.base : 10;
      let vMin = Math.min(lo, hi);
      let vMax = Math.max(lo, hi);
      if (vMax <= 0) return [];
      if (vMin <= 0) vMin = vMax / Math.pow(base, 6);
      const eMin = Math.log(vMin) / Math.log(base);
      const eMax = Math.log(vMax) / Math.log(base);
      const decades = eMax - eMin;
      if (decades >= 1.5) {
        const eStep = Math.max(1, Math.ceil(decades / Math.max(2, targetTicks || 5)));
        const kStart = Math.ceil((eMin - 1e-9) / eStep) * eStep;
        const kEnd = Math.floor(eMax + 1e-9);
        const out = [];
        for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k += eStep, cnt++) {
          const val = Math.pow(base, k);
          let lbl;
          if (Math.abs(base - 10) < 1e-9) {
            lbl = (k >= -2 && k <= 3) ? fmtNum(val, val) : ("10" + toSuperscript(k));
          } else {
            lbl = fmtNum(base, 1) + toSuperscript(k);
          }
          out.push({ value: val, label: lbl });
        }
        return out;
      }
      // Narrow log range (< 1.5 decades): 1-2-5 nice ticks
      const step = niceStep(vMax - vMin, targetTicks);
      const kStart = Math.ceil((vMin - 1e-9 * step) / step);
      const kEnd = Math.floor((vMax + 1e-9 * step) / step);
      const out = [];
      for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
        const val = k * step;
        if (val > 0) out.push({ value: val, label: fmtNum(val, step) });
      }
      return out;
    }

    if (kind === "logicle") {
      const vMin = Math.min(lo, hi);
      const vMax = Math.max(lo, hi);
      if (!Number.isFinite(vMin) || !Number.isFinite(vMax) || vMax <= vMin) return [];
      const c = logicleCoeffs(scale);
      let rawLt = 100;
      if (c) {
        const yEdge = (2 * c.w + c.a) / (c.m + c.a);
        const inv = Math.abs(logicleEvalU(c, yEdge - c.x1)[0]);
        if (Number.isFinite(inv) && inv > 0) {
          rawLt = inv;
        } else {
          const exp = -Math.max(-12, Math.min(12, c.m - 2 * c.w));
          rawLt = Math.abs(c.t * Math.pow(10, exp));
        }
      }
      const lt = (Number.isFinite(rawLt) && rawLt > 0)
        ? Math.pow(10, Math.max(-12, Math.min(12, Math.round(Math.log10(rawLt)))))
        : 100;
      if (vMax - vMin <= 2.5 * lt) {
        const step = niceStep(vMax - vMin, targetTicks);
        const kStart = Math.ceil((vMin - 1e-9 * step) / step);
        const kEnd = Math.floor((vMax + 1e-9 * step) / step);
        const out = [];
        for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
          const val = Math.abs(k * step) < 1e-12 * step ? 0 : (k * step);
          out.push({ value: val, label: fmtNum(val, step) });
        }
        return out;
      }
      const ltExp = Math.round(Math.log10(lt));
      const vals = [];
      if (vMin < -lt) {
        const maxNegExp = Math.floor(Math.log10(-vMin) + 1e-9);
        for (let k = maxNegExp; k >= ltExp; k--) {
          const v = -Math.pow(10, k);
          if (v >= vMin - 1e-9 * Math.abs(v) && v <= vMax + 1e-9 * Math.abs(v)) vals.push(v);
        }
      }
      if (vMin <= 0 && vMax >= 0) vals.push(0);
      if (vMax > lt) {
        const maxPosExp = Math.floor(Math.log10(vMax) + 1e-9);
        for (let k = ltExp; k <= maxPosExp; k++) {
          const v = Math.pow(10, k);
          if (v >= vMin - 1e-9 * v && v <= vMax + 1e-9 * v) vals.push(v);
        }
      }
      const maxN = Math.max(4, (targetTicks || 6) + 2);
      const stride = vals.length > maxN ? Math.ceil(vals.length / maxN) : 1;
      const out = [];
      for (let i = 0; i < vals.length; i += stride) {
        const v = vals[i];
        const stepHint = Math.abs(v) <= lt ? lt : Math.abs(v);
        out.push({ value: v, label: fmtNum(v, stepHint) });
      }
      if (vMin <= 0 && vMax >= 0 && !out.some(function(t) { return t.value === 0; })) {
        out.push({ value: 0, label: "0" });
        out.sort(function(a, b) { return a.value - b.value; });
      }
      return out;
    }

    const vMin = Math.min(lo, hi);
    const vMax = Math.max(lo, hi);
    const span = vMax - vMin;
    if (!Number.isFinite(span) || span <= 0) return [];
    const step = niceStep(span, targetTicks);
    const kStart = Math.ceil((vMin - 1e-9 * step) / step);
    const kEnd = Math.floor((vMax + 1e-9 * step) / step);
    const isLat = (kind === "sine_lat" || kind === "mercator_lat");
    const out = [];
    for (let k = kStart, cnt = 0; k <= kEnd && cnt < 40; k++, cnt++) {
      const val = Math.abs(k * step) < 1e-12 * step ? 0 : (k * step);
      let lbl = fmtNum(val, step);
      if (isLat) lbl += "\u00b0";
      out.push({ value: val, label: lbl });
    }
    return out;
  }

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) {
      if (attrs[k] !== null && attrs[k] !== undefined && attrs[k] !== "") {
        el.setAttribute(k, String(attrs[k]));
      }
    }
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function tickEndpointsJs(pos, size, dir, posOut) {
    const sign = posOut ? 1 : -1;
    if (dir === "in") return [pos - sign * size, pos];
    if (dir === "inout") return [pos - 0.5 * sign * size, pos + 0.5 * sign * size];
    return [pos, pos + sign * size];
  }

  function updateDynamicTicks(ax) {
    if (!ax || !ax.dynamic_ticks || ax.is_3d || !ax.tick_geom) return;
    const v = view2d.get(ax.axes_id);
    if (!v) return;
    const isTransformed = Math.abs(v.zx - 1) > 1e-5 || Math.abs(v.zy - 1) > 1e-5 || Math.abs(v.tx) > 0.05 || Math.abs(v.ty) > 0.05;
    const staticTicksX = svg.querySelector('[data-mp-static-ticks-x="' + ax.axes_id + '"]');
    const staticTicksY = svg.querySelector('[data-mp-static-ticks-y="' + ax.axes_id + '"]');
    const staticGrid = svg.querySelector('[data-mp-static-grid="' + ax.axes_id + '"]');
    const dynTicks = svg.querySelector('[data-mp-dyn-ax="' + ax.axes_id + '"]');
    const dynGrid = svg.querySelector('[data-mp-dyn-grid="' + ax.axes_id + '"]');

    if (!isTransformed) {
      if (staticTicksX) staticTicksX.style.display = "";
      if (staticTicksY) staticTicksY.style.display = "";
      if (staticGrid) staticGrid.style.display = "";
      if (dynTicks) while (dynTicks.firstChild) dynTicks.removeChild(dynTicks.firstChild);
      if (dynGrid) while (dynGrid.firstChild) dynGrid.removeChild(dynGrid.firstChild);
      return;
    }

    if (staticTicksX) staticTicksX.style.display = "none";
    if (staticTicksY) staticTicksY.style.display = "none";
    if (staticGrid) staticGrid.style.display = "none";
    if (dynTicks) while (dynTicks.firstChild) dynTicks.removeChild(dynTicks.firstChild);
    if (dynGrid) while (dynGrid.firstChild) dynGrid.removeChild(dynGrid.firstChild);

    const pb = ax.plot_box;
    const g = ax.tick_geom;
    const pBL = svg0ToData(ax, (pb.x - v.tx) / v.zx, (pb.y + pb.height - v.ty) / v.zy);
    const pTR = svg0ToData(ax, (pb.x + pb.width - v.tx) / v.zx, (pb.y - v.ty) / v.zy);
    const targetX = Math.max(2, Math.min(8, Math.round(pb.width / ((ax.xscale && ax.xscale.kind === "datetime") ? 58 : 44))));
    const targetY = Math.max(2, Math.min(8, Math.round(pb.height / 32)));

    const xTicks = computeNiceTicks(pBL.x, pTR.x, ax.xscale, targetX, ax.x_tz_offset, ax.x_date_fmt);
    const yTicks = computeNiceTicks(pBL.y, pTR.y, ax.yscale, targetY, ax.y_tz_offset, ax.y_date_fmt);

    const tickFrag = dynTicks ? document.createDocumentFragment() : null;
    const gridFrag = dynGrid ? document.createDocumentFragment() : null;
    const refY = 0.5 * (ax.y_bounds[0] + ax.y_bounds[1]);
    const refX = 0.5 * (ax.x_bounds[0] + ax.x_bounds[1]);

    // X dynamic ticks & gridlines
    const xPosList = [];
    for (let i = 0; i < xTicks.length; i++) {
      const sp0 = dataToSvg0(ax, xTicks[i].value, refY);
      const px = v.tx + v.zx * sp0.x;
      if (Number.isFinite(px) && px >= pb.x - 0.5 && px <= pb.x + pb.width + 0.5) {
        xPosList.push({ px: px, label: xTicks[i].label });
      }
    }
    xPosList.sort(function(a, b) { return a.px - b.px; });

    const xOnTop = ax.x_tick_side === "top";
    const xTickOut = (g.x_tick_width > 0 && g.x_tick_dir !== "in") ? g.x_tick_len : 0;
    const fsX = ax.x_tick_font_size || 8;
    const rotX = g.tick_rotation_x || 0;
    const cosX = Math.abs(Math.cos(rotX * Math.PI / 180));
    const anchorY = xOnTop
      ? (g.x_tick_y - xTickOut - g.tick_pad - 0.5 * fsX * cosX)
      : (g.x_tick_y + xTickOut + g.tick_pad + 0.5 * fsX * cosX);
    let xAnchor = "middle";
    if (rotX > 1e-6) xAnchor = xOnTop ? "end" : "start";
    else if (rotX < -1e-6) xAnchor = xOnTop ? "start" : "end";

    let lastXLabelRight = -Infinity;
    for (let i = 0; i < xPosList.length; i++) {
      const item = xPosList[i];
      if (gridFrag && g.grid_x) {
        gridFrag.appendChild(svgEl("line", {
          x1: item.px.toFixed(2), y1: pb.y.toFixed(2),
          x2: item.px.toFixed(2), y2: (pb.y + pb.height).toFixed(2),
          stroke: g.grid_color, "stroke-width": g.grid_linewidth.toFixed(2),
          "stroke-opacity": g.grid_alpha < 0.999 ? g.grid_alpha.toFixed(3) : null,
          "stroke-dasharray": g.grid_dasharray || null
        }));
      }
      if (tickFrag) {
        if (g.x_tick_len > 0 && g.x_tick_width > 0) {
          const ends = tickEndpointsJs(g.x_tick_y, g.x_tick_len, g.x_tick_dir, !xOnTop);
          tickFrag.appendChild(svgEl("line", {
            x1: item.px.toFixed(2), y1: ends[0].toFixed(2),
            x2: item.px.toFixed(2), y2: ends[1].toFixed(2),
            stroke: ax.x_tick_color, "stroke-width": g.x_tick_width.toFixed(2)
          }));
        }
        if (ax.show_x_ticklabels && item.label) {
          const estW = item.label.length * fsX * 0.56 + 4;
          const canDraw = Math.abs(rotX) > 1e-6 || (item.px - 0.5 * estW >= lastXLabelRight);
          if (canDraw) {
            const attrs = {
              x: item.px.toFixed(2), y: anchorY.toFixed(2),
              "font-size": fsX.toFixed(2), "font-family": ax.x_tick_font_family,
              fill: ax.x_tick_color, "text-anchor": xAnchor, "dominant-baseline": "central"
            };
            if (Math.abs(rotX) > 1e-6) {
              attrs.transform = "rotate(" + rotX.toFixed(2) + ", " + item.px.toFixed(2) + ", " + anchorY.toFixed(2) + ")";
            }
            tickFrag.appendChild(svgEl("text", attrs, item.label));
            lastXLabelRight = item.px + 0.5 * estW;
          }
        }
      }
    }

    // Y dynamic ticks & gridlines
    const yPosList = [];
    for (let i = 0; i < yTicks.length; i++) {
      const sp0 = dataToSvg0(ax, refX, yTicks[i].value);
      const py = v.ty + v.zy * sp0.y;
      if (Number.isFinite(py) && py >= pb.y - 0.5 && py <= pb.y + pb.height + 0.5) {
        yPosList.push({ py: py, label: yTicks[i].label });
      }
    }
    yPosList.sort(function(a, b) { return a.py - b.py; });

    const yOnRight = ax.y_tick_side === "right";
    const yTickOut = (g.y_tick_width > 0 && g.y_tick_dir !== "in") ? g.y_tick_len : 0;
    const fsY = ax.y_tick_font_size || ax.x_tick_font_size || 8;
    const rotY = g.tick_rotation_y || 0;
    const yColor = ax.y_tick_color || ax.x_tick_color;
    const labelX = yOnRight ? (g.y_tick_x + yTickOut + g.tick_pad) : (g.y_tick_x - yTickOut - g.tick_pad);
    const yAnchor = yOnRight ? "start" : "end";

    let lastYLabelBottom = -Infinity;
    for (let i = 0; i < yPosList.length; i++) {
      const item = yPosList[i];
      if (gridFrag && g.grid_y) {
        gridFrag.appendChild(svgEl("line", {
          x1: pb.x.toFixed(2), y1: item.py.toFixed(2),
          x2: (pb.x + pb.width).toFixed(2), y2: item.py.toFixed(2),
          stroke: g.grid_color, "stroke-width": g.grid_linewidth.toFixed(2),
          "stroke-opacity": g.grid_alpha < 0.999 ? g.grid_alpha.toFixed(3) : null,
          "stroke-dasharray": g.grid_dasharray || null
        }));
      }
      if (tickFrag) {
        if (g.y_tick_len > 0 && g.y_tick_width > 0) {
          const ends = tickEndpointsJs(g.y_tick_x, g.y_tick_len, g.y_tick_dir, yOnRight);
          tickFrag.appendChild(svgEl("line", {
            x1: ends[0].toFixed(2), y1: item.py.toFixed(2),
            x2: ends[1].toFixed(2), y2: item.py.toFixed(2),
            stroke: yColor, "stroke-width": g.y_tick_width.toFixed(2)
          }));
        }
        if (ax.show_y_ticklabels && item.label) {
          const canDraw = (item.py - 0.55 * fsY >= lastYLabelBottom);
          if (canDraw) {
            const attrs = {
              x: labelX.toFixed(2), y: item.py.toFixed(2),
              "font-size": fsY.toFixed(2), "font-family": ax.x_tick_font_family,
              fill: yColor, "text-anchor": yAnchor, "dominant-baseline": "central"
            };
            if (Math.abs(rotY) > 1e-6) {
              attrs.transform = "rotate(" + rotY.toFixed(2) + ", " + labelX.toFixed(2) + ", " + item.py.toFixed(2) + ")";
            }
            tickFrag.appendChild(svgEl("text", attrs, item.label));
            lastYLabelBottom = item.py + 0.55 * fsY;
          }
        }
      }
    }

    if (dynGrid && gridFrag) dynGrid.appendChild(gridFrag);
    if (dynTicks && tickFrag) dynTicks.appendChild(tickFrag);
  }

  function fmtVal(v, s, dateFmt, tzOffset) {
    if (!Number.isFinite(v)) return "NaN";
    if (s && s.kind === "categorical" && Array.isArray(s.labels)) {
      const idx = Math.round(v);
      if (Math.abs(v - idx) < 0.35 && idx >= 0 && idx < s.labels.length) {
        return s.labels[idx];
      }
    }
    if (s && s.kind === "datetime") {
      try {
        const tz = Number.isFinite(tzOffset) ? tzOffset : 0;
        const d = new Date((v + tz) * 1000);
        if (dateFmt) return formatStrftime(d, dateFmt);
        return d.toISOString().slice(0, 19).replace("T", " ");
      } catch (_) {}
    }
    const av = Math.abs(v);
    const num = (av !== 0 && (av >= 1e5 || av < 1e-3))
      ? v.toExponential(3)
      : Number(v.toPrecision(5)).toString();
    if (s && (s.kind === "sine_lat" || s.kind === "mercator_lat")) {
      return num + "\u00b0";
    }
    return num;
  }

  function findAxes2dAt(sx, sy) {
    for (let i = all2dAxes.length - 1; i >= 0; i--) {
      const ax = all2dAxes[i];
      const pb = ax.plot_box;
      if (sx >= pb.x && sx <= pb.x + pb.width && sy >= pb.y && sy <= pb.y + pb.height) {
        return ax;
      }
    }
    return null;
  }

  function apply2dTransform(axesId) {
    const v = view2d.get(axesId);
    if (!v) return;
    const layer = svg.querySelector('[data-mp-zoom-layer="' + axesId + '"]');
    if (layer) {
      if (Math.abs(v.zx - 1) < 1e-6 && Math.abs(v.zy - 1) < 1e-6 && Math.abs(v.tx) < 1e-4 && Math.abs(v.ty) < 1e-4) {
        layer.removeAttribute("transform");
      } else {
        layer.setAttribute("transform", "translate(" + v.tx.toFixed(3) + "," + v.ty.toFixed(3) + ") scale(" + v.zx.toFixed(5) + "," + v.zy.toFixed(5) + ")");
      }
    }
    const ax = axes2dById.get(axesId);
    if (ax) updateDynamicTicks(ax);
  }

  function update2dStatus(ax) {
    if (!statusEl || !ax) return;
    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    const pb = ax.plot_box;
    const p0 = svg0ToData(ax, (pb.x - v.tx) / v.zx, (pb.y + pb.height - v.ty) / v.zy);
    const p1 = svg0ToData(ax, (pb.x + pb.width - v.tx) / v.zx, (pb.y - v.ty) / v.zy);
    const isZoomed = Math.abs(v.zx - 1) > 1e-3 || Math.abs(v.zy - 1) > 1e-3 || Math.abs(v.tx) > 0.1 || Math.abs(v.ty) > 0.1;
    if (isZoomed) {
      statusEl.textContent = "x: [" + fmtVal(p0.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset) + ", " + fmtVal(p1.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset) + "]  y: [" + fmtVal(p0.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset) + ", " + fmtVal(p1.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset) + "] (" + v.zx.toFixed(1) + "x)";
    } else {
      statusEl.textContent = defaultHint;
    }
  }

  function hideHover() {
    if (tooltip) tooltip.style.display = "none";
    if (xhairV) xhairV.style.display = "none";
    if (xhairH) xhairH.style.display = "none";
    if (snapDot) snapDot.style.display = "none";
  }

  function hideZoomBox() {
    if (zoomBox) zoomBox.style.display = "none";
  }

  // 2D Hover, Tap-to-Inspect, Pan, Pinch-Zoom, Box-Zoom, Wheel-Zoom, Double-Click/Double-Tap Reset
  const active2dPointers = new Map();
  let panState = null;
  let boxState = null;
  let pinch2d = null;
  let wasPinch2d = false;
  let touchDown2d = null;
  let lastTapTime2d = 0;
  let lastTapX2d = 0;
  let lastTapY2d = 0;

  function inspect2dAt(clientX, clientY) {
    const p = clientToSvg(clientX, clientY);
    const ax = findAxes2dAt(p.x, p.y);
    if (!ax) { hideHover(); return false; }
    lastActive2dId = ax.axes_id;

    const v = view2d.get(ax.axes_id) || { zx: 1, zy: 1, tx: 0, ty: 0 };
    const sx0 = (p.x - v.tx) / v.zx;
    const sy0 = (p.y - v.ty) / v.zy;
    const dataPt = svg0ToData(ax, sx0, sy0);

    // Crosshair positioned in stage CSS coordinates
    const stageRect = stage.getBoundingClientRect();
    const pxLeft = clientX - stageRect.left;
    const pxTop = clientY - stageRect.top;
    if (crosshairEnabled && xhairV && xhairH) {
      xhairV.style.display = "block";
      xhairH.style.display = "block";
      xhairV.style.left = pxLeft.toFixed(1) + "px";
      xhairH.style.top = pxTop.toFixed(1) + "px";
    } else {
      if (xhairV) xhairV.style.display = "none";
      if (xhairH) xhairH.style.display = "none";
    }

    // Nearest series point lookup (snapped tooltip + highlight ring)
    let best = null;
    let bestDist = 26; // SVG pt radius
    for (const ser of (ax.series_2d || [])) {
      if (hiddenSeries.has(ax.axes_id + ":" + ser.series_idx)) continue;
      const pts = ser.points || [];
      for (let i = 0; i < pts.length; i++) {
        const sp0 = dataToSvg0(ax, pts[i][0], pts[i][1]);
        const spx = v.tx + v.zx * sp0.x;
        const spy = v.ty + v.zy * sp0.y;
        const d = Math.hypot(spx - p.x, spy - p.y);
        if (d < bestDist) {
          bestDist = d;
          best = { series: ser, x: pts[i][0], y: pts[i][1], sx: ax.xscale, sy: ax.yscale, spx: spx, spy: spy };
        }
      }
    }
    if (ax.twin_x) {
      const txId = ax.twin_x.axes_id;
      for (const ser of (ax.twin_x.series_2d || [])) {
        if (txId != null && hiddenSeries.has(txId + ":" + ser.series_idx)) continue;
        const pts = ser.points || [];
        for (let i = 0; i < pts.length; i++) {
          const sp0 = twinToSvg0(ax, ax.twin_x, pts[i][0], pts[i][1], true);
          const spx = v.tx + v.zx * sp0.x;
          const spy = v.ty + v.zy * sp0.y;
          const d = Math.hypot(spx - p.x, spy - p.y);
          if (d < bestDist) {
            bestDist = d;
            best = { series: ser, x: pts[i][0], y: pts[i][1], sx: ax.xscale, sy: ax.twin_x.scale, spx: spx, spy: spy };
          }
        }
      }
    }
    if (ax.twin_y) {
      const tyId = ax.twin_y.axes_id;
      for (const ser of (ax.twin_y.series_2d || [])) {
        if (tyId != null && hiddenSeries.has(tyId + ":" + ser.series_idx)) continue;
        const pts = ser.points || [];
        for (let i = 0; i < pts.length; i++) {
          const sp0 = twinToSvg0(ax, ax.twin_y, pts[i][0], pts[i][1], false);
          const spx = v.tx + v.zx * sp0.x;
          const spy = v.ty + v.zy * sp0.y;
          const d = Math.hypot(spx - p.x, spy - p.y);
          if (d < bestDist) {
            bestDist = d;
            best = { series: ser, x: pts[i][0], y: pts[i][1], sx: ax.twin_y.scale, sy: ax.yscale, spx: spx, spy: spy };
          }
        }
      }
    }

    if (snapDot) {
      if (best) {
        snapDot.style.display = "block";
        snapDot.style.left = ((best.spx / figW) * stageRect.width).toFixed(1) + "px";
        snapDot.style.top = ((best.spy / figH) * stageRect.height).toFixed(1) + "px";
        snapDot.style.borderColor = best.series.color || "#2b5b84";
      } else {
        snapDot.style.display = "none";
      }
    }

    if (tooltip) {
      let html = "";
      if (best) {
        const lbl = best.series.label ? best.series.label : ("Series " + (best.series.series_idx + 1));
        html += "<div><span class=\"mp-swatch-dot\" style=\"background:" + escapeHtml(best.series.color) + "\"></span><b>" +
          escapeHtml(lbl) + "</b>: (" + escapeHtml(fmtVal(best.x, best.sx, ax.x_date_fmt, ax.x_tz_offset)) + ", " + escapeHtml(fmtVal(best.y, best.sy, ax.y_date_fmt, ax.y_tz_offset)) + ")</div>";
      }
      if (ax.projection === "polar") {
        const deg = (dataPt.x * 180 / Math.PI).toFixed(1);
        html += "<div><b>\u03b8:</b> " + escapeHtml(fmtVal(dataPt.x, ax.xscale)) + " rad (" + deg + "\u00b0) &nbsp;<b>r:</b> " + escapeHtml(fmtVal(dataPt.y, ax.yscale)) + "</div>";
      } else {
        html += "<div><b>x:</b> " + escapeHtml(fmtVal(dataPt.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset)) + " &nbsp;<b>y:</b> " + escapeHtml(fmtVal(dataPt.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset)) + "</div>";
      }
      if (ax.twin_x) {
        const y2 = twinValueAt(ax, ax.twin_x, sx0, sy0, true);
        html += "<div><b>y2:</b> " + escapeHtml(fmtVal(y2, ax.twin_x.scale)) + "</div>";
      }
      if (ax.twin_y) {
        const x2 = twinValueAt(ax, ax.twin_y, sx0, sy0, false);
        html += "<div><b>x2:</b> " + escapeHtml(fmtVal(x2, ax.twin_y.scale)) + "</div>";
      }
      tooltip.innerHTML = html;
      tooltip.style.display = "block";
      const tw = tooltip.offsetWidth || 130;
      const th = tooltip.offsetHeight || 36;
      const anchorX = best ? ((best.spx / figW) * stageRect.width) : pxLeft;
      const anchorY = best ? ((best.spy / figH) * stageRect.height) : pxTop;
      const left = (anchorX + 12 + tw > stageRect.width) ? Math.max(4, anchorX - tw - 10) : anchorX + 12;
      const top = (anchorY - 12 - th < 4) ? anchorY + 14 : anchorY - th - 8;
      tooltip.style.left = left.toFixed(1) + "px";
      tooltip.style.top = top.toFixed(1) + "px";
    }
    if (statusEl) {
      if (best) {
        const lbl = best.series.label ? best.series.label : ("Series " + (best.series.series_idx + 1));
        statusEl.textContent = lbl + " (" + fmtVal(best.x, best.sx, ax.x_date_fmt, ax.x_tz_offset) + ", " + fmtVal(best.y, best.sy, ax.y_date_fmt, ax.y_tz_offset) + ")";
      } else if (ax.projection === "polar") {
        statusEl.textContent = "\u03b8=" + (dataPt.x * 180 / Math.PI).toFixed(1) + "\u00b0, r=" + fmtVal(dataPt.y, ax.yscale);
      } else {
        statusEl.textContent = "x=" + fmtVal(dataPt.x, ax.xscale, ax.x_date_fmt, ax.x_tz_offset) + ", y=" + fmtVal(dataPt.y, ax.yscale, ax.y_date_fmt, ax.y_tz_offset);
      }
    }
    return true;
  }

  svg.addEventListener("pointerdown", function(e) {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (e.target && e.target.closest && e.target.closest("[data-mp-legend-item]")) return;
    const p = clientToSvg(e.clientX, e.clientY);
    active2dPointers.set(e.pointerId, {
      clientX: e.clientX,
      clientY: e.clientY,
      sx: p.x,
      sy: p.y,
      pointerType: e.pointerType
    });

    if (active2dPointers.size === 2) {
      panState = null;
      boxState = null;
      touchDown2d = null;
      wasPinch2d = true;
      hideZoomBox();
      hideHover();
      const entries = Array.from(active2dPointers.entries());
      const id1 = entries[0][0], p1 = entries[0][1];
      const id2 = entries[1][0], p2 = entries[1][1];
      const midX = 0.5 * (p1.sx + p2.sx);
      const midY = 0.5 * (p1.sy + p2.sy);
      const ax = findAxes2dAt(midX, midY) || findAxes2dAt(p1.sx, p1.sy) || findAxes2dAt(p2.sx, p2.sy);
      if (ax) {
        lastActive2dId = ax.axes_id;
        const v = view2d.get(ax.axes_id);
        const startDist = Math.max(1e-3, Math.hypot(p2.sx - p1.sx, p2.sy - p1.sy));
        pinch2d = {
          id1: id1,
          id2: id2,
          axesId: ax.axes_id,
          ax: ax,
          startDist: startDist,
          startMidX: midX,
          startMidY: midY,
          origZx: v.zx,
          origZy: v.zy,
          origTx: v.tx,
          origTy: v.ty
        };
      }
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }

    if (active2dPointers.size > 2) {
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }

    wasPinch2d = false;
    if (e.pointerType === "touch") {
      touchDown2d = { pointerId: e.pointerId, clientX: e.clientX, clientY: e.clientY };
    } else {
      touchDown2d = null;
    }

    const ax = findAxes2dAt(p.x, p.y);
    if (!ax) {
      if (e.pointerType !== "touch") active2dPointers.delete(e.pointerId);
      return;
    }
    lastActive2dId = ax.axes_id;
    if (boxZoomMode || e.shiftKey) {
      boxState = { axesId: ax.axes_id, ax: ax, x0: p.x, y0: p.y, x1: p.x, y1: p.y };
      hideHover();
      if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
      return;
    }
    const v = view2d.get(ax.axes_id);
    panState = {
      axesId: ax.axes_id,
      pointerId: e.pointerId,
      pointerType: e.pointerType,
      startX: p.x,
      startY: p.y,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origTx: v.tx,
      origTy: v.ty,
      ax: ax,
      moved: false,
      maxMovePx: 0
    };
    if (svg.setPointerCapture) { try { svg.setPointerCapture(e.pointerId); } catch (_) {} }
  });

  svg.addEventListener("pointermove", function(e) {
    const p = clientToSvg(e.clientX, e.clientY);
    if (active2dPointers.has(e.pointerId)) {
      active2dPointers.set(e.pointerId, {
        clientX: e.clientX,
        clientY: e.clientY,
        sx: p.x,
        sy: p.y,
        pointerType: e.pointerType
      });
    }

    if (pinch2d && active2dPointers.size >= 2) {
      const p1 = active2dPointers.get(pinch2d.id1);
      const p2 = active2dPointers.get(pinch2d.id2);
      if (p1 && p2) {
        const midX = 0.5 * (p1.sx + p2.sx);
        const midY = 0.5 * (p1.sy + p2.sy);
        const curDist = Math.max(1e-3, Math.hypot(p2.sx - p1.sx, p2.sy - p1.sy));
        const scale = curDist / Math.max(1e-3, pinch2d.startDist);
        const nextZx = Math.min(80, Math.max(0.2, pinch2d.origZx * scale));
        const nextZy = Math.min(80, Math.max(0.2, pinch2d.origZy * scale));
        const v = view2d.get(pinch2d.axesId);
        v.zx = nextZx;
        v.zy = nextZy;
        v.tx = midX - (pinch2d.startMidX - pinch2d.origTx) * (nextZx / pinch2d.origZx);
        v.ty = midY - (pinch2d.startMidY - pinch2d.origTy) * (nextZy / pinch2d.origZy);
        apply2dTransform(pinch2d.axesId);
        update2dStatus(pinch2d.ax);
        hideHover();
      }
      return;
    }

    if (boxState) {
      const pb = boxState.ax.plot_box;
      boxState.x1 = Math.min(pb.x + pb.width, Math.max(pb.x, p.x));
      boxState.y1 = Math.min(pb.y + pb.height, Math.max(pb.y, p.y));
      if (zoomBox) {
        const sr = stage.getBoundingClientRect();
        const xMin = Math.min(boxState.x0, boxState.x1);
        const xMax = Math.max(boxState.x0, boxState.x1);
        const yMin = Math.min(boxState.y0, boxState.y1);
        const yMax = Math.max(boxState.y0, boxState.y1);
        zoomBox.style.display = "block";
        zoomBox.style.left = ((xMin / figW) * sr.width).toFixed(1) + "px";
        zoomBox.style.top = ((yMin / figH) * sr.height).toFixed(1) + "px";
        zoomBox.style.width = Math.max(1, ((xMax - xMin) / figW) * sr.width).toFixed(1) + "px";
        zoomBox.style.height = Math.max(1, ((yMax - yMin) / figH) * sr.height).toFixed(1) + "px";
      }
      hideHover();
      return;
    }
    if (panState && panState.pointerId === e.pointerId) {
      const movePx = Math.hypot(e.clientX - panState.startClientX, e.clientY - panState.startClientY);
      if (movePx > panState.maxMovePx) panState.maxMovePx = movePx;
      if (panState.pointerType === "touch" && !panState.moved) {
        if (movePx <= 6) return;
        panState.moved = true;
      }
      const v = view2d.get(panState.axesId);
      v.tx = panState.origTx + (p.x - panState.startX);
      v.ty = panState.origTy + (p.y - panState.startY);
      apply2dTransform(panState.axesId);
      update2dStatus(panState.ax);
      hideHover();
      return;
    }

    if (e.pointerType === "touch") return;
    inspect2dAt(e.clientX, e.clientY);
  });

  svg.addEventListener("pointerup", function(e) {
    active2dPointers.delete(e.pointerId);
    if (svg.releasePointerCapture) {
      try { svg.releasePointerCapture(e.pointerId); } catch (_) {}
    }
    if (pinch2d) {
      if (active2dPointers.size < 2) pinch2d = null;
      if (active2dPointers.size === 0) wasPinch2d = false;
      return;
    }
    if (boxState) {
      hideZoomBox();
      const pb = boxState.ax.plot_box;
      const xMin = Math.min(boxState.x0, boxState.x1);
      const xMax = Math.max(boxState.x0, boxState.x1);
      const yMin = Math.min(boxState.y0, boxState.y1);
      const yMax = Math.max(boxState.y0, boxState.y1);
      if ((xMax - xMin) >= 4 && (yMax - yMin) >= 4) {
        const v = view2d.get(boxState.axesId);
        const u0 = (xMin - v.tx) / v.zx;
        const u1 = (xMax - v.tx) / v.zx;
        const w0 = (yMin - v.ty) / v.zy;
        const w1 = (yMax - v.ty) / v.zy;
        const nextZx = Math.min(200, Math.max(0.2, pb.width / Math.max(1e-6, u1 - u0)));
        const nextZy = Math.min(200, Math.max(0.2, pb.height / Math.max(1e-6, w1 - w0)));
        v.zx = nextZx;
        v.zy = nextZy;
        v.tx = pb.x - nextZx * u0;
        v.ty = pb.y - nextZy * w0;
        apply2dTransform(boxState.axesId);
        update2dStatus(boxState.ax);
      }
      boxState = null;
      if (active2dPointers.size === 0) wasPinch2d = false;
      return;
    }
    const endedPan = (panState && panState.pointerId === e.pointerId) ? panState : null;
    if (endedPan) panState = null;

    if (e.pointerType === "touch" && !wasPinch2d) {
      const refX = endedPan ? endedPan.startClientX : (touchDown2d ? touchDown2d.clientX : e.clientX);
      const refY = endedPan ? endedPan.startClientY : (touchDown2d ? touchDown2d.clientY : e.clientY);
      const totalMove = Math.max(endedPan ? endedPan.maxMovePx : 0, Math.hypot(e.clientX - refX, e.clientY - refY));
      if (totalMove < 8) {
        const now = Date.now();
        const isDoubleTap = (now - lastTapTime2d) < 320 && Math.hypot(e.clientX - lastTapX2d, e.clientY - lastTapY2d) < 28;
        const p = clientToSvg(e.clientX, e.clientY);
        const ax = findAxes2dAt(p.x, p.y);
        if (isDoubleTap && ax) {
          const v = view2d.get(ax.axes_id);
          v.zx = 1; v.zy = 1; v.tx = 0; v.ty = 0;
          apply2dTransform(ax.axes_id);
          update2dStatus(ax);
          hideHover();
          lastTapTime2d = 0;
        } else {
          lastTapTime2d = now;
          lastTapX2d = e.clientX;
          lastTapY2d = e.clientY;
          if (!inspect2dAt(e.clientX, e.clientY)) {
            if (statusEl) statusEl.textContent = defaultHint;
          }
        }
      }
    }
    if (touchDown2d && touchDown2d.pointerId === e.pointerId) touchDown2d = null;
    if (active2dPointers.size === 0) wasPinch2d = false;
  });

  svg.addEventListener("pointercancel", function(e) {
    active2dPointers.delete(e.pointerId);
    if (svg.releasePointerCapture) {
      try { svg.releasePointerCapture(e.pointerId); } catch (_) {}
    }
    pinch2d = null;
    panState = null;
    boxState = null;
    touchDown2d = null;
    if (active2dPointers.size === 0) wasPinch2d = false;
    hideZoomBox();
  });

  svg.addEventListener("pointerleave", function(e) {
    if (e.pointerType === "touch") return;
    if (!panState && !boxState && !pinch2d) {
      hideHover();
      if (statusEl) statusEl.textContent = defaultHint;
    }
  });

  svg.addEventListener("wheel", function(e) {
    const p = clientToSvg(e.clientX, e.clientY);
    const ax = findAxes2dAt(p.x, p.y);
    if (!ax) return;
    e.preventDefault();
    lastActive2dId = ax.axes_id;
    const v = view2d.get(ax.axes_id);
    const factor = e.deltaY < 0 ? 1.15 : (1 / 1.15);
    const nextZx = Math.min(80, Math.max(0.2, v.zx * factor));
    const nextZy = Math.min(80, Math.max(0.2, v.zy * factor));
    const rx = nextZx / v.zx;
    const ry = nextZy / v.zy;
    v.tx = p.x - (p.x - v.tx) * rx;
    v.ty = p.y - (p.y - v.ty) * ry;
    v.zx = nextZx;
    v.zy = nextZy;
    apply2dTransform(ax.axes_id);
    update2dStatus(ax);
  }, { passive: false });

  svg.addEventListener("dblclick", function(e) {
    const p = clientToSvg(e.clientX, e.clientY);
    const ax = findAxes2dAt(p.x, p.y);
    if (!ax) return;
    lastActive2dId = ax.axes_id;
    const v = view2d.get(ax.axes_id);
    v.zx = 1; v.zy = 1; v.tx = 0; v.ty = 0;
    apply2dTransform(ax.axes_id);
    update2dStatus(ax);
  });

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, function(ch) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[ch];
    });
  }

  // Interactive 3D Orbit & Zoom Canvas
  const controllers3d = [];
  for (const ax of all3dAxes) {
    if (!ax.is_3d || !ax.camera) continue;
    const initCam = ax.camera;
    const state = {
      elev: initCam.elev_deg,
      azim: initCam.azim_deg,
      dist: initCam.distance,
      fov: initCam.fov_deg,
      ortho: !!initCam.orthographic
    };
    let rafPending = false;
    function scheduleRender3d() {
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(function() {
        rafPending = false;
        render3d();
      });
    }

    const canvas = document.createElement("canvas");
    canvas.className = "mp-3d-canvas";
    canvas.setAttribute("data-mp-3d-canvas", String(ax.axes_id));
    const pb = ax.plot_box;
    canvas.style.left = (pb.x / figW * 100).toFixed(4) + "%";
    canvas.style.top = (pb.y / figH * 100).toFixed(4) + "%";
    canvas.style.width = (pb.width / figW * 100).toFixed(4) + "%";
    canvas.style.height = (pb.height / figH * 100).toFixed(4) + "%";
    stage.appendChild(canvas);

    // Hide static 3D SVG layer while HiDPI interactive canvas is active
    const svg3dGroup = svg.querySelector('[data-mp-3d-svg="' + ax.axes_id + '"]');
    if (svg3dGroup) svg3dGroup.style.display = "none";

    function render3d() {
      const rect = canvas.getBoundingClientRect();
      const cssW = Math.max(10, rect.width || pb.width * 96 / 72);
      const cssH = Math.max(10, rect.height || pb.height * 96 / 72);
      const dpr = window.devicePixelRatio || 1;
      const bw = Math.max(1, Math.round(cssW * dpr));
      const bh = Math.max(1, Math.round(cssH * dpr));
      if (canvas.width !== bw || canvas.height !== bh) {
        canvas.width = bw;
        canvas.height = bh;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const t3d = ax.ticks_3d || { facecolor: "#ffffff", edgecolor: "#22252a", grid_color: "#000000", grid_alpha: 0.1, x: [], y: [], z: [] };
      ctx.fillStyle = t3d.facecolor || "#ffffff";
      ctx.fillRect(0, 0, cssW, cssH);

      // Camera math matching Camera3D in plotato-core
      const elevR = state.elev * Math.PI / 180;
      const azimR = state.azim * Math.PI / 180;
      const d = Math.max(0.1, state.dist);
      const eye = [
        d * Math.cos(elevR) * Math.cos(azimR),
        d * Math.cos(elevR) * Math.sin(azimR),
        d * Math.sin(elevR)
      ];
      const fLen = Math.hypot(eye[0], eye[1], eye[2]) || 1;
      const fx = -eye[0] / fLen, fy = -eye[1] / fLen, fz = -eye[2] / fLen;
      const up = Math.abs(Math.abs(state.elev) - 90) < 1e-3 ? [0, 1, 0] : [0, 0, 1];
      let sx = fy * up[2] - fz * up[1];
      let sy = fz * up[0] - fx * up[2];
      let sz = fx * up[1] - fy * up[0];
      const sLen = Math.hypot(sx, sy, sz) || 1;
      sx /= sLen; sy /= sLen; sz /= sLen;
      const ux = sy * fz - sz * fy;
      const uy = sz * fx - sx * fz;
      const uz = sx * fy - sy * fx;

      const aspect = Math.max(0.1, cssW / Math.max(1, cssH));
      const near = 0.05, far = 50.0;
      const fovR = Math.min(2.8, Math.max(0.1, state.fov * Math.PI / 180));
      const fProj = 1 / Math.tan(0.5 * fovR);

      function project(p) {
        const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
        const vx = sx * dx + sy * dy + sz * dz;
        const vy = ux * dx + uy * dy + uz * dz;
        const vz = -(fx * dx + fy * dy + fz * dz);
        let ndcX, ndcY, ndcZ;
        if (state.ortho) {
          const so = 1.05 * (d / 2.6);
          ndcX = vx / (so * aspect);
          ndcY = vy / so;
          ndcZ = (-vz - near) / (far - near);
        } else {
          const w = Math.abs(-vz) < 1e-6 ? 1e-6 : -vz;
          ndcX = (vx * fProj / aspect) / w;
          ndcY = (vy * fProj) / w;
          ndcZ = (far / (near - far) * vz + (far * near) / (near - far)) / w;
        }
        return [(ndcX * 0.5 + 0.5) * cssW, (0.5 - ndcY * 0.5) * cssH, ndcZ];
      }

      const bx = eye[0] >= 0 ? -0.5 : 0.5;
      const by = eye[1] >= 0 ? -0.5 : 0.5;
      const bz = eye[2] >= 0 ? -0.5 : 0.5;
      const fxC = -bx, fyC = -by, fzC = -bz;

      function drawSeg(a, b) {
        const pa = project(a), pb = project(b);
        ctx.beginPath();
        ctx.moveTo(pa[0], pa[1]);
        ctx.lineTo(pb[0], pb[1]);
        ctx.stroke();
      }

      if (!ax.is_globe) {
        // 1. Subtle back grid planes
        ctx.fillStyle = "rgba(34, 37, 42, 0.035)";
        const planes = [
          [[bx, by, bz], [fxC, by, bz], [fxC, fyC, bz], [bx, fyC, bz]],
          [[bx, by, bz], [fxC, by, bz], [fxC, by, fzC], [bx, by, fzC]],
          [[bx, by, bz], [bx, fyC, bz], [bx, fyC, fzC], [bx, by, fzC]]
        ];
        for (const pl of planes) {
          ctx.beginPath();
          for (let k = 0; k < 4; k++) {
            const q = project(pl[k]);
            if (k === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
          }
          ctx.closePath();
          ctx.fill();
        }

        // Grid lines
        ctx.strokeStyle = "rgba(0, 0, 0, " + (t3d.grid_alpha || 0.1) + ")";
        ctx.lineWidth = 0.7;
        for (const tk of (t3d.x || [])) {
          drawSeg([tk.norm, by, bz], [tk.norm, fyC, bz]);
          drawSeg([tk.norm, by, bz], [tk.norm, by, fzC]);
        }
        for (const tk of (t3d.y || [])) {
          drawSeg([bx, tk.norm, bz], [fxC, tk.norm, bz]);
          drawSeg([bx, tk.norm, bz], [bx, tk.norm, fzC]);
        }
        for (const tk of (t3d.z || [])) {
          drawSeg([bx, by, tk.norm], [fxC, by, tk.norm]);
          drawSeg([bx, by, tk.norm], [bx, fyC, tk.norm]);
        }

        // 2. Back bounding cube edges
        ctx.strokeStyle = t3d.edgecolor || "#22252a";
        ctx.lineWidth = 0.85;
        const backEdges = [
          [[bx, by, bz], [fxC, by, bz]], [[bx, by, bz], [bx, fyC, bz]], [[bx, by, bz], [bx, by, fzC]],
          [[fxC, by, bz], [fxC, fyC, bz]], [[fxC, by, bz], [fxC, by, fzC]],
          [[bx, fyC, bz], [fxC, fyC, bz]], [[bx, fyC, bz], [bx, fyC, fzC]],
          [[bx, by, fzC], [fxC, by, fzC]], [[bx, by, fzC], [bx, fyC, fzC]]
        ];
        for (const e of backEdges) drawSeg(e[0], e[1]);
      }

      // 3. Collect, shade, depth-sort, and draw 3D primitives
      const ldx = 0.38, ldy = -0.52, ldz = 0.76;
      const lLen = Math.hypot(ldx, ldy, ldz);
      const lx = ldx / lLen, ly = ldy / lLen, lz = ldz / lLen;

      function hexToRgb(hex) {
        const h = hex.startsWith("#") ? hex.slice(1) : hex;
        return [parseInt(h.slice(0, 2), 16) || 0, parseInt(h.slice(2, 4), 16) || 0, parseInt(h.slice(4, 6), 16) || 0];
      }
      function lambertRgba(hex, nx, ny, nz, alpha, signedSphere) {
        const len = Math.hypot(nx, ny, nz);
        let factor = 1;
        if (len > 1e-9) {
          const ndotl = (nx * lx + ny * ly + nz * lz) / len;
          factor = signedSphere ? (0.52 + 0.48 * (0.5 + 0.5 * ndotl)) : (0.58 + 0.42 * Math.abs(ndotl));
        }
        const rgb = hexToRgb(hex);
        const r = Math.min(255, Math.round(rgb[0] * factor));
        const g = Math.min(255, Math.round(rgb[1] * factor));
        const b = Math.min(255, Math.round(rgb[2] * factor));
        return "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
      }

      const prims = [];
      for (const s3 of (ax.series_3d || [])) {
        if (!s3.basemap && hiddenSeries.has(ax.axes_id + ":" + s3.series_idx)) continue;
        const a = s3.alpha == null ? 1 : s3.alpha;
        if (s3.kind === "surface") {
          const verts = s3.vertices || [];
          const proj = new Array(verts.length);
          for (let i = 0; i < verts.length; i++) proj[i] = project(verts[i]);
          for (const q of (s3.quads || [])) {
            const p0 = proj[q.i[0]], p1 = proj[q.i[1]], p2 = proj[q.i[2]], p3 = proj[q.i[3]];
            const v0 = verts[q.i[0]], v1 = verts[q.i[1]], v2 = verts[q.i[2]], v3 = verts[q.i[3]];
            const ax1 = v2[0] - v0[0], ay1 = v2[1] - v0[1], az1 = v2[2] - v0[2];
            const bx1 = v3[0] - v1[0], by1 = v3[1] - v1[1], bz1 = v3[2] - v1[2];
            const nx = ay1 * bz1 - az1 * by1, ny = az1 * bx1 - ax1 * bz1, nz = ax1 * by1 - ay1 * bx1;
            prims.push({
              kind: "poly",
              depth: 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]),
              pts: [p0, p1, p2, p3],
              fill: lambertRgba(q.c, nx, ny, nz, a, false),
              wire: !!s3.wireframe,
              alpha: a
            });
          }
        } else if (s3.kind === "mesh") {
          const verts = s3.vertices || [];
          const proj = new Array(verts.length);
          for (let i = 0; i < verts.length; i++) proj[i] = project(verts[i]);
          const cull = !!s3.cull_backface;
          const sphereShade = !!ax.is_globe;
          for (const tr of (s3.tris || [])) {
            const v0 = verts[tr.i[0]], v1 = verts[tr.i[1]], v2 = verts[tr.i[2]];
            const ax1 = v1[0] - v0[0], ay1 = v1[1] - v0[1], az1 = v1[2] - v0[2];
            const bx1 = v2[0] - v0[0], by1 = v2[1] - v0[1], bz1 = v2[2] - v0[2];
            const nx = ay1 * bz1 - az1 * by1, ny = az1 * bx1 - ax1 * bz1, nz = ax1 * by1 - ay1 * bx1;
            if (cull) {
              const vx = state.ortho ? eye[0] : (eye[0] - (v0[0] + v1[0] + v2[0]) / 3);
              const vy = state.ortho ? eye[1] : (eye[1] - (v0[1] + v1[1] + v2[1]) / 3);
              const vz = state.ortho ? eye[2] : (eye[2] - (v0[2] + v1[2] + v2[2]) / 3);
              if (nx * vx + ny * vy + nz * vz <= 0) continue;
            }
            const p0 = proj[tr.i[0]], p1 = proj[tr.i[1]], p2 = proj[tr.i[2]];
            prims.push({
              kind: "poly",
              depth: (p0[2] + p1[2] + p2[2]) / 3,
              pts: [p0, p1, p2],
              fill: lambertRgba(tr.c, nx, ny, nz, a, sphereShade),
              wire: false,
              alpha: a
            });
          }
        } else if (s3.kind === "scatter") {
          const pts = s3.points || [];
          const hc = !!s3.hemisphere_cull;
          for (let i = 0; i < pts.length; i++) {
            const pt = pts[i];
            if (hc) {
              const r2 = pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2];
              const dotEye = pt[0] * eye[0] + pt[1] * eye[1] + pt[2] * eye[2];
              if (state.ortho ? (dotEye <= -0.01) : (dotEye <= r2 * 0.90)) continue;
            }
            const p = project(pt);
            prims.push({
              kind: "pt",
              depth: hc ? (p[2] - 0.005) : p[2],
              p: p,
              r: (s3.radii && s3.radii[i]) || 2.5,
              color: (s3.colors && s3.colors[i]) || "#2b5b84",
              alpha: a
            });
          }
        } else if (s3.kind === "line") {
          const pts = s3.points || [];
          const proj = new Array(pts.length);
          for (let i = 0; i < pts.length; i++) proj[i] = project(pts[i]);
          const hc = !!s3.hemisphere_cull;
          for (const seg of (s3.segments || [])) {
            if (hc) {
              const va = pts[seg[0]], vb = pts[seg[1]];
              const mx = 0.5 * (va[0] + vb[0]), my = 0.5 * (va[1] + vb[1]), mz = 0.5 * (va[2] + vb[2]);
              const r2 = mx * mx + my * my + mz * mz;
              const dotEye = mx * eye[0] + my * eye[1] + mz * eye[2];
              if (state.ortho ? (dotEye <= -0.01) : (dotEye <= r2 * 0.90)) continue;
            }
            const p0 = proj[seg[0]], p1 = proj[seg[1]];
            prims.push({
              kind: "line",
              depth: (hc ? 0.5 * (p0[2] + p1[2]) - 0.004 : 0.5 * (p0[2] + p1[2])),
              p0: p0,
              p1: p1,
              color: s3.color || "#2b5b84",
              w: s3.linewidth || 1.5,
              alpha: a
            });
          }
        }
      }

      prims.sort(function(a, b) { return b.depth - a.depth; });
      for (let i = 0; i < prims.length; i++) {
        const pr = prims[i];
        if (pr.kind === "poly") {
          ctx.beginPath();
          ctx.moveTo(pr.pts[0][0], pr.pts[0][1]);
          for (let k = 1; k < pr.pts.length; k++) ctx.lineTo(pr.pts[k][0], pr.pts[k][1]);
          ctx.closePath();
          ctx.fillStyle = pr.fill;
          ctx.fill();
          if (pr.wire) {
            ctx.strokeStyle = "rgba(30, 34, 42, " + (0.65 * pr.alpha) + ")";
            ctx.lineWidth = 0.6;
            ctx.stroke();
          } else if (pr.alpha >= 0.99) {
            ctx.strokeStyle = pr.fill;
            ctx.lineWidth = 0.4;
            ctx.stroke();
          }
        } else if (pr.kind === "line") {
          ctx.globalAlpha = pr.alpha;
          ctx.strokeStyle = pr.color;
          ctx.lineWidth = pr.w;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(pr.p0[0], pr.p0[1]);
          ctx.lineTo(pr.p1[0], pr.p1[1]);
          ctx.stroke();
          ctx.globalAlpha = 1;
        } else if (pr.kind === "pt") {
          ctx.globalAlpha = pr.alpha;
          ctx.fillStyle = pr.color;
          ctx.beginPath();
          ctx.arc(pr.p[0], pr.p[1], pr.r, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = "rgba(34, 37, 42, 0.45)";
          ctx.lineWidth = 0.5;
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      }

      if (!ax.is_globe) {
        // 4. Subtle front wireframe edges
        ctx.globalAlpha = 0.35;
        ctx.strokeStyle = t3d.edgecolor || "#22252a";
        ctx.lineWidth = 0.65;
        drawSeg([fxC, fyC, fzC], [bx, fyC, fzC]);
        drawSeg([fxC, fyC, fzC], [fxC, by, fzC]);
        drawSeg([fxC, fyC, fzC], [fxC, fyC, bz]);
        ctx.globalAlpha = 1;

        // 5. Crisp tick labels along front X/Y and side Z edges
        ctx.fillStyle = t3d.edgecolor || "#22252a";
        ctx.font = "9px Helvetica, Arial, sans-serif";
        ctx.textBaseline = "middle";
        function drawTicks(ticks, makePt, outFrom, outTo) {
          if (!ticks || !ticks.length) return;
          const pA = project(outFrom), pB = project(outTo);
          let ox = pB[0] - pA[0], oy = pB[1] - pA[1];
          const oLen = Math.hypot(ox, oy) || 1;
          ox /= oLen; oy /= oLen;
          ctx.textAlign = ox > 0.25 ? "left" : (ox < -0.25 ? "right" : "center");
          for (const tk of ticks) {
            const p = project(makePt(tk.norm));
            const lx = Math.min(cssW - 14, Math.max(14, p[0] + ox * 10));
            const ly = Math.min(cssH - 8, Math.max(8, p[1] + oy * 10));
            ctx.fillText(tk.label, lx, ly);
          }
        }
        drawTicks(t3d.x, function(n) { return [n, fyC, bz]; }, [0, by, bz], [0, fyC, bz]);
        drawTicks(t3d.y, function(n) { return [fxC, n, bz]; }, [bx, 0, bz], [fxC, 0, bz]);
        if (t3d.z && t3d.z.length) {
          const cA = project([fxC, by, 0]);
          const cB = project([bx, fyC, 0]);
          const ctr = project([0, 0, 0]);
          const zEdge = Math.abs(cA[0] - ctr[0]) >= Math.abs(cB[0] - ctr[0]) ? [fxC, by] : [bx, fyC];
          const edgeMid = project([zEdge[0], zEdge[1], 0]);
          const zDir = edgeMid[0] >= ctr[0] ? 1 : -1;
          ctx.textAlign = zDir > 0 ? "left" : "right";
          for (const tk of t3d.z) {
            const p = project([zEdge[0], zEdge[1], tk.norm]);
            const lx = Math.min(cssW - 6, Math.max(6, p[0] + zDir * 8));
            const ly = Math.min(cssH - 8, Math.max(8, p[1]));
            ctx.fillText(tk.label, lx, ly);
          }
        }
      }
    }

    const active3dPointers = new Map();
    let drag3d = null;
    let pinch3d = null;
    let wasPinch3d = false;
    let touchDown3d = null;
    let lastTapTime3d = 0;
    let lastTapX3d = 0;
    let lastTapY3d = 0;

    canvas.addEventListener("pointerdown", function(e) {
      if (e.pointerType === "mouse" && e.button !== 0) return;
      active3dPointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY, pointerType: e.pointerType });
      if (canvas.setPointerCapture) { try { canvas.setPointerCapture(e.pointerId); } catch (_) {} }
      if (active3dPointers.size === 2) {
        drag3d = null;
        touchDown3d = null;
        wasPinch3d = true;
        const entries = Array.from(active3dPointers.entries());
        const id1 = entries[0][0], p1 = entries[0][1];
        const id2 = entries[1][0], p2 = entries[1][1];
        const startDist = Math.max(1e-3, Math.hypot(p2.clientX - p1.clientX, p2.clientY - p1.clientY));
        pinch3d = { id1: id1, id2: id2, startDist: startDist, origDist: state.dist };
        return;
      }
      if (active3dPointers.size > 2) return;
      wasPinch3d = false;
      drag3d = { pointerId: e.pointerId, x: e.clientX, y: e.clientY, elev: state.elev, azim: state.azim, maxMovePx: 0 };
      if (e.pointerType === "touch") {
        touchDown3d = { pointerId: e.pointerId, x: e.clientX, y: e.clientY };
      } else {
        touchDown3d = null;
      }
    });
    canvas.addEventListener("pointermove", function(e) {
      if (active3dPointers.has(e.pointerId)) {
        active3dPointers.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY, pointerType: e.pointerType });
      }
      if (pinch3d && active3dPointers.size >= 2) {
        const p1 = active3dPointers.get(pinch3d.id1);
        const p2 = active3dPointers.get(pinch3d.id2);
        if (p1 && p2) {
          const curDist = Math.max(1e-3, Math.hypot(p2.clientX - p1.clientX, p2.clientY - p1.clientY));
          state.dist = Math.max(1.0, Math.min(8.0, pinch3d.origDist * (pinch3d.startDist / curDist)));
          scheduleRender3d();
          if (statusEl) {
            statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " · elev: " + state.elev.toFixed(1) + "° · azim: " + state.azim.toFixed(1) + "° · dist: " + state.dist.toFixed(2);
          }
        }
        return;
      }
      if (!drag3d || drag3d.pointerId !== e.pointerId) return;
      const dx = e.clientX - drag3d.x;
      const dy = e.clientY - drag3d.y;
      const movePx = Math.hypot(dx, dy);
      if (movePx > drag3d.maxMovePx) drag3d.maxMovePx = movePx;
      if (e.pointerType === "touch" && drag3d.maxMovePx <= 4) return;
      state.azim = drag3d.azim - dx * 0.45;
      state.elev = Math.max(-89.9, Math.min(89.9, drag3d.elev + dy * 0.45));
      scheduleRender3d();
      if (statusEl) {
        statusEl.textContent = (ax.is_globe ? "Globe Orbit" : "3D Orbit") + " · elev: " + state.elev.toFixed(1) + "° · azim: " + state.azim.toFixed(1) + "° · dist: " + state.dist.toFixed(2);
      }
    });
    canvas.addEventListener("pointerup", function(e) {
      active3dPointers.delete(e.pointerId);
      if (canvas.releasePointerCapture) { try { canvas.releasePointerCapture(e.pointerId); } catch (_) {} }
      if (pinch3d) {
        if (active3dPointers.size < 2) pinch3d = null;
        if (active3dPointers.size === 0) wasPinch3d = false;
        return;
      }
      const endedDrag = (drag3d && drag3d.pointerId === e.pointerId) ? drag3d : null;
      if (endedDrag) drag3d = null;
      if (e.pointerType === "touch" && !wasPinch3d && touchDown3d && touchDown3d.pointerId === e.pointerId) {
        const movePx = Math.max(endedDrag ? endedDrag.maxMovePx : 0, Math.hypot(e.clientX - touchDown3d.x, e.clientY - touchDown3d.y));
        if (movePx < 8) {
          const now = Date.now();
          if ((now - lastTapTime3d) < 320 && Math.hypot(e.clientX - lastTapX3d, e.clientY - lastTapY3d) < 28) {
            state.elev = initCam.elev_deg;
            state.azim = initCam.azim_deg;
            state.dist = initCam.distance;
            render3d();
            if (statusEl) statusEl.textContent = defaultHint;
            lastTapTime3d = 0;
          } else {
            lastTapTime3d = now;
            lastTapX3d = e.clientX;
            lastTapY3d = e.clientY;
          }
        }
      }
      if (touchDown3d && touchDown3d.pointerId === e.pointerId) touchDown3d = null;
      if (active3dPointers.size === 0) wasPinch3d = false;
    });
    canvas.addEventListener("pointercancel", function(e) {
      active3dPointers.delete(e.pointerId);
      if (canvas.releasePointerCapture) { try { canvas.releasePointerCapture(e.pointerId); } catch (_) {} }
      pinch3d = null;
      drag3d = null;
      touchDown3d = null;
      if (active3dPointers.size === 0) wasPinch3d = false;
    });
    canvas.addEventListener("wheel", function(e) {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 0.9 : 1.1;
      state.dist = Math.max(1.0, Math.min(8.0, state.dist * factor));
      scheduleRender3d();
      if (statusEl) {
        statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " · elev: " + state.elev.toFixed(1) + "° · azim: " + state.azim.toFixed(1) + "° · dist: " + state.dist.toFixed(2);
      }
    }, { passive: false });
    canvas.addEventListener("dblclick", function() {
      state.elev = initCam.elev_deg;
      state.azim = initCam.azim_deg;
      state.dist = initCam.distance;
      render3d();
      if (statusEl) statusEl.textContent = defaultHint;
    });

    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(function() { render3d(); }).observe(canvas);
    }
    render3d();
    controllers3d.push({
      reset: function() {
        state.elev = initCam.elev_deg;
        state.azim = initCam.azim_deg;
        state.dist = initCam.distance;
        render3d();
      },
      zoom: function(factor) {
        state.dist = Math.max(1.0, Math.min(8.0, state.dist / factor));
        scheduleRender3d();
        if (statusEl && all2dAxes.length === 0) {
          statusEl.textContent = (ax.is_globe ? "Globe Zoom" : "3D Zoom") + " · elev: " + state.elev.toFixed(1) + "° · azim: " + state.azim.toFixed(1) + "° · dist: " + state.dist.toFixed(2);
        }
      },
      render: render3d
    });
  }

  // Interactive Legend Toggle
  const legendMap = new Map();
  for (const leg of (meta.legends || [])) {
    for (const item of (leg.items || [])) {
      legendMap.set(leg.legend_idx + ":" + item.item_idx, item);
    }
  }
  const legEls = svg.querySelectorAll("[data-mp-legend-item]");
  for (let i = 0; i < legEls.length; i++) {
    const el = legEls[i];
    el.addEventListener("click", function() {
      const key = el.getAttribute("data-mp-legend-item");
      const itemMeta = legendMap.get(key);
      const nowHidden = el.getAttribute("data-mp-hidden") !== "true";
      el.setAttribute("data-mp-hidden", nowHidden ? "true" : "false");
      if (itemMeta && Array.isArray(itemMeta.targets)) {
        for (const t of itemMeta.targets) {
          const sk = t.axes_id + ":" + t.series_idx;
          if (nowHidden) hiddenSeries.add(sk); else hiddenSeries.delete(sk);
          const serEl = svg.querySelector('[data-mp-series-ax="' + t.axes_id + '"][data-mp-series-idx="' + t.series_idx + '"]');
          if (serEl) serEl.style.display = nowHidden ? "none" : "";
        }
      }
      for (const c3 of controllers3d) c3.render();
    });
  }

  // Toolbar Actions & Keyboard Shortcuts (R = Reset, +/- = Zoom)
  function zoomByFactor(factor) {
    const targets2d = (lastActive2dId != null && axes2dById.has(lastActive2dId))
      ? [axes2dById.get(lastActive2dId)]
      : all2dAxes;
    for (let i = 0; i < targets2d.length; i++) {
      const ax = targets2d[i];
      const v = view2d.get(ax.axes_id);
      if (!v) continue;
      const pb = ax.plot_box;
      const cx = pb.x + 0.5 * pb.width;
      const cy = pb.y + 0.5 * pb.height;
      const nextZx = Math.min(80, Math.max(0.2, v.zx * factor));
      const nextZy = Math.min(80, Math.max(0.2, v.zy * factor));
      const rx = nextZx / v.zx;
      const ry = nextZy / v.zy;
      v.tx = cx - (cx - v.tx) * rx;
      v.ty = cy - (cy - v.ty) * ry;
      v.zx = nextZx;
      v.zy = nextZy;
      apply2dTransform(ax.axes_id);
      if (i === targets2d.length - 1) update2dStatus(ax);
    }
    for (let i = 0; i < controllers3d.length; i++) {
      controllers3d[i].zoom(factor);
    }
    hideHover();
  }

  function resetAllViews() {
    for (const [id, v] of view2d.entries()) {
      v.zx = 1; v.zy = 1; v.tx = 0; v.ty = 0;
      apply2dTransform(id);
    }
    for (const c3 of controllers3d) c3.reset();
    hideHover();
    hideZoomBox();
    if (statusEl) statusEl.textContent = defaultHint;
  }

  root.addEventListener("pointerenter", function() { pointerInside = true; });
  root.addEventListener("pointerleave", function() { pointerInside = false; });

  document.addEventListener("keydown", function(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const active = document.activeElement;
    if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.tagName === "SELECT" || active.isContentEditable)) {
      return;
    }
    if (pointerInside || root.contains(active)) {
      if (e.key === "r" || e.key === "R") {
        resetAllViews();
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        zoomByFactor(1.35);
      } else if (e.key === "-") {
        e.preventDefault();
        zoomByFactor(1 / 1.35);
      }
    }
  });

  const zoomInBtn = root.querySelector('[data-mp-action="zoom-in"]');
  if (zoomInBtn) {
    zoomInBtn.addEventListener("click", function() { zoomByFactor(1.35); });
  }

  const zoomOutBtn = root.querySelector('[data-mp-action="zoom-out"]');
  if (zoomOutBtn) {
    zoomOutBtn.addEventListener("click", function() { zoomByFactor(1 / 1.35); });
  }

  const boxZoomBtn = root.querySelector('[data-mp-action="box-zoom"]');
  if (boxZoomBtn) {
    boxZoomBtn.addEventListener("click", function() {
      boxZoomMode = !boxZoomMode;
      boxZoomBtn.setAttribute("aria-pressed", boxZoomMode ? "true" : "false");
      stage.style.cursor = boxZoomMode ? "crosshair" : "";
    });
  }

  const resetBtn = root.querySelector('[data-mp-action="reset"]');
  if (resetBtn) {
    resetBtn.addEventListener("click", resetAllViews);
  }

  const xhairBtn = root.querySelector('[data-mp-action="crosshair"]');
  if (xhairBtn) {
    xhairBtn.addEventListener("click", function() {
      crosshairEnabled = !crosshairEnabled;
      xhairBtn.setAttribute("aria-pressed", crosshairEnabled ? "true" : "false");
      if (!crosshairEnabled) hideHover();
    });
  }

  function buildExportSvgString(include3dStatic) {
    const clone = svg.cloneNode(true);
    clone.removeAttribute("style");
    clone.removeAttribute("data-mp-svg");
    const zoomLayers = clone.querySelectorAll("[data-mp-zoom-layer]");
    for (let i = 0; i < zoomLayers.length; i++) zoomLayers[i].removeAttribute("transform");
    const dynGroups = clone.querySelectorAll("[data-mp-dyn-ax],[data-mp-dyn-grid]");
    for (let i = 0; i < dynGroups.length; i++) {
      while (dynGroups[i].firstChild) dynGroups[i].removeChild(dynGroups[i].firstChild);
    }
    const staticGroups = clone.querySelectorAll("[data-mp-static-ticks-x],[data-mp-static-ticks-y],[data-mp-static-grid]");
    for (let i = 0; i < staticGroups.length; i++) staticGroups[i].style.display = "";
    const hidden3d = clone.querySelectorAll("[data-mp-3d-svg]");
    for (let i = 0; i < hidden3d.length; i++) {
      hidden3d[i].style.display = include3dStatic ? "" : "none";
    }
    const serializer = new XMLSerializer();
    return serializer.serializeToString(clone);
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function() { URL.revokeObjectURL(url); }, 1500);
  }

  const dlSvgBtn = root.querySelector('[data-mp-action="download-svg"]');
  if (dlSvgBtn) {
    dlSvgBtn.addEventListener("click", function() {
      const svgText = buildExportSvgString(true);
      const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
      triggerBlobDownload(blob, "plotato.svg");
    });
  }

  const dlPngBtn = root.querySelector('[data-mp-action="download-png"]');
  if (dlPngBtn) {
    dlPngBtn.addEventListener("click", function() {
      const scale = Math.max(2, Math.min(3, window.devicePixelRatio || 2));
      const pxW = Math.max(1, Math.round((figW * 96 / 72) * scale));
      const pxH = Math.max(1, Math.round((figH * 96 / 72) * scale));
      const hasLive3d = controllers3d.length > 0;
      const svgText = buildExportSvgString(!hasLive3d);
      const svgBlob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
      const svgUrl = URL.createObjectURL(svgBlob);
      const img = new Image();
      img.onload = function() {
        try {
          const canvas = document.createElement("canvas");
          canvas.width = pxW;
          canvas.height = pxH;
          const ctx = canvas.getContext("2d");
          if (!ctx) return;
          ctx.fillStyle = meta.figure_facecolor || "#ffffff";
          ctx.fillRect(0, 0, pxW, pxH);
          ctx.drawImage(img, 0, 0, pxW, pxH);
          if (hasLive3d) {
            const canvases3d = stage.querySelectorAll("canvas[data-mp-3d-canvas]");
            for (let i = 0; i < canvases3d.length; i++) {
              const c3 = canvases3d[i];
              const axId = Number(c3.getAttribute("data-mp-3d-canvas"));
              const ax3 = all3dAxes.find(function(a) { return a.axes_id === axId; });
              if (ax3 && ax3.plot_box) {
                const pb = ax3.plot_box;
                ctx.drawImage(
                  c3,
                  (pb.x / figW) * pxW,
                  (pb.y / figH) * pxH,
                  (pb.width / figW) * pxW,
                  (pb.height / figH) * pxH
                );
              }
            }
          }
          if (canvas.toBlob) {
            canvas.toBlob(function(pngBlob) {
              if (pngBlob) triggerBlobDownload(pngBlob, "plotato.png");
            }, "image/png");
          } else {
            const a = document.createElement("a");
            a.href = canvas.toDataURL("image/png");
            a.download = "plotato.png";
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
          }
        } finally {
          URL.revokeObjectURL(svgUrl);
        }
      };
      img.onerror = function() { URL.revokeObjectURL(svgUrl); };
      img.src = svgUrl;
    });
  }"###;

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn write_scoped_svg_fragment_rewrites_ids_and_refs_without_touching_text_or_labels() {
        let input = concat!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\">",
            "<defs>",
            "<clipPath id=\"clip-ax-0\"><rect x=\"0\" y=\"0\" width=\"10\" height=\"10\"/></clipPath>",
            "<linearGradient id=\"cb-grad-0\"></linearGradient>",
            "<pattern id=\"hatch-slash-1\"></pattern>",
            "<radialGradient id=\"clip-ax-0-globe-ocean\"></radialGradient>",
            "</defs>",
            "<g clip-path=\"url(#clip-ax-0)\" data-mp-label=\"check url(#clip-ax-0)\">",
            "<rect fill=\"url(#cb-grad-0)\" stroke=\"url(#hatch-slash-1)\"/>",
            "<use href=\"#sym-a\" xlink:href=\"#sym-b\"/>",
            "<text x=\"1\" y=\"2\">id=\"clip-ax-0\" url(#cb-grad-0)</text>",
            "</g></svg>"
        );
        let mut out = String::new();
        write_scoped_svg_fragment(&mut out, input, "u42");

        assert!(out.contains("id=\"u42-clip-ax-0\""));
        assert!(out.contains("id=\"u42-cb-grad-0\""));
        assert!(out.contains("id=\"u42-hatch-slash-1\""));
        assert!(out.contains("id=\"u42-clip-ax-0-globe-ocean\""));
        assert!(out.contains("clip-path=\"url(#u42-clip-ax-0)\""));
        assert!(out.contains("fill=\"url(#u42-cb-grad-0)\""));
        assert!(out.contains("stroke=\"url(#u42-hatch-slash-1)\""));
        assert!(out.contains("href=\"#u42-sym-a\""));
        assert!(out.contains("xlink:href=\"#u42-sym-b\""));
        // Label attribute and text node must remain untouched
        assert!(out.contains("data-mp-label=\"check url(#clip-ax-0)\""));
        assert!(out.contains("<text x=\"1\" y=\"2\">id=\"clip-ax-0\" url(#cb-grad-0)</text>"));

        // Idempotent if already scoped
        let mut out2 = String::new();
        write_scoped_svg_fragment(&mut out2, &out, "u42");
        assert_eq!(out, out2);
    }

    #[test]
    fn find_clip_open_in_respects_limit_and_never_bleeds_into_later_axes() {
        let synthetic = concat!(
            "<rect x=\"10.00\" y=\"10.00\" width=\"50.00\" height=\"50.00\" fill=\"#fff\"/>\n",
            "<!-- axes 0 intentionally missing its clip group -->\n",
            "<rect x=\"80.00\" y=\"10.00\" width=\"50.00\" height=\"50.00\" fill=\"#fff\"/>\n",
            "<g clip-path=\"url(#clip-ax-1)\">\n<path d=\"M0,0\"/>\n</g>\n",
        );
        let ax1_pos = synthetic.find("x=\"80.00\"").unwrap();
        // Searching axes 0 bounded to `0..ax1_pos` must return None
        assert!(find_clip_open_in(synthetic, 0, ax1_pos, "clip-ax-0", 0).is_none());
        // Even with an unbounded limit, clip-ax-1 must never be matched as clip-ax-0
        assert!(find_clip_open_in(synthetic, 0, synthetic.len(), "clip-ax-0", 0).is_none());
        // Searching axes 1 finds clip-ax-1 cleanly
        assert!(find_clip_open_in(synthetic, ax1_pos, synthetic.len(), "clip-ax-1", 1).is_some());
    }

    fn extract_embedded_json(html: &str) -> serde_json::Value {
        let marker = "<script type=\"application/json\"";
        let start = html.find(marker).expect("missing application/json script");
        let gt = html[start..].find('>').expect("unclosed script tag") + start + 1;
        let end = html[gt..]
            .find("</script>")
            .expect("missing closing </script>")
            + gt;
        serde_json::from_str(&html[gt..end]).expect("valid embedded interaction JSON")
    }

    fn collect_dom_and_svg_ids(html: &str) -> Vec<String> {
        let mut ids = Vec::new();
        let bytes = html.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'<' {
                if html[i..].starts_with("<style")
                    && let Some(end) = html[i..].find("</style>")
                {
                    i += end + "</style>".len();
                    continue;
                }
                if html[i..].starts_with("<script")
                    && let Some(gt) = html[i..].find('>')
                {
                    let tag = &html[i..i + gt];
                    if let Some(id_pos) = tag.find(" id=\"") {
                        let rest = &tag[id_pos + 5..];
                        if let Some(q) = rest.find('"') {
                            ids.push(rest[..q].to_string());
                        }
                    }
                    if let Some(end) = html[i + gt..].find("</script>") {
                        i += gt + end + "</script>".len();
                        continue;
                    }
                }
                if let Some(gt) = html[i..].find('>') {
                    let tag = &html[i..i + gt];
                    let mut search = tag;
                    while let Some(id_pos) = search.find(" id=\"") {
                        let rest = &search[id_pos + 5..];
                        if let Some(q) = rest.find('"') {
                            ids.push(rest[..q].to_string());
                            search = &rest[q + 1..];
                        } else {
                            break;
                        }
                    }
                    i += gt + 1;
                    continue;
                }
            }
            i += 1;
        }
        ids
    }

    #[test]
    fn live_tick_js_helpers_emitted_in_interactive_and_embed_html() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 4.0, 2.0, 5.0],
            Some("Series A"),
        )
        .unwrap();
        fig.axes[0].config.grid_x = Some(true);
        fig.axes[0].config.grid_y = Some(true);

        let interactive = render_interactive_html_impl(&fig).expect("interactive html");
        let embed = render_embed_html_impl(&fig).expect("embed html");

        for (label, html) in [("interactive", &interactive), ("embed", &embed)] {
            for helper in [
                "function niceStep(",
                "function fmtNum(",
                "function computeNiceTicks(",
                "function computeDateTicks(",
                "function formatStrftime(",
                "function updateDynamicTicks(",
            ] {
                assert!(
                    html.contains(helper),
                    "{label} HTML missing live tick JS helper `{helper}`"
                );
            }
            assert!(
                html.contains("data-mp-static-ticks-x=\"0\""),
                "{label} HTML missing static X ticks wrapper"
            );
            assert!(
                html.contains("data-mp-static-ticks-y=\"0\""),
                "{label} HTML missing static Y ticks wrapper"
            );
            assert!(
                html.contains("class=\"mp-dyn-ticks\" data-mp-dyn-ax=\"0\""),
                "{label} HTML missing dynamic ticks SVG overlay group"
            );
            assert!(
                html.contains("data-mp-static-grid=\"0\""),
                "{label} HTML missing static grid wrapper"
            );
            assert!(
                html.contains("class=\"mp-dyn-grid\" data-mp-dyn-grid=\"0\""),
                "{label} HTML missing dynamic grid SVG overlay group"
            );
        }
    }

    #[test]
    fn datetime_axis_metadata_serialized_in_embed_json() {
        let mut fig = FigureSpec::subplots(1, 1);
        let t0 = 1_704_067_200.0; // 2024-01-01 00:00:00 UTC
        fig.add_line(
            0,
            vec![t0, t0 + 86400.0, t0 + 2.0 * 86400.0, t0 + 3.0 * 86400.0],
            vec![10.0, 12.5, 11.0, 14.0],
            Some("Temperature"),
        )
        .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xscale = ScaleKind::DateTime;
        ax.config.x_formatter = Some(FormatterSpec::DateTime {
            format: Some("%b %d %H:%M".to_string()),
            tz_offset_secs: 3600,
        });
        ax.config.x_tick_loc = Some(Side::Top);
        ax.config.y_tick_loc = Some(Side::Right);
        ax.config.x_color = Some(Color::from_hex("#1F4E79").unwrap());
        ax.config.tick_label_size_x = Some(9.5);

        let embed = render_embed_html_impl(&fig).expect("datetime embed html");
        let payload = extract_embedded_json(&embed);
        let ax0 = &payload["axes"][0];

        assert_eq!(ax0["xscale"]["kind"], "datetime");
        assert_eq!(ax0["yscale"]["kind"], "linear");
        assert_eq!(ax0["x_date_fmt"], "%b %d %H:%M");
        assert_eq!(ax0["x_tz_offset"], 3600);
        assert_eq!(ax0["y_tz_offset"], 0);
        assert!(ax0["y_date_fmt"].is_null());
        assert_eq!(ax0["x_tick_color"], "#1f4e79");
        assert_eq!(ax0["x_tick_font_size"], 9.5);
        assert!(
            !ax0["x_tick_font_family"]
                .as_str()
                .unwrap_or_default()
                .is_empty()
        );
        assert_eq!(ax0["x_tick_side"], "top");
        assert_eq!(ax0["y_tick_side"], "right");
        assert_eq!(ax0["show_x_ticklabels"], true);
        assert_eq!(ax0["show_y_ticklabels"], true);
        assert_eq!(ax0["dynamic_ticks"], true);
        assert!(ax0["tick_geom"].is_object());
    }

    #[test]
    fn dual_render_embed_html_has_zero_duplicate_ids_with_dynamic_ticks() {
        use std::collections::HashSet;

        let mut fig1 = FigureSpec::subplots(1, 1);
        let t0 = 1_704_067_200.0;
        fig1.add_line(
            0,
            vec![t0, t0 + 3600.0, t0 + 7200.0],
            vec![1.0, 10.0, 100.0],
            Some("LogDate"),
        )
        .unwrap();
        fig1.axes[0].config.xscale = ScaleKind::DateTime;
        fig1.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
        fig1.axes[0].config.grid_x = Some(true);
        fig1.axes[0].config.grid_y = Some(true);

        let mut fig2 = FigureSpec::subplots(1, 2);
        fig2.add_line(0, vec![0.0, 5.0, 10.0], vec![2.0, 4.0, 3.0], Some("A"))
            .unwrap();
        fig2.add_line(1, vec![0.0, 5.0, 10.0], vec![1.0, 3.0, 5.0], Some("B"))
            .unwrap();
        fig2.axes[0].config.grid_x = Some(true);
        fig2.axes[1].config.grid_y = Some(true);

        let embed1 = render_embed_html_impl(&fig1).expect("first embed");
        let embed2 = render_embed_html_impl(&fig2).expect("second embed");
        let combined = format!("{embed1}\n{embed2}");

        assert!(!combined.contains("id=\"clip-ax-"));
        assert!(!combined.contains("url(#clip-ax-"));

        let ids = collect_dom_and_svg_ids(&combined);
        assert!(ids.len() >= 6, "expected multiple scoped IDs, got {ids:?}");
        let mut seen = HashSet::new();
        for id in &ids {
            assert!(
                seen.insert(id.as_str()),
                "duplicate DOM/SVG id `{id}` collided across dual render_embed_html() embeds"
            );
        }
    }

    fn assert_js_delimiters_balanced(js: &str) {
        let mut stack: Vec<char> = Vec::new();
        let bytes = js.as_bytes();
        let mut i = 0usize;
        let mut in_single = false;
        let mut in_double = false;
        let mut in_line_comment = false;
        let mut in_block_comment = false;
        let mut prev_non_ws = '\0';

        while i < bytes.len() {
            let ch = bytes[i] as char;
            if in_line_comment {
                if ch == '\n' {
                    in_line_comment = false;
                }
                i += 1;
                continue;
            }
            if in_block_comment {
                if ch == '*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }
            if in_single {
                if ch == '\\' {
                    i += 2;
                    continue;
                }
                if ch == '\'' {
                    in_single = false;
                    prev_non_ws = '\'';
                }
                i += 1;
                continue;
            }
            if in_double {
                if ch == '\\' {
                    i += 2;
                    continue;
                }
                if ch == '"' {
                    in_double = false;
                    prev_non_ws = '"';
                }
                i += 1;
                continue;
            }
            if ch == '/' && i + 1 < bytes.len() {
                let next = bytes[i + 1] as char;
                if next == '/' {
                    in_line_comment = true;
                    i += 2;
                    continue;
                }
                if next == '*' {
                    in_block_comment = true;
                    i += 2;
                    continue;
                }
                // Regex literal after operator/delimiter/keyword separator
                if matches!(
                    prev_non_ws,
                    '\0' | '(' | '[' | '{' | ',' | ';' | ':' | '=' | '?' | '!' | '&' | '|' | '~'
                ) {
                    i += 1;
                    let mut in_class = false;
                    while i < bytes.len() {
                        let rc = bytes[i] as char;
                        if rc == '\\' {
                            i += 2;
                            continue;
                        }
                        if rc == '[' {
                            in_class = true;
                        } else if rc == ']' {
                            in_class = false;
                        } else if rc == '/' && !in_class {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    prev_non_ws = '/';
                    continue;
                }
            }
            match ch {
                '\'' => in_single = true,
                '"' => in_double = true,
                '{' | '(' | '[' => stack.push(ch),
                '}' => assert_eq!(stack.pop(), Some('{'), "unmatched `}}` in JS"),
                ')' => assert_eq!(stack.pop(), Some('('), "unmatched `)` in JS"),
                ']' => assert_eq!(stack.pop(), Some('['), "unmatched `]` in JS"),
                _ => {}
            }
            if !ch.is_ascii_whitespace() {
                prev_non_ws = ch;
            }
            i += 1;
        }
        assert!(!in_single, "unterminated single-quoted string in JS");
        assert!(!in_double, "unterminated double-quoted string in JS");
        assert!(!in_block_comment, "unterminated block comment in JS");
        assert!(stack.is_empty(), "unclosed delimiters in JS: {stack:?}");
    }

    #[test]
    fn embed_html_includes_touch_controls_multitouch_pinch_and_balanced_js() {
        let mut fig2d = FigureSpec::subplots(1, 1);
        fig2d
            .add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Wave"))
            .unwrap();
        let embed2d = render_embed_html_impl(&fig2d).expect("2D embed html");

        let mut fig3d = FigureSpec::subplots(1, 1);
        fig3d.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
        let embed3d = render_embed_html_impl(&fig3d).expect("3D embed html");

        for (label, html) in [("2D", &embed2d), ("3D", &embed3d)] {
            for needle in [
                "data-mp-action=\"zoom-in\"",
                "data-mp-action=\"zoom-out\"",
                "pointer: coarse",
                "touch-action: none",
                "pointercancel",
                "active2dPointers",
                "pinch2d",
                "active3dPointers",
                "pinch3d",
                "function inspect2dAt(",
                "function zoomByFactor(",
                "isCoarsePointer",
            ] {
                assert!(
                    html.contains(needle),
                    "{label} embed HTML missing touch feature `{needle}`"
                );
            }
        }

        assert_js_delimiters_balanced(INTERACTIVE_JS);
    }
}
