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
    ScaleKind, SeriesSpec, Side, TickLoc, compute_box_stats, compute_hexbin, compute_histogram,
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
use std::borrow::Cow;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// Options controlling embeddable HTML fragment generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbedHtmlOptions {
    /// When `true` (default), inline the interactive JS runtime (idempotently defining
    /// `window.__plotatoInitEmbed`) and invoke it for this figure. When `false`, omit the
    /// shared runtime JS and emit only a lightweight `window.__plotatoInitEmbed(...)` call
    /// (for pages that include [`embed_runtime_js()`] once in `<head>` or a shared `<script>`).
    pub include_js: bool,
    /// Optional stage/container background color override. When `None`, uses
    /// `layout.theme.figure_facecolor`. Transparent colors (`alpha <= 0.0`) emit
    /// CSS `transparent` instead of `#000000`.
    pub facecolor: Option<Color>,
    /// When `true`, enable interactive linked cross-panel brushing by default so
    /// box/lasso selections in one subplot highlight matching point indices across
    /// all matching-length series in other subplots.
    pub linked_brush: bool,
}

impl Default for EmbedHtmlOptions {
    fn default() -> Self {
        Self {
            include_js: true,
            facecolor: None,
            linked_brush: false,
        }
    }
}

/// Return the shared zero-dependency JavaScript runtime defining `window.__plotatoInitEmbed`.
pub fn embed_runtime_js() -> &'static str {
    INTERACTIVE_JS
}

fn color_to_css(c: Color) -> String {
    if c.a <= 0.0 {
        "transparent".to_string()
    } else if c.a < 1.0 {
        let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u8;
        format!("rgba({r}, {g}, {b}, {:.3})", c.a.clamp(0.0, 1.0))
    } else {
        c.to_svg_rgb()
    }
}

const MAX_HOVER_POINTS: usize = 2000;
const MAX_SURFACE_CELLS: usize = 10_000;
const MAX_SCATTER_3D_POINTS: usize = 5000;
const MAX_MESH_3D_TRIS: usize = 12_000;
const MAX_LINE_3D_POINTS: usize = 10_000;

static INSTANCE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Serialize)]
struct InteractionPayload {
    container_id: String,
    figure_width_pt: f64,
    figure_height_pt: f64,
    figure_facecolor: String,
    linked_brush: bool,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    point_indices: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_points: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    orig_len: Option<usize>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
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
    #[serde(skip_serializing_if = "Option::is_none")]
    camera: Option<CameraMeta>,
    series_2d: Vec<SeriesHoverMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ticks_3d: Option<Ticks3DMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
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
    render_embed_html_with_options_impl(spec, &EmbedHtmlOptions::default())
}

/// Render a `FigureSpec` into an embeddable HTML fragment with explicit [`EmbedHtmlOptions`].
pub fn render_embed_html_with_options_impl(
    spec: &FigureSpec,
    options: &EmbedHtmlOptions,
) -> Result<String, WasmError> {
    let layout = solve_layout(spec)?;
    render_embed_html_with_options_and_layout_impl(spec, &layout, options)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` into a self-contained, collision-free
/// embeddable HTML fragment.
pub fn render_embed_html_with_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, WasmError> {
    render_embed_html_with_options_and_layout_impl(spec, layout, &EmbedHtmlOptions::default())
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` and explicit [`EmbedHtmlOptions`].
pub fn render_embed_html_with_options_and_layout_impl(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &EmbedHtmlOptions,
) -> Result<String, WasmError> {
    let eff_layout: Cow<'_, LayoutResult> = if let Some(fc) = options.facecolor {
        let mut cloned = layout.clone();
        cloned.theme.figure_facecolor = fc;
        Cow::Owned(cloned)
    } else {
        Cow::Borrowed(layout)
    };
    let raw_svg = render_svg_with_layout(spec, &eff_layout)?;
    let uid = make_unique_container_id(spec, &eff_layout);

    let payload = extract_metadata(spec, &eff_layout, &uid, options.linked_brush)?;
    let annotated_svg = annotate_and_scope_svg(spec, &eff_layout, &raw_svg, &uid)?;

    let raw_json = serde_json::to_string(&payload)?;
    let safe_json = escape_json_for_html_script(&raw_json);

    let count_2d = payload.axes.iter().filter(|a| !a.is_3d).count();
    let has_2d = count_2d > 0;
    let has_3d = payload.axes.iter().any(|a| a.is_3d);

    Ok(build_embed_fragment(
        &uid,
        spec,
        &eff_layout,
        &annotated_svg,
        &safe_json,
        has_2d,
        has_3d,
        count_2d > 1,
        options,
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
    linked_brush: bool,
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
        linked_brush,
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
                    project_geo_hover_meta(&mut meta, *projection, *center_lon);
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

fn project_geo_hover_meta(meta: &mut SeriesHoverMeta, proj: GeoProjection, center_lon: f64) {
    let mut new_pts = Vec::with_capacity(meta.points.len());
    let mut new_idx = Vec::with_capacity(meta.points.len());
    let mut any_dropped = false;
    for (pos, &[lon, lat]) in meta.points.iter().enumerate() {
        let orig_i = meta
            .point_indices
            .as_ref()
            .and_then(|v| v.get(pos).copied())
            .unwrap_or(pos);
        if let Some(p) = project_lonlat_shifted(lon, lat, proj, center_lon) {
            new_pts.push(p);
            new_idx.push(orig_i);
        } else {
            any_dropped = true;
        }
    }
    if any_dropped || meta.point_indices.is_some() {
        meta.point_indices = Some(new_idx);
    }
    meta.points = new_pts;
}

fn sample_xy_pairs_with_indices(
    x: &[f64],
    y: &[f64],
    max_pts: usize,
) -> (Vec<[f64; 2]>, Option<Vec<usize>>, Option<usize>) {
    let n = x.len().min(y.len());
    if n == 0 || max_pts == 0 {
        return (Vec::new(), None, None);
    }
    if n <= max_pts {
        let mut pts = Vec::with_capacity(n);
        let mut idxs = Vec::with_capacity(n);
        let mut skipped = false;
        for i in 0..n {
            if x[i].is_finite() && y[i].is_finite() {
                pts.push([x[i], y[i]]);
                idxs.push(i);
            } else {
                skipped = true;
            }
        }
        if skipped {
            let total = pts.len();
            return (pts, Some(idxs), Some(total));
        }
        return (pts, None, None);
    }

    let total_finite = (0..n)
        .filter(|&i| x[i].is_finite() && y[i].is_finite())
        .count();
    let mut pts = Vec::with_capacity(max_pts);
    let mut idxs = Vec::with_capacity(max_pts);
    for idx in sampled_indices(n, max_pts) {
        if x[idx].is_finite() && y[idx].is_finite() {
            pts.push([x[idx], y[idx]]);
            idxs.push(idx);
        }
    }
    (pts, Some(idxs), Some(total_finite))
}

fn make_hover_meta_xy(
    series_idx: usize,
    label: &Option<String>,
    color: String,
    x: &[f64],
    y: &[f64],
) -> SeriesHoverMeta {
    let n = x.len().min(y.len());
    let (points, point_indices, total_points) =
        sample_xy_pairs_with_indices(x, y, MAX_HOVER_POINTS);
    let orig_len = (n != points.len()).then_some(n);
    SeriesHoverMeta {
        series_idx,
        label: label.clone(),
        color,
        points,
        point_indices,
        total_points,
        orig_len,
    }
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
        } => Some(make_hover_meta_xy(
            series_idx,
            label,
            color.to_svg_rgb(),
            x,
            y,
        )),
        SeriesSpec::Scatter {
            x,
            y,
            label,
            color,
            source_len,
            source_indices,
            ..
        } => {
            let mut meta = make_hover_meta_xy(series_idx, label, color.to_svg_rgb(), x, y);
            if let Some(src_idxs) = source_indices {
                let mapped: Vec<usize> = match meta.point_indices {
                    Some(local_idxs) => local_idxs
                        .into_iter()
                        .map(|i| src_idxs.get(i).copied().unwrap_or(i))
                        .collect(),
                    None => (0..meta.points.len())
                        .map(|i| src_idxs.get(i).copied().unwrap_or(i))
                        .collect(),
                };
                meta.point_indices = Some(mapped);
            }
            let eff_orig_len = source_len.unwrap_or_else(|| x.len().min(y.len()));
            meta.orig_len = (eff_orig_len != meta.points.len()).then_some(eff_orig_len);
            Some(meta)
        }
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
            let mut idxs = Vec::with_capacity(n.min(MAX_HOVER_POINTS));
            let ids = sampled_indices(n, MAX_HOVER_POINTS);
            let mut skipped = n > MAX_HOVER_POINTS;
            for i in ids {
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + heights[i];
                let p = positions[i];
                if p.is_finite() && top.is_finite() {
                    pts.push(if *horizontal { [top, p] } else { [p, top] });
                    idxs.push(i);
                } else {
                    skipped = true;
                }
            }
            let orig_len = (n != pts.len()).then_some(n);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                point_indices: skipped.then_some(idxs),
                total_points: skipped.then_some(n),
                orig_len,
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
                point_indices: None,
                total_points: None,
                orig_len: None,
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
                point_indices: None,
                total_points: None,
                orig_len: None,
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
                point_indices: None,
                total_points: None,
                orig_len: None,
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
            Some(make_hover_meta_xy(
                series_idx,
                label,
                color.to_svg_rgb(),
                x,
                &ym,
            ))
        }
        SeriesSpec::ErrorBar {
            x, y, color, label, ..
        }
        | SeriesSpec::Quiver {
            x, y, color, label, ..
        }
        | SeriesSpec::Barbs {
            x, y, color, label, ..
        } => Some(make_hover_meta_xy(
            series_idx,
            label,
            color.to_svg_rgb(),
            x,
            y,
        )),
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
            Some(make_hover_meta_xy(
                series_idx,
                label,
                col.to_svg_rgb(),
                x,
                y,
            ))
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
            let total_cells = cells.len();
            let ids = sampled_indices(total_cells, MAX_HOVER_POINTS);
            let mut pts = Vec::with_capacity(ids.len());
            let mut idxs = Vec::with_capacity(ids.len());
            let mut skipped = total_cells > MAX_HOVER_POINTS;
            for i in ids {
                let c = &cells[i];
                if c.cx.is_finite() && c.cy.is_finite() {
                    pts.push([c.cx, c.cy]);
                    idxs.push(i);
                } else {
                    skipped = true;
                }
            }
            let col = spec.resolve_colormap(colormap)?.sample(0.6);
            let orig_len = (total_cells != pts.len()).then_some(total_cells);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: col.to_svg_rgb(),
                points: pts,
                point_indices: skipped.then_some(idxs),
                total_points: skipped.then_some(total_cells),
                orig_len,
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
            Some(make_hover_meta_xy(
                series_idx,
                label,
                col.to_svg_rgb(),
                x,
                y,
            ))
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
            let mut idxs = Vec::with_capacity(total_pts.min(MAX_HOVER_POINTS));
            let sampled = total_pts > MAX_HOVER_POINTS;
            if !sampled {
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
                        idxs.push(idx);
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
            let orig_len = (total_pts != all_pts.len()).then_some(total_pts);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: resolved_color.to_svg_rgb(),
                points: all_pts,
                point_indices: sampled.then_some(idxs),
                total_points: sampled.then_some(total_pts),
                orig_len,
            })
        }
        SeriesSpec::Pie { .. }
        | SeriesSpec::Image { .. }
        | SeriesSpec::GeoRaster { .. }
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

fn detect_regular_tri_grid(n_verts: usize, indices: &[[u32; 3]]) -> Option<(usize, usize)> {
    if n_verts < 4 || indices.is_empty() || !indices.len().is_multiple_of(2) {
        return None;
    }
    let cells = indices.len() / 2;
    let sum = (n_verts + 1).checked_sub(cells)?;
    let disc = (sum as u128)
        .checked_mul(sum as u128)?
        .checked_sub(4u128 * (n_verts as u128))?;
    let root = (disc as f64).sqrt().round() as u128;
    if root * root != disc {
        return None;
    }
    let root_u = usize::try_from(root).ok()?;
    if sum < root_u || !(sum - root_u).is_multiple_of(2) {
        return None;
    }
    let a = (sum - root_u) / 2;
    let b = (sum + root_u) / 2;
    if a < 2 || b < 2 || a.checked_mul(b) != Some(n_verts) {
        return None;
    }
    for (nr, nc) in [(a, b), (b, a)] {
        let cell_cols = nc - 1;
        let mut ok = true;
        for r in 0..(nr - 1) {
            for c in 0..cell_cols {
                let v00 = (r * nc + c) as u32;
                let v01 = (r * nc + c + 1) as u32;
                let v10 = ((r + 1) * nc + c) as u32;
                let v11 = ((r + 1) * nc + c + 1) as u32;
                let base = 2 * (r * cell_cols + c);
                for tri in [indices[base], indices[base + 1]] {
                    if !tri
                        .iter()
                        .all(|&v| v == v00 || v == v01 || v == v10 || v == v11)
                    {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return Some((nr, nc));
        }
    }
    None
}

fn decimate_mesh_vertex_cluster(
    src_verts: &[[f32; 3]],
    idx_map: &[u32],
    indices: &[[u32; 3]],
    vertex_colors: Option<&[Color]>,
    face_color: Color,
    max_tris: usize,
) -> (Vec<[f32; 3]>, Vec<Tri3DMeta>) {
    use std::collections::HashMap;
    let mut k: u32 = ((max_tris as f64 / 2.0).sqrt().floor() as u32).clamp(4, 96);

    loop {
        let kf = (k - 1) as f32;
        let mut cell_to_new: HashMap<(u32, u32, u32), usize> = HashMap::new();
        let mut sum_pos: Vec<[f64; 3]> = Vec::new();
        let mut sum_col: Vec<[f64; 4]> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        let mut old_to_new = vec![u32::MAX; src_verts.len()];

        for (old_vi, &mapped) in idx_map.iter().enumerate() {
            if mapped == u32::MAX {
                continue;
            }
            let p = src_verts[mapped as usize];
            let ix = ((p[0] + 0.5).clamp(0.0, 1.0) * kf).round() as u32;
            let iy = ((p[1] + 0.5).clamp(0.0, 1.0) * kf).round() as u32;
            let iz = ((p[2] + 0.5).clamp(0.0, 1.0) * kf).round() as u32;
            let cid = *cell_to_new.entry((ix, iy, iz)).or_insert_with(|| {
                let id = sum_pos.len();
                sum_pos.push([0.0; 3]);
                sum_col.push([0.0; 4]);
                counts.push(0);
                id
            });
            sum_pos[cid][0] += f64::from(p[0]);
            sum_pos[cid][1] += f64::from(p[1]);
            sum_pos[cid][2] += f64::from(p[2]);
            let c = vertex_colors
                .and_then(|vc| vc.get(old_vi).copied())
                .unwrap_or(face_color);
            sum_col[cid][0] += f64::from(c.r);
            sum_col[cid][1] += f64::from(c.g);
            sum_col[cid][2] += f64::from(c.b);
            sum_col[cid][3] += f64::from(c.a);
            counts[cid] += 1;
            old_to_new[mapped as usize] = cid as u32;
        }

        let new_verts: Vec<[f32; 3]> = sum_pos
            .iter()
            .zip(counts.iter())
            .map(|(s, &n)| {
                let inv = 1.0 / f64::from(n.max(1));
                [
                    (s[0] * inv) as f32,
                    (s[1] * inv) as f32,
                    (s[2] * inv) as f32,
                ]
            })
            .collect();
        let new_cols: Vec<Color> = sum_col
            .iter()
            .zip(counts.iter())
            .map(|(s, &n)| {
                let inv = 1.0 / f64::from(n.max(1));
                Color::rgba(
                    (s[0] * inv) as f32,
                    (s[1] * inv) as f32,
                    (s[2] * inv) as f32,
                    (s[3] * inv) as f32,
                )
            })
            .collect();

        let mut tris = Vec::with_capacity(indices.len().min(max_tris));
        for &[a, b, c] in indices {
            let (Some(&ma), Some(&mb), Some(&mc)) = (
                idx_map.get(a as usize),
                idx_map.get(b as usize),
                idx_map.get(c as usize),
            ) else {
                continue;
            };
            if ma == u32::MAX || mb == u32::MAX || mc == u32::MAX {
                continue;
            }
            let na = old_to_new[ma as usize];
            let nb = old_to_new[mb as usize];
            let nc = old_to_new[mc as usize];
            if na == u32::MAX
                || nb == u32::MAX
                || nc == u32::MAX
                || na == nb
                || nb == nc
                || nc == na
            {
                continue;
            }
            let c0 = new_cols[na as usize];
            let c1 = new_cols[nb as usize];
            let c2 = new_cols[nc as usize];
            let avg = Color::rgba(
                (c0.r + c1.r + c2.r) / 3.0,
                (c0.g + c1.g + c2.g) / 3.0,
                (c0.b + c1.b + c2.b) / 3.0,
                (c0.a + c1.a + c2.a) / 3.0,
            );
            tris.push(Tri3DMeta {
                i: [na, nb, nc],
                c: avg.to_svg_rgb(),
            });
        }

        if tris.len() <= max_tris || k <= 4 {
            return (new_verts, tris);
        }
        k = ((k as f64) * 0.75).floor().max(4.0) as u32;
    }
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
            if indices.len() > MAX_MESH_3D_TRIS
                && let Some((nr, nc)) = detect_regular_tri_grid(src_verts.len(), indices)
            {
                // Preserve full connected regular-grid topology & exact boundaries while keeping <= MAX_MESH_3D_TRIS
                let max_cells = (MAX_MESH_3D_TRIS / 2).max(1) as f64;
                let aspect = ((nc - 1) as f64) / ((nr - 1) as f64);
                let target_r = ((max_cells / aspect).sqrt().floor() as usize + 1).clamp(2, nr);
                let target_c =
                    ((max_cells / ((target_r - 1) as f64)).floor() as usize + 1).clamp(2, nc);
                let row_ids = sampled_indices(nr, target_r);
                let col_ids = sampled_indices(nc, target_c);
                let sr = row_ids.len();
                let sc = col_ids.len();

                let mut vertices = Vec::with_capacity(sr * sc);
                let mut v_idx_grid = vec![u32::MAX; sr * sc];
                let mut col_grid = vec![*face_color; sr * sc];

                for (ri, &r) in row_ids.iter().enumerate() {
                    for (ci, &c) in col_ids.iter().enumerate() {
                        let src_i = r * nc + c;
                        let v = src_verts[src_i];
                        if let Some(p) = to_norm(v[0], v[1], v[2]) {
                            let vi = vertices.len() as u32;
                            vertices.push(p);
                            v_idx_grid[ri * sc + ci] = vi;
                            if let Some(vc) = vertex_colors
                                && let Some(&cc) = vc.get(src_i)
                            {
                                col_grid[ri * sc + ci] = cc;
                            }
                        }
                    }
                }

                let mut tris = Vec::with_capacity(2 * (sr - 1) * (sc - 1));
                for ri in 0..(sr - 1) {
                    for ci in 0..(sc - 1) {
                        let g00 = ri * sc + ci;
                        let g01 = ri * sc + (ci + 1);
                        let g10 = (ri + 1) * sc + ci;
                        let g11 = (ri + 1) * sc + (ci + 1);
                        let (i00, i01, i10, i11) = (
                            v_idx_grid[g00],
                            v_idx_grid[g01],
                            v_idx_grid[g10],
                            v_idx_grid[g11],
                        );
                        if i00 == u32::MAX || i01 == u32::MAX || i10 == u32::MAX || i11 == u32::MAX
                        {
                            continue;
                        }
                        let avg3 = |a: Color, b: Color, c: Color| {
                            Color::rgba(
                                (a.r + b.r + c.r) / 3.0,
                                (a.g + b.g + c.g) / 3.0,
                                (a.b + b.b + c.b) / 3.0,
                                (a.a + b.a + c.a) / 3.0,
                            )
                            .to_svg_rgb()
                        };
                        tris.push(Tri3DMeta {
                            i: [i00, i01, i11],
                            c: avg3(col_grid[g00], col_grid[g01], col_grid[g11]),
                        });
                        tris.push(Tri3DMeta {
                            i: [i00, i11, i10],
                            c: avg3(col_grid[g00], col_grid[g11], col_grid[g10]),
                        });
                    }
                }
                return Ok(Some(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh { vertices, tris },
                }));
            }

            let mut vertices = Vec::with_capacity(src_verts.len());
            let mut idx_map = vec![u32::MAX; src_verts.len()];
            for (k, v) in src_verts.iter().enumerate() {
                if let Some(p) = to_norm(v[0], v[1], v[2]) {
                    idx_map[k] = vertices.len() as u32;
                    vertices.push(p);
                }
            }
            if indices.len() > MAX_MESH_3D_TRIS {
                let (dec_verts, dec_tris) = decimate_mesh_vertex_cluster(
                    &vertices,
                    &idx_map,
                    indices,
                    vertex_colors.as_deref(),
                    *face_color,
                    MAX_MESH_3D_TRIS,
                );
                return Ok(Some(Series3DMeta {
                    series_idx,
                    alpha: *alpha,
                    basemap: false,
                    cull_backface: false,
                    hemisphere_cull: false,
                    data: Series3DKind::Mesh {
                        vertices: dec_verts,
                        tris: dec_tris,
                    },
                }));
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
            // Split into contiguous finite runs BEFORE downsampling so NaN breaks are never bridged.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut run_start: Option<usize> = None;
            for i in 0..n {
                if to_norm(x[i], y[i], z[i]).is_some() {
                    if run_start.is_none() {
                        run_start = Some(i);
                    }
                } else if let Some(s) = run_start.take() {
                    runs.push((s, i));
                }
            }
            if let Some(s) = run_start {
                runs.push((s, n));
            }
            let total_finite: usize = runs.iter().map(|&(a, b)| b - a).sum();
            let mut points = Vec::with_capacity(total_finite.min(MAX_LINE_3D_POINTS));
            let mut segments = Vec::new();

            for &(start, end) in &runs {
                let run_len = end - start;
                let budget = if total_finite <= MAX_LINE_3D_POINTS {
                    run_len
                } else {
                    let min_pts = run_len.min(2);
                    let prop = (((run_len as f64) / (total_finite as f64))
                        * (MAX_LINE_3D_POINTS as f64))
                        .floor() as usize;
                    prop.max(min_pts).min(run_len)
                };
                let mut prev_idx: Option<u32> = None;
                for rel in sampled_indices(run_len, budget) {
                    let i = start + rel;
                    if let Some(p) = to_norm(x[i], y[i], z[i]) {
                        let cur_idx = points.len() as u32;
                        points.push(p);
                        if let Some(p_idx) = prev_idx {
                            segments.push([p_idx, cur_idx]);
                        }
                        prev_idx = Some(cur_idx);
                    }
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
        | SeriesSpec::GeoRaster { zorder, .. }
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
                schema_version: spec.schema_version,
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
                text_mode: spec.text_mode,
                typst_preamble: spec.typst_preamble.clone(),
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
    let bg_css = color_to_css(layout.theme.figure_facecolor);

    let mut out = String::with_capacity(fragment.len() + 256);
    let _ = writeln!(
        out,
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{escaped_title}</title>\n</head>\n<body style=\"margin:0;padding:12px;background:{bg_css};\">"
    );
    out.push_str(fragment);
    if !fragment.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("</body>\n</html>\n");
    out
}

#[allow(clippy::too_many_arguments)]
fn build_embed_fragment(
    uid: &str,
    spec: &FigureSpec,
    layout: &LayoutResult,
    annotated_svg: &str,
    safe_json: &str,
    has_2d: bool,
    has_3d: bool,
    has_multi_2d: bool,
    options: &EmbedHtmlOptions,
) -> String {
    let embed_id = format!("plotato-embed-{uid}");
    let fig_w = layout.figure_width_pt;
    let fig_h = layout.figure_height_pt;
    let max_w_px = (fig_w * 96.0 / 72.0).max(320.0);
    let bg_color = options.facecolor.unwrap_or(layout.theme.figure_facecolor);
    let bg_css = color_to_css(bg_color);
    let wrapper_bg_rule = if options.facecolor.is_some() {
        format!("\n  background: {bg_css};")
    } else {
        String::new()
    };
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
    let hud_bg = if dark {
        "rgba(22, 27, 34, 0.82)"
    } else {
        "rgba(255, 255, 255, 0.86)"
    };
    let css_3d = if has_3d {
        format!(
            r#"#{embed_id} .mp-3d-canvas {{
  position: absolute;
  z-index: 4;
  cursor: grab;
  touch-action: none;
}}
#{embed_id} .mp-3d-canvas:active {{
  cursor: grabbing;
}}
#{embed_id} .mp-3d-hud {{
  position: absolute;
  z-index: 6;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 2px 7px;
  background: {hud_bg};
  color: {ui_text};
  border: 1px solid {ui_border};
  border-radius: 999px;
  font-size: 10px;
  line-height: 1.3;
  font-variant-numeric: tabular-nums;
  box-shadow: {tooltip_shadow};
  pointer-events: auto;
  backdrop-filter: blur(4px);
}}
#{embed_id} .mp-3d-hud-reset {{
  appearance: none;
  border: 1px solid {ui_border};
  background: {ui_btn_bg};
  color: {ui_text};
  border-radius: 999px;
  padding: 1px 6px;
  font-size: 10px;
  font-weight: 500;
  cursor: pointer;
}}
#{embed_id} .mp-3d-hud-reset:hover {{
  background: {ui_btn_hover};
  border-color: {ui_accent};
}}
"#
        )
    } else {
        String::new()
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
  color: {ui_text};{wrapper_bg_rule}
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
  background: {bg_css};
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
  background: {bg_css};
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
#{embed_id} [data-mp-zoom-layer] path,
#{embed_id} [data-mp-zoom-layer] line {{
  vector-effect: non-scaling-stroke;
}}
#{embed_id} .mp-dyn-ticks,
#{embed_id} .mp-dyn-grid {{
  pointer-events: none;
}}
#{embed_id} svg .plotato-lasso {{
  fill: {zoom_fill};
  stroke: {ui_accent};
  stroke-width: 1.4;
  stroke-dasharray: 4 3;
  pointer-events: none;
}}
#{embed_id} svg .plotato-brush-highlights {{
  pointer-events: none;
}}
#{embed_id} svg .plotato-brush-point {{
  vector-effect: non-scaling-stroke;
}}
#{embed_id} svg [data-mp-brush-dimmed="1"] {{
  opacity: 0.2;
}}
{css_3d}</style>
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
        let link_btn = if has_multi_2d || options.linked_brush {
            let pressed = if options.linked_brush {
                "true"
            } else {
                "false"
            };
            format!(
                "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"linked-brush\" aria-pressed=\"{pressed}\" title=\"Toggle linked cross-panel brushing\">Link</button>"
            )
        } else {
            String::new()
        };
        format!(
            "<button type=\"button\" class=\"mp-btn\" data-mp-action=\"box-zoom\" aria-pressed=\"false\" title=\"Box zoom (or Shift+drag)\">Box Zoom</button>\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"box-select\" aria-pressed=\"false\" title=\"Box select points\">Box Select</button>\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"lasso\" aria-pressed=\"false\" title=\"Freehand lasso selection\">Lasso</button>\
             {link_btn}\
             <button type=\"button\" class=\"mp-btn\" data-mp-action=\"clear-selection\" style=\"display:none;\" title=\"Clear active selection (Esc)\">Clear</button>"
        )
    } else {
        String::new()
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
    let embed_id_json = escape_json_for_html_script(
        &serde_json::to_string(&embed_id).unwrap_or_else(|_| format!("\"{embed_id}\"")),
    );
    if options.include_js {
        out.push_str("<script>\n(function(){if(!window.__plotatoInitEmbed){\n");
        out.push_str(INTERACTIVE_JS.trim_end());
        let _ = writeln!(
            out,
            "\n}}window.__plotatoInitEmbed({embed_id_json});}})();\n</script>"
        );
    } else {
        let _ = writeln!(
            out,
            "<script>(function(id){{if(window.__plotatoInitEmbed){{window.__plotatoInitEmbed(id);}}else{{(window.__plotatoEmbedQueue=window.__plotatoEmbedQueue||[]).push(id);}}}})({embed_id_json});</script>"
        );
    }

    out.push_str("</div>\n");
    out
}

const INTERACTIVE_JS: &str = include_str!("embed.js");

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

        // Verify each embed invokes window.__plotatoInitEmbed with its own unique quoted embed ID
        let uid1 = extract_embedded_json(&embed1)["container_id"]
            .as_str()
            .expect("uid1")
            .to_string();
        let uid2 = extract_embedded_json(&embed2)["container_id"]
            .as_str()
            .expect("uid2")
            .to_string();
        assert_ne!(uid1, uid2, "dual embeds must get distinct container IDs");
        assert!(embed1.contains(&format!(
            "window.__plotatoInitEmbed(\"plotato-embed-{uid1}\");"
        )));
        assert!(embed2.contains(&format!(
            "window.__plotatoInitEmbed(\"plotato-embed-{uid2}\");"
        )));
    }

    #[test]
    fn embed_html_includes_touch_controls_multitouch_pinch_and_iife_invocation() {
        let mut fig2d = FigureSpec::subplots(1, 1);
        fig2d
            .add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Wave"))
            .unwrap();
        let embed2d = render_embed_html_impl(&fig2d).expect("2D embed html");

        let mut fig3d = FigureSpec::subplots(1, 1);
        fig3d.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
        let embed3d = render_embed_html_impl(&fig3d).expect("3D embed html");

        assert!(
            INTERACTIVE_JS.trim_start().starts_with(
                "window.__plotatoInitEmbed = window.__plotatoInitEmbed || function (rootId) {"
            ),
            "embed.js must define idempotent window.__plotatoInitEmbed"
        );
        assert!(
            INTERACTIVE_JS.contains("window.__plotatoEmbedQueue"),
            "embed.js must drain window.__plotatoEmbedQueue for runtime-last embeds"
        );
        assert!(
            INTERACTIVE_JS.contains("plotatoEmbedInit"),
            "embed.js must guard against duplicate initialization listeners"
        );

        for (label, html) in [("2D", &embed2d), ("3D", &embed3d)] {
            let uid = extract_embedded_json(html)["container_id"]
                .as_str()
                .expect("container_id")
                .to_string();
            assert!(
                html.contains("<script>\n(function(){if(!window.__plotatoInitEmbed){\n"),
                "{label} embed HTML missing guarded runtime script header"
            );
            assert!(
                html.contains(&format!(
                    "window.__plotatoInitEmbed(\"plotato-embed-{uid}\");"
                )),
                "{label} embed HTML missing __plotatoInitEmbed invocation with scoped embed ID"
            );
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
    }

    #[test]
    fn embed_html_options_include_js_false_and_facecolor_overrides() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("Line"))
            .unwrap();

        let full = render_embed_html_with_options_impl(&fig, &EmbedHtmlOptions::default())
            .expect("default embed html");
        let slim = render_embed_html_with_options_impl(
            &fig,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: None,
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("slim embed html");

        assert!(
            full.len() > slim.len() + 40_000,
            "expected include_js=false to save >40KB (full={}, slim={})",
            full.len(),
            slim.len()
        );
        assert!(slim.contains("window.__plotatoInitEmbed(id)"));
        assert!(slim.contains("window.__plotatoEmbedQueue"));
        assert!(!slim.contains("function computeNiceTicks("));
        assert!(embed_runtime_js().contains("window.__plotatoInitEmbed"));

        // facecolor = TRANSPARENT -> CSS `transparent`, never `#000000`
        let transparent = render_embed_html_with_options_impl(
            &fig,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: Some(Color::TRANSPARENT),
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("transparent embed html");
        assert!(transparent.contains("background: transparent;"));
        assert!(!transparent.contains("background: #000000;"));

        // custom hex facecolor -> appears in CSS
        let custom = render_embed_html_with_options_impl(
            &fig,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: Some(Color::from_hex("#123456").unwrap()),
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("custom facecolor embed html");
        assert!(custom.contains("background: #123456;"));

        // linked_brush = true emits linked_brush metadata and toolbar controls
        let mut fig_multi = FigureSpec::subplots(1, 2);
        fig_multi
            .add_scatter(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], Some("A"))
            .unwrap();
        fig_multi
            .add_scatter(1, vec![3.0, 2.0, 1.0], vec![0.5, 1.5, 2.5], Some("B"))
            .unwrap();
        let linked = render_embed_html_with_options_impl(
            &fig_multi,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: None,
                linked_brush: true,
            },
        )
        .expect("linked brush embed html");
        let linked_payload = extract_embedded_json(&linked);
        assert_eq!(linked_payload["linked_brush"], true);
        assert!(linked.contains("data-mp-action=\"lasso\""));
        assert!(linked.contains("data-mp-action=\"box-select\""));
        assert!(linked.contains("data-mp-action=\"linked-brush\" aria-pressed=\"true\""));
    }

    #[test]
    fn embed_html_3d_scene_payload_hud_events_and_zero_2d_overhead() {
        // 2D-only figure must have zero 3D payload keys or 3D CSS rules
        let mut fig2d = FigureSpec::subplots(1, 1);
        fig2d
            .add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("2D"))
            .unwrap();
        let html2d = render_embed_html_with_options_impl(
            &fig2d,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: None,
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("2d embed");
        let payload2d = extract_embedded_json(&html2d);
        let ax2d = payload2d["axes"][0].as_object().expect("axes object");
        assert!(!ax2d.contains_key("z_bounds"));
        assert!(!ax2d.contains_key("camera"));
        assert!(!ax2d.contains_key("ticks_3d"));
        assert!(!ax2d.contains_key("series_3d"));
        assert!(!html2d.contains(".mp-3d-hud"));
        assert!(!html2d.contains(".mp-3d-canvas"));

        // 3D figure emits compact 3D scene payload, HUD CSS, static SVG fallback, and CustomEvents
        let mut fig3d = FigureSpec::subplots(1, 1);
        fig3d.axes[0].projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 28.0,
            azim_deg: -50.0,
            distance: 2.6,
            fov_deg: 35.0,
            orthographic: false,
        });
        fig3d.axes[0].config.xlabel = Some("X Axis".to_string());
        fig3d.axes[0].config.ylabel = Some("Y Axis".to_string());
        fig3d.axes[0].config.zlabel = Some("Z Axis".to_string());
        fig3d.axes[0].add_series(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 0.0],
            nrows: 3,
            ncols: 3,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            wireframe: true,
            alpha: 0.9,
            label: Some("Surf".to_string()),
        });
        fig3d.axes[0].add_series(SeriesSpec::Scatter3D {
            x: vec![0.2, 1.0, 1.8],
            y: vec![0.3, 1.1, 1.7],
            z: vec![0.4, 0.9, 0.2],
            sizes: vec![24.0],
            color: Color::from_hex("#d62728").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: Some("Pts".to_string()),
        });
        fig3d.axes[0].add_series(SeriesSpec::Line3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.1, 0.8, 0.3],
            color: Color::from_hex("#1f77b4").unwrap(),
            linewidth: 1.5,
            alpha: 1.0,
            label: Some("Curve".to_string()),
        });

        let html3d = render_embed_html_impl(&fig3d).expect("3d embed");
        let payload3d = extract_embedded_json(&html3d);
        let ax3d = &payload3d["axes"][0];
        assert_eq!(ax3d["is_3d"], true);
        assert_eq!(ax3d["camera"]["elev_deg"], 28.0);
        assert_eq!(ax3d["camera"]["azim_deg"], -50.0);
        assert_eq!(ax3d["ticks_3d"]["xlabel"], "X Axis");
        assert_eq!(ax3d["ticks_3d"]["ylabel"], "Y Axis");
        assert_eq!(ax3d["ticks_3d"]["zlabel"], "Z Axis");
        let s3d = ax3d["series_3d"].as_array().expect("series_3d array");
        assert_eq!(s3d.len(), 3);
        assert_eq!(s3d[0]["kind"], "surface");
        assert_eq!(s3d[1]["kind"], "scatter");
        assert_eq!(s3d[2]["kind"], "line");
        assert!(html3d.contains(".mp-3d-hud"));
        assert!(html3d.contains("data-mp-3d-svg=\"0\""));
        for ev in [
            "plotato:camera3d",
            "plotato:zoom",
            "plotato:click",
            "plotato:select",
        ] {
            assert!(html3d.contains(ev), "missing CustomEvent {ev} in embed JS");
        }
    }

    #[test]
    fn dense_mesh3d_preserves_area_line3d_preserves_nan_break_and_2d_preserves_source_indices() {
        // 1. Planar 111x111 grid split into 24,200 equal-area triangles
        let nr = 111usize;
        let nc = 111usize;
        let mut verts = Vec::with_capacity(nr * nc);
        for r in 0..nr {
            for c in 0..nc {
                verts.push([
                    (c as f64) / ((nc - 1) as f64),
                    (r as f64) / ((nr - 1) as f64),
                    0.5,
                ]);
            }
        }
        let mut indices = Vec::with_capacity(2 * (nr - 1) * (nc - 1));
        for r in 0..(nr - 1) {
            for c in 0..(nc - 1) {
                let v00 = (r * nc + c) as u32;
                let v01 = (r * nc + c + 1) as u32;
                let v10 = ((r + 1) * nc + c) as u32;
                let v11 = ((r + 1) * nc + c + 1) as u32;
                indices.push([v00, v01, v11]);
                indices.push([v00, v11, v10]);
            }
        }
        let mut fig_mesh = FigureSpec::subplots(1, 1);
        fig_mesh.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
        fig_mesh.axes[0].add_series(SeriesSpec::Mesh3D {
            vertices: verts,
            indices,
            vertex_colors: None,
            face_color: Color::from_hex("#2b5b84").unwrap(),
            alpha: 1.0,
            label: None,
        });
        let html_mesh = render_embed_html_with_options_impl(
            &fig_mesh,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: None,
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("dense mesh3d embed");
        let p_mesh = extract_embedded_json(&html_mesh);
        let s_mesh = &p_mesh["axes"][0]["series_3d"][0];
        let out_verts = s_mesh["vertices"].as_array().unwrap();
        let out_tris = s_mesh["tris"].as_array().unwrap();
        assert!(out_tris.len() <= MAX_MESH_3D_TRIS);
        assert!(out_tris.len() >= 8000);
        // Sum projected XY area across all emitted triangles: must cover full [min_x..max_x] x [min_y..max_y] with zero holes
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for v in out_verts {
            let x = v[0].as_f64().unwrap();
            let y = v[1].as_f64().unwrap();
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let mut total_area = 0.0;
        for tr in out_tris {
            let i0 = tr["i"][0].as_u64().unwrap() as usize;
            let i1 = tr["i"][1].as_u64().unwrap() as usize;
            let i2 = tr["i"][2].as_u64().unwrap() as usize;
            let (x0, y0) = (
                out_verts[i0][0].as_f64().unwrap(),
                out_verts[i0][1].as_f64().unwrap(),
            );
            let (x1, y1) = (
                out_verts[i1][0].as_f64().unwrap(),
                out_verts[i1][1].as_f64().unwrap(),
            );
            let (x2, y2) = (
                out_verts[i2][0].as_f64().unwrap(),
                out_verts[i2][1].as_f64().unwrap(),
            );
            total_area += 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)).abs();
        }
        let bbox_area = (max_x - min_x) * (max_y - min_y);
        assert!(
            (total_area - bbox_area).abs() < 1e-3 * bbox_area,
            "dense mesh lost coverage: area={total_area} vs bbox={bbox_area}"
        );

        // 2. 19,999-point Line3D with y[9999] = NaN must NEVER bridge across the NaN break
        let n_line = 19_999usize;
        let lx: Vec<f64> = (0..n_line)
            .map(|i| (i as f64) / ((n_line - 1) as f64))
            .collect();
        let mut ly: Vec<f64> = (0..n_line)
            .map(|i| if i < 9999 { 0.0 } else { 1.0 })
            .collect();
        ly[9999] = f64::NAN;
        let lz = vec![0.5; n_line];
        let mut fig_line = FigureSpec::subplots(1, 1);
        fig_line.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
        fig_line.axes[0].add_series(SeriesSpec::Line3D {
            x: lx,
            y: ly,
            z: lz,
            color: Color::from_hex("#d62728").unwrap(),
            linewidth: 1.5,
            alpha: 1.0,
            label: None,
        });
        let html_line = render_embed_html_with_options_impl(
            &fig_line,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: None,
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("dense line3d embed");
        let p_line = extract_embedded_json(&html_line);
        let s_line = &p_line["axes"][0]["series_3d"][0];
        let l_pts = s_line["points"].as_array().unwrap();
        let l_segs = s_line["segments"].as_array().unwrap();
        assert!(l_pts.len() <= MAX_LINE_3D_POINTS);
        // No segment may jump from y ~ -0.5 (first half) to y ~ +0.5 (second half)
        for seg in l_segs {
            let a = seg[0].as_u64().unwrap() as usize;
            let b = seg[1].as_u64().unwrap() as usize;
            let ya = l_pts[a][1].as_f64().unwrap();
            let yb = l_pts[b][1].as_f64().unwrap();
            assert!(
                (ya - yb).abs() < 0.1,
                "Line3D bridged across NaN break: seg [{a}, {b}] jumped y={ya} -> y={yb}"
            );
        }

        // 3. 20,000-point 2D diagonal preserves exact source point_indices (ending at 19999)
        let n2d = 20_000usize;
        let x2d: Vec<f64> = (0..n2d).map(|i| (i as f64) / ((n2d - 1) as f64)).collect();
        let y2d = x2d.clone();
        let mut fig2d = FigureSpec::subplots(1, 1);
        fig2d.add_line(0, x2d, y2d, Some("Diag")).unwrap();
        let html2d = render_embed_html_with_options_impl(
            &fig2d,
            &EmbedHtmlOptions {
                include_js: false,
                facecolor: None,
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("20k 2d embed");
        let p2d = extract_embedded_json(&html2d);
        let s2d = &p2d["axes"][0]["series_2d"][0];
        let p_idxs = s2d["point_indices"]
            .as_array()
            .expect("point_indices present");
        assert_eq!(p_idxs.first().unwrap().as_u64().unwrap(), 0);
        assert_eq!(p_idxs.last().unwrap().as_u64().unwrap(), 19_999);
        assert_eq!(s2d["total_points"].as_u64().unwrap(), 20_000);
    }

    #[test]
    fn scatter_source_len_and_indices_preserved_for_linked_brushing() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![3.0, 7.0, 7.0],
            y: vec![3.0, 3.0, 7.0],
            sizes: vec![25.0],
            color: Color::rgb(0.2, 0.4, 0.8),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: plotato_style::MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: Some("filtered".into()),
            zorder: 0,
            source_len: Some(4),
            source_indices: Some(vec![0, 2, 3]),
        });
        fig.axes[1].add_series(SeriesSpec::Scatter {
            x: vec![1.0, 2.0, 3.0, 4.0],
            y: vec![2.0, 3.0, 4.0, 5.0],
            sizes: vec![25.0],
            color: Color::rgb(0.8, 0.2, 0.2),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: plotato_style::MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: Some("plain".into()),
            zorder: 0,
            source_len: None,
            source_indices: None,
        });

        let html = render_embed_html_with_options_impl(
            &fig,
            &EmbedHtmlOptions {
                include_js: false,
                linked_brush: true,
                ..EmbedHtmlOptions::default()
            },
        )
        .expect("scatter embed");
        let payload = extract_embedded_json(&html);
        let s0 = &payload["axes"][0]["series_2d"][0];
        assert_eq!(s0["orig_len"].as_u64(), Some(4));
        let idxs0: Vec<u64> = s0["point_indices"]
            .as_array()
            .expect("point_indices present")
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(idxs0, vec![0, 2, 3]);

        let s1 = &payload["axes"][1]["series_2d"][0];
        assert!(s1.get("orig_len").is_none());
        assert!(s1.get("point_indices").is_none());
    }
}
