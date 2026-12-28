mod axes_meta;
mod hover;

use super::interactive::compile_interactive_html;
use super::payload::{HexColor, InteractionPayload, TickGeomMeta, TickInkMeta};
use crate::WasmError;
use axes_meta::extract_axes_meta;
use hover::extract_legend_bindings;
use plotato_core::{
    AxesSpec, FigureSpec, FormatterSpec, ScaleKind, SeriesSpec, Side, scale_normalize,
};
use plotato_export_svg::AdaptiveChromeCtx;
use plotato_export_svg::chrome::cartesian_chrome_flags;
use plotato_layout::{AxesLayout, LayoutResult, Rect, resolve_spine_coord};
use plotato_style::{Color, LineStyle, Theme, TickDirection};
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Metadata Extraction
// ---------------------------------------------------------------------------

pub(super) fn extract_metadata<'a>(
    spec: &'a FigureSpec,
    layout: &LayoutResult,
    uid: &'a str,
    linked_brush: bool,
    chrome_ctx: Option<AdaptiveChromeCtx>,
) -> Result<InteractionPayload<'a>, WasmError> {
    let mut axes_meta = Vec::with_capacity(layout.axes.len());

    for al in &layout.axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        axes_meta.push(extract_axes_meta(
            spec,
            ax,
            al,
            &layout.theme,
            chrome_ctx,
            false,
        )?);
    }

    let legends = extract_legend_bindings(spec, layout);
    let interactive = compile_interactive_html(spec, uid, chrome_ctx.is_some())?;
    let eff_linked_brush = linked_brush
        || spec
            .interactive
            .as_ref()
            .is_some_and(|i| i.brushes.iter().any(|b| b.linked));

    Ok(InteractionPayload {
        container_id: uid,
        figure_width_pt: layout.figure_width_pt,
        figure_height_pt: layout.figure_height_pt,
        figure_facecolor: png_download_background(layout.theme.figure_facecolor),
        linked_brush: eff_linked_brush,
        adaptive_theme: chrome_ctx.is_some(),
        axes: axes_meta,
        legends,
        interactive,
    })
}

pub(super) fn is_pie_only_axes(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

pub(super) fn extract_datetime_fmt(fmt: Option<&FormatterSpec>) -> (Option<String>, i32) {
    match fmt {
        Some(FormatterSpec::DateTime {
            format,
            tz_offset_secs,
        }) => (format.clone(), *tz_offset_secs),
        _ => (None, 0),
    }
}

pub(super) fn tick_dir_str(dir: TickDirection) -> &'static str {
    match dir {
        TickDirection::In => "in",
        TickDirection::Out => "out",
        TickDirection::InOut => "inout",
    }
}

pub(super) fn map_x_pt(
    x: f64,
    pb: Rect,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
) -> f64 {
    let mut tx = scale_normalize(x, bounds.0, bounds.1, scale);
    if invert {
        tx = 1.0 - tx;
    }
    pb.x + tx * pb.width
}

pub(super) fn map_y_pt(
    y: f64,
    pb: Rect,
    bounds: (f64, f64),
    scale: &ScaleKind,
    invert: bool,
) -> f64 {
    let mut ty = scale_normalize(y, bounds.0, bounds.1, scale);
    if invert {
        ty = 1.0 - ty;
    }
    pb.y + (1.0 - ty) * pb.height
}

pub(super) fn resolve_font_family(theme: &Theme) -> String {
    if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    }
}

pub(super) fn extract_tick_geom(ax: &AxesSpec, al: &AxesLayout, theme: &Theme) -> TickGeomMeta {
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
        grid_color: HexColor::from_color(theme.grid_color),
        grid_alpha,
        grid_linewidth: theme.grid_linewidth,
        grid_dasharray,
    }
}

/// PNG download canvas fill: the figure facecolor, but white (never opaque black) when the
/// figure background is transparent so exported PNGs stay readable.
pub(super) fn png_download_background(fc: Color) -> HexColor {
    if fc.a <= 0.0 {
        HexColor::white()
    } else {
        HexColor::from_color(fc)
    }
}

pub(super) fn tick_ink_meta(
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    chrome_ctx: Option<AdaptiveChromeCtx>,
    is_inset: bool,
) -> TickInkMeta {
    let c = &ax.config;
    let flags = chrome_ctx
        .map(|ctx| cartesian_chrome_flags(&ctx, theme, ax, al, is_inset))
        .unwrap_or_default();
    let x_top = al.x_tick_loc == Some(Side::Top);
    let y_right = al.y_tick_loc == Some(Side::Right);
    TickInkMeta {
        x_tick_color: HexColor::from_color(
            c.tick_color_x.or(c.x_color).unwrap_or(theme.tick_color),
        ),
        y_tick_color: HexColor::from_color(
            c.tick_color_y.or(c.y_color).unwrap_or(theme.tick_color),
        ),
        x_tick_label_color: HexColor::from_color(
            c.tick_label_color_x
                .or(c.x_color)
                .unwrap_or(theme.tick_color),
        ),
        y_tick_label_color: HexColor::from_color(
            c.tick_label_color_y
                .or(c.y_color)
                .unwrap_or(theme.tick_color),
        ),
        // The runtime regenerates ticks on one side per axis (`x_tick_side` / `y_tick_side`),
        // so report that side's independent decision.
        adaptive_x_ticks: if x_top {
            flags.x_ticks_top
        } else {
            flags.x_ticks
        },
        adaptive_x_labels: if x_top {
            flags.x_labels_top
        } else {
            flags.x_labels
        },
        adaptive_y_ticks: if y_right {
            flags.y_ticks_right
        } else {
            flags.y_ticks
        },
        adaptive_y_labels: if y_right {
            flags.y_labels_right
        } else {
            flags.y_labels
        },
    }
}
