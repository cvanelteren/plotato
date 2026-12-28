mod chrome;
mod grid;
mod metrics;
mod solve;
mod subaxes;

use chrome::*;
use grid::*;
pub use metrics::*;
pub use solve::*;
use subaxes::*;

use crate::LayoutError;
#[cfg(test)]
use crate::bounds::resolve_all_bounds;
use crate::bounds::{
    ResolvedAxesBounds, cells_overlap_cols, cells_overlap_rows, filter_ticks_to_spine_bounds,
    hides_cartesian_ticks, is_pie_only, resolve_all_bounds_with_theme,
};
use crate::guides::{
    MeasuredColorbar, MeasuredLegend, is_outer_legend, layout_colorbar, layout_legend,
    layout_legend_in_box, measure_colorbar, measure_legend,
};
use crate::types::{
    AxesLayout, ColorbarLayout, InsetLayout, LayoutResult, LegendLayout, PanelLayout,
    PositionedText, Rect, SecondaryAxisLayout, TwinAxisLayout, resolve_spine_coord,
    resolve_x_tick_label_sides, resolve_x_tick_sides, resolve_y_tick_label_sides,
    resolve_y_tick_sides,
};
use plotato_core::{
    AbcLocation, AxesProjection, AxesSpec, FigureSpec, FormatterSpec, GuideAlign, GuideSpec,
    GuideTarget, InsetSpec, LegendLocation, LocatorSpec, PanelSpec, ScaleKind, SecondaryAxisSpec,
    SeriesSpec, ShareMode, Side, SpineOffset, Tick, TickLoc, TickResult, TwinKind, compute_ticks,
    compute_ticks_with_spec, format_tick, format_tick_with_spec, scale_forward,
};
use plotato_style::{FontWeight, TextAlign, Theme, TickDirection, inches_to_pt};

#[inline]
fn measure_text(text: &str, font_size_pt: f64, bold: bool, theme: &Theme) -> (f64, f64) {
    let stack = theme.font_family_stack();
    crate::measure_text_for_mode(
        text,
        font_size_pt,
        bold,
        stack.as_ref(),
        crate::active_layout_text_mode(),
    )
}

#[inline]
fn effective_label_pad_x(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .label_pad_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.label_pad)
}

#[inline]
fn effective_label_pad_y(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .label_pad_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.label_pad)
}

#[inline]
fn effective_abc_size(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .abc_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.abc_size)
}

#[inline]
fn effective_abc_color(ax: &AxesSpec, theme: &Theme) -> plotato_style::Color {
    ax.config
        .abc_color
        .or(theme.abc_color)
        .unwrap_or(theme.title_color)
}

#[inline]
fn effective_title_weight(ax: &AxesSpec, theme: &Theme) -> FontWeight {
    ax.config.title_weight.unwrap_or(theme.title_weight)
}

#[inline]
fn effective_title_color(ax: &AxesSpec, theme: &Theme) -> plotato_style::Color {
    ax.config.title_color.unwrap_or(theme.title_color)
}
