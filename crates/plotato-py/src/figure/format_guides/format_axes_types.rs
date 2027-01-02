//! Parameter bundle structs and color parsing for `FigureHandle::format_axes`.

use crate::figure::helpers::prelude::*;
use plotato_core::{LocatorSpec, ScaleKind};
use plotato_style::{FontWeight, TextAlign, TickDirection};

pub(super) struct FormatTitlesLabels {
    pub(super) title: Option<String>,
    pub(super) title_align: Option<TextAlign>,
    pub(super) title_weight: Option<FontWeight>,
    pub(super) title_pad_pt: Option<f64>,
    pub(super) title_above: Option<bool>,
    pub(super) title_border: Option<bool>,
    pub(super) title_bbox: Option<bool>,
    pub(super) xlabel: Option<String>,
    pub(super) ylabel: Option<String>,
    pub(super) zlabel: Option<String>,
    pub(super) xlabel_size: Option<f64>,
    pub(super) ylabel_size: Option<f64>,
    pub(super) xlabel_pos: Option<f64>,
    pub(super) ylabel_pos: Option<f64>,
    pub(super) xlabel_loc: Option<Side>,
    pub(super) ylabel_loc: Option<Side>,
    pub(super) xlabel_rotation: Option<f64>,
    pub(super) ylabel_rotation: Option<f64>,
    pub(super) label_pad_x: Option<f64>,
    pub(super) label_pad_y: Option<f64>,
    pub(super) abc: Option<String>,
    pub(super) abc_literal: Option<bool>,
    pub(super) abcloc: Option<AbcLocation>,
    pub(super) abc_size: Option<f64>,
    pub(super) abc_border: Option<bool>,
    pub(super) abc_bbox: Option<bool>,
}

pub(super) struct FormatLimitsGrid {
    pub(super) xlim: Option<(f64, f64)>,
    pub(super) ylim: Option<(f64, f64)>,
    pub(super) zlim: Option<(f64, f64)>,
    pub(super) xscale: Option<ScaleKind>,
    pub(super) yscale: Option<ScaleKind>,
    pub(super) zscale: Option<ScaleKind>,
    pub(super) invert_x: Option<bool>,
    pub(super) invert_y: Option<bool>,
    pub(super) aspect: Option<Option<f64>>,
    pub(super) margin_x: Option<f64>,
    pub(super) margin_y: Option<f64>,
    pub(super) inbounds: Option<bool>,
    pub(super) cycle: Option<ColorCycle>,
    pub(super) color_norm: Option<ColorNorm>,
    pub(super) hatch: Option<HatchPattern>,
    pub(super) grid_x: Option<bool>,
    pub(super) grid_y: Option<bool>,
    pub(super) grid_minor_x: Option<bool>,
    pub(super) grid_minor_y: Option<bool>,
    pub(super) grid_linestyle: Option<LineStyle>,
    pub(super) grid_linestyle_x: Option<LineStyle>,
    pub(super) grid_linestyle_y: Option<LineStyle>,
    pub(super) grid_dash_pattern: Option<Vec<f64>>,
    pub(super) grid_dash_offset: Option<f64>,
    pub(super) grid_dash_pattern_x: Option<Vec<f64>>,
    pub(super) grid_dash_offset_x: Option<f64>,
    pub(super) grid_dash_pattern_y: Option<Vec<f64>>,
    pub(super) grid_dash_offset_y: Option<f64>,
    pub(super) grid_linewidth: Option<f64>,
    pub(super) grid_linewidth_x: Option<f64>,
    pub(super) grid_linewidth_y: Option<f64>,
    pub(super) grid_alpha: Option<f64>,
    pub(super) grid_alpha_x: Option<f64>,
    pub(super) grid_alpha_y: Option<f64>,
}

pub(super) struct FormatTicks {
    pub(super) xticks: Option<Vec<f64>>,
    pub(super) yticks: Option<Vec<f64>>,
    pub(super) xticklabels: Option<Vec<String>>,
    pub(super) yticklabels: Option<Vec<String>>,
    pub(super) minor_ticks_x: Option<bool>,
    pub(super) minor_ticks_y: Option<bool>,
    pub(super) tick_rotation_x: Option<f64>,
    pub(super) tick_rotation_y: Option<f64>,
    pub(super) x_tick_loc: Option<Side>,
    pub(super) y_tick_loc: Option<Side>,
    pub(super) xtick_loc: Option<TickLoc>,
    pub(super) ytick_loc: Option<TickLoc>,
    pub(super) xtick_label_loc: Option<TickLoc>,
    pub(super) ytick_label_loc: Option<TickLoc>,
    pub(super) tick_label_weight_x: Option<FontWeight>,
    pub(super) tick_label_weight_y: Option<FontWeight>,
    pub(super) tick_dir_x: Option<TickDirection>,
    pub(super) tick_dir_y: Option<TickDirection>,
    pub(super) tick_label_size_x: Option<f64>,
    pub(super) tick_label_size_y: Option<f64>,
    pub(super) x_locator: Option<LocatorSpec>,
    pub(super) y_locator: Option<LocatorSpec>,
    pub(super) x_formatter: Option<FormatterSpec>,
    pub(super) y_formatter: Option<FormatterSpec>,
    pub(super) xtick_len_pt: Option<f64>,
    pub(super) ytick_len_pt: Option<f64>,
    pub(super) xtick_minor_len_pt: Option<f64>,
    pub(super) ytick_minor_len_pt: Option<f64>,
    pub(super) xtick_width_pt: Option<f64>,
    pub(super) ytick_width_pt: Option<f64>,
}

pub(super) struct FormatSpines<'a, 'py> {
    pub(super) spines: Option<&'a Bound<'py, PyAny>>,
    pub(super) x_bounds: Option<(f64, f64)>,
    pub(super) y_bounds: Option<(f64, f64)>,
    pub(super) x_spine_bounds: Option<(f64, f64)>,
    pub(super) y_spine_bounds: Option<(f64, f64)>,
    pub(super) x_spine_loc: Option<String>,
    pub(super) y_spine_loc: Option<String>,
    pub(super) spine_linewidth: Option<f64>,
    pub(super) spine_lw_bottom: Option<f64>,
    pub(super) spine_lw_top: Option<f64>,
    pub(super) spine_lw_left: Option<f64>,
    pub(super) spine_lw_right: Option<f64>,
}

pub(super) struct FormatColorsRaw<'a> {
    pub(super) facecolor: Option<&'a str>,
    pub(super) xlabel_color: Option<&'a str>,
    pub(super) ylabel_color: Option<&'a str>,
    pub(super) x_color: Option<&'a str>,
    pub(super) y_color: Option<&'a str>,
    pub(super) title_color: Option<&'a str>,
    pub(super) abc_color: Option<&'a str>,
    pub(super) grid_color_x: Option<&'a str>,
    pub(super) grid_color_y: Option<&'a str>,
    pub(super) spine_color_bottom: Option<&'a str>,
    pub(super) spine_color_top: Option<&'a str>,
    pub(super) spine_color_left: Option<&'a str>,
    pub(super) spine_color_right: Option<&'a str>,
    pub(super) tick_color_x: Option<&'a str>,
    pub(super) tick_color_y: Option<&'a str>,
    pub(super) tick_minor_color_x: Option<&'a str>,
    pub(super) tick_minor_color_y: Option<&'a str>,
    pub(super) tick_label_color_x: Option<&'a str>,
    pub(super) tick_label_color_y: Option<&'a str>,
}

impl FormatColorsRaw<'_> {
    #[inline]
    pub(super) fn any_some(&self) -> bool {
        self.facecolor.is_some()
            || self.xlabel_color.is_some()
            || self.ylabel_color.is_some()
            || self.x_color.is_some()
            || self.y_color.is_some()
            || self.title_color.is_some()
            || self.abc_color.is_some()
            || self.grid_color_x.is_some()
            || self.grid_color_y.is_some()
            || self.spine_color_bottom.is_some()
            || self.spine_color_top.is_some()
            || self.spine_color_left.is_some()
            || self.spine_color_right.is_some()
            || self.tick_color_x.is_some()
            || self.tick_color_y.is_some()
            || self.tick_minor_color_x.is_some()
            || self.tick_minor_color_y.is_some()
            || self.tick_label_color_x.is_some()
            || self.tick_label_color_y.is_some()
    }
}

#[derive(Default)]
pub(super) struct ParsedFormatColors {
    pub(super) facecolor: Option<Color>,
    pub(super) xlabel_color: Option<Color>,
    pub(super) ylabel_color: Option<Color>,
    pub(super) x_color: Option<Color>,
    pub(super) y_color: Option<Color>,
    pub(super) title_color: Option<Color>,
    pub(super) abc_color: Option<Color>,
    pub(super) grid_color_x: Option<Color>,
    pub(super) grid_color_y: Option<Color>,
    pub(super) spine_color_bottom: Option<Color>,
    pub(super) spine_color_top: Option<Color>,
    pub(super) spine_color_left: Option<Color>,
    pub(super) spine_color_right: Option<Color>,
    pub(super) tick_color_x: Option<Color>,
    pub(super) tick_color_y: Option<Color>,
    pub(super) tick_minor_color_x: Option<Color>,
    pub(super) tick_minor_color_y: Option<Color>,
    pub(super) tick_label_color_x: Option<Color>,
    pub(super) tick_label_color_y: Option<Color>,
}

fn parse_opt_color(spec: Option<&str>, active_cycle: &ColorCycle) -> PyResult<Option<Color>> {
    spec.map(|c| parse_color_spec(c, Some(active_cycle)))
        .transpose()
}

pub(super) fn parse_colors(
    raw: &FormatColorsRaw<'_>,
    active_cycle: &ColorCycle,
) -> PyResult<ParsedFormatColors> {
    Ok(ParsedFormatColors {
        facecolor: parse_opt_color(raw.facecolor, active_cycle)?,
        xlabel_color: parse_opt_color(raw.xlabel_color, active_cycle)?,
        ylabel_color: parse_opt_color(raw.ylabel_color, active_cycle)?,
        x_color: parse_opt_color(raw.x_color, active_cycle)?,
        y_color: parse_opt_color(raw.y_color, active_cycle)?,
        title_color: parse_opt_color(raw.title_color, active_cycle)?,
        abc_color: parse_opt_color(raw.abc_color, active_cycle)?,
        grid_color_x: parse_opt_color(raw.grid_color_x, active_cycle)?,
        grid_color_y: parse_opt_color(raw.grid_color_y, active_cycle)?,
        spine_color_bottom: parse_opt_color(raw.spine_color_bottom, active_cycle)?,
        spine_color_top: parse_opt_color(raw.spine_color_top, active_cycle)?,
        spine_color_left: parse_opt_color(raw.spine_color_left, active_cycle)?,
        spine_color_right: parse_opt_color(raw.spine_color_right, active_cycle)?,
        tick_color_x: parse_opt_color(raw.tick_color_x, active_cycle)?,
        tick_color_y: parse_opt_color(raw.tick_color_y, active_cycle)?,
        tick_minor_color_x: parse_opt_color(raw.tick_minor_color_x, active_cycle)?,
        tick_minor_color_y: parse_opt_color(raw.tick_minor_color_y, active_cycle)?,
        tick_label_color_x: parse_opt_color(raw.tick_label_color_x, active_cycle)?,
        tick_label_color_y: parse_opt_color(raw.tick_label_color_y, active_cycle)?,
    })
}
