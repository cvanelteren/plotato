use super::super::*;

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn build_ticks(
    bounds: (f64, f64),
    scale: &ScaleKind,
    custom_ticks: Option<&Vec<f64>>,
    custom_labels: Option<&Vec<String>>,
    bar_cat_ticks: Option<(&[f64], &[String])>,
    locator: Option<&LocatorSpec>,
    formatter: Option<&FormatterSpec>,
    target_count: usize,
) -> TickResult {
    let hide_all_labels = custom_labels.is_some_and(|lbls| lbls.is_empty());

    if let Some(vals) = custom_ticks {
        let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
        let step = if finite.len() >= 2 {
            (finite[finite.len() - 1] - finite[0]).abs() / (finite.len() - 1) as f64
        } else {
            1.0
        };
        let major = finite
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let label = if hide_all_labels {
                    String::new()
                } else {
                    custom_labels
                        .and_then(|lbls| lbls.get(i))
                        .cloned()
                        .unwrap_or_else(|| match formatter {
                            Some(fmt) => format_tick_with_spec(v, scale, step, fmt, i),
                            None => format_tick(v, scale, step),
                        })
                };
                Tick {
                    value: v,
                    label,
                    is_major: true,
                }
            })
            .collect();
        return TickResult {
            major,
            minor: Vec::new(),
            step,
        };
    }

    if let ScaleKind::Categorical(cats) = scale
        && !cats.is_empty()
    {
        let major = cats
            .iter()
            .enumerate()
            .map(|(i, cat)| {
                let label = if hide_all_labels {
                    String::new()
                } else {
                    custom_labels
                        .and_then(|lbls| lbls.get(i))
                        .cloned()
                        .unwrap_or_else(|| cat.clone())
                };
                Tick {
                    value: i as f64,
                    label,
                    is_major: true,
                }
            })
            .collect();
        return TickResult {
            major,
            minor: Vec::new(),
            step: 1.0,
        };
    }

    if let Some((positions, labels)) = bar_cat_ticks
        && !positions.is_empty()
        && positions.len() == labels.len()
        && (custom_labels.is_none() || hide_all_labels)
    {
        let major = positions
            .iter()
            .zip(labels.iter())
            .filter(|(p, _)| p.is_finite())
            .map(|(&p, lbl)| Tick {
                value: p,
                label: if hide_all_labels {
                    String::new()
                } else {
                    lbl.clone()
                },
                is_major: true,
            })
            .collect();
        return TickResult {
            major,
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let mut result = compute_ticks_with_spec(
        bounds.0,
        bounds.1,
        scale,
        target_count.max(2),
        locator,
        formatter,
    );
    if let Some(lbls) = custom_labels {
        if lbls.is_empty() {
            for tick in &mut result.major {
                tick.label.clear();
            }
        } else {
            for (i, tick) in result.major.iter_mut().enumerate() {
                if let Some(l) = lbls.get(i) {
                    tick.label = l.clone();
                }
            }
        }
    }
    result
}

pub(in super::super) fn bar_category_ticks_for_axis(
    ax: &AxesSpec,
    want_horizontal: bool,
) -> Option<(&[f64], &[String])> {
    for s in &ax.series {
        if let SeriesSpec::Bar {
            positions,
            horizontal,
            category_labels: Some(labels),
            ..
        } = s
            && *horizontal == want_horizontal
            && !labels.is_empty()
            && positions.len() == labels.len()
        {
            return Some((positions.as_slice(), labels.as_slice()));
        }
    }
    None
}

pub(in super::super) fn index_to_alpha(idx: usize, upper: bool) -> String {
    let base = if upper { b'A' } else { b'a' };
    if idx < 26 {
        ((base + idx as u8) as char).to_string()
    } else {
        let mut n = idx;
        let mut chars = Vec::new();
        loop {
            chars.push((base + (n % 26) as u8) as char);
            if n < 26 {
                break;
            }
            n = n / 26 - 1;
        }
        chars.into_iter().rev().collect()
    }
}

pub fn format_abc_label(style: &str, idx: usize) -> String {
    if style.contains('a') {
        style.replacen('a', &index_to_alpha(idx, false), 1)
    } else if style.contains('A') {
        style.replacen('A', &index_to_alpha(idx, true), 1)
    } else if style.contains('1') {
        style.replacen('1', &(idx + 1).to_string(), 1)
    } else {
        format!("{style}{}", index_to_alpha(idx, false))
    }
}

/// Returns `true` when `s` is an UltraPlot-style auto-incrementing abc template
/// (e.g. `"a"`, `"a."`, `"(a)"`, `"A."`, `"1."`) rather than a literal custom label
/// like `"Custom"` or `"Panel X"`.
pub(in super::super) fn is_abc_style_template(s: &str) -> bool {
    let mut alnum = s.chars().filter(|c| c.is_alphanumeric());
    matches!((alnum.next(), alnum.next()), (Some('a' | 'A' | '1'), None))
}

/// Matplotlib/UltraPlot-aligned `AutoLocator` target tick count from axis length in `pt`.
/// Returns `nbins + 1` where `nbins = floor(len_pt / (font_size * factor)).clamp(2, 9)`.
pub(in super::super) fn auto_tick_target(
    axis_len_pt: f64,
    tick_font_size: f64,
    is_x: bool,
) -> usize {
    let factor = if is_x { 3.0 } else { 2.0 };
    let denom = tick_font_size.max(4.0) * factor;
    let nbins = (axis_len_pt / denom).floor().clamp(2.0, 9.0) as usize;
    nbins + 1
}

#[derive(Debug, Clone)]
pub(in super::super) struct SecondaryAxisMetric {
    pub(in super::super) side: Side,
    pub(in super::super) ticks: Vec<(f64, String)>,
    pub(in super::super) tick_space: f64,
    pub(in super::super) label: Option<String>,
    pub(in super::super) label_h: f64,
    pub(in super::super) label_space: f64,
}

#[derive(Debug, Clone, Default)]
pub(in super::super) struct AxesMetrics {
    pub(in super::super) xtick_space: f64,
    pub(in super::super) ytick_space: f64,
    pub(in super::super) xlabel_space: f64,
    pub(in super::super) ylabel_space: f64,
    pub(in super::super) xlabel_h: f64,
    pub(in super::super) ylabel_h: f64,
    pub(in super::super) twin_x_tick_space: f64,
    pub(in super::super) twin_x_label_space: f64,
    pub(in super::super) twin_x_label_h: f64,
    pub(in super::super) twin_x_space: f64,
    pub(in super::super) twin_y_tick_space: f64,
    pub(in super::super) twin_y_label_space: f64,
    pub(in super::super) twin_y_label_h: f64,
    pub(in super::super) twin_y_space: f64,
    pub(in super::super) twin_side_space: SideReservation,
    pub(in super::super) main_spine_out: SideReservation,
    pub(in super::super) sec_axes: SideReservation,
    pub(in super::super) sec_axis_metrics: Vec<SecondaryAxisMetric>,
    pub(in super::super) title_h: f64,
    pub(in super::super) abc_w: f64,
    pub(in super::super) abc_h: f64,
    pub(in super::super) top_text_h: f64,
    pub(in super::super) top_text_space: f64,
    pub(in super::super) first_xtick_half_w: f64,
    pub(in super::super) last_xtick_half_w: f64,
    pub(in super::super) top_ytick_half_h: f64,
    pub(in super::super) bot_ytick_half_h: f64,
    pub(in super::super) panels: SideReservation,
    pub(in super::super) guides: SideReservation,
    pub(in super::super) extra_pad: SideReservation,
    pub(in super::super) inset_overhang: SideReservation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) struct WcsTickPlacement {
    pub(in super::super) x_tick_loc: Option<Side>,
    pub(in super::super) y_tick_loc: Option<Side>,
    pub(in super::super) show_x_ticklabels: bool,
    pub(in super::super) show_y_ticklabels: bool,
    pub(in super::super) x_use_top_ticks: bool,
    pub(in super::super) y_use_right_ticks: bool,
    pub(in super::super) x_extra_top_ticks: bool,
    pub(in super::super) y_extra_right_ticks: bool,
}

pub(in super::super) fn resolve_wcs_tick_placement(ax: &AxesSpec) -> WcsTickPlacement {
    let AxesProjection::Wcs(wcs) = &ax.projection else {
        let x_tick_loc = match ax.config.xtick_loc {
            Some(TickLoc::Top) => Some(Side::Top),
            Some(TickLoc::Bottom) => Some(Side::Bottom),
            Some(TickLoc::Both) | Some(TickLoc::Neither) => None,
            _ => ax.config.x_tick_loc,
        };
        let y_tick_loc = match ax.config.ytick_loc {
            Some(TickLoc::Right) => Some(Side::Right),
            Some(TickLoc::Left) => Some(Side::Left),
            Some(TickLoc::Both) | Some(TickLoc::Neither) => None,
            _ => ax.config.y_tick_loc,
        };
        return WcsTickPlacement {
            x_tick_loc,
            y_tick_loc,
            show_x_ticklabels: ax.config.xtick_label_loc != Some(TickLoc::Neither),
            show_y_ticklabels: ax.config.ytick_label_loc != Some(TickLoc::Neither),
            x_use_top_ticks: false,
            y_use_right_ticks: false,
            x_extra_top_ticks: false,
            y_extra_right_ticks: false,
        };
    };

    let (x_tick_loc, show_x_ticklabels, x_use_top_ticks, x_extra_top_ticks) =
        match wcs.ticklabel_position_lon.as_deref() {
            Some(pos) => {
                let s = pos.trim().to_ascii_lowercase();
                let has_b = s.contains('b');
                let has_t = s.contains('t');
                if !has_b && !has_t {
                    (ax.config.x_tick_loc, false, false, false)
                } else if has_t && !has_b {
                    (Some(Side::Top), wcs.ticklabel_visible_lon, true, false)
                } else if has_b && has_t {
                    (
                        Some(Side::Bottom),
                        wcs.ticklabel_visible_lon,
                        false,
                        wcs.ticklabel_visible_lon,
                    )
                } else {
                    (Some(Side::Bottom), wcs.ticklabel_visible_lon, false, false)
                }
            }
            None => (
                ax.config.x_tick_loc,
                wcs.ticklabel_visible_lon,
                ax.config.x_tick_loc == Some(Side::Top),
                false,
            ),
        };

    let (y_tick_loc, show_y_ticklabels, y_use_right_ticks, y_extra_right_ticks) =
        match wcs.ticklabel_position_lat.as_deref() {
            Some(pos) => {
                let s = pos.trim().to_ascii_lowercase();
                let has_l = s.contains('l');
                let has_r = s.contains('r');
                if !has_l && !has_r {
                    (ax.config.y_tick_loc, false, false, false)
                } else if has_r && !has_l {
                    (Some(Side::Right), wcs.ticklabel_visible_lat, true, false)
                } else if has_l && has_r {
                    (
                        Some(Side::Left),
                        wcs.ticklabel_visible_lat,
                        false,
                        wcs.ticklabel_visible_lat,
                    )
                } else {
                    (Some(Side::Left), wcs.ticklabel_visible_lat, false, false)
                }
            }
            None => (
                ax.config.y_tick_loc,
                wcs.ticklabel_visible_lat,
                ax.config.y_tick_loc == Some(Side::Right),
                false,
            ),
        };

    WcsTickPlacement {
        x_tick_loc,
        y_tick_loc,
        show_x_ticklabels,
        show_y_ticklabels,
        x_use_top_ticks,
        y_use_right_ticks,
        x_extra_top_ticks,
        y_extra_right_ticks,
    }
}

impl AxesMetrics {
    /// Per-side chrome outside the main plot box (outward spines, tick marks/labels,
    /// projection extra_pad such as Geo/Taylor labels, and primary/twin axis labels).
    pub(in super::super) fn side_chrome(&self, ax: &AxesSpec) -> SideReservation {
        let wp = resolve_wcs_tick_placement(ax);
        let (x_tick_bot, x_tick_top) = resolve_x_tick_sides(wp.x_tick_loc, ax.config.xtick_loc);
        let (x_lbl_bot, x_lbl_top) = resolve_x_tick_label_sides(
            wp.show_x_ticklabels,
            wp.x_tick_loc,
            ax.config.xtick_loc,
            ax.config.xtick_label_loc,
        );
        let (y_tick_left, y_tick_right) = resolve_y_tick_sides(wp.y_tick_loc, ax.config.ytick_loc);
        let (y_lbl_left, y_lbl_right) = resolve_y_tick_label_sides(
            wp.show_y_ticklabels,
            wp.y_tick_loc,
            ax.config.ytick_loc,
            ax.config.ytick_label_loc,
        );
        let xtick_bottom = if x_lbl_bot || x_tick_bot {
            self.xtick_space
        } else {
            0.0
        };
        let xtick_top = if x_lbl_top || x_tick_top {
            self.xtick_space
        } else {
            0.0
        };
        let ytick_left = if y_lbl_left || y_tick_left {
            self.ytick_space
        } else {
            0.0
        };
        let ytick_right = if y_lbl_right || y_tick_right {
            self.ytick_space
        } else {
            0.0
        };
        let ylabel_on_right = ax.config.ylabel_loc == Some(Side::Right);
        let xlabel_on_top = ax.config.xlabel_loc == Some(Side::Top);
        let ylabel_left = if ylabel_on_right {
            0.0
        } else {
            self.ylabel_space
        };
        let ylabel_right = if ylabel_on_right {
            self.ylabel_space
        } else {
            0.0
        };
        let xlabel_bottom = if xlabel_on_top {
            0.0
        } else {
            self.xlabel_space
        };
        let xlabel_top = if xlabel_on_top {
            self.xlabel_space
        } else {
            0.0
        };
        SideReservation {
            left: (self.main_spine_out.left + ytick_left + self.extra_pad.left + ylabel_left)
                .max(self.twin_side_space.left)
                .max(self.inset_overhang.left),
            right: (self.main_spine_out.right
                + ytick_right
                + self.extra_pad.right
                + self.twin_x_space
                + ylabel_right)
                .max(self.twin_side_space.right)
                .max(self.inset_overhang.right),
            top: (self.main_spine_out.top
                + xtick_top
                + self.extra_pad.top
                + self.twin_y_space
                + xlabel_top)
                .max(self.twin_side_space.top)
                .max(self.inset_overhang.top),
            bottom: (self.main_spine_out.bottom
                + xtick_bottom
                + self.extra_pad.bottom
                + xlabel_bottom)
                .max(self.twin_side_space.bottom)
                .max(self.inset_overhang.bottom),
        }
    }
}
