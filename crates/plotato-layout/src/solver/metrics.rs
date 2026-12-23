use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn build_ticks(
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

pub(super) fn bar_category_ticks_for_axis(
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

pub(super) fn index_to_alpha(idx: usize, upper: bool) -> String {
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
pub(super) fn is_abc_style_template(s: &str) -> bool {
    let mut alnum = s.chars().filter(|c| c.is_alphanumeric());
    matches!((alnum.next(), alnum.next()), (Some('a' | 'A' | '1'), None))
}

/// Matplotlib/UltraPlot-aligned `AutoLocator` target tick count from axis length in `pt`.
/// Returns `nbins + 1` where `nbins = floor(len_pt / (font_size * factor)).clamp(2, 9)`.
pub(super) fn auto_tick_target(axis_len_pt: f64, tick_font_size: f64, is_x: bool) -> usize {
    let factor = if is_x { 3.0 } else { 2.0 };
    let denom = tick_font_size.max(4.0) * factor;
    let nbins = (axis_len_pt / denom).floor().clamp(2.0, 9.0) as usize;
    nbins + 1
}

#[derive(Debug, Clone)]
pub(super) struct SecondaryAxisMetric {
    pub(super) side: Side,
    pub(super) ticks: Vec<(f64, String)>,
    pub(super) tick_space: f64,
    pub(super) label: Option<String>,
    pub(super) label_h: f64,
    pub(super) label_space: f64,
}

#[derive(Debug, Clone, Default)]
pub(super) struct AxesMetrics {
    pub(super) xtick_space: f64,
    pub(super) ytick_space: f64,
    pub(super) xlabel_space: f64,
    pub(super) ylabel_space: f64,
    pub(super) xlabel_h: f64,
    pub(super) ylabel_h: f64,
    pub(super) twin_x_tick_space: f64,
    pub(super) twin_x_label_space: f64,
    pub(super) twin_x_label_h: f64,
    pub(super) twin_x_space: f64,
    pub(super) twin_y_tick_space: f64,
    pub(super) twin_y_label_space: f64,
    pub(super) twin_y_label_h: f64,
    pub(super) twin_y_space: f64,
    pub(super) twin_side_space: SideReservation,
    pub(super) main_spine_out: SideReservation,
    pub(super) sec_axes: SideReservation,
    pub(super) sec_axis_metrics: Vec<SecondaryAxisMetric>,
    pub(super) title_h: f64,
    pub(super) abc_w: f64,
    pub(super) abc_h: f64,
    pub(super) top_text_h: f64,
    pub(super) top_text_space: f64,
    pub(super) first_xtick_half_w: f64,
    pub(super) last_xtick_half_w: f64,
    pub(super) top_ytick_half_h: f64,
    pub(super) bot_ytick_half_h: f64,
    pub(super) panels: SideReservation,
    pub(super) guides: SideReservation,
    pub(super) extra_pad: SideReservation,
    pub(super) inset_overhang: SideReservation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WcsTickPlacement {
    pub(super) x_tick_loc: Option<Side>,
    pub(super) y_tick_loc: Option<Side>,
    pub(super) show_x_ticklabels: bool,
    pub(super) show_y_ticklabels: bool,
    pub(super) x_use_top_ticks: bool,
    pub(super) y_use_right_ticks: bool,
    pub(super) x_extra_top_ticks: bool,
    pub(super) y_extra_right_ticks: bool,
}

pub(super) fn resolve_wcs_tick_placement(ax: &AxesSpec) -> WcsTickPlacement {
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
    pub(super) fn side_chrome(&self, ax: &AxesSpec) -> SideReservation {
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
        SideReservation {
            left: (self.main_spine_out.left + ytick_left + self.extra_pad.left + self.ylabel_space)
                .max(self.twin_side_space.left)
                .max(self.inset_overhang.left),
            right: (self.main_spine_out.right
                + ytick_right
                + self.extra_pad.right
                + self.twin_x_space)
                .max(self.twin_side_space.right)
                .max(self.inset_overhang.right),
            top: (self.main_spine_out.top + xtick_top + self.extra_pad.top + self.twin_y_space)
                .max(self.twin_side_space.top)
                .max(self.inset_overhang.top),
            bottom: (self.main_spine_out.bottom
                + xtick_bottom
                + self.extra_pad.bottom
                + self.xlabel_space)
                .max(self.twin_side_space.bottom)
                .max(self.inset_overhang.bottom),
        }
    }
}

pub(super) fn tick_mark_outward_dir_len(dir: TickDirection, len: f64) -> f64 {
    match dir {
        TickDirection::Out | TickDirection::InOut => len,
        TickDirection::In => 0.0,
    }
}

pub(super) fn tick_mark_outward_dir(dir: TickDirection, theme: &Theme) -> f64 {
    tick_mark_outward_dir_len(dir, theme.tick_major_size)
}

pub(super) fn tick_mark_outward(theme: &Theme) -> f64 {
    tick_mark_outward_dir(theme.tick_direction, theme)
}

pub(super) fn effective_title_pad(ax: &AxesSpec, theme: &Theme) -> f64 {
    ax.config
        .title_pad_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.title_pad)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_axes_metrics(
    ax: &AxesSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    est_w: f64,
    est_h: f64,
    x_ticks: &TickResult,
    y_ticks: &TickResult,
    twin_x_ticks: Option<&TickResult>,
    twin_y_ticks: Option<&TickResult>,
    extra_twin_ticks: &[(TwinKind, TickResult)],
    inset_bounds: &[ResolvedAxesBounds],
    show_x_ticklabels: bool,
    show_y_ticklabels: bool,
    keep_xlabel: bool,
    keep_ylabel: bool,
    abc_text: Option<&str>,
    abc_loc: Option<AbcLocation>,
    theme: &Theme,
) -> AxesMetrics {
    let mut m = AxesMetrics::default();
    let tick_mark = tick_mark_outward(theme);
    let xtick_len = if ax.config.xtick_loc == Some(TickLoc::Neither) {
        0.0
    } else {
        ax.config
            .xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let ytick_len = if ax.config.ytick_loc == Some(TickLoc::Neither) {
        0.0
    } else {
        ax.config
            .ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let tick_mark_x = tick_mark_outward_dir_len(
        ax.config.tick_dir_x.unwrap_or(theme.tick_direction),
        xtick_len,
    );
    let tick_mark_y = tick_mark_outward_dir_len(
        ax.config.tick_dir_y.unwrap_or(theme.tick_direction),
        ytick_len,
    );
    let tick_fs_x = ax
        .config
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = ax
        .config
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let hide_cartesian = hides_cartesian_ticks(ax);

    let tick_bold_x = ax.config.tick_label_weight_x == Some(FontWeight::Bold);
    let tick_bold_y = ax.config.tick_label_weight_y == Some(FontWeight::Bold);

    if show_x_ticklabels && !x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let mut max_h = 0.0_f64;
        for (i, t) in x_ticks.major.iter().enumerate() {
            let (tw, th) = measure_text(&t.label, tick_fs_x, tick_bold_x, theme);
            let proj_h = tw * sin_t + th * cos_t;
            let proj_w = tw * cos_t + th * sin_t;
            max_h = max_h.max(proj_h);
            if i == 0 {
                m.first_xtick_half_w = 0.5 * proj_w;
            }
            if i + 1 == x_ticks.major.len() {
                m.last_xtick_half_w = 0.5 * proj_w;
            }
        }
        m.xtick_space = tick_mark_x + theme.tick_major_pad + max_h;
    } else if !hide_cartesian && !x_ticks.major.is_empty() {
        m.xtick_space = tick_mark_x;
    }

    if show_y_ticklabels && !y_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_y.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let mut max_w = 0.0_f64;
        for (i, t) in y_ticks.major.iter().enumerate() {
            let (tw, th) = measure_text(&t.label, tick_fs_y, tick_bold_y, theme);
            let proj_w = tw * cos_t + th * sin_t;
            let proj_h = tw * sin_t + th * cos_t;
            max_w = max_w.max(proj_w);
            if i == 0 {
                m.bot_ytick_half_h = 0.5 * proj_h;
            }
            if i + 1 == y_ticks.major.len() {
                m.top_ytick_half_h = 0.5 * proj_h;
            }
        }
        m.ytick_space = tick_mark_y + theme.tick_major_pad + max_w;
    } else if !hide_cartesian && !y_ticks.major.is_empty() {
        m.ytick_space = tick_mark_y;
    }

    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let (pt, frac) = spine_outward_pt_and_frac(side, &ax.config.spine_offsets);
        let dim = match side {
            Side::Left | Side::Right => est_w,
            Side::Top | Side::Bottom => est_h,
        };
        m.main_spine_out.max_side(side, pt + frac * dim);
    }

    let mut account_twin = |twin: &AxesSpec, kind: TwinKind, ticks: &TickResult| {
        let side = twin_active_side(twin, kind);
        let (pt, frac) = spine_outward_pt_and_frac(side, &twin.config.spine_offsets);
        let dim = match side {
            Side::Left | Side::Right => est_w,
            Side::Top | Side::Bottom => est_h,
        };
        let outward = pt + frac * dim;
        let (tick_space, label_space, label_h) = measure_twin_chrome(twin, kind, ticks, theme);
        let tick_fs = match kind {
            TwinKind::TwinX => twin
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
            TwinKind::TwinY => twin
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size),
        };
        if !ticks.major.is_empty() {
            match kind {
                TwinKind::TwinX => {
                    let (_, th0) = measure_text(&ticks.major[0].label, tick_fs, false, theme);
                    let (_, th1) = measure_text(
                        &ticks.major[ticks.major.len() - 1].label,
                        tick_fs,
                        false,
                        theme,
                    );
                    m.bot_ytick_half_h = m.bot_ytick_half_h.max(0.5 * th0);
                    m.top_ytick_half_h = m.top_ytick_half_h.max(0.5 * th1);
                }
                TwinKind::TwinY => {
                    let (tw0, _) = measure_text(&ticks.major[0].label, tick_fs, false, theme);
                    let (tw1, _) = measure_text(
                        &ticks.major[ticks.major.len() - 1].label,
                        tick_fs,
                        false,
                        theme,
                    );
                    m.first_xtick_half_w = m.first_xtick_half_w.max(0.5 * tw0);
                    m.last_xtick_half_w = m.last_xtick_half_w.max(0.5 * tw1);
                }
            }
        }
        m.twin_side_space
            .max_side(side, outward + tick_space + label_space);
        (side, tick_space, label_space, label_h)
    };

    if let (Some(tx), Some(ticks)) = (ax.twin_x.as_deref(), twin_x_ticks) {
        let (side, tick_space, label_space, label_h) = account_twin(tx, TwinKind::TwinX, ticks);
        if side == Side::Right {
            m.twin_x_tick_space = tick_space;
            m.twin_x_label_space = label_space;
            m.twin_x_label_h = label_h;
            m.twin_x_space = tick_space + label_space;
        }
    }

    if let (Some(ty), Some(ticks)) = (ax.twin_y.as_deref(), twin_y_ticks) {
        let (side, tick_space, label_space, label_h) = account_twin(ty, TwinKind::TwinY, ticks);
        if side == Side::Top {
            m.twin_y_tick_space = tick_space;
            m.twin_y_label_space = label_space;
            m.twin_y_label_h = label_h;
            m.twin_y_space = tick_space + label_space;
        }
    }

    for (twin, (kind, ticks)) in ax.extra_twins.iter().zip(extra_twin_ticks.iter()) {
        account_twin(twin, *kind, ticks);
    }

    if keep_xlabel
        && ax.config.axis_on
        && let Some(lbl) = ax
            .config
            .xlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let fs = ax
            .config
            .xlabel_size
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.label_size);
        let (w, h) = measure_text(lbl, fs, false, theme);
        let (_, rot_h) = rotated_label_extents(w, h, effective_xlabel_rotation(ax));
        m.xlabel_h = rot_h;
        m.xlabel_space = effective_label_pad_x(ax, theme) + rot_h;
    }

    if keep_ylabel
        && ax.config.axis_on
        && let Some(lbl) = ax
            .config
            .ylabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    {
        let fs = ax
            .config
            .ylabel_size
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.label_size);
        let (w, h) = measure_text(lbl, fs, false, theme);
        let (rot_w, _) = rotated_label_extents(w, h, effective_ylabel_rotation(ax));
        m.ylabel_h = rot_w;
        m.ylabel_space = effective_label_pad_y(ax, theme) + rot_w;
    }

    let is_bold_title = effective_title_weight(ax, theme) == FontWeight::Bold;
    for opt_t in [
        ax.config.title.as_deref(),
        ax.config.ltitle.as_deref(),
        ax.config.rtitle.as_deref(),
    ] {
        if let Some(t) = opt_t.map(str::trim).filter(|s| !s.is_empty()) {
            let (_, h) = measure_text(t, theme.title_size, is_bold_title, theme);
            m.title_h = m.title_h.max(h);
        }
    }

    if let Some(abc) = abc_text {
        let is_bold = theme.abc_weight == FontWeight::Bold;
        let (w, h) = measure_text(abc, effective_abc_size(ax, theme), is_bold, theme);
        m.abc_w = w;
        m.abc_h = h;
    }

    let outer_abc_h = if matches!(
        abc_loc,
        Some(AbcLocation::UpperLeftOuter | AbcLocation::CenterOuter | AbcLocation::UpperRightOuter)
    ) {
        m.abc_h
    } else {
        0.0
    };
    m.top_text_h = m.title_h.max(outer_abc_h);
    if m.top_text_h > 0.0 {
        m.top_text_space = effective_title_pad(ax, theme) + m.top_text_h;
    }

    for panel in &ax.panels {
        let w = if panel.width_pt.is_finite() {
            panel.width_pt.max(0.0)
        } else {
            0.0
        };
        let gap = compute_panel_gap_pt(panel, ax, &m, theme);
        let extra = panel_outer_extra_pt(panel, theme);
        m.panels.add(panel.side, gap + w + extra);
    }

    for sec in &ax.config.secondary_axes {
        let sm = measure_secondary_axis(sec, ax, tick_mark, theme, &mut m);
        m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
        m.sec_axis_metrics.push(sm);
    }

    // Synthesize top/right secondary axes for WCS primary "bt"/"lr" ticklabel positions
    // and native WCS secondary frame overlays (`get_coords_overlay`)
    if let AxesProjection::Wcs(wcs) = &ax.projection {
        let wp = resolve_wcs_tick_placement(ax);
        let need_top = wp.x_extra_top_ticks && show_x_ticklabels;
        let need_right = wp.y_extra_right_ticks && show_y_ticklabels;
        if need_top || need_right {
            let grid = plotato_geo::compute_wcs_grid(
                wcs,
                x_bounds,
                y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                5,
            );
            if need_top && !grid.top_ticks.is_empty() {
                let sec = SecondaryAxisSpec {
                    side: Side::Top,
                    tick_values: grid.top_ticks.iter().map(|t| t.pixel_pos).collect(),
                    tick_labels: grid.top_ticks.iter().map(|t| t.label.clone()).collect(),
                    label: None,
                };
                let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                m.sec_axis_metrics.push(sm);
            }
            if need_right && !grid.right_ticks.is_empty() {
                let sec = SecondaryAxisSpec {
                    side: Side::Right,
                    tick_values: grid.right_ticks.iter().map(|t| t.pixel_pos).collect(),
                    tick_labels: grid.right_ticks.iter().map(|t| t.label.clone()).collect(),
                    label: None,
                };
                let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                m.sec_axis_metrics.push(sm);
            }
        }
        if !wcs.overlays.is_empty() {
            for overlay in &wcs.overlays {
                let og = plotato_geo::compute_wcs_overlay_grid(
                    wcs,
                    overlay,
                    x_bounds,
                    y_bounds,
                    ax.config.invert_x,
                    ax.config.invert_y,
                    4,
                );
                let (top_label, right_label) = if og.swapped_top_right {
                    (overlay.label_lat.clone(), overlay.label_lon.clone())
                } else {
                    (overlay.label_lon.clone(), overlay.label_lat.clone())
                };
                if overlay.show_top_ticks && !og.top_ticks.is_empty() {
                    let sec = SecondaryAxisSpec {
                        side: Side::Top,
                        tick_values: og.top_ticks.iter().map(|t| t.pixel_pos).collect(),
                        tick_labels: og.top_ticks.iter().map(|t| t.label.clone()).collect(),
                        label: top_label,
                    };
                    let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                    m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                    m.sec_axis_metrics.push(sm);
                }
                if overlay.show_right_ticks && !og.right_ticks.is_empty() {
                    let sec = SecondaryAxisSpec {
                        side: Side::Right,
                        tick_values: og.right_ticks.iter().map(|t| t.pixel_pos).collect(),
                        tick_labels: og.right_ticks.iter().map(|t| t.label.clone()).collect(),
                        label: right_label,
                    };
                    let sm = measure_secondary_axis(&sec, ax, tick_mark, theme, &mut m);
                    m.sec_axes.add(sm.side, sm.tick_space + sm.label_space);
                    m.sec_axis_metrics.push(sm);
                }
            }
        }
    }

    // Reserve outer tick-label gutter for Geo axes when meridian/parallel labels are enabled
    if let AxesProjection::Geo {
        show_labels,
        show_lon_labels,
        show_lat_labels,
        ..
    } = &ax.projection
        && (*show_labels || *show_lon_labels == Some(true) || *show_lat_labels == Some(true))
    {
        let has_lat = show_lat_labels.unwrap_or(*show_labels);
        let has_lon = show_lon_labels.unwrap_or(*show_labels);
        if has_lat {
            m.extra_pad.left += 22.0;
            m.extra_pad.right += 22.0;
        }
        if has_lon {
            m.extra_pad.top += 14.0;
            m.extra_pad.bottom += 14.0;
        }
    }

    // Reserve extra top/right breathing room for Taylor correlation arc title
    if let AxesProjection::Taylor { corr_label, .. } = &ax.projection
        && corr_label
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
    {
        m.extra_pad.top += 12.0;
        m.extra_pad.right += 16.0;
    }

    if !ax.insets.is_empty() && !inset_bounds.is_empty() {
        measure_insets_overhang(
            &ax.insets,
            inset_bounds,
            [0.0, 0.0, 1.0, 1.0],
            est_w,
            est_h,
            theme,
            &mut m,
        );
    }

    m
}
