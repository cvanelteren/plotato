//! Native `gpui 0.3` docked reactive widget bar (`Slider` + playback transport,
//! `Toggle`, `Dropdown`, and `Custom` plugin fallback) and pure-Rust dock layout helpers.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use gpui::{Context, MouseButton, MouseDownEvent, canvas, div, prelude::*, px, rgb};
use plotato_core::{ControlDock, ControlSpec, InteractiveSpec, LoopMode, ParamValue};

use crate::app::{FigureView, HudPalette};

/// Height of a horizontal top/bottom reactive widget bar row in pixels.
pub(crate) const WIDGET_ROW_HEIGHT_PX: f32 = 42.0;

/// Width of an expanded left/right reactive widget sidebar in pixels.
pub(crate) const WIDGET_SIDEBAR_WIDTH_PX: f32 = 248.0;

/// Width of a collapsed left/right widget dock tab in pixels.
pub(crate) const WIDGET_COLLAPSED_TAB_PX: f32 = 26.0;

/// Resolve [`ControlDock::Auto`] into a concrete placement (`Bottom` for `<= 3` controls,
/// `Right` sidebar for `> 3` controls).
pub(crate) fn effective_dock(inter: &InteractiveSpec) -> ControlDock {
    match inter.layout.dock {
        ControlDock::Auto => {
            if inter.controls.len() <= 3 {
                ControlDock::Bottom
            } else {
                ControlDock::Right
            }
        }
        explicit => explicit,
    }
}

/// Compute viewport insets `(top, right, bottom, left)` in pixels reserved for the active
/// reactive widget dock so figure sheet coordinate mapping stays exact.
pub(crate) fn dock_insets(
    inter: Option<&InteractiveSpec>,
    collapsed: bool,
) -> (f32, f32, f32, f32) {
    let Some(inter) = inter else {
        return (0.0, 0.0, 0.0, 0.0);
    };
    if inter.controls.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    match effective_dock(inter) {
        ControlDock::Top => (
            if collapsed { 0.0 } else { WIDGET_ROW_HEIGHT_PX },
            0.0,
            0.0,
            0.0,
        ),
        ControlDock::Bottom | ControlDock::Auto => (
            0.0,
            0.0,
            if collapsed { 0.0 } else { WIDGET_ROW_HEIGHT_PX },
            0.0,
        ),
        ControlDock::Right => (
            0.0,
            if collapsed {
                WIDGET_COLLAPSED_TAB_PX
            } else {
                WIDGET_SIDEBAR_WIDTH_PX
            },
            0.0,
            0.0,
        ),
        ControlDock::Left => (
            0.0,
            0.0,
            0.0,
            if collapsed {
                WIDGET_COLLAPSED_TAB_PX
            } else {
                WIDGET_SIDEBAR_WIDTH_PX
            },
        ),
    }
}

/// Snap a raw numeric value onto the slider grid `[min, max]` with step `step`.
pub(crate) fn snap_slider_value(raw: f64, min: f64, max: f64, step: f64) -> f64 {
    if !raw.is_finite() {
        return min;
    }
    let clamped = raw.clamp(min, max);
    if !step.is_finite() || step <= 0.0 {
        return clamped;
    }
    let steps = ((clamped - min) / step).round();
    let snapped = (min + steps * step).clamp(min, max);
    if snapped.abs() < 1e-12 && min <= 0.0 && max >= 0.0 {
        0.0
    } else {
        snapped
    }
}

/// Format a slider numeric value for display using optional `format_hint` and `unit`.
pub(crate) fn format_slider_value(
    value: f64,
    step: f64,
    unit: Option<&str>,
    format_hint: Option<&str>,
) -> String {
    let decimals = infer_decimals(step, format_hint);
    let num = format!("{value:.decimals$}");
    if let Some(hint) = format_hint
        && let Some(start) = hint.find('{')
        && let Some(rel_end) = hint[start..].find('}')
    {
        let end = start + rel_end + 1;
        let mut out = String::with_capacity(hint.len() + num.len());
        out.push_str(&hint[..start]);
        out.push_str(&num);
        out.push_str(&hint[end..]);
        return out;
    }
    match unit.filter(|u| !u.is_empty()) {
        Some(u) => format!("{num} {u}"),
        None => num,
    }
}

fn infer_decimals(step: f64, format_hint: Option<&str>) -> usize {
    if let Some(hint) = format_hint
        && let Some(dot) = hint.find(":.")
    {
        let digits: String = hint[dot + 2..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(p) = digits.parse::<usize>() {
            return p.min(6);
        }
    }
    if !step.is_finite() || step <= 0.0 || step >= 1.0 {
        return if step.fract().abs() < 1e-9 { 0 } else { 2 };
    }
    let d = (-step.log10()).ceil().clamp(0.0, 6.0) as usize;
    d.max(1)
}

/// Advance a slider by one playback tick according to `mode`.
///
/// Returns `(next_value, keep_playing)`.
pub(crate) fn advance_playback_step(
    value: f64,
    min: f64,
    max: f64,
    step: f64,
    mode: LoopMode,
    direction: &mut f64,
) -> (f64, bool) {
    let eff_step = if step.is_finite() && step > 0.0 {
        step
    } else {
        (max - min) / 100.0
    };
    if *direction == 0.0 {
        *direction = 1.0;
    }
    let candidate = value + eff_step * direction.signum();
    let eps = eff_step * 1e-4;
    match mode {
        LoopMode::Once => {
            if candidate >= max - eps {
                (max, false)
            } else {
                (snap_slider_value(candidate, min, max, eff_step), true)
            }
        }
        LoopMode::Loop => {
            if candidate > max + eps {
                (min, true)
            } else {
                (snap_slider_value(candidate, min, max, eff_step), true)
            }
        }
        LoopMode::PingPong => {
            if candidate >= max - eps {
                *direction = -1.0;
                (max, true)
            } else if candidate <= min + eps {
                *direction = 1.0;
                (min, true)
            } else {
                (snap_slider_value(candidate, min, max, eff_step), true)
            }
        }
    }
}

/// Tracks active slider playback loops and ping-pong directions.
#[derive(Debug, Default, Clone)]
pub(crate) struct PlaybackState {
    /// Maps active playing `control_id -> direction (+1.0 or -1.0)`.
    pub playing: HashMap<String, f64>,
}

impl PlaybackState {
    pub(crate) fn is_playing(&self, id: &str) -> bool {
        self.playing.contains_key(id)
    }

    pub(crate) fn toggle(&mut self, id: &str) -> bool {
        if self.playing.remove(id).is_some() {
            false
        } else {
            self.playing.insert(id.to_string(), 1.0);
            true
        }
    }

    pub(crate) fn stop(&mut self, id: &str) {
        self.playing.remove(id);
    }

    pub(crate) fn stop_all(&mut self) {
        self.playing.clear();
    }
}

/// Screen-space `(origin_x_px, width_px)` map updated during paint for pointer-draggable sliders.
pub(crate) type SliderTrackBoundsMap = Arc<Mutex<HashMap<String, (f32, f32)>>>;

/// Render the docked reactive widget bar for `inter` into a `gpui` element.
pub(crate) fn render_widget_dock(
    inter: &InteractiveSpec,
    dock: ControlDock,
    collapsed: bool,
    palette: HudPalette,
    view: &FigureView,
    cx: &mut Context<FigureView>,
) -> gpui::Div {
    let is_sidebar = matches!(dock, ControlDock::Left | ControlDock::Right);

    if collapsed && is_sidebar {
        let chevron = if dock == ControlDock::Right { "<" } else { ">" };
        return div()
            .w(px(WIDGET_COLLAPSED_TAB_PX))
            .h_full()
            .bg(rgb(palette.bar_bg))
            .border_l_1()
            .border_color(rgb(palette.bar_border))
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .id("btn-widget-dock-expand")
                    .px_1()
                    .py_2()
                    .rounded_sm()
                    .bg(rgb(palette.btn_bg))
                    .border_1()
                    .border_color(rgb(palette.btn_border))
                    .text_xs()
                    .text_color(rgb(palette.text_primary))
                    .cursor_pointer()
                    .hover(move |s| s.bg(rgb(palette.btn_hover)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_widget_dock_collapsed(cx);
                    }))
                    .child(chevron),
            );
    }

    let mut container = if is_sidebar {
        let base = div()
            .w(px(WIDGET_SIDEBAR_WIDTH_PX))
            .h_full()
            .p_2()
            .flex()
            .flex_col()
            .gap_2()
            .bg(rgb(palette.bar_bg))
            .overflow_hidden();
        if dock == ControlDock::Right {
            base.border_l_1().border_color(rgb(palette.bar_border))
        } else {
            base.border_r_1().border_color(rgb(palette.bar_border))
        }
    } else {
        let base = div()
            .h(px(WIDGET_ROW_HEIGHT_PX))
            .w_full()
            .px_3()
            .flex()
            .flex_row()
            .items_center()
            .gap_3()
            .bg(rgb(palette.bar_bg));
        if dock == ControlDock::Top {
            base.border_b_1().border_color(rgb(palette.bar_border))
        } else {
            base.border_t_1().border_color(rgb(palette.bar_border))
        }
    };

    if is_sidebar {
        let collapse_glyph = if dock == ControlDock::Right { ">" } else { "<" };
        container = container.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .pb_1()
                .border_b_1()
                .border_color(rgb(palette.bar_border))
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(palette.text_muted))
                        .child("Controls (W)"),
                )
                .child(
                    div()
                        .id("btn-widget-dock-collapse")
                        .px_1()
                        .rounded_sm()
                        .bg(rgb(palette.btn_bg))
                        .border_1()
                        .border_color(rgb(palette.btn_border))
                        .text_xs()
                        .text_color(rgb(palette.text_primary))
                        .cursor_pointer()
                        .hover(move |s| s.bg(rgb(palette.btn_hover)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.toggle_widget_dock_collapsed(cx);
                        }))
                        .child(collapse_glyph),
                ),
        );
    }

    for (idx, ctrl) in inter.controls.iter().enumerate() {
        container = container.child(render_control_item(
            idx, ctrl, is_sidebar, palette, view, cx,
        ));
    }

    container
}

fn render_control_item(
    idx: usize,
    ctrl: &ControlSpec,
    is_sidebar: bool,
    palette: HudPalette,
    view: &FigureView,
    cx: &mut Context<FigureView>,
) -> gpui::Div {
    match ctrl {
        ControlSpec::Slider {
            id,
            label,
            min,
            max,
            step,
            value,
            unit,
            format,
            play,
            ..
        } => {
            let current = view
                .control_value(id)
                .and_then(ParamValue::as_f64)
                .unwrap_or(*value);
            let span = (*max - *min).max(1e-12);
            let frac = ((current - *min) / span).clamp(0.0, 1.0) as f32;
            let track_w: f32 = if is_sidebar { 190.0 } else { 132.0 };
            let fill_w = (track_w * frac).clamp(0.0, track_w);
            let thumb_left = (fill_w - 5.0).clamp(0.0, (track_w - 10.0).max(0.0));
            let formatted = format_slider_value(current, *step, unit.as_deref(), format.as_deref());

            let id_canvas = id.clone();
            let track_bounds = view.slider_track_bounds();
            let id_down = id.clone();
            let (s_min, s_max, s_step) = (*min, *max, *step);

            let track = div()
                .id(("slider-track", idx))
                .relative()
                .w(px(track_w))
                .h(px(16.0))
                .flex()
                .items_center()
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, event: &MouseDownEvent, _window, cx| {
                        let mx: f32 = event.position.x.into();
                        this.begin_slider_drag(&id_down, s_min, s_max, s_step, mx, cx);
                    }),
                )
                .child(
                    canvas(
                        move |bounds, _window, _cx| {
                            let ox: f32 = bounds.origin.x.into();
                            let w: f32 = bounds.size.width.into();
                            if let Ok(mut map) = track_bounds.lock() {
                                map.insert(id_canvas.clone(), (ox, w));
                            }
                        },
                        |_, _, _, _| {},
                    )
                    .absolute()
                    .size_full(),
                )
                .child(
                    div()
                        .w_full()
                        .h(px(4.0))
                        .rounded_sm()
                        .bg(rgb(palette.btn_border)),
                )
                .child(
                    div()
                        .absolute()
                        .left(px(0.0))
                        .w(px(fill_w))
                        .h(px(4.0))
                        .rounded_sm()
                        .bg(rgb(palette.btn_toggled_border)),
                )
                .child(
                    div()
                        .absolute()
                        .left(px(thumb_left))
                        .w(px(10.0))
                        .h(px(10.0))
                        .rounded_full()
                        .bg(rgb(palette.btn_toggled_text))
                        .border_1()
                        .border_color(rgb(palette.bar_bg)),
                );

            let mut row = div().flex().items_center().gap_2();
            if is_sidebar {
                row = row.flex_col().items_start().w_full().gap_1();
            } else {
                row = row.flex_row();
            }

            let mut header = div()
                .flex()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(palette.text_primary))
                        .child(label.clone()),
                )
                .child(
                    div()
                        .px_1()
                        .rounded_sm()
                        .bg(rgb(palette.btn_bg))
                        .border_1()
                        .border_color(rgb(palette.btn_border))
                        .text_xs()
                        .text_color(rgb(palette.text_muted))
                        .child(formatted),
                );

            if play.is_some() {
                let playing = view.is_slider_playing(id);
                let id_play = id.clone();
                header = header.child(
                    div()
                        .id(("slider-play", idx))
                        .px_1()
                        .py(px(1.0))
                        .rounded_sm()
                        .bg(rgb(if playing {
                            palette.btn_toggled_bg
                        } else {
                            palette.btn_bg
                        }))
                        .border_1()
                        .border_color(rgb(if playing {
                            palette.btn_toggled_border
                        } else {
                            palette.btn_border
                        }))
                        .text_xs()
                        .text_color(rgb(if playing {
                            palette.btn_toggled_text
                        } else {
                            palette.text_primary
                        }))
                        .cursor_pointer()
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.toggle_slider_playback(&id_play, window, cx);
                        }))
                        .child(if playing { "Pause" } else { "Play" }),
                );
            }

            row.child(header).child(track)
        }
        ControlSpec::Toggle {
            id, label, value, ..
        } => {
            let active = view
                .control_value(id)
                .and_then(ParamValue::as_bool)
                .unwrap_or(*value);
            let id_click = id.clone();
            let (bg, border, text) = if active {
                (
                    palette.btn_toggled_bg,
                    palette.btn_toggled_border,
                    palette.btn_toggled_text,
                )
            } else {
                (palette.btn_bg, palette.btn_border, palette.text_primary)
            };
            div().flex().flex_row().items_center().child(
                div()
                    .id(("ctrl-toggle", idx))
                    .px_2()
                    .py(px(2.0))
                    .rounded_sm()
                    .bg(rgb(bg))
                    .border_1()
                    .border_color(rgb(border))
                    .text_xs()
                    .text_color(rgb(text))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.apply_control_update(&id_click, ParamValue::Bool(!active), true, cx);
                    }))
                    .child(format!("{label}: {}", if active { "ON" } else { "OFF" })),
            )
        }
        ControlSpec::Dropdown {
            id,
            label,
            options,
            selected,
            ..
        } => {
            let current_val = view
                .control_value(id)
                .map(ParamValue::to_key_string)
                .unwrap_or_else(|| selected.clone());
            let current_lbl = options
                .iter()
                .find(|o| o.value == current_val)
                .map(|o| o.label.clone())
                .unwrap_or(current_val);
            let is_open = view.open_dropdown_id() == Some(id.as_str());
            let id_toggle = id.clone();

            let mut wrapper = div()
                .relative()
                .flex()
                .flex_row()
                .items_center()
                .gap_1()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(palette.text_muted))
                        .child(label.clone()),
                )
                .child(
                    div()
                        .id(("ctrl-dropdown", idx))
                        .px_2()
                        .py(px(2.0))
                        .rounded_sm()
                        .bg(rgb(palette.btn_bg))
                        .border_1()
                        .border_color(rgb(if is_open {
                            palette.btn_toggled_border
                        } else {
                            palette.btn_border
                        }))
                        .text_xs()
                        .text_color(rgb(palette.text_primary))
                        .cursor_pointer()
                        .hover(move |s| s.bg(rgb(palette.btn_hover)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.toggle_dropdown_open(&id_toggle, cx);
                        }))
                        .child(format!("{current_lbl} v")),
                );

            if is_open {
                let mut menu = div()
                    .absolute()
                    .bottom(px(26.0))
                    .left(px(0.0))
                    .min_w(px(130.0))
                    .p_1()
                    .rounded_sm()
                    .bg(rgb(palette.bar_bg))
                    .border_1()
                    .border_color(rgb(palette.btn_border))
                    .flex()
                    .flex_col()
                    .gap(px(2.0));
                for (opt_i, opt) in options.iter().enumerate() {
                    let id_sel = id.clone();
                    let val_sel = opt.value.clone();
                    let is_cur = opt.label == current_lbl;
                    menu = menu.child(
                        div()
                            .id(("ctrl-dropdown-opt", idx * 1000 + opt_i))
                            .px_2()
                            .py(px(2.0))
                            .rounded_sm()
                            .bg(rgb(if is_cur {
                                palette.btn_toggled_bg
                            } else {
                                palette.btn_bg
                            }))
                            .text_xs()
                            .text_color(rgb(if is_cur {
                                palette.btn_toggled_text
                            } else {
                                palette.text_primary
                            }))
                            .cursor_pointer()
                            .hover(move |s| s.bg(rgb(palette.btn_hover)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.select_dropdown_option(&id_sel, &val_sel, cx);
                            }))
                            .child(opt.label.clone()),
                    );
                }
                wrapper = wrapper.child(menu);
            }
            wrapper
        }
        ControlSpec::Custom {
            label, plugin_kind, ..
        } => div()
            .px_2()
            .py(px(2.0))
            .rounded_sm()
            .bg(rgb(palette.btn_bg))
            .border_1()
            .border_color(rgb(palette.btn_border))
            .text_xs()
            .text_color(rgb(palette.text_muted))
            .child(format!("{label} [{plugin_kind}]")),
        _ => div(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::InteractiveLayoutSpec;

    #[test]
    fn dock_resolution_and_insets_follow_auto_rule() {
        let mut inter = InteractiveSpec::default();
        assert_eq!(dock_insets(Some(&inter), false), (0.0, 0.0, 0.0, 0.0));

        for i in 0..3 {
            inter.controls.push(ControlSpec::Toggle {
                id: format!("t{i}"),
                label: format!("T{i}"),
                value: false,
                bindings: Vec::new(),
                host_callback: false,
            });
        }
        assert_eq!(effective_dock(&inter), ControlDock::Bottom);
        assert_eq!(
            dock_insets(Some(&inter), false),
            (0.0, 0.0, WIDGET_ROW_HEIGHT_PX, 0.0)
        );

        inter.controls.push(ControlSpec::Toggle {
            id: "t3".to_string(),
            label: "T3".to_string(),
            value: false,
            bindings: Vec::new(),
            host_callback: false,
        });
        assert_eq!(effective_dock(&inter), ControlDock::Right);
        assert_eq!(
            dock_insets(Some(&inter), false),
            (0.0, WIDGET_SIDEBAR_WIDTH_PX, 0.0, 0.0)
        );
        assert_eq!(
            dock_insets(Some(&inter), true),
            (0.0, WIDGET_COLLAPSED_TAB_PX, 0.0, 0.0)
        );

        inter.layout = InteractiveLayoutSpec {
            dock: ControlDock::Top,
            ..InteractiveLayoutSpec::default()
        };
        assert_eq!(effective_dock(&inter), ControlDock::Top);
        assert_eq!(
            dock_insets(Some(&inter), false),
            (WIDGET_ROW_HEIGHT_PX, 0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn slider_snap_format_and_playback_modes() {
        assert!((snap_slider_value(2.37, 0.0, 10.0, 0.5) - 2.5).abs() < 1e-9);
        assert!((snap_slider_value(-5.0, 0.0, 10.0, 0.5) - 0.0).abs() < 1e-9);
        assert!((snap_slider_value(99.0, 0.0, 10.0, 0.5) - 10.0).abs() < 1e-9);

        assert_eq!(format_slider_value(2.5, 0.5, Some("Hz"), None), "2.5 Hz");
        assert_eq!(
            format_slider_value(2.754, 0.01, None, Some("t = {:.2} s")),
            "t = 2.75 s"
        );

        let mut dir = 1.0;
        assert_eq!(
            advance_playback_step(9.0, 0.0, 10.0, 1.0, LoopMode::Once, &mut dir),
            (10.0, false)
        );

        dir = 1.0;
        assert_eq!(
            advance_playback_step(10.0, 0.0, 10.0, 1.0, LoopMode::Loop, &mut dir),
            (0.0, true)
        );

        dir = 1.0;
        assert_eq!(
            advance_playback_step(9.0, 0.0, 10.0, 1.0, LoopMode::PingPong, &mut dir),
            (10.0, true)
        );
        assert_eq!(dir, -1.0);
        assert_eq!(
            advance_playback_step(1.0, 0.0, 10.0, 1.0, LoopMode::PingPong, &mut dir),
            (0.0, true)
        );
        assert_eq!(dir, 1.0);
    }
}
