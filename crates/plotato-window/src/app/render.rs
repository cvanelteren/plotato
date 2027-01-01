use std::time::{Duration, Instant};

use gpui::{
    Context, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, Render,
    ScrollDelta, ScrollEvent, Window, div, img, prelude::*, px, rgb,
};
use plotato_core::ControlDock;

use super::FigureView;
use super::hud::{
    BOTTOM_HUD_HEIGHT_PX, HOVER_THROTTLE_MS, IDLE_CURSOR_HINT, TOP_HUD_HEIGHT_PX, VIEWPORT_PAD_PX,
    hud_palette_for_spec,
};
use crate::export::ExportFormat;
use crate::ipc::InteractiveEvent;
use crate::selection::InteractionTool;
use crate::widgets::{effective_dock, render_widget_dock};

impl Render for FigureView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = hud_palette_for_spec(&self.state.current_spec);
        let grid_on = self.state.is_grid_enabled();
        let (badge_label, badge_bg, badge_text) = if self.state.fast_mode {
            ("Fast", palette.badge_fast_bg, palette.badge_fast_text)
        } else {
            (
                "Quality",
                palette.badge_quality_bg,
                palette.badge_quality_text,
            )
        };

        let can_undo = self.state.can_undo();
        let can_redo = self.state.can_redo();
        let box_active = self.state.tool == InteractionTool::BoxSelect;
        let lasso_active = self.state.tool == InteractionTool::LassoSelect;

        let top_hud = div()
            .h(px(TOP_HUD_HEIGHT_PX))
            .w_full()
            .px_2()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .bg(rgb(palette.bar_bg))
            .border_b_1()
            .border_color(rgb(palette.bar_border))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_1()
                    .child(self.hud_button(
                        "btn-undo",
                        "<",
                        (false, !can_undo),
                        palette,
                        |this, _, _, cx| this.request_undo(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-redo",
                        ">",
                        (false, !can_redo),
                        palette,
                        |this, _, _, cx| this.request_redo(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-reset",
                        "Reset (R)",
                        (false, false),
                        palette,
                        |this, _, _, cx| this.request_reset(cx),
                        cx,
                    ))
                    .child(div().mx_1().w(px(1.0)).h(px(16.0)).bg(rgb(palette.divider)))
                    .child(self.hud_button(
                        "btn-box-select",
                        "Box (B)",
                        (box_active, false),
                        palette,
                        |this, _, _, cx| this.toggle_tool(InteractionTool::BoxSelect, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-lasso-select",
                        "Lasso (L)",
                        (lasso_active, false),
                        palette,
                        |this, _, _, cx| this.toggle_tool(InteractionTool::LassoSelect, cx),
                        cx,
                    ))
                    .child(div().mx_1().w(px(1.0)).h(px(16.0)).bg(rgb(palette.divider)))
                    .child(self.hud_button(
                        "btn-quality",
                        "Quality (Q)",
                        (!self.state.fast_mode, false),
                        palette,
                        |this, _, _, cx| this.toggle_quality(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-grid",
                        "Grid (G)",
                        (grid_on, false),
                        palette,
                        |this, _, _, cx| this.toggle_grid(cx),
                        cx,
                    ))
                    .child(div().mx_1().w(px(1.0)).h(px(16.0)).bg(rgb(palette.divider)))
                    .child(self.hud_button(
                        "btn-svg",
                        "SVG (S)",
                        (false, false),
                        palette,
                        |this, _, _, cx| this.export_format(ExportFormat::Svg, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-pdf",
                        "PDF (E)",
                        (false, false),
                        palette,
                        |this, _, _, cx| this.export_format(ExportFormat::Pdf, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-png",
                        "PNG (P)",
                        (false, false),
                        palette,
                        |this, _, _, cx| this.export_format(ExportFormat::Png, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-publish",
                        "Publish...",
                        (self.publish_menu_open, false),
                        palette,
                        |this, _, _, cx| {
                            this.publish_menu_open = !this.publish_menu_open;
                            this.open_dropdown_id = None;
                            cx.notify();
                        },
                        cx,
                    ))
                    .when(self.editor.is_available(), |row| {
                        row.child(div().mx_1().w(px(1.0)).h(px(16.0)).bg(rgb(palette.divider)))
                            .child(self.hud_button(
                                "btn-edit-mode",
                                if self.editor.active {
                                    "Edit: ON (I)"
                                } else {
                                    "Edit (I)"
                                },
                                (self.editor.active, false),
                                palette,
                                |this, _, _, cx| this.toggle_edit_mode(cx),
                                cx,
                            ))
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .px_2()
                            .py(px(1.0))
                            .rounded_sm()
                            .bg(rgb(badge_bg))
                            .text_xs()
                            .text_color(rgb(badge_text))
                            .child(badge_label),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child(format!("{:.1} ms", self.state.last_render_ms)),
                    ),
            );

        let mut viewport = div()
            .id("plot-viewport")
            .flex_1()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .p(px(VIEWPORT_PAD_PX))
            .bg(rgb(palette.canvas_bg))
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    this.focus_handle.focus(window, cx);
                    this.publish_menu_open = false;
                    this.open_dropdown_id = None;
                    this.scroll_gesture_active = false;
                    let pt = this.window_pos_to_canvas_pt(event.position, window);
                    if this.handle_editor_mouse_down(pt, cx) {
                        this.drag_target = None;
                        this.drag_snapshot_pushed = false;
                        this.last_mouse_pt = None;
                        return;
                    }
                    if event.click_count >= 2 && this.state.tool == InteractionTool::PanOrbit {
                        this.drag_target = None;
                        this.drag_snapshot_pushed = false;
                        this.last_mouse_pt = None;
                        this.request_reset(cx);
                        return;
                    }
                    let effective_tool =
                        if this.state.tool == InteractionTool::PanOrbit && event.modifiers.shift {
                            this.temp_box_select_active = true;
                            InteractionTool::BoxSelect
                        } else {
                            this.temp_box_select_active = false;
                            this.state.tool
                        };
                    match effective_tool {
                        InteractionTool::BoxSelect => {
                            if let Some(axes_id) = this.state.hit_test_axes(pt.0, pt.1) {
                                this.state
                                    .selection
                                    .begin_box(axes_id, pt.0, pt.1, "brush_0");
                            }
                            this.drag_target = None;
                            cx.notify();
                        }
                        InteractionTool::LassoSelect => {
                            if let Some(axes_id) = this.state.hit_test_axes(pt.0, pt.1) {
                                this.state
                                    .selection
                                    .begin_lasso(axes_id, pt.0, pt.1, "brush_0");
                            }
                            this.drag_target = None;
                            cx.notify();
                        }
                        InteractionTool::PanOrbit => {
                            this.drag_target =
                                this.state.hit_test_axes(pt.0, pt.1).and_then(|id| {
                                    this.state
                                        .layout
                                        .axes
                                        .iter()
                                        .find(|a| a.axes_id == id)
                                        .map(|a| (id, a.plot_box))
                                });
                            this.drag_snapshot_pushed = false;
                            this.last_mouse_pt = Some(pt);
                            this.state.update_cursor(pt.0, pt.1);
                            cx.notify();
                        }
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _event: &MouseUpEvent, window, cx| {
                    if this.handle_editor_mouse_up(window, cx) {
                        return;
                    }
                    if this.state.selection.is_drafting() {
                        if this
                            .state
                            .selection
                            .commit(&this.state.current_spec, &this.state.layout)
                        {
                            let count = this.state.selection.committed_points.len();
                            this.state.status_message = Some(format!("Selected {count} point(s)"));
                            if let Some(axes_id) = this.state.selection.active_axes_id {
                                this.emit_ipc(InteractiveEvent::Selection {
                                    brush_id: this.state.selection.brush_id.clone(),
                                    axes_id,
                                    mode: this.state.selection.mode,
                                    indices: this.state.selection.committed_indices.clone(),
                                    points: this.state.selection.committed_points.clone(),
                                    bounds: this.state.selection.data_bounds,
                                });
                            }
                        }
                        this.temp_box_select_active = false;
                        cx.notify();
                        return;
                    }
                    let finished_axes = this.drag_target.map(|(id, _)| id);
                    this.drag_target = None;
                    this.drag_snapshot_pushed = false;
                    this.last_mouse_pt = None;
                    if this.dirty_hq {
                        this.request_hq_settle();
                        if let Some(aid) = finished_axes {
                            this.emit_viewport_or_camera_event(aid);
                        }
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                let pt = this.window_pos_to_canvas_pt(event.position, window);
                if this.handle_editor_mouse_move(pt, event.dragging(), cx) {
                    return;
                }
                if event.dragging() {
                    if this.state.selection.is_drafting() {
                        if this.state.selection.draft_box_pt.is_some() {
                            this.state.selection.update_box(pt.0, pt.1);
                        } else {
                            this.state.selection.push_lasso_point(pt.0, pt.1);
                        }
                        cx.notify();
                        return;
                    }
                    if let (Some((axes_id, pb)), Some(prev)) =
                        (this.drag_target, this.last_mouse_pt)
                    {
                        let pre_drag_snap = if !this.drag_snapshot_pushed {
                            Some(this.state.capture_view_snapshot())
                        } else {
                            None
                        };
                        if this.state.drag_locked_from(axes_id, pb, prev, pt) {
                            if let Some(before) = pre_drag_snap {
                                let after = this.state.capture_view_snapshot();
                                if before != after {
                                    this.state.push_snapshot_before_mutation(before);
                                    this.drag_snapshot_pushed = true;
                                }
                            }
                            this.last_mouse_pt = Some(pt);
                            this.request_interactive();
                            return;
                        }
                    }
                } else {
                    if this.dirty_hq && this.drag_target.is_some() {
                        this.request_hq_settle();
                    }
                    this.drag_target = None;
                    this.drag_snapshot_pushed = false;
                    this.last_mouse_pt = None;
                }
                if this.last_hover_notify.elapsed() >= Duration::from_millis(HOVER_THROTTLE_MS) {
                    this.last_hover_notify = Instant::now();
                    if this.state.update_cursor_changed(pt.0, pt.1) {
                        cx.notify();
                    }
                }
            }))
            .on_scroll(cx.listener(|this, event: &ScrollEvent, window, cx| {
                if this.editor.active && this.editor.is_available() {
                    return;
                }
                let dy = match event.delta {
                    ScrollDelta::Lines(delta) => delta.y as f64,
                    ScrollDelta::Pixels(delta) => {
                        let py: f32 = delta.y.into();
                        (py as f64) / 24.0
                    }
                };
                if dy.abs() < 1e-6 {
                    return;
                }
                let factor = (-dy * 0.12).exp().clamp(0.5, 2.0);
                let pt = this.window_pos_to_canvas_pt(event.position, window);
                let pre_scroll_snap = if !this.scroll_gesture_active {
                    Some(this.state.capture_view_snapshot())
                } else {
                    None
                };
                let changed = if event.modifiers.shift {
                    this.state.zoom_fov_at_fast(pt.0, pt.1, factor)
                        || this.state.zoom_at_fast(pt.0, pt.1, factor)
                } else {
                    this.state.zoom_at_fast(pt.0, pt.1, factor)
                };
                if changed {
                    let scrolled_axes = this.state.hit_test_axes(pt.0, pt.1);
                    if let Some(before) = pre_scroll_snap {
                        this.state.push_snapshot_before_mutation(before);
                        this.scroll_gesture_active = true;
                    }
                    this.request_interactive();
                    this.scroll_settle_gen = this.scroll_settle_gen.wrapping_add(1);
                    let my_gen = this.scroll_settle_gen;
                    cx.spawn_in(window, async move |weak, cx| {
                        cx.background_executor()
                            .timer(Duration::from_millis(120))
                            .await;
                        let _ = weak.update_in(cx, |this, _window, cx| {
                            if this.scroll_settle_gen == my_gen {
                                this.scroll_gesture_active = false;
                                if this.dirty_hq {
                                    this.request_hq_settle();
                                    if let Some(aid) = scrolled_axes {
                                        this.emit_viewport_or_camera_event(aid);
                                    }
                                }
                                cx.notify();
                            }
                        });
                    })
                    .detach();
                }
            }));

        if let Some(rendered) = &self.render_image {
            let (_, _, img_w, img_h, scale) = self.fitted_sheet_rect(window);
            let mut overlays = self.render_sheet_overlays(scale, img_w, img_h, palette);
            overlays.extend(self.render_editor_overlays(scale, img_w, img_h, palette));
            let mut sheet = div()
                .relative()
                .w(px(img_w as f32 + 2.0))
                .h(px(img_h as f32 + 2.0))
                .border_1()
                .border_color(rgb(palette.frame_border))
                .overflow_hidden()
                .child(
                    img(rendered.clone())
                        .size_full()
                        .object_fit(ObjectFit::Contain),
                );
            for ov in overlays {
                sheet = sheet.child(ov);
            }
            viewport = viewport.child(sheet);
        }

        // Compose viewport + optional docked reactive widget bar
        let widget_dock = self
            .state
            .current_spec
            .interactive
            .as_ref()
            .filter(|i| !i.controls.is_empty())
            .map(|inter| {
                let dock = effective_dock(inter);
                let el =
                    render_widget_dock(inter, dock, self.widget_dock_collapsed, palette, self, cx);
                (dock, el)
            });

        let main_area = match widget_dock {
            Some((ControlDock::Top, dock_el)) => {
                if self.widget_dock_collapsed {
                    viewport.into_any_element()
                } else {
                    div()
                        .flex_1()
                        .w_full()
                        .flex()
                        .flex_col()
                        .child(dock_el)
                        .child(viewport)
                        .into_any_element()
                }
            }
            Some((ControlDock::Bottom | ControlDock::Auto, dock_el)) => {
                if self.widget_dock_collapsed {
                    viewport.into_any_element()
                } else {
                    div()
                        .flex_1()
                        .w_full()
                        .flex()
                        .flex_col()
                        .child(viewport)
                        .child(dock_el)
                        .into_any_element()
                }
            }
            Some((ControlDock::Right, dock_el)) => div()
                .flex_1()
                .w_full()
                .flex()
                .flex_row()
                .child(viewport)
                .child(dock_el)
                .into_any_element(),
            Some((ControlDock::Left, dock_el)) => div()
                .flex_1()
                .w_full()
                .flex()
                .flex_row()
                .child(dock_el)
                .child(viewport)
                .into_any_element(),
            None => viewport.into_any_element(),
        };

        let main_area = if self.editor.active && self.editor.is_available() {
            let center_col = if self.editor.diff_open {
                div()
                    .flex_1()
                    .size_full()
                    .flex()
                    .flex_col()
                    .overflow_hidden()
                    .child(main_area)
                    .child(self.render_editor_diff_drawer(palette, cx))
                    .into_any_element()
            } else {
                main_area
            };
            div()
                .flex_1()
                .w_full()
                .flex()
                .flex_row()
                .overflow_hidden()
                .child(center_col)
                .child(self.render_editor_panel(palette, cx))
                .into_any_element()
        } else {
            main_area
        };

        let idle_hint = if self.editor.active && self.editor.is_available() {
            "Click label/legend to select | Drag to move | I toggle edit | R reset"
        } else {
            IDLE_CURSOR_HINT
        };
        let (cursor_text, cursor_color) = match self.state.cursor_readout() {
            Some(readout) => (readout.to_string(), palette.text_primary),
            None => (idle_hint.to_string(), palette.text_muted),
        };
        let status_toast = self.state.status_message().unwrap_or("");
        let toast_color = if status_toast.starts_with("Export error")
            || status_toast.starts_with("Render error")
            || status_toast.starts_with("IPC")
            || status_toast.starts_with("Edit error")
            || status_toast.starts_with("Save error")
            || status_toast.starts_with("Undo error")
            || status_toast.starts_with("Reset error")
            || status_toast.starts_with("Editor sync error")
        {
            palette.toast_err
        } else {
            palette.toast_ok
        };

        let mut cursor_group = div()
            .flex()
            .flex_row()
            .items_center()
            .gap_2()
            .child(div().text_color(rgb(cursor_color)).child(cursor_text));
        if let Some(hovered) = self.state.hovered_point() {
            cursor_group = cursor_group.child(
                div()
                    .px_2()
                    .py(px(1.0))
                    .rounded_sm()
                    .bg(rgb(palette.snap_badge_bg))
                    .border_1()
                    .border_color(rgb(palette.snap_badge_border))
                    .text_color(rgb(palette.snap_badge_text))
                    .child(hovered.format_readout()),
            );
        }

        let bottom_hud = div()
            .h(px(BOTTOM_HUD_HEIGHT_PX))
            .w_full()
            .px_3()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .bg(rgb(palette.bar_bg))
            .border_t_1()
            .border_color(rgb(palette.bar_border))
            .text_xs()
            .child(cursor_group)
            .child(
                div()
                    .text_color(rgb(toast_color))
                    .child(status_toast.to_string()),
            );

        let mut root = div()
            .id("plotato-viewer-root")
            .relative()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                if this.editor.drag.is_some() {
                    let pt = this.window_pos_to_canvas_pt(event.position, window);
                    let _ = this.handle_editor_mouse_move(pt, event.dragging(), cx);
                    return;
                }
                if this.active_slider_drag.is_some() && event.dragging() {
                    let mx: f32 = event.position.x.into();
                    this.update_slider_drag(mx, false, cx);
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, window, cx| {
                    if this.editor.drag.is_some() {
                        let _ = this.handle_editor_mouse_up(window, cx);
                        return;
                    }
                    if this.active_slider_drag.is_some() {
                        let mx: f32 = event.position.x.into();
                        this.update_slider_drag(mx, true, cx);
                        this.active_slider_drag = None;
                    }
                }),
            )
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(palette.canvas_bg))
            .child(top_hud)
            .child(main_area)
            .child(bottom_hud);

        if self.publish_menu_open {
            root = root.child(self.render_publish_menu(palette, cx));
        }
        root
    }
}
