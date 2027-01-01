use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use gpui::{Context, KeyDownEvent, Pixels, Point, RenderImage, Window, div, prelude::*, px, rgb};
use plotato_core::{ControlSpec, FigureSpec, ParamValue, UpdateTier};

use super::FigureView;
use super::hud::{BOTTOM_HUD_HEIGHT_PX, HudPalette, TOP_HUD_HEIGHT_PX, VIEWPORT_PAD_PX};
use crate::export::ExportFormat;
use crate::ipc::InteractiveEvent;
use crate::selection::InteractionTool;
use crate::widgets::{advance_playback_step, dock_insets};
use crate::worker::{RenderJob, snapshot_axes_views};

impl FigureView {
    pub(crate) fn toggle_slider_playback(
        &mut self,
        id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.playback.toggle(id) {
            cx.notify();
            return;
        }
        let fps = self
            .state
            .current_spec
            .interactive
            .as_ref()
            .and_then(|i| i.control(id))
            .and_then(|c| match c {
                ControlSpec::Slider { play: Some(p), .. } => Some(p.fps.clamp(1.0, 120.0)),
                _ => None,
            })
            .unwrap_or(24.0);
        self.playback_gen = self.playback_gen.wrapping_add(1);
        let my_gen = self.playback_gen;
        let control_id = id.to_string();
        let interval = Duration::from_secs_f64(1.0 / fps);

        cx.spawn_in(window, async move |weak, cx| {
            loop {
                cx.background_executor().timer(interval).await;
                let keep_going = weak
                    .update_in(cx, |this, _window, cx| {
                        if this.playback_gen != my_gen || !this.playback.is_playing(&control_id) {
                            return false;
                        }
                        let Some((min, max, step, mode, cur)) = this
                            .state
                            .current_spec
                            .interactive
                            .as_ref()
                            .and_then(|i| i.control(&control_id))
                            .and_then(|c| match c {
                                ControlSpec::Slider {
                                    min,
                                    max,
                                    step,
                                    value,
                                    play: Some(p),
                                    ..
                                } => {
                                    let cur = this
                                        .state
                                        .control_value(&control_id)
                                        .and_then(ParamValue::as_f64)
                                        .unwrap_or(*value);
                                    Some((*min, *max, *step, p.loop_mode, cur))
                                }
                                _ => None,
                            })
                        else {
                            this.playback.stop(&control_id);
                            return false;
                        };
                        let dir = this
                            .playback
                            .playing
                            .entry(control_id.clone())
                            .or_insert(1.0);
                        let (next_val, cont) =
                            advance_playback_step(cur, min, max, step, mode, dir);
                        if !cont {
                            this.playback.stop(&control_id);
                        }
                        this.apply_control_update(
                            &control_id,
                            ParamValue::Number(next_val),
                            !cont,
                            cx,
                        );
                        cont
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();
        cx.notify();
    }

    /// Compute the fitted figure sheet rect `(origin_x, origin_y, img_w, img_h, scale)` inside
    /// the viewport, subtracting HUD bars, active widget dock insets, padding, and frame border.
    pub(super) fn fitted_sheet_rect(&self, window: &Window) -> (f64, f64, f64, f64, f64) {
        let vp = window.viewport_size();
        let vp_w: f32 = vp.width.into();
        let vp_h: f32 = vp.height.into();
        let (dock_top, dock_right, dock_bottom, dock_left) = dock_insets(
            self.state.current_spec.interactive.as_ref(),
            self.widget_dock_collapsed,
        );
        let ed_right = self.editor.panel_right_inset();
        let ed_bottom = self.editor.diff_bottom_inset();
        let avail_w = (vp_w - dock_left - dock_right - ed_right - 2.0 * VIEWPORT_PAD_PX - 2.0)
            .max(1.0) as f64;
        let avail_h = (vp_h
            - TOP_HUD_HEIGHT_PX
            - BOTTOM_HUD_HEIGHT_PX
            - dock_top
            - dock_bottom
            - ed_bottom
            - 2.0 * VIEWPORT_PAD_PX
            - 2.0)
            .max(1.0) as f64;
        let fig_w = self.state.layout.figure_width_pt.max(1.0);
        let fig_h = self.state.layout.figure_height_pt.max(1.0);
        let scale = (avail_w / fig_w).min(avail_h / fig_h);
        let img_w = fig_w * scale;
        let img_h = fig_h * scale;
        let origin_x = (dock_left + VIEWPORT_PAD_PX) as f64 + 1.0 + 0.5 * (avail_w - img_w);
        let origin_y =
            (TOP_HUD_HEIGHT_PX + dock_top + VIEWPORT_PAD_PX) as f64 + 1.0 + 0.5 * (avail_h - img_h);
        (origin_x, origin_y, img_w, img_h, scale)
    }

    pub(super) fn window_pos_to_canvas_pt(
        &self,
        pos: Point<Pixels>,
        window: &Window,
    ) -> (f64, f64) {
        let (origin_x, origin_y, _, _, scale) = self.fitted_sheet_rect(window);
        let px_x: f32 = pos.x.into();
        let px_y: f32 = pos.y.into();
        (
            (px_x as f64 - origin_x) / scale,
            (px_y as f64 - origin_y) / scale,
        )
    }

    pub(super) fn set_render_image(&mut self, next: Arc<RenderImage>, window: &mut Window) {
        if let Some(old) = self.render_image.replace(next) {
            let _ = window.drop_image(old);
        }
    }

    pub(super) fn request_replace_spec(&mut self, spec: FigureSpec, _cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        self.drag_target = None;
        self.drag_snapshot_pushed = false;
        self.dirty_hq = false;
        self.view_gen = self.view_gen.wrapping_add(1);
        self.worker.submit(RenderJob::ReplaceSpec {
            spec: Box::new(spec),
            generation: self.view_gen,
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
    }

    pub(super) fn request_apply_reactive(&mut self, tier: UpdateTier) {
        self.view_gen = self.view_gen.wrapping_add(1);
        self.dirty_hq = tier == UpdateTier::UniformViewOnly;
        self.worker.submit(RenderJob::ApplyReactive {
            frame_gen: self.view_gen,
            spec: Box::new(self.state.current_spec.clone()),
            tier,
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
    }

    pub(super) fn request_interactive(&mut self) {
        self.view_gen = self.view_gen.wrapping_add(1);
        self.dirty_hq = true;
        self.worker.submit(RenderJob::Interactive {
            frame_gen: self.view_gen,
            updates: snapshot_axes_views(&self.state.current_spec),
        });
    }

    pub(super) fn request_hq_settle(&mut self) {
        self.view_gen = self.view_gen.wrapping_add(1);
        self.worker.submit(RenderJob::SettleHq {
            frame_gen: self.view_gen,
            updates: snapshot_axes_views(&self.state.current_spec),
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
    }

    pub(super) fn request_undo(&mut self, cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        if self.state.undo_view() {
            self.request_hq_settle();
            cx.notify();
        }
    }

    pub(super) fn request_redo(&mut self, cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        if self.state.redo_view() {
            self.request_hq_settle();
            cx.notify();
        }
    }

    pub(super) fn request_reset(&mut self, cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        self.playback.stop_all();
        self.state.reset_view();
        self.view_gen = self.view_gen.wrapping_add(1);
        self.dirty_hq = false;
        self.worker.submit(RenderJob::Reset {
            frame_gen: self.view_gen,
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
        cx.notify();
    }

    pub(super) fn toggle_quality(&mut self, cx: &mut Context<Self>) {
        self.state.toggle_quality();
        self.request_hq_settle();
        cx.notify();
    }

    pub(super) fn toggle_grid(&mut self, cx: &mut Context<Self>) {
        self.state.toggle_grid();
        self.request_hq_settle();
        cx.notify();
    }

    pub(super) fn toggle_tool(&mut self, target: InteractionTool, cx: &mut Context<Self>) {
        let next = if self.state.tool == target {
            InteractionTool::PanOrbit
        } else {
            target
        };
        self.state.set_tool(next);
        self.publish_menu_open = false;
        cx.notify();
    }

    pub(super) fn export_format(&mut self, format: ExportFormat, cx: &mut Context<Self>) {
        self.publish_menu_open = false;
        let dir = self
            .state
            .export_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        if let Ok((path, bytes)) = self.state.export_current_view_with_bytes(format, &dir) {
            self.emit_ipc(InteractiveEvent::Exported {
                format: format.ipc_name().to_string(),
                path: path.display().to_string(),
                bytes,
            });
        }
        cx.notify();
    }

    pub(super) fn export_clean_json(&mut self, cx: &mut Context<Self>) {
        self.publish_menu_open = false;
        let dir = self
            .state
            .export_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        if let Ok((path, bytes)) = self.state.export_clean_json(&dir) {
            self.emit_ipc(InteractiveEvent::Exported {
                format: "json".to_string(),
                path: path.display().to_string(),
                bytes,
            });
        }
        cx.notify();
    }

    pub(super) fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.handle_editor_key_down(event, window, cx) {
            return;
        }
        let mods = &event.keystroke.modifiers;
        let key = event.keystroke.key.to_ascii_lowercase();
        let primary_mod = mods.platform || mods.control;

        if primary_mod && !mods.alt && !mods.function {
            match key.as_str() {
                "z" if mods.shift => self.request_redo(cx),
                "z" => self.request_undo(cx),
                "s" if !mods.shift => self.export_format(ExportFormat::Svg, cx),
                _ => {}
            }
            return;
        }
        if mods.control || mods.alt || mods.platform || mods.function {
            return;
        }

        match key.as_str() {
            "escape" => {
                self.publish_menu_open = false;
                self.open_dropdown_id = None;
                self.state.clear_selection();
                self.state.set_tool(InteractionTool::PanOrbit);
                cx.notify();
            }
            "backspace" | "[" => self.request_undo(cx),
            "]" => self.request_redo(cx),
            "r" | "home" => self.request_reset(cx),
            "q" => self.toggle_quality(cx),
            "g" => self.toggle_grid(cx),
            "b" => self.toggle_tool(InteractionTool::BoxSelect, cx),
            "l" => self.toggle_tool(InteractionTool::LassoSelect, cx),
            "w" => self.toggle_widget_dock_collapsed(cx),
            "i" => self.toggle_edit_mode(cx),
            "s" => self.export_format(ExportFormat::Svg, cx),
            "d" | "e" => self.export_format(ExportFormat::Pdf, cx),
            "p" => self.export_format(ExportFormat::Png, cx),
            "t" if mods.shift => self.export_format(ExportFormat::Tiff600, cx),
            "t" => self.export_format(ExportFormat::Tiff300, cx),
            "h" => self.export_format(ExportFormat::Html, cx),
            _ => {}
        }
    }

    pub(super) fn hud_button(
        &self,
        id: &'static str,
        label: impl Into<String>,
        flags: (bool, bool),
        palette: HudPalette,
        on_click: impl Fn(&mut Self, &gpui::ClickEvent, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (toggled, disabled) = flags;
        let (bg, hover_bg, border, text) = if disabled {
            (
                palette.btn_bg,
                palette.btn_bg,
                palette.btn_border,
                palette.btn_disabled_text,
            )
        } else if toggled {
            (
                palette.btn_toggled_bg,
                palette.btn_toggled_hover,
                palette.btn_toggled_border,
                palette.btn_toggled_text,
            )
        } else {
            (
                palette.btn_bg,
                palette.btn_hover,
                palette.btn_border,
                palette.text_primary,
            )
        };
        let mut el = div()
            .id(id)
            .px_2()
            .py(px(2.0))
            .bg(rgb(bg))
            .border_1()
            .border_color(rgb(border))
            .rounded_sm()
            .text_xs()
            .text_color(rgb(text))
            .child(label.into());
        if !disabled {
            el = el
                .hover(move |style| style.bg(rgb(hover_bg)))
                .active(move |style| style.bg(rgb(palette.btn_active)))
                .cursor_pointer()
                .on_click(cx.listener(on_click));
        }
        el
    }

    pub(super) fn render_publish_menu(
        &self,
        palette: HudPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        const ITEMS: [(&str, &str, Option<ExportFormat>); 7] = [
            (
                "pub-pdf",
                "Publication PDF (Vector)",
                Some(ExportFormat::Pdf),
            ),
            (
                "pub-svg",
                "Publication SVG (Vector)",
                Some(ExportFormat::Svg),
            ),
            (
                "pub-typst",
                "Publication Typst (.typ)",
                Some(ExportFormat::Typst),
            ),
            (
                "pub-tiff300",
                "Journal TIFF 300 DPI (Lossless LZW)",
                Some(ExportFormat::Tiff300),
            ),
            (
                "pub-tiff600",
                "Journal TIFF 600 DPI (Lossless LZW)",
                Some(ExportFormat::Tiff600),
            ),
            (
                "pub-html",
                "Interactive Web App (.html, Zero-JS)",
                Some(ExportFormat::Html),
            ),
            ("pub-json", "Clean FigureSpec (.json, stripped)", None),
        ];

        let mut menu = div()
            .absolute()
            .top(px(TOP_HUD_HEIGHT_PX - 2.0))
            .left(px(340.0))
            .w(px(230.0))
            .p_1()
            .rounded_sm()
            .bg(rgb(palette.bar_bg))
            .border_1()
            .border_color(rgb(palette.btn_border))
            .flex()
            .flex_col()
            .gap(px(2.0));
        for (id, text, fmt_opt) in ITEMS {
            menu = menu.child(
                div()
                    .id(id)
                    .px_2()
                    .py(px(3.0))
                    .rounded_sm()
                    .text_xs()
                    .text_color(rgb(palette.text_primary))
                    .cursor_pointer()
                    .hover(move |s| s.bg(rgb(palette.btn_hover)))
                    .on_click(cx.listener(move |this, _, _, cx| match fmt_opt {
                        Some(fmt) => this.export_format(fmt, cx),
                        None => this.export_clean_json(cx),
                    }))
                    .child(text),
            );
        }
        menu
    }
}
