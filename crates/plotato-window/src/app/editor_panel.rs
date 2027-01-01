//! Native GPUI 0.3 selection overlays, compact right-hand inspector panel, and live diff drawer.

use gpui::{Context, ElementId, SharedString, div, prelude::*, px, rgb, rgba};

use super::FigureView;
use super::hud::HudPalette;
use crate::editor_state::{EDITOR_DIFF_HEIGHT_PX, EDITOR_PANEL_WIDTH_PX};

impl FigureView {
    /// Render native GPUI bounding boxes, drag handle, and live coordinate HUD over the figure sheet.
    pub(super) fn render_editor_overlays(
        &self,
        scale: f64,
        img_w: f64,
        img_h: f64,
        _palette: HudPalette,
    ) -> Vec<gpui::AnyElement> {
        let mut out: Vec<gpui::AnyElement> = Vec::new();
        if !self.editor.active || !self.editor.is_available() {
            return out;
        }

        let drag = self.editor.drag.as_ref();
        for artist in &self.editor.snapshot.artists {
            let Some(rect) = artist.rect else {
                continue;
            };
            let is_selected = self.editor.selected_id.as_deref() == Some(artist.artist_id.as_str());
            let is_hovered = self.editor.hovered_id.as_deref() == Some(artist.artist_id.as_str());
            if !is_selected && !is_hovered && !artist.is_dirty {
                continue;
            }
            let (dx_pt, dy_pt) = match drag {
                Some(d) if d.artist_id == artist.artist_id => (d.dx_pt, d.dy_pt),
                _ => (0.0, 0.0),
            };
            let left = ((rect.x + dx_pt) * scale) as f32;
            let top = ((rect.y + dy_pt) * scale) as f32;
            let w = (rect.width * scale).max(14.0) as f32;
            let h = (rect.height * scale).max(12.0) as f32;

            let (border_hex, fill_hex) = if is_selected {
                (0x2563EB, 0x2563EB1A)
            } else if is_hovered {
                (0x3B82F6, 0x3B82F614)
            } else {
                (0xD97706, 0xD9770612)
            };

            out.push(
                div()
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .w(px(w))
                    .h(px(h))
                    .rounded(px(2.0))
                    .bg(rgba(fill_hex))
                    .border_1()
                    .border_color(rgb(border_hex))
                    .into_any_element(),
            );

            if is_selected && artist.draggable {
                out.push(
                    div()
                        .absolute()
                        .left(px(left + w - 4.0))
                        .top(px(top - 4.0))
                        .w(px(7.0))
                        .h(px(7.0))
                        .rounded(px(1.5))
                        .bg(rgb(0x2563EB))
                        .border_1()
                        .border_color(rgb(0xFFFFFF))
                        .into_any_element(),
                );
            }

            if is_selected && let Some((tx, ty)) = artist.target_pt {
                let tsx = (tx * scale) as f32;
                let tsy = (ty * scale) as f32;
                out.push(
                    div()
                        .absolute()
                        .left(px(tsx - 3.0))
                        .top(px(tsy - 3.0))
                        .w(px(6.0))
                        .h(px(6.0))
                        .rounded_full()
                        .bg(rgb(0x2563EB))
                        .border_1()
                        .border_color(rgb(0xFFFFFF))
                        .into_any_element(),
                );
            }
        }

        // Live drag coordinate HUD pill
        if let Some(d) = drag
            && d.moved
            && !d.hud_text.is_empty()
            && let Some(artist) = self.editor.artist_by_id(&d.artist_id)
        {
            let sx = ((artist.x_pt + d.dx_pt) * scale) as f32;
            let sy = ((artist.y_pt + d.dy_pt) * scale) as f32;
            let hud_left = (sx + 10.0).clamp(6.0, (img_w as f32 - 190.0).max(6.0));
            let hud_top = (sy - 26.0).clamp(6.0, (img_h as f32 - 24.0).max(6.0));
            out.push(
                div()
                    .absolute()
                    .left(px(hud_left))
                    .top(px(hud_top))
                    .px_2()
                    .py(px(2.0))
                    .rounded_sm()
                    .bg(rgb(0x0F172A))
                    .text_xs()
                    .text_color(rgb(0xF8FAFC))
                    .child(d.hud_text.clone())
                    .into_any_element(),
            );
        }

        out
    }

    /// Render the compact right-hand native GPUI Edit Inspector panel.
    pub(super) fn render_editor_panel(
        &self,
        palette: HudPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let snap = &self.editor.snapshot;
        let pending = snap.pending_count;
        let header_title = if snap.script_name.is_empty() {
            "Edit Inspector".to_string()
        } else {
            snap.script_name.clone()
        };
        let status_label = if pending == 0 {
            "Clean".to_string()
        } else if pending == 1 {
            "1 edit".to_string()
        } else {
            format!("{pending} edits")
        };
        let (badge_bg, badge_fg) = if pending > 0 {
            (palette.badge_fast_bg, palette.badge_fast_text)
        } else {
            (palette.badge_quality_bg, palette.badge_quality_text)
        };

        // 1. Tracked artists compact list
        let mut artist_rows = div()
            .id("editor-artist-list")
            .max_h(px(168.0))
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(px(2.0));
        for (idx, a) in snap.artists.iter().enumerate() {
            let aid = a.artist_id.clone();
            let is_sel = self.editor.selected_id.as_deref() == Some(a.artist_id.as_str());
            let row_bg = if is_sel {
                palette.btn_toggled_bg
            } else {
                palette.bar_bg
            };
            let row_border = if is_sel {
                palette.btn_toggled_border
            } else {
                palette.bar_bg
            };
            let tag_text = match a.source_line {
                Some(ln) => format!("L{ln}"),
                None => "tweaks".to_string(),
            };
            let (tag_bg, tag_fg) = if a.source_line.is_some() {
                (palette.badge_quality_bg, palette.badge_quality_text)
            } else {
                (palette.badge_fast_bg, palette.badge_fast_text)
            };
            let mut summary = a.summary_label();
            if summary.chars().count() > 20 {
                summary = format!("{}...", summary.chars().take(18).collect::<String>());
            }

            artist_rows = artist_rows.child(
                div()
                    .id(ElementId::Name(SharedString::from(format!("ed-row-{idx}"))))
                    .px(px(6.0))
                    .py(px(3.0))
                    .rounded_sm()
                    .bg(rgb(row_bg))
                    .border_1()
                    .border_color(rgb(row_border))
                    .cursor_pointer()
                    .hover(move |s| s.bg(rgb(palette.btn_hover)))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap(px(5.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.editor.select_artist(aid.clone());
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(5.0))
                            .overflow_hidden()
                            .child(
                                div()
                                    .px(px(4.0))
                                    .py(px(1.0))
                                    .rounded(px(3.0))
                                    .bg(rgb(palette.btn_bg))
                                    .border_1()
                                    .border_color(rgb(palette.btn_border))
                                    .text_xs()
                                    .text_color(rgb(palette.text_muted))
                                    .child(a.kind_badge()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(palette.text_primary))
                                    .child(summary),
                            ),
                    )
                    .child(
                        div()
                            .px(px(4.0))
                            .py(px(1.0))
                            .rounded(px(3.0))
                            .bg(rgb(tag_bg))
                            .text_xs()
                            .text_color(rgb(tag_fg))
                            .child(tag_text),
                    ),
            );
        }

        // 2. Selected artist options body
        let inspector_body = match self.editor.selected_artist() {
            Some(sel) => self.render_selected_controls(sel, palette, cx),
            None => div()
                .text_xs()
                .text_color(rgb(palette.text_muted))
                .child("Click any label, title, annotation, or legend on the figure to edit."),
        };

        // 3. Action footer (Diff / Save Code / Tweaks / Undo / Reset)
        let can_save = self.editor.can_save();
        let can_undo = self.editor.can_undo();
        let can_reset = self.editor.can_reset();
        let actions_footer = div()
            .pt_2()
            .border_t_1()
            .border_color(rgb(palette.bar_border))
            .flex()
            .flex_col()
            .gap(px(5.0))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(4.0))
                    .child(self.hud_button(
                        "ed-btn-save-code",
                        "Save Code",
                        (can_save, !can_save),
                        palette,
                        |this, _, window, cx| this.editor_save("code", window, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "ed-btn-save-tweaks",
                        "Tweaks",
                        (false, !can_save),
                        palette,
                        |this, _, window, cx| this.editor_save("sidecar", window, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "ed-btn-diff",
                        if self.editor.diff_open {
                            "Hide Diff"
                        } else {
                            "Diff"
                        },
                        (self.editor.diff_open, false),
                        palette,
                        |this, _, _, cx| {
                            this.editor.diff_open = !this.editor.diff_open;
                            cx.notify();
                        },
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(4.0))
                    .child(self.hud_button(
                        "ed-btn-undo",
                        "Undo Save",
                        (false, !can_undo),
                        palette,
                        |this, _, window, cx| this.editor_undo_save(window, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "ed-btn-reset",
                        "Reset Edits",
                        (false, !can_reset),
                        palette,
                        |this, _, window, cx| this.editor_reset_edits(window, cx),
                        cx,
                    )),
            );

        let show_resync = self.editor.needs_resync || snap.external_change;
        let mut header_right = div().flex().flex_row().items_center().gap(px(4.0));
        if show_resync {
            header_right = header_right.child(self.hud_button(
                "ed-btn-resync",
                "Resync",
                (true, self.editor.busy),
                palette,
                |this, _, window, cx| this.resync_editor_state(window, cx),
                cx,
            ));
        }
        header_right = header_right.child(
            div()
                .px(px(6.0))
                .py(px(1.0))
                .rounded_sm()
                .bg(rgb(badge_bg))
                .text_xs()
                .text_color(rgb(badge_fg))
                .child(status_label),
        );

        div()
            .w(px(EDITOR_PANEL_WIDTH_PX))
            .h_full()
            .bg(rgb(palette.bar_bg))
            .border_l_1()
            .border_color(rgb(palette.bar_border))
            .p_2()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .pb_1()
                    .border_b_1()
                    .border_color(rgb(palette.bar_border))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_primary))
                            .child(header_title),
                    )
                    .child(header_right),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(palette.text_muted))
                    .child("TRACKED ARTISTS"),
            )
            .child(artist_rows)
            .child(
                div()
                    .pt_1()
                    .border_t_1()
                    .border_color(rgb(palette.bar_border))
                    .text_xs()
                    .text_color(rgb(palette.text_muted))
                    .child("SELECTED OPTIONS"),
            )
            .child(
                div()
                    .id("editor-inspector-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .child(inspector_body),
            )
            .child(actions_footer)
    }

    /// Render the collapsible native GPUI Live Unified Diff drawer beneath the canvas.
    pub(super) fn render_editor_diff_drawer(
        &self,
        palette: HudPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let mut body = div()
            .id("editor-diff-scroll")
            .flex_1()
            .overflow_y_scroll()
            .p_2()
            .flex()
            .flex_col()
            .gap_2();

        if self.editor.snapshot.diffs.is_empty() {
            body = body.child(
                div()
                    .text_xs()
                    .text_color(rgb(palette.text_muted))
                    .child("No pending diffs yet. Drag an element or adjust an option to preview exact code changes."),
            );
        } else {
            for block in &self.editor.snapshot.diffs {
                let (tag_lbl, tag_bg, tag_fg) = if block.is_sidecar {
                    (
                        "Tweaks Sidecar",
                        palette.badge_fast_bg,
                        palette.badge_fast_text,
                    )
                } else {
                    (
                        "Python Source",
                        palette.badge_quality_bg,
                        palette.badge_quality_text,
                    )
                };
                let mut lines_col = div().flex().flex_col().gap(px(1.0));
                for line in block.diff.lines() {
                    let fg = if line.starts_with('+') && !line.starts_with("+++") {
                        palette.badge_quality_text
                    } else if line.starts_with('-') && !line.starts_with("---") {
                        palette.toast_err
                    } else if line.starts_with("@@") {
                        palette.btn_toggled_text
                    } else {
                        palette.text_muted
                    };
                    lines_col = lines_col
                        .child(div().text_xs().text_color(rgb(fg)).child(line.to_string()));
                }
                body = body.child(
                    div()
                        .flex_1()
                        .p(px(6.0))
                        .rounded_sm()
                        .bg(rgb(palette.btn_bg))
                        .border_1()
                        .border_color(rgb(palette.btn_border))
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .px(px(5.0))
                                        .py(px(1.0))
                                        .rounded(px(3.0))
                                        .bg(rgb(tag_bg))
                                        .text_xs()
                                        .text_color(rgb(tag_fg))
                                        .child(tag_lbl),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(palette.text_primary))
                                        .child(block.file_name.clone()),
                                ),
                        )
                        .child(lines_col),
                );
            }
        }

        div()
            .h(px(EDITOR_DIFF_HEIGHT_PX))
            .w_full()
            .bg(rgb(palette.bar_bg))
            .border_t_1()
            .border_color(rgb(palette.bar_border))
            .flex()
            .flex_col()
            .child(
                div()
                    .px_2()
                    .py(px(4.0))
                    .border_b_1()
                    .border_color(rgb(palette.bar_border))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_primary))
                            .child("Live Unified Diff Preview"),
                    )
                    .child(self.hud_button(
                        "ed-btn-close-diff",
                        "Hide",
                        (false, false),
                        palette,
                        |this, _, _, cx| {
                            this.editor.diff_open = false;
                            cx.notify();
                        },
                        cx,
                    )),
            )
            .child(body)
    }
}
