//! Per-artist inline option controls (text, position nudge, font size, colors, align, legend, limits).

use gpui::{Context, ElementId, SharedString, div, prelude::*, px, rgb};
use serde_json::json;

use super::FigureView;
use super::hud::HudPalette;
use crate::editor_client::TrackedArtistInfo;
use crate::editor_state::{CURATED_COLORS, LEGEND_LOCS, LimitNudge};

impl FigureView {
    pub(super) fn render_selected_controls(
        &self,
        sel: &TrackedArtistInfo,
        palette: HudPalette,
        cx: &mut Context<Self>,
    ) -> gpui::Div {
        let mut col = div().flex().flex_col().gap(px(7.0));
        let aid = sel.artist_id.clone();

        // Header: artist_id + kind
        col = col.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(palette.text_primary))
                        .child(sel.artist_id.clone()),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(palette.text_muted))
                        .child(sel.kind.clone()),
                ),
        );

        // Text inline editor (click to type, Enter to commit)
        if matches!(
            sel.kind.as_str(),
            "text" | "annotate" | "title" | "xlabel" | "ylabel" | "suptitle"
        ) {
            let is_editing = self.editor.text_editing;
            let is_sel_all = is_editing && self.editor.text_select_all;
            let display_val = if is_editing {
                let buf = &self.editor.text_buffer;
                let cur = self.editor.text_cursor.min(buf.len());
                if is_sel_all {
                    buf.clone()
                } else {
                    format!("{}|{}", &buf[..cur], &buf[cur..])
                }
            } else {
                sel.text.clone().unwrap_or_default()
            };
            let hint = if is_editing {
                "Text (Enter apply, Esc cancel, Ctrl+A/C/V)"
            } else {
                "Text (click to edit)"
            };
            let border = if is_editing {
                palette.btn_toggled_border
            } else {
                palette.btn_border
            };
            let text_bg = if is_sel_all {
                palette.btn_toggled_bg
            } else {
                palette.btn_bg
            };
            col = col.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child(hint),
                    )
                    .child(
                        div()
                            .id("ed-text-input")
                            .px_2()
                            .py(px(4.0))
                            .rounded_sm()
                            .bg(rgb(text_bg))
                            .border_1()
                            .border_color(rgb(border))
                            .text_xs()
                            .text_color(rgb(palette.text_primary))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                if let Some(cur) = this.editor.selected_artist() {
                                    let txt = cur.text.clone().unwrap_or_default();
                                    this.editor.text_cursor = txt.len();
                                    this.editor.text_buffer = txt;
                                    this.editor.text_select_all = false;
                                    this.editor.text_editing = true;
                                    cx.notify();
                                }
                            }))
                            .child(display_val),
                    ),
            );
        }

        // Position readout + nudge controls for draggable artists
        if sel.draggable && sel.kind != "legend" {
            let pos_str = if sel.kind == "annotate"
                && let Some((tx, ty)) = sel.xytext
            {
                format!("xytext = ({tx:.3}, {ty:.3}) [{}]", sel.coord_space)
            } else {
                format!(
                    "pos = ({:.3}, {:.3}) [{}]",
                    sel.x.unwrap_or(0.5),
                    sel.y.unwrap_or(0.5),
                    sel.coord_space
                )
            };
            col = col.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child(pos_str),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(3.0))
                            .child(self.hud_button(
                                "ed-nudge-l",
                                "Left",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_position(-6.0, 0.0, window, cx)
                                },
                                cx,
                            ))
                            .child(self.hud_button(
                                "ed-nudge-r",
                                "Right",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_position(6.0, 0.0, window, cx)
                                },
                                cx,
                            ))
                            .child(self.hud_button(
                                "ed-nudge-u",
                                "Up",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_position(0.0, -6.0, window, cx)
                                },
                                cx,
                            ))
                            .child(self.hud_button(
                                "ed-nudge-d",
                                "Down",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_position(0.0, 6.0, window, cx)
                                },
                                cx,
                            )),
                    ),
            );
        }

        // Font size stepper
        if matches!(
            sel.kind.as_str(),
            "text" | "annotate" | "title" | "xlabel" | "ylabel" | "suptitle" | "legend"
        ) {
            let fs = sel.fontsize.unwrap_or(9.5);
            col = col.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child("Font Size"),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(4.0))
                            .child(self.hud_button(
                                "ed-fs-dec",
                                "-",
                                (false, false),
                                palette,
                                |this, _, window, cx| this.editor_step_fontsize(-0.5, window, cx),
                                cx,
                            ))
                            .child(
                                div()
                                    .px(px(6.0))
                                    .text_xs()
                                    .text_color(rgb(palette.text_primary))
                                    .child(format!("{fs:.1} pt")),
                            )
                            .child(self.hud_button(
                                "ed-fs-inc",
                                "+",
                                (false, false),
                                palette,
                                |this, _, window, cx| this.editor_step_fontsize(0.5, window, cx),
                                cx,
                            )),
                    ),
            );
        }

        // Curated color swatches
        if matches!(
            sel.kind.as_str(),
            "text" | "annotate" | "title" | "xlabel" | "ylabel" | "suptitle"
        ) {
            let cur_color = sel.color.as_deref().unwrap_or("").to_ascii_lowercase();
            let mut swatch_row = div().flex().flex_row().items_center().gap(px(5.0));
            for (idx, (hex_str, hex_u32)) in CURATED_COLORS.iter().enumerate() {
                let is_cur = cur_color == *hex_str;
                let aid_c = aid.clone();
                let hex_owned = (*hex_str).to_string();
                let border_col = if is_cur {
                    palette.btn_toggled_border
                } else {
                    palette.btn_border
                };
                swatch_row = swatch_row.child(
                    div()
                        .id(ElementId::Name(SharedString::from(format!("ed-col-{idx}"))))
                        .w(px(20.0))
                        .h(px(20.0))
                        .rounded(px(4.0))
                        .bg(rgb(*hex_u32))
                        .border_1()
                        .border_color(rgb(border_col))
                        .cursor_pointer()
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.commit_editor_update(
                                aid_c.clone(),
                                json!({ "color": hex_owned }),
                                window,
                                cx,
                            );
                        })),
                );
            }
            col = col.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child(format!(
                                "Color ({})",
                                sel.color.as_deref().unwrap_or("auto")
                            )),
                    )
                    .child(swatch_row),
            );
        }

        // Horizontal alignment segmented buttons
        if matches!(sel.kind.as_str(), "text" | "annotate" | "suptitle") {
            let cur_ha = sel.ha.as_deref().unwrap_or("left").to_ascii_lowercase();
            let mut ha_row = div().flex().flex_row().items_center().gap(px(4.0));
            for (id_s, val, lbl) in [
                ("ed-ha-l", "left", "Left"),
                ("ed-ha-c", "center", "Center"),
                ("ed-ha-r", "right", "Right"),
            ] {
                let aid_c = aid.clone();
                ha_row = ha_row.child(self.hud_button(
                    id_s,
                    lbl,
                    (cur_ha == val, false),
                    palette,
                    move |this, _, window, cx| {
                        this.commit_editor_update(aid_c.clone(), json!({ "ha": val }), window, cx)
                    },
                    cx,
                ));
            }
            col = col.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child("Align"),
                    )
                    .child(ha_row),
            );
        }

        // Legend location selector grid
        if sel.kind == "legend" {
            let cur_loc = sel.loc.as_deref().unwrap_or("ur").to_ascii_lowercase();
            let mut grid = div().flex().flex_row().flex_wrap().gap(px(4.0));
            for (idx, (code, label)) in LEGEND_LOCS.iter().enumerate() {
                let aid_c = aid.clone();
                let code_s = (*code).to_string();
                let active = cur_loc == *code;
                grid = grid.child(
                    div()
                        .id(ElementId::Name(SharedString::from(format!("ed-loc-{idx}"))))
                        .px(px(7.0))
                        .py(px(2.0))
                        .rounded_sm()
                        .bg(rgb(if active {
                            palette.btn_toggled_bg
                        } else {
                            palette.btn_bg
                        }))
                        .border_1()
                        .border_color(rgb(if active {
                            palette.btn_toggled_border
                        } else {
                            palette.btn_border
                        }))
                        .text_xs()
                        .text_color(rgb(if active {
                            palette.btn_toggled_text
                        } else {
                            palette.text_primary
                        }))
                        .cursor_pointer()
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.commit_editor_update(
                                aid_c.clone(),
                                json!({ "loc": code_s }),
                                window,
                                cx,
                            );
                        }))
                        .child(*label),
                );
            }
            col = col.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child(format!("Legend Loc ({cur_loc})")),
                    )
                    .child(grid),
            );
        }

        // Axis limits nudging controls
        if sel.kind == "xlim" || sel.kind == "ylim" {
            let lim_str = if sel.kind == "xlim" {
                sel.xlim
                    .map(|(a, b)| format!("[{a:.3}, {b:.3}]"))
                    .unwrap_or_default()
            } else {
                sel.ylim
                    .map(|(a, b)| format!("[{a:.3}, {b:.3}]"))
                    .unwrap_or_default()
            };
            col = col.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_primary))
                            .child(format!("Bounds: {lim_str}")),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(3.0))
                            .child(self.hud_button(
                                "ed-lim-in",
                                "Zoom +",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_limits(
                                        LimitNudge::ZoomIn,
                                        window,
                                        cx,
                                    )
                                },
                                cx,
                            ))
                            .child(self.hud_button(
                                "ed-lim-out",
                                "Zoom -",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_limits(
                                        LimitNudge::ZoomOut,
                                        window,
                                        cx,
                                    )
                                },
                                cx,
                            ))
                            .child(self.hud_button(
                                "ed-lim-neg",
                                "Shift -",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_limits(
                                        LimitNudge::ShiftNeg,
                                        window,
                                        cx,
                                    )
                                },
                                cx,
                            ))
                            .child(self.hud_button(
                                "ed-lim-pos",
                                "Shift +",
                                (false, false),
                                palette,
                                |this, _, window, cx| {
                                    this.editor_nudge_selected_limits(
                                        LimitNudge::ShiftPos,
                                        window,
                                        cx,
                                    )
                                },
                                cx,
                            )),
                    ),
            );
        }

        // Provenance + routing diagnostics card
        let prov_line = match (&sel.source_file, sel.source_line) {
            (Some(file), Some(line)) => format!("Source: {file}:{line} ({})", sel.call_method),
            _ => "Source: Untracked (saves to *.tweaks.json)".to_string(),
        };
        let mut prov_card = div()
            .p(px(6.0))
            .rounded_sm()
            .bg(rgb(palette.btn_bg))
            .border_1()
            .border_color(rgb(palette.btn_border))
            .flex()
            .flex_col()
            .gap(px(3.0))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(palette.text_primary))
                    .child(prov_line),
            );
        for diag in self
            .editor
            .snapshot
            .diagnostics
            .iter()
            .filter(|d| d.artist_id == sel.artist_id)
        {
            let (bg, fg) = if diag.mode == "source" {
                (palette.badge_quality_bg, palette.badge_quality_text)
            } else {
                (palette.badge_fast_bg, palette.badge_fast_text)
            };
            prov_card = prov_card.child(
                div()
                    .px(px(5.0))
                    .py(px(2.0))
                    .rounded(px(3.0))
                    .bg(rgb(bg))
                    .text_xs()
                    .text_color(rgb(fg))
                    .child(format!("{}: {}", diag.field, diag.reason)),
            );
        }
        col = col.child(prov_card);
        col
    }
}
