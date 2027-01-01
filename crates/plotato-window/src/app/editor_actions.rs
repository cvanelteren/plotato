//! Async loopback HTTP actions, drag handlers, and inline text keyboard editing for GPUI edit mode.

use gpui::{Context, KeyDownEvent, Window};
use plotato_core::FigureSpec;
use serde_json::{Value, json};

use super::FigureView;
use crate::editor_client::EditorSnapshot;
use crate::editor_state::{EditorDragState, LimitNudge, compute_drag_patch, nudge_limits};

impl FigureView {
    pub(super) fn fetch_initial_editor_state(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(client) = self.editor.client.clone() else {
            return;
        };
        self.editor.busy = true;
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { client.fetch_state() })
                .await;
            let _ = weak.update_in(cx, |this, _window, cx| {
                this.editor.busy = false;
                match res {
                    Ok(snap) => {
                        this.apply_editor_snapshot(snap, cx);
                    }
                    Err(err) => {
                        this.state.status_message = Some(format!("Editor sync error: {err}"));
                        cx.notify();
                    }
                }
            });
        })
        .detach();
    }

    pub(super) fn apply_editor_snapshot(&mut self, snap: EditorSnapshot, cx: &mut Context<Self>) {
        let next_spec = snap
            .spec_json
            .as_deref()
            .and_then(|raw| FigureSpec::from_json(raw).ok());
        self.editor.apply_snapshot(snap);
        if let Some(spec) = next_spec {
            self.request_replace_spec(spec, cx);
        }
        cx.notify();
    }

    pub(super) fn toggle_edit_mode(&mut self, cx: &mut Context<Self>) {
        if !self.editor.is_available() {
            return;
        }
        self.editor.active = !self.editor.active;
        self.editor.drag = None;
        self.editor.text_editing = false;
        self.publish_menu_open = false;
        self.open_dropdown_id = None;
        cx.notify();
    }

    pub(super) fn commit_editor_update(
        &mut self,
        artist_id: String,
        changes: Value,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(client) = self.editor.client.clone() else {
            return;
        };
        self.editor.busy = true;
        cx.notify();
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { client.update_artist(&artist_id, changes) })
                .await;
            let _ = weak.update_in(cx, |this, _window, cx| {
                this.editor.busy = false;
                match res {
                    Ok(snap) => {
                        this.state.status_message = Some(format!(
                            "{} pending edit(s)",
                            snap.pending_count
                        ));
                        this.apply_editor_snapshot(snap, cx);
                    }
                    Err(err) => {
                        this.state.status_message = Some(format!("Edit error: {err}"));
                        cx.notify();
                    }
                }
            });
        })
        .detach();
    }

    pub(super) fn editor_save(&mut self, mode: &'static str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(client) = self.editor.client.clone() else {
            return;
        };
        self.editor.busy = true;
        cx.notify();
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { client.save(mode) })
                .await;
            let _ = weak.update_in(cx, |this, _window, cx| {
                this.editor.busy = false;
                match res {
                    Ok((snap, msg)) => {
                        this.state.status_message = Some(msg);
                        this.apply_editor_snapshot(snap, cx);
                    }
                    Err(err) => {
                        this.state.status_message = Some(format!("Save error: {err}"));
                        cx.notify();
                    }
                }
            });
        })
        .detach();
    }

    pub(super) fn editor_undo_save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(client) = self.editor.client.clone() else {
            return;
        };
        self.editor.busy = true;
        cx.notify();
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { client.undo() })
                .await;
            let _ = weak.update_in(cx, |this, _window, cx| {
                this.editor.busy = false;
                match res {
                    Ok((snap, msg)) => {
                        this.state.status_message = Some(msg);
                        this.apply_editor_snapshot(snap, cx);
                    }
                    Err(err) => {
                        this.state.status_message = Some(format!("Undo error: {err}"));
                        cx.notify();
                    }
                }
            });
        })
        .detach();
    }

    pub(super) fn editor_reset_edits(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(client) = self.editor.client.clone() else {
            return;
        };
        self.editor.busy = true;
        cx.notify();
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { client.reset() })
                .await;
            let _ = weak.update_in(cx, |this, _window, cx| {
                this.editor.busy = false;
                match res {
                    Ok(snap) => {
                        this.state.status_message = Some("Reverted unsaved edits".to_string());
                        this.apply_editor_snapshot(snap, cx);
                    }
                    Err(err) => {
                        this.state.status_message = Some(format!("Reset error: {err}"));
                        cx.notify();
                    }
                }
            });
        })
        .detach();
    }

    pub(super) fn editor_step_fontsize(&mut self, delta: f64, window: &mut Window, cx: &mut Context<Self>) {
        let Some(sel) = self.editor.selected_artist() else {
            return;
        };
        let aid = sel.artist_id.clone();
        let cur = sel.fontsize.unwrap_or(9.5);
        let next = ((cur + delta).clamp(5.0, 48.0) * 2.0).round() / 2.0;
        self.commit_editor_update(aid, json!({ "fontsize": next }), window, cx);
    }

    pub(super) fn editor_nudge_selected_limits(
        &mut self,
        nudge: LimitNudge,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(sel) = self.editor.selected_artist() else {
            return;
        };
        let aid = sel.artist_id.clone();
        if sel.kind == "xlim"
            && let Some(lim) = sel.xlim
        {
            let (lo, hi) = nudge_limits(lim, nudge);
            self.commit_editor_update(aid, json!({ "xlim": [lo, hi] }), window, cx);
        } else if sel.kind == "ylim"
            && let Some(lim) = sel.ylim
        {
            let (lo, hi) = nudge_limits(lim, nudge);
            self.commit_editor_update(aid, json!({ "ylim": [lo, hi] }), window, cx);
        }
    }

    pub(super) fn editor_nudge_selected_position(
        &mut self,
        dx_pt: f64,
        dy_pt: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(sel) = self.editor.selected_artist().cloned() else {
            return;
        };
        if let Some((patch, _)) = compute_drag_patch(&sel, dx_pt, dy_pt, &self.state.layout) {
            self.commit_editor_update(sel.artist_id, patch, window, cx);
        }
    }

    pub(super) fn handle_editor_mouse_down(&mut self, pt: (f64, f64), cx: &mut Context<Self>) -> bool {
        if !self.editor.active || !self.editor.is_available() {
            return false;
        }
        let Some(hit_id) = self.editor.hit_test_artist(pt.0, pt.1) else {
            self.editor.text_editing = false;
            return false;
        };
        self.editor.select_artist(hit_id.clone());
        if let Some(artist) = self.editor.artist_by_id(&hit_id)
            && artist.draggable
        {
            self.editor.drag = Some(EditorDragState {
                artist_id: hit_id,
                start_pt: pt,
                dx_pt: 0.0,
                dy_pt: 0.0,
                moved: false,
                hud_text: String::new(),
            });
        } else {
            self.editor.drag = None;
        }
        cx.notify();
        true
    }

    pub(super) fn handle_editor_mouse_move(
        &mut self,
        pt: (f64, f64),
        dragging: bool,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.editor.active || !self.editor.is_available() {
            return false;
        }
        if dragging && let Some(ref mut drag) = self.editor.drag {
            let mut dx = pt.0 - drag.start_pt.0;
            let mut dy = pt.1 - drag.start_pt.1;
            let artist_opt = self
                .editor
                .snapshot
                .artists
                .iter()
                .find(|a| a.artist_id == drag.artist_id)
                .cloned();
            if let Some(artist) = artist_opt {
                if artist.drag_axis.as_deref() == Some("x") {
                    dy = 0.0;
                } else if artist.drag_axis.as_deref() == Some("y") {
                    dx = 0.0;
                }
                if dx.abs() > 0.6 || dy.abs() > 0.6 {
                    drag.moved = true;
                }
                drag.dx_pt = dx;
                drag.dy_pt = dy;
                if let Some((_, hud)) = compute_drag_patch(&artist, dx, dy, &self.state.layout) {
                    drag.hud_text = hud;
                }
            }
            cx.notify();
            return true;
        }

        let next_hover = self.editor.hit_test_artist(pt.0, pt.1);
        if next_hover != self.editor.hovered_id {
            self.editor.hovered_id = next_hover;
            cx.notify();
        }
        false
    }

    pub(super) fn handle_editor_mouse_up(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.editor.active || !self.editor.is_available() {
            return false;
        }
        let Some(drag) = self.editor.drag.take() else {
            return false;
        };
        if drag.moved
            && let Some(artist) = self.editor.artist_by_id(&drag.artist_id).cloned()
            && let Some((patch, _)) =
                compute_drag_patch(&artist, drag.dx_pt, drag.dy_pt, &self.state.layout)
        {
            self.commit_editor_update(artist.artist_id, patch, window, cx);
        } else {
            cx.notify();
        }
        true
    }

    pub(super) fn handle_editor_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.editor.active || !self.editor.text_editing {
            return false;
        }
        let mods = &event.keystroke.modifiers;
        let key = event.keystroke.key.as_str();
        if mods.control || mods.alt || mods.platform {
            return false;
        }
        match key {
            "escape" => {
                self.editor.text_editing = false;
                if let Some(sel) = self.editor.selected_artist() {
                    self.editor.text_buffer = sel.text.clone().unwrap_or_default();
                }
                cx.notify();
                true
            }
            "enter" => {
                self.editor.text_editing = false;
                if let Some(sel) = self.editor.selected_artist() {
                    let aid = sel.artist_id.clone();
                    let next_text = self.editor.text_buffer.clone();
                    self.commit_editor_update(aid, json!({ "text": next_text }), window, cx);
                }
                true
            }
            "backspace" => {
                self.editor.text_buffer.pop();
                cx.notify();
                true
            }
            _ => {
                if let Some(ref ch) = event.keystroke.key_char {
                    if !ch.chars().any(char::is_control) {
                        self.editor.text_buffer.push_str(ch);
                        cx.notify();
                        return true;
                    }
                } else if key.len() == 1 {
                    if mods.shift {
                        self.editor.text_buffer.push_str(&key.to_uppercase());
                    } else {
                        self.editor.text_buffer.push_str(key);
                    }
                    cx.notify();
                    return true;
                } else if key == "space" {
                    self.editor.text_buffer.push(' ');
                    cx.notify();
                    return true;
                }
                true
            }
        }
    }
}
