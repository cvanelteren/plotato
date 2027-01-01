//! Async loopback HTTP actions, drag handlers, and inline text keyboard editing for GPUI edit mode.

use gpui::{Context, KeyDownEvent, Window};
use plotato_core::FigureSpec;
use serde_json::{Value, json};

use super::FigureView;
use crate::editor_client::EditorSnapshot;
use crate::editor_state::{
    EditorDragState, LimitNudge, QueuedEditorOp, compute_drag_patch, nudge_limits,
};

enum OpResult {
    Snapshot {
        snap: EditorSnapshot,
        force: bool,
        status: Option<String>,
    },
    Error(String),
}

impl FigureView {
    pub(super) fn fetch_initial_editor_state(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.editor.is_available() {
            return;
        }
        self.editor
            .pending_ops
            .push_back(QueuedEditorOp::FetchState { force: true });
        self.dispatch_next_editor_op(window, cx);
    }

    pub(super) fn resync_editor_state(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.editor.is_available() {
            return;
        }
        self.editor.pending_ops.clear();
        self.editor.drag = None;
        self.editor
            .pending_ops
            .push_back(QueuedEditorOp::FetchState { force: true });
        self.dispatch_next_editor_op(window, cx);
    }

    fn dispatch_next_editor_op(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.editor.in_flight > 0 {
            return;
        }
        let Some(op) = self.editor.pending_ops.pop_front() else {
            self.editor.busy = false;
            return;
        };
        let Some(client) = self.editor.client.clone() else {
            self.editor.pending_ops.clear();
            self.editor.busy = false;
            return;
        };
        self.editor.in_flight += 1;
        self.editor.busy = true;
        cx.notify();

        cx.spawn_in(window, async move |weak, cx| {
            let outcome = cx
                .background_executor()
                .spawn(async move {
                    match op {
                        QueuedEditorOp::FetchState { force } => match client.fetch_state() {
                            Ok(snap) => OpResult::Snapshot {
                                snap,
                                force,
                                status: None,
                            },
                            Err(err) => OpResult::Error(format!("Editor sync error: {err}")),
                        },
                        QueuedEditorOp::Update { artist_id, changes } => {
                            match client.update_artist(&artist_id, changes) {
                                Ok(snap) => {
                                    let status = format!("{} pending edit(s)", snap.pending_count);
                                    OpResult::Snapshot {
                                        snap,
                                        force: false,
                                        status: Some(status),
                                    }
                                }
                                Err(err) => OpResult::Error(format!("Edit error: {err}")),
                            }
                        }
                        QueuedEditorOp::Save { mode } => match client.save(mode) {
                            Ok((snap, msg)) => OpResult::Snapshot {
                                snap,
                                force: true,
                                status: Some(msg),
                            },
                            Err(err) => OpResult::Error(format!("Save error: {err}")),
                        },
                        QueuedEditorOp::Undo => match client.undo() {
                            Ok((snap, msg)) => OpResult::Snapshot {
                                snap,
                                force: true,
                                status: Some(msg),
                            },
                            Err(err) => OpResult::Error(format!("Undo error: {err}")),
                        },
                        QueuedEditorOp::Reset => match client.reset() {
                            Ok(snap) => OpResult::Snapshot {
                                snap,
                                force: true,
                                status: Some("Reverted unsaved edits".to_string()),
                            },
                            Err(err) => OpResult::Error(format!("Reset error: {err}")),
                        },
                    }
                })
                .await;

            let _ = weak.update_in(cx, |this, window, cx| {
                this.editor.in_flight = this.editor.in_flight.saturating_sub(1);
                match outcome {
                    OpResult::Snapshot {
                        snap,
                        force,
                        status,
                    } => {
                        if let Some(msg) = status {
                            this.state.status_message = Some(msg);
                        }
                        this.apply_editor_snapshot(snap, force, cx);
                        this.editor.busy = !this.editor.is_idle();
                        this.dispatch_next_editor_op(window, cx);
                    }
                    OpResult::Error(msg) => {
                        this.editor.pending_ops.clear();
                        this.editor.needs_resync = true;
                        this.editor.busy = false;
                        this.state.status_message = Some(msg);
                        cx.notify();
                    }
                }
            });
        })
        .detach();
    }

    pub(super) fn apply_editor_snapshot(
        &mut self,
        snap: EditorSnapshot,
        force: bool,
        cx: &mut Context<Self>,
    ) {
        let next_spec = snap
            .spec_json
            .as_deref()
            .and_then(|raw| FigureSpec::from_json(raw).ok());
        if self.editor.apply_snapshot(snap, force)
            && let Some(spec) = next_spec
        {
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
        if self.editor.active {
            self.drag_target = None;
            self.drag_snapshot_pushed = false;
            self.last_mouse_pt = None;
            self.state.clear_selection();
            if self.state.can_undo() {
                self.request_reset(cx);
                return;
            }
        }
        cx.notify();
    }

    pub(super) fn cancel_editor_drag(&mut self, cx: &mut Context<Self>) {
        if self.editor.drag.take().is_some() {
            cx.notify();
        }
    }

    pub(super) fn commit_editor_update(
        &mut self,
        artist_id: String,
        changes: Value,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.editor.is_available() {
            return;
        }
        self.editor.enqueue_update(artist_id, changes);
        self.dispatch_next_editor_op(window, cx);
    }

    pub(super) fn editor_save(
        &mut self,
        mode: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.editor.is_available() || !self.editor.can_save() {
            return;
        }
        self.editor
            .pending_ops
            .push_back(QueuedEditorOp::Save { mode });
        self.dispatch_next_editor_op(window, cx);
    }

    pub(super) fn editor_undo_save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.editor.is_available() || !self.editor.can_undo() {
            return;
        }
        self.editor.pending_ops.push_back(QueuedEditorOp::Undo);
        self.dispatch_next_editor_op(window, cx);
    }

    pub(super) fn editor_reset_edits(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.editor.is_available() {
            return;
        }
        self.editor.pending_ops.clear();
        self.editor.pending_ops.push_back(QueuedEditorOp::Reset);
        self.dispatch_next_editor_op(window, cx);
    }

    pub(super) fn editor_step_fontsize(
        &mut self,
        delta: f64,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(aid) = self.editor.selected_id.clone() else {
            return;
        };
        let cur = self.editor.effective_fontsize(&aid);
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
        let kind = sel.kind.clone();
        if (kind == "xlim" || kind == "ylim")
            && let Some(lim) = self.editor.effective_limits(&aid, &kind)
            && let Some((lo, hi)) = nudge_limits(lim, nudge)
        {
            self.commit_editor_update(aid, json!({ kind: [lo, hi] }), window, cx);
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
        if let Some((patch, _)) = compute_drag_patch(
            &sel,
            dx_pt,
            dy_pt,
            &self.state.current_spec,
            &self.state.layout,
        ) {
            self.commit_editor_update(sel.artist_id, patch, window, cx);
        }
    }

    pub(super) fn handle_editor_mouse_down(
        &mut self,
        pt: (f64, f64),
        cx: &mut Context<Self>,
    ) -> bool {
        if !self.editor.active || !self.editor.is_available() {
            return false;
        }
        let Some(hit_id) = self.editor.hit_test_artist(pt.0, pt.1) else {
            self.editor.text_editing = false;
            self.editor.drag = None;
            cx.notify();
            return true;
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
        if self.editor.drag.is_some() {
            if !dragging {
                self.cancel_editor_drag(cx);
                return true;
            }
            if let Some(ref mut drag) = self.editor.drag {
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
                    if let Some((_, hud)) = compute_drag_patch(
                        &artist,
                        dx,
                        dy,
                        &self.state.current_spec,
                        &self.state.layout,
                    ) {
                        drag.hud_text = hud;
                    }
                }
                cx.notify();
                return true;
            }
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
            && let Some((patch, _)) = compute_drag_patch(
                &artist,
                drag.dx_pt,
                drag.dy_pt,
                &self.state.current_spec,
                &self.state.layout,
            )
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
        if !self.editor.active {
            return false;
        }
        let mods = &event.keystroke.modifiers;
        let key = event.keystroke.key.as_str();
        if self.editor.drag.is_some() && key == "escape" {
            self.cancel_editor_drag(cx);
            return true;
        }
        if !self.editor.text_editing {
            return false;
        }
        // While editing an inline text field, consume ALL keystrokes (including shortcuts)
        // so typing never falls through to viewer shortcuts like Ctrl+S, Ctrl+Z, R, or Q.
        if mods.control || mods.alt || mods.platform {
            if (mods.control || mods.platform)
                && (key == "backspace" || key.eq_ignore_ascii_case("u"))
            {
                self.editor.text_buffer.clear();
                cx.notify();
            }
            return true;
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
