//! Pure, headless-testable state, hit-testing, and coordinate delta math for the GPUI editor.

use std::collections::VecDeque;

use plotato_core::{FigureSpec, ScaleKind, scale_forward, scale_inverse};
use plotato_layout::LayoutResult;
use serde_json::{Value, json};

use crate::editor_client::{
    EditorClient, EditorConnectionConfig, EditorSnapshot, TrackedArtistInfo,
};
use crate::selection::{canvas_to_data_2d, data_to_canvas_2d};

pub(crate) const EDITOR_PANEL_WIDTH_PX: f32 = 282.0;
pub(crate) const EDITOR_DIFF_HEIGHT_PX: f32 = 196.0;
const HIT_PADDING_PT: f64 = 4.0;

/// Curated publication-friendly swatch palette shown in the GPUI inspector.
pub(crate) const CURATED_COLORS: [(&str, u32); 8] = [
    ("#0f172a", 0x0F172A),
    ("#2563eb", 0x2563EB),
    ("#dc2626", 0xDC2626),
    ("#0f766e", 0x0F766E),
    ("#d97706", 0xD97706),
    ("#7c3aed", 0x7C3AED),
    ("#64748b", 0x64748B),
    ("#16a34a", 0x16A34A),
];

/// Legend locations exposed in the compact GPUI inspector grid.
pub(crate) const LEGEND_LOCS: [(&str, &str); 9] = [
    ("ul", "UL"),
    ("uc", "UC"),
    ("ur", "UR"),
    ("ll", "LL"),
    ("lc", "LC"),
    ("lr", "LR"),
    ("l", "Out L"),
    ("r", "Out R"),
    ("b", "Out B"),
];

/// Active drag state when directly repositioning a tracked artist on the GPUI canvas.
#[derive(Clone, Debug, PartialEq)]
pub struct EditorDragState {
    pub artist_id: String,
    pub start_pt: (f64, f64),
    pub dx_pt: f64,
    pub dy_pt: f64,
    pub moved: bool,
    pub hud_text: String,
}

/// Direction for axis limit nudging in the GPUI inspector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitNudge {
    ZoomIn,
    ZoomOut,
    ShiftNeg,
    ShiftPos,
}

/// Serialized loopback HTTP operation queued by the GPUI editor panel.
#[derive(Clone, Debug, PartialEq)]
pub enum QueuedEditorOp {
    FetchState,
    Update { artist_id: String, changes: Value },
    Save { mode: &'static str },
    Undo,
    Reset,
}

/// Full in-window GPUI editing state backed by an optional loopback `EditorClient`.
#[derive(Clone, Debug)]
pub struct EditorPanelState {
    pub client: Option<EditorClient>,
    pub active: bool,
    pub diff_open: bool,
    pub selected_id: Option<String>,
    pub hovered_id: Option<String>,
    pub drag: Option<EditorDragState>,
    pub text_editing: bool,
    pub text_buffer: String,
    pub text_cursor: usize,
    pub text_select_all: bool,
    pub snapshot: EditorSnapshot,
    pub session_id: Option<String>,
    pub revision: i64,
    pub in_flight: usize,
    pub in_flight_update: Option<(String, Value)>,
    pub needs_resync: bool,
    pub pending_ops: VecDeque<QueuedEditorOp>,
    pub busy: bool,
}

impl Default for EditorPanelState {
    fn default() -> Self {
        Self {
            client: None,
            active: false,
            diff_open: false,
            selected_id: None,
            hovered_id: None,
            drag: None,
            text_editing: false,
            text_buffer: String::new(),
            text_cursor: 0,
            text_select_all: false,
            snapshot: EditorSnapshot::default(),
            session_id: None,
            revision: -1,
            in_flight: 0,
            in_flight_update: None,
            needs_resync: false,
            pending_ops: VecDeque::new(),
            busy: false,
        }
    }
}

impl EditorPanelState {
    pub fn from_config(config: Option<EditorConnectionConfig>) -> Self {
        let has_cfg = config.is_some();
        Self {
            client: config.map(EditorClient::new),
            active: has_cfg,
            ..Self::default()
        }
    }

    pub fn is_available(&self) -> bool {
        self.client.is_some()
    }

    pub fn is_idle(&self) -> bool {
        self.in_flight == 0 && self.pending_ops.is_empty()
    }

    pub fn can_save(&self) -> bool {
        self.snapshot.pending_count > 0 && self.is_idle() && !self.needs_resync
    }

    pub fn can_undo(&self) -> bool {
        self.snapshot.can_undo
            && self.snapshot.pending_count == 0
            && self.is_idle()
            && !self.needs_resync
    }

    pub fn can_reset(&self) -> bool {
        self.snapshot.pending_count > 0 && self.is_idle()
    }

    pub fn panel_right_inset(&self) -> f32 {
        if self.active && self.is_available() {
            EDITOR_PANEL_WIDTH_PX
        } else {
            0.0
        }
    }

    pub fn diff_bottom_inset(&self) -> f32 {
        if self.active && self.is_available() && self.diff_open {
            EDITOR_DIFF_HEIGHT_PX
        } else {
            0.0
        }
    }

    /// Enqueue an artist mutation, coalescing consecutive queued updates for the same artist.
    pub fn enqueue_update(&mut self, artist_id: String, changes: Value) {
        if let Some(QueuedEditorOp::Update {
            artist_id: last_id,
            changes: last_changes,
        }) = self.pending_ops.back_mut()
            && *last_id == artist_id
            && let (Some(dst), Some(src)) = (last_changes.as_object_mut(), changes.as_object())
        {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
            return;
        }
        self.pending_ops
            .push_back(QueuedEditorOp::Update { artist_id, changes });
    }

    fn latest_pending_or_inflight_field(&self, artist_id: &str, field: &str) -> Option<&Value> {
        for op in self.pending_ops.iter().rev() {
            if let QueuedEditorOp::Update {
                artist_id: aid,
                changes,
            } = op
                && aid == artist_id
                && let Some(val) = changes.get(field)
            {
                return Some(val);
            }
        }
        if let Some((aid, changes)) = &self.in_flight_update
            && aid == artist_id
            && let Some(val) = changes.get(field)
        {
            return Some(val);
        }
        None
    }

    /// Return the most recent queued, in-flight, or committed fontsize for `artist_id`.
    pub fn effective_fontsize(&self, artist_id: &str) -> f64 {
        if let Some(fs) = self
            .latest_pending_or_inflight_field(artist_id, "fontsize")
            .and_then(Value::as_f64)
        {
            return fs;
        }
        self.artist_by_id(artist_id)
            .and_then(|a| a.fontsize)
            .unwrap_or(9.5)
    }

    /// Return the most recent queued, in-flight, or committed `(lo, hi)` axis limits.
    pub fn effective_limits(&self, artist_id: &str, kind: &str) -> Option<(f64, f64)> {
        if let Some(arr) = self
            .latest_pending_or_inflight_field(artist_id, kind)
            .and_then(Value::as_array)
            && arr.len() >= 2
            && let (Some(a), Some(b)) = (arr[0].as_f64(), arr[1].as_f64())
        {
            return Some((a, b));
        }
        let artist = self.artist_by_id(artist_id)?;
        if kind == "xlim" {
            artist.xlim
        } else {
            artist.ylim
        }
    }

    /// Return a cloned artist overlaid with any in-flight or queued coordinate updates.
    pub fn effective_artist_for_nudge(&self, artist_id: &str) -> Option<TrackedArtistInfo> {
        let mut artist = self.artist_by_id(artist_id)?.clone();
        if let Some(x) = self
            .latest_pending_or_inflight_field(artist_id, "x")
            .and_then(Value::as_f64)
        {
            artist.x = Some(x);
        }
        if let Some(y) = self
            .latest_pending_or_inflight_field(artist_id, "y")
            .and_then(Value::as_f64)
        {
            artist.y = Some(y);
        }
        if let Some(arr) = self
            .latest_pending_or_inflight_field(artist_id, "xytext")
            .and_then(Value::as_array)
            && arr.len() >= 2
            && let (Some(x), Some(y)) = (arr[0].as_f64(), arr[1].as_f64())
        {
            artist.xytext = Some((x, y));
        }
        Some(artist)
    }

    /// Apply a snapshot, rejecting stale revisions within the same session.
    ///
    /// Revision resets are permitted ONLY when a new non-empty `session_id` arrives.
    pub fn apply_snapshot(&mut self, snap: EditorSnapshot) -> bool {
        let incoming_sid = (!snap.session_id.is_empty()).then_some(snap.session_id.as_str());
        let same_session = match (self.session_id.as_deref(), incoming_sid) {
            (Some(cur), Some(inc)) => cur == inc,
            (Some(_), None) => true,
            (None, _) => false,
        };
        let rev = snap.revision as i64;
        if same_session && rev < self.revision {
            return false;
        }
        if let Some(inc) = incoming_sid
            && self.session_id.as_deref() != Some(inc)
        {
            self.session_id = Some(inc.to_string());
        }
        self.revision = rev;
        self.needs_resync = false;
        self.snapshot = snap;
        let still_exists = self
            .selected_id
            .as_deref()
            .is_some_and(|id| self.snapshot.artists.iter().any(|a| a.artist_id == id));
        if !still_exists {
            self.selected_id = self
                .snapshot
                .artists
                .iter()
                .find(|a| a.kind == "text" || a.kind == "annotate")
                .or_else(|| self.snapshot.artists.first())
                .map(|a| a.artist_id.clone());
            self.text_editing = false;
            self.text_select_all = false;
        }
        if !self.text_editing
            && let Some(sel) = self.selected_artist()
        {
            self.text_buffer = sel.text.clone().unwrap_or_default();
            self.text_cursor = self.text_buffer.len();
            self.text_select_all = false;
        }
        true
    }

    pub fn selected_artist(&self) -> Option<&TrackedArtistInfo> {
        let id = self.selected_id.as_deref()?;
        self.snapshot.artists.iter().find(|a| a.artist_id == id)
    }

    pub fn artist_by_id(&self, id: &str) -> Option<&TrackedArtistInfo> {
        self.snapshot.artists.iter().find(|a| a.artist_id == id)
    }

    pub fn select_artist(&mut self, id: String) {
        self.selected_id = Some(id);
        self.text_editing = false;
        self.text_select_all = false;
        if let Some(sel) = self.selected_artist() {
            self.text_buffer = sel.text.clone().unwrap_or_default();
            self.text_cursor = self.text_buffer.len();
        }
    }

    /// Hit-test tracked artists in figure point space, preferring the smallest enclosing box.
    pub fn hit_test_artist(&self, x_pt: f64, y_pt: f64) -> Option<String> {
        if !x_pt.is_finite() || !y_pt.is_finite() {
            return None;
        }
        let mut best: Option<(&str, f64)> = None;
        for artist in &self.snapshot.artists {
            let Some(rect) = artist.rect else {
                continue;
            };
            if rect.contains_padded(x_pt, y_pt, HIT_PADDING_PT) {
                let area = rect.area();
                if best.is_none_or(|(_, best_area)| area < best_area) {
                    best = Some((artist.artist_id.as_str(), area));
                }
            }
        }
        best.map(|(id, _)| id.to_string())
    }
}

fn fmt_hud_num(v: f64) -> String {
    let abs = v.abs();
    if abs > 0.0 && !(1e-3..1e5).contains(&abs) {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

/// Convert a canvas-space drag delta `(dx_pt, dy_pt)` into an API changes JSON object and HUD text.
pub fn compute_drag_patch(
    artist: &TrackedArtistInfo,
    dx_pt: f64,
    dy_pt: f64,
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Option<(Value, String)> {
    if !dx_pt.is_finite() || !dy_pt.is_finite() {
        return None;
    }
    let fig_w = layout.figure_width_pt.max(1.0);
    let fig_h = layout.figure_height_pt.max(1.0);
    let ax_l = artist
        .axes_id
        .and_then(|aid| layout.axes.iter().find(|a| a.axes_id == aid));
    let ax_spec = artist
        .axes_id
        .and_then(|aid| spec.axes.iter().find(|a| a.id == aid));

    if artist.kind == "legend" {
        let al = ax_l?;
        let pb = al.plot_box;
        let nx_pt = artist.x_pt + dx_pt;
        let ny_pt = artist.y_pt + dy_pt;
        let u = (nx_pt - pb.x) / pb.width.max(1.0);
        let v = 1.0 - (ny_pt - pb.y) / pb.height.max(1.0);
        let loc = if u > 1.04 {
            "r"
        } else if u < -0.04 {
            "l"
        } else if v > 1.04 {
            "t"
        } else if v < -0.04 {
            "b"
        } else {
            match (v > 0.66, v < 0.34, u < 0.34, u > 0.66) {
                (true, _, true, _) => "ul",
                (true, _, _, true) => "ur",
                (true, _, false, false) => "uc",
                (_, true, true, _) => "ll",
                (_, true, _, true) => "lr",
                (_, true, false, false) => "lc",
                (false, false, true, _) => "cl",
                (false, false, _, true) => "cr",
                (false, false, false, false) => "c",
            }
        };
        return Some((json!({ "loc": loc }), format!("loc = \"{loc}\"")));
    }

    if artist.kind == "xlabel" {
        let pb = ax_l?.plot_box;
        let cur_x = artist.x.unwrap_or(0.5);
        let nx = (cur_x + dx_pt / pb.width.max(1.0)).clamp(0.0, 1.0);
        return Some((
            json!({ "x": nx }),
            format!("x = {} [axes]", fmt_hud_num(nx)),
        ));
    }

    if artist.kind == "ylabel" {
        let pb = ax_l?.plot_box;
        let cur_y = artist.y.unwrap_or(0.5);
        let ny = (cur_y - dy_pt / pb.height.max(1.0)).clamp(0.0, 1.0);
        return Some((
            json!({ "y": ny }),
            format!("y = {} [axes]", fmt_hud_num(ny)),
        ));
    }

    if artist.kind == "suptitle" {
        let cur_x = artist.x.unwrap_or(0.5);
        let cur_y = artist.y.unwrap_or(0.96);
        let nx = (cur_x + dx_pt / fig_w).clamp(0.02, 0.98);
        let ny = (cur_y - dy_pt / fig_h).clamp(0.02, 0.99);
        return Some((
            json!({ "x": nx, "y": ny }),
            format!("x = {}, y = {} [figure]", fmt_hud_num(nx), fmt_hud_num(ny)),
        ));
    }

    let (base_x, base_y) = if artist.kind == "annotate" {
        artist
            .xytext
            .unwrap_or((artist.x.unwrap_or(0.0), artist.y.unwrap_or(0.0)))
    } else {
        (artist.x.unwrap_or(0.0), artist.y.unwrap_or(0.0))
    };

    let (nx, ny) = match artist.coord_space.as_str() {
        "figure" => (base_x + dx_pt / fig_w, base_y - dy_pt / fig_h),
        "axes" => {
            let pb = ax_l?.plot_box;
            (
                base_x + dx_pt / pb.width.max(1.0),
                base_y - dy_pt / pb.height.max(1.0),
            )
        }
        "offset_points" => (base_x + dx_pt, base_y - dy_pt),
        "data" => {
            let al = ax_l?;
            if let Some(ax) = ax_spec {
                let (sx, sy) =
                    data_to_canvas_2d(al, ax, base_x, base_y).unwrap_or((artist.x_pt, artist.y_pt));
                canvas_to_data_2d(al, ax, sx + dx_pt, sy + dy_pt)?
            } else {
                let pb = al.plot_box;
                let dx_data = (dx_pt / pb.width.max(1.0)) * (al.x_bounds.1 - al.x_bounds.0);
                let dy_data = -(dy_pt / pb.height.max(1.0)) * (al.y_bounds.1 - al.y_bounds.0);
                (base_x + dx_data, base_y + dy_data)
            }
        }
        _ => return None,
    };

    if !nx.is_finite() || !ny.is_finite() {
        return None;
    }

    if artist.kind == "annotate" {
        Some((
            json!({ "xytext": [nx, ny] }),
            format!(
                "xytext = ({}, {}) [{}]",
                fmt_hud_num(nx),
                fmt_hud_num(ny),
                artist.coord_space
            ),
        ))
    } else {
        Some((
            json!({ "x": nx, "y": ny }),
            format!(
                "x = {}, y = {} [{}]",
                fmt_hud_num(nx),
                fmt_hud_num(ny),
                artist.coord_space
            ),
        ))
    }
}

/// Compute nudged axis limits in active scale space, preserving inverted order and domain validity.
pub fn nudge_limits(
    (lo, hi): (f64, f64),
    nudge: LimitNudge,
    scale: &ScaleKind,
) -> Option<(f64, f64)> {
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    if (hi - lo).abs() <= 0.0 {
        return None;
    }
    let inverted = lo > hi;
    let (a, b) = if inverted { (hi, lo) } else { (lo, hi) };

    let fa = scale_forward(a, scale);
    let fb = scale_forward(b, scale);
    if !fa.is_finite() || !fb.is_finite() {
        return None;
    }
    let fspan = (fb - fa).abs();
    if fspan <= 0.0 || !fspan.is_finite() {
        return None;
    }
    let fstep = fspan * 0.10;
    let (nfa, nfb) = match nudge {
        LimitNudge::ZoomIn => {
            let mid = 0.5 * (fa + fb);
            let half = 0.5 * fspan * 0.85;
            (mid - half, mid + half)
        }
        LimitNudge::ZoomOut => {
            let mid = 0.5 * (fa + fb);
            let half = 0.5 * fspan * 1.18;
            (mid - half, mid + half)
        }
        LimitNudge::ShiftNeg => (fa - fstep, fb - fstep),
        LimitNudge::ShiftPos => (fa + fstep, fb + fstep),
    };
    let na = scale_inverse(nfa, scale);
    let nb = scale_inverse(nfb, scale);
    if !na.is_finite() || !nb.is_finite() || (nb - na).abs() <= 0.0 {
        return None;
    }
    if matches!(scale, ScaleKind::Log { .. }) && (na <= 0.0 || nb <= 0.0) {
        return None;
    }
    if matches!(scale, ScaleKind::Logit) && (!(0.0..1.0).contains(&na) || !(0.0..1.0).contains(&nb))
    {
        return None;
    }
    if inverted {
        Some((nb, na))
    } else {
        Some((na, nb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor_client::{EditRect, parse_http_json_response, parse_snapshot};
    use plotato_core::{FigureSpec, ScaleKind};
    use plotato_layout::solve_layout;

    fn sample_artist(kind: &str, coord_space: &str) -> TrackedArtistInfo {
        TrackedArtistInfo {
            artist_id: "ax0_text_0".to_string(),
            kind: kind.to_string(),
            axes_id: Some(0),
            call_method: kind.to_string(),
            source_file: Some("demo.py".to_string()),
            source_line: Some(12),
            text: Some("Peak".to_string()),
            x: Some(5.0),
            y: Some(5.0),
            xytext: Some((5.0, 5.0)),
            xlim: Some((0.0, 10.0)),
            ylim: Some((0.0, 10.0)),
            fontsize: Some(10.0),
            color: Some("#2563eb".to_string()),
            ha: Some("left".to_string()),
            va: Some("center".to_string()),
            loc: Some("ur".to_string()),
            coord_space: coord_space.to_string(),
            draggable: true,
            drag_axis: None,
            x_pt: 100.0,
            y_pt: 100.0,
            target_pt: None,
            rect: Some(EditRect {
                x: 90.0,
                y: 92.0,
                width: 40.0,
                height: 16.0,
            }),
            is_dirty: false,
        }
    }

    #[test]
    fn hit_test_prefers_smallest_enclosing_artist_rect() {
        let mut st = EditorPanelState::default();
        let mut big = sample_artist("legend", "axes");
        big.artist_id = "big".to_string();
        big.rect = Some(EditRect {
            x: 80.0,
            y: 80.0,
            width: 80.0,
            height: 40.0,
        });
        let small = sample_artist("text", "data");
        st.snapshot.artists = vec![big, small];

        assert_eq!(
            st.hit_test_artist(100.0, 100.0).as_deref(),
            Some("ax0_text_0")
        );
        assert_eq!(st.hit_test_artist(145.0, 100.0).as_deref(), Some("big"));
        assert_eq!(st.hit_test_artist(10.0, 10.0), None);
        assert_eq!(st.hit_test_artist(f64::NAN, 100.0), None);
    }

    #[test]
    fn drag_patch_converts_pt_deltas_to_data_axes_and_legend_snaps() {
        let mut fig = FigureSpec::subplots(1, 1);
        let _ = fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], Some("S"));
        if let Some(ax) = fig.axes_mut(0) {
            ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        }
        let layout = solve_layout(&fig).expect("layout");
        let pb = layout.axes[0].plot_box;

        let a_data = sample_artist("text", "data");
        let (patch, hud) =
            compute_drag_patch(&a_data, pb.width * 0.2, -pb.height * 0.1, &fig, &layout)
                .expect("data patch");
        assert!((patch["x"].as_f64().unwrap_or(0.0) - 7.0).abs() < 1e-3);
        assert!((patch["y"].as_f64().unwrap_or(0.0) - 6.0).abs() < 1e-3);
        assert!(hud.contains("[data]"));

        let mut a_leg = sample_artist("legend", "axes");
        a_leg.x_pt = pb.x + pb.width * 0.5;
        a_leg.y_pt = pb.y + pb.height * 0.5;
        let (leg_patch, _) =
            compute_drag_patch(&a_leg, -pb.width * 0.4, pb.height * 0.4, &fig, &layout)
                .expect("legend patch");
        assert_eq!(leg_patch["loc"].as_str(), Some("ll"));
    }

    #[test]
    fn drag_patch_respects_log_scale_inverted_axes_offset_points_and_small_precision() {
        let mut log_fig = FigureSpec::subplots(1, 1);
        let _ = log_fig.add_line(0, vec![1.0, 100.0], vec![1.0, 100.0], None);
        if let Some(ax) = log_fig.axes_mut(0) {
            ax.config.xscale = ScaleKind::Log { base: 10.0 };
            ax.set_xlim(1.0, 100.0).set_ylim(1.0, 100.0);
        }
        let log_layout = solve_layout(&log_fig).expect("log layout");
        let pb = log_layout.axes[0].plot_box;
        let mut a_log = sample_artist("text", "data");
        a_log.x = Some(10.0);
        a_log.y = Some(50.0);
        let (patch, _) = compute_drag_patch(&a_log, pb.width * 0.25, 0.0, &log_fig, &log_layout)
            .expect("log patch");
        let nx = patch["x"].as_f64().expect("nx");
        assert!((nx - 10.0_f64.powf(1.5)).abs() < 1e-2, "got {nx}");

        let mut inv_fig = FigureSpec::subplots(1, 1);
        let _ = inv_fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None);
        if let Some(ax) = inv_fig.axes_mut(0) {
            ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
            ax.config.invert_x = true;
        }
        let inv_layout = solve_layout(&inv_fig).expect("inv layout");
        let ipb = inv_layout.axes[0].plot_box;
        let a_inv = sample_artist("text", "data");
        let (inv_patch, _) =
            compute_drag_patch(&a_inv, ipb.width * 0.2, 0.0, &inv_fig, &inv_layout)
                .expect("inv patch");
        let inv_nx = inv_patch["x"].as_f64().expect("inv_nx");
        assert!((inv_nx - 3.0).abs() < 1e-3, "expected ~3.0, got {inv_nx}");

        let mut a_off = sample_artist("annotate", "offset_points");
        a_off.xytext = Some((12.0, -8.0));
        let (off_patch, hud) =
            compute_drag_patch(&a_off, 5.5, -3.5, &inv_fig, &inv_layout).expect("offset patch");
        assert_eq!(off_patch["xytext"][0].as_f64(), Some(17.5));
        assert_eq!(off_patch["xytext"][1].as_f64(), Some(-4.5));
        assert!(hud.contains("[offset_points]"));

        let mut tiny_fig = FigureSpec::subplots(1, 1);
        let _ = tiny_fig.add_line(0, vec![0.0, 1e-5], vec![0.0, 1e-5], None);
        if let Some(ax) = tiny_fig.axes_mut(0) {
            ax.set_xlim(0.0, 1e-5).set_ylim(0.0, 1e-5);
        }
        let tiny_layout = solve_layout(&tiny_fig).expect("tiny layout");
        let tpb = tiny_layout.axes[0].plot_box;
        let mut a_tiny = sample_artist("text", "data");
        a_tiny.x = Some(2e-6);
        a_tiny.y = Some(2e-6);
        let (tiny_patch, _) =
            compute_drag_patch(&a_tiny, tpb.width * 0.1, 0.0, &tiny_fig, &tiny_layout)
                .expect("tiny patch");
        let tiny_nx = tiny_patch["x"].as_f64().expect("tiny_nx");
        assert!((tiny_nx - 3e-6).abs() < 1e-9, "got {tiny_nx}");
    }

    #[test]
    fn http_response_parser_and_snapshot_roundtrip() {
        let body = json!({
            "session_id": "sess-abc",
            "revision": 7,
            "script_name": "demo.py",
            "sidecar_name": "demo.tweaks.json",
            "can_undo": true,
            "dirty_changes": { "ax0_text_0": { "x": 2.5 } },
            "artists": [{
                "artist_id": "ax0_text_0",
                "kind": "text",
                "axes_id": 0,
                "call_method": "text",
                "provenance": { "file_name": "demo.py", "lineno": 14 },
                "props": { "text": "Peak", "x": 2.5, "y": 1.0, "fontsize": 11.0, "color": "#dc2626" },
                "geometry": { "draggable": true, "coord_space": "data", "x_pt": 120.0, "y_pt": 80.0, "rect": { "x": 110.0, "y": 72.0, "width": 36.0, "height": 16.0 } }
            }],
            "preview": {
                "source_diffs": [{ "name": "demo.py", "diff": "--- a/demo.py\n+++ b/demo.py\n-old\n+new\n", "applied_count": 1 }],
                "diagnostics": [{ "artist_id": "ax0_text_0", "field": "x", "mode": "source", "reason": "Replaced literal in demo.py:14." }]
            }
        });
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{}",
            body
        );
        let parsed = parse_http_json_response(raw.as_bytes()).expect("valid HTTP 200");
        let snap = parse_snapshot(&parsed);
        assert_eq!(snap.session_id, "sess-abc");
        assert_eq!(snap.revision, 7);
        assert_eq!(snap.script_name, "demo.py");
        assert_eq!(snap.pending_count, 1);
        assert!(snap.can_undo);
        assert_eq!(snap.artists.len(), 1);
        assert!(snap.artists[0].is_dirty);
        assert_eq!(snap.diffs.len(), 1);
        assert_eq!(snap.diagnostics.len(), 1);

        let err_raw = b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\n\r\n{\"error\":\"Bad token\"}";
        assert!(parse_http_json_response(err_raw).is_err());
    }

    #[test]
    fn limit_nudge_respects_log_scale_inverted_order_precision_and_rejects_collapsed() {
        let lin = ScaleKind::Linear;
        let (lo, hi) = nudge_limits((0.0, 10.0), LimitNudge::ShiftPos, &lin).expect("shift");
        assert!((lo - 1.0).abs() < 1e-12 && (hi - 11.0).abs() < 1e-12);
        let (zlo, zhi) = nudge_limits((0.0, 10.0), LimitNudge::ZoomIn, &lin).expect("zoom");
        assert!(zlo > 0.0 && zhi < 10.0);

        let (ilo, ihi) = nudge_limits((10.0, 0.0), LimitNudge::ZoomIn, &lin).expect("inv zoom");
        assert!(ilo > ihi && ilo < 10.0 && ihi > 0.0);

        let (tlo, thi) = nudge_limits((1e-6, 3e-6), LimitNudge::ShiftPos, &lin).expect("tiny");
        assert!((tlo - 1.2e-6).abs() < 1e-12 && (thi - 3.2e-6).abs() < 1e-12);

        // Log-scale ZoomOut on (1, 100) stays strictly positive and symmetric in log10 space
        let log10 = ScaleKind::Log { base: 10.0 };
        let (llo, lhi) = nudge_limits((1.0, 100.0), LimitNudge::ZoomOut, &log10).expect("log zoom");
        assert!(llo > 0.0 && llo < 1.0 && lhi > 100.0);
        assert!((llo * lhi - 100.0).abs() < 1e-9);
        let (slo, shi) =
            nudge_limits((1.0, 100.0), LimitNudge::ShiftNeg, &log10).expect("log shift");
        assert!(slo > 0.0 && slo < 1.0 && shi > 10.0 && shi < 100.0);

        assert_eq!(nudge_limits((5.0, 5.0), LimitNudge::ZoomIn, &lin), None);
        assert_eq!(
            nudge_limits((f64::NAN, 1.0), LimitNudge::ZoomIn, &lin),
            None
        );
    }

    #[test]
    fn queue_inflight_coalescing_dirty_undo_gate_and_session_scoped_revisions() {
        let mut st = EditorPanelState::default();
        st.snapshot.artists = vec![sample_artist("text", "data")];
        st.in_flight_update = Some(("ax0_text_0".to_string(), json!({ "fontsize": 10.5 })));
        assert_eq!(st.effective_fontsize("ax0_text_0"), 10.5);

        st.enqueue_update("ax0_text_0".to_string(), json!({ "fontsize": 11.0 }));
        st.enqueue_update(
            "ax0_text_0".to_string(),
            json!({ "fontsize": 11.5, "color": "#dc2626" }),
        );
        assert_eq!(st.pending_ops.len(), 1);
        assert_eq!(st.effective_fontsize("ax0_text_0"), 11.5);

        // Undo Save must be disabled whenever unsaved pending edits exist
        let snap_dirty = EditorSnapshot {
            session_id: "sess-1".to_string(),
            revision: 5,
            can_undo: true,
            pending_count: 1,
            ..EditorSnapshot::default()
        };
        assert!(st.apply_snapshot(snap_dirty));
        assert!(!st.can_undo());

        // Stale revision within the SAME session_id is rejected
        let snap_stale = EditorSnapshot {
            session_id: "sess-1".to_string(),
            revision: 3,
            can_undo: true,
            pending_count: 0,
            ..EditorSnapshot::default()
        };
        assert!(!st.apply_snapshot(snap_stale));
        assert_eq!(st.revision, 5);

        // Newer revision in same session with 0 pending and idle queue enables Undo
        let snap_clean = EditorSnapshot {
            session_id: "sess-1".to_string(),
            revision: 6,
            can_undo: true,
            pending_count: 0,
            ..EditorSnapshot::default()
        };
        assert!(st.apply_snapshot(snap_clean));
        assert!(!st.can_undo()); // still blocked while pending_ops non-empty
        st.pending_ops.clear();
        st.in_flight_update = None;
        assert!(st.can_undo());

        // Brand-new session_id may reset revision cleanly
        let snap_new_session = EditorSnapshot {
            session_id: "sess-2".to_string(),
            revision: 0,
            ..EditorSnapshot::default()
        };
        assert!(st.apply_snapshot(snap_new_session));
        assert_eq!(st.revision, 0);
        assert_eq!(st.session_id.as_deref(), Some("sess-2"));
    }
}
