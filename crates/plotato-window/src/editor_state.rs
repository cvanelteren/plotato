//! Pure, headless-testable state, hit-testing, and coordinate delta math for the GPUI editor.

use plotato_layout::LayoutResult;
use serde_json::{Value, json};

use crate::editor_client::{
    EditorClient, EditorConnectionConfig, EditorSnapshot, TrackedArtistInfo,
};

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

/// Full in-window GPUI editing state backed by an optional loopback `EditorClient`.
#[derive(Clone, Debug, Default)]
pub struct EditorPanelState {
    pub client: Option<EditorClient>,
    pub active: bool,
    pub diff_open: bool,
    pub selected_id: Option<String>,
    pub hovered_id: Option<String>,
    pub drag: Option<EditorDragState>,
    pub text_editing: bool,
    pub text_buffer: String,
    pub snapshot: EditorSnapshot,
    pub busy: bool,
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

    pub fn apply_snapshot(&mut self, snap: EditorSnapshot) {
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
        }
        if !self.text_editing
            && let Some(sel) = self.selected_artist()
        {
            self.text_buffer = sel.text.clone().unwrap_or_default();
        }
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
        if let Some(sel) = self.selected_artist() {
            self.text_buffer = sel.text.clone().unwrap_or_default();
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

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Convert a canvas-space drag delta `(dx_pt, dy_pt)` into an API changes JSON object and HUD text.
pub fn compute_drag_patch(
    artist: &TrackedArtistInfo,
    dx_pt: f64,
    dy_pt: f64,
    layout: &LayoutResult,
) -> Option<(Value, String)> {
    let fig_w = layout.figure_width_pt.max(1.0);
    let fig_h = layout.figure_height_pt.max(1.0);
    let ax_l = artist
        .axes_id
        .and_then(|aid| layout.axes.iter().find(|a| a.axes_id == aid));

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
        let nx = round4((cur_x + dx_pt / pb.width.max(1.0)).clamp(0.0, 1.0));
        return Some((json!({ "x": nx }), format!("x = {nx:.4} [axes]")));
    }

    if artist.kind == "ylabel" {
        let pb = ax_l?.plot_box;
        let cur_y = artist.y.unwrap_or(0.5);
        let ny = round4((cur_y - dy_pt / pb.height.max(1.0)).clamp(0.0, 1.0));
        return Some((json!({ "y": ny }), format!("y = {ny:.4} [axes]")));
    }

    if artist.kind == "suptitle" {
        let cur_x = artist.x.unwrap_or(0.5);
        let cur_y = artist.y.unwrap_or(0.96);
        let nx = round4((cur_x + dx_pt / fig_w).clamp(0.02, 0.98));
        let ny = round4((cur_y - dy_pt / fig_h).clamp(0.02, 0.99));
        return Some((
            json!({ "x": nx, "y": ny }),
            format!("x = {nx:.4}, y = {ny:.4} [figure]"),
        ));
    }

    let (base_x, base_y) = if artist.kind == "annotate" {
        artist.xytext.unwrap_or((artist.x.unwrap_or(0.0), artist.y.unwrap_or(0.0)))
    } else {
        (artist.x.unwrap_or(0.0), artist.y.unwrap_or(0.0))
    };

    let (nx, ny) = match artist.coord_space.as_str() {
        "figure" => (
            round4(base_x + dx_pt / fig_w),
            round4(base_y - dy_pt / fig_h),
        ),
        "axes" => {
            let pb = ax_l?.plot_box;
            (
                round4(base_x + dx_pt / pb.width.max(1.0)),
                round4(base_y - dy_pt / pb.height.max(1.0)),
            )
        }
        _ => {
            let al = ax_l?;
            let pb = al.plot_box;
            let dx_data = (dx_pt / pb.width.max(1.0)) * (al.x_bounds.1 - al.x_bounds.0);
            let dy_data = -(dy_pt / pb.height.max(1.0)) * (al.y_bounds.1 - al.y_bounds.0);
            (round4(base_x + dx_data), round4(base_y + dy_data))
        }
    };

    if artist.kind == "annotate" {
        Some((
            json!({ "xytext": [nx, ny] }),
            format!("xytext = ({nx:.4}, {ny:.4}) [{}]", artist.coord_space),
        ))
    } else {
        Some((
            json!({ "x": nx, "y": ny }),
            format!("x = {nx:.4}, y = {ny:.4} [{}]", artist.coord_space),
        ))
    }
}

/// Compute nudged axis limits for compact inspector controls.
pub fn nudge_limits((lo, hi): (f64, f64), nudge: LimitNudge) -> (f64, f64) {
    let span = (hi - lo).abs().max(1e-6);
    let step = span * 0.10;
    match nudge {
        LimitNudge::ZoomIn => {
            let mid = 0.5 * (lo + hi);
            let half = (0.5 * span * 0.85).max(1e-6);
            (round4(mid - half), round4(mid + half))
        }
        LimitNudge::ZoomOut => {
            let mid = 0.5 * (lo + hi);
            let half = 0.5 * span * 1.18;
            (round4(mid - half), round4(mid + half))
        }
        LimitNudge::ShiftNeg => (round4(lo - step), round4(hi - step)),
        LimitNudge::ShiftPos => (round4(lo + step), round4(hi + step)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor_client::{EditRect, parse_http_json_response, parse_snapshot};
    use plotato_core::FigureSpec;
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

        assert_eq!(st.hit_test_artist(100.0, 100.0).as_deref(), Some("ax0_text_0"));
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

        // Data-space drag: +20% width -> +2.0 x; -10% height -> +1.0 y
        let a_data = sample_artist("text", "data");
        let (patch, hud) =
            compute_drag_patch(&a_data, pb.width * 0.2, -pb.height * 0.1, &layout)
                .expect("data patch");
        assert!((patch["x"].as_f64().unwrap_or(0.0) - 7.0).abs() < 1e-3);
        assert!((patch["y"].as_f64().unwrap_or(0.0) - 6.0).abs() < 1e-3);
        assert!(hud.contains("[data]"));

        // Legend drag near lower-left corner snaps to "ll"
        let mut a_leg = sample_artist("legend", "axes");
        a_leg.x_pt = pb.x + pb.width * 0.5;
        a_leg.y_pt = pb.y + pb.height * 0.5;
        let (leg_patch, _) =
            compute_drag_patch(&a_leg, -pb.width * 0.4, pb.height * 0.4, &layout)
                .expect("legend patch");
        assert_eq!(leg_patch["loc"].as_str(), Some("ll"));
    }

    #[test]
    fn http_response_parser_and_snapshot_roundtrip() {
        let body = json!({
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
    fn limit_nudge_zoom_and_shift() {
        let (lo, hi) = nudge_limits((0.0, 10.0), LimitNudge::ShiftPos);
        assert!((lo - 1.0).abs() < 1e-6 && (hi - 11.0).abs() < 1e-6);
        let (zlo, zhi) = nudge_limits((0.0, 10.0), LimitNudge::ZoomIn);
        assert!(zlo > 0.0 && zhi < 10.0);
    }
}
