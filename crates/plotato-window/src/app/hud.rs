use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use plotato_core::FigureSpec;
use plotato_style::Color;

pub(super) const TOP_HUD_HEIGHT_PX: f32 = 34.0;
pub(super) const BOTTOM_HUD_HEIGHT_PX: f32 = 28.0;
pub(super) const VIEWPORT_PAD_PX: f32 = 8.0;
pub(super) const HOVER_THROTTLE_MS: u64 = 16;
pub(super) const IDLE_CURSOR_HINT: &str =
    "Drag to pan/orbit | Scroll zoom | B/L select | [ / ] history | R reset";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HudPalette {
    pub(crate) canvas_bg: u32,
    pub(crate) frame_border: u32,
    pub(crate) bar_bg: u32,
    pub(crate) bar_border: u32,
    pub(crate) text_primary: u32,
    pub(crate) text_muted: u32,
    pub(crate) btn_bg: u32,
    pub(crate) btn_hover: u32,
    pub(crate) btn_active: u32,
    pub(crate) btn_border: u32,
    pub(crate) btn_disabled_text: u32,
    pub(crate) btn_toggled_bg: u32,
    pub(crate) btn_toggled_hover: u32,
    pub(crate) btn_toggled_border: u32,
    pub(crate) btn_toggled_text: u32,
    pub(crate) snap_badge_bg: u32,
    pub(crate) snap_badge_border: u32,
    pub(crate) snap_badge_text: u32,
    pub(crate) badge_quality_bg: u32,
    pub(crate) badge_quality_text: u32,
    pub(crate) badge_fast_bg: u32,
    pub(crate) badge_fast_text: u32,
    pub(crate) toast_ok: u32,
    pub(crate) toast_err: u32,
    pub(crate) divider: u32,
}

pub(super) fn color_to_rgb_hex(c: Color) -> u32 {
    let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

pub(crate) fn hud_palette_for_spec(spec: &FigureSpec) -> HudPalette {
    let bg = spec.effective_theme().figure_facecolor;
    let lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    if lum < 0.45 {
        HudPalette {
            canvas_bg: color_to_rgb_hex(bg),
            frame_border: 0x2D3748,
            bar_bg: 0x111827,
            bar_border: 0x1F2937,
            text_primary: 0xF1F5F9,
            text_muted: 0x94A3B8,
            btn_bg: 0x1E293B,
            btn_hover: 0x334155,
            btn_active: 0x475569,
            btn_border: 0x334155,
            btn_disabled_text: 0x475569,
            btn_toggled_bg: 0x0C4A6E,
            btn_toggled_hover: 0x075985,
            btn_toggled_border: 0x38BDF8,
            btn_toggled_text: 0xBAE6FD,
            snap_badge_bg: 0x1E293B,
            snap_badge_border: 0x38BDF8,
            snap_badge_text: 0x7DD3FC,
            badge_quality_bg: 0x064E3B,
            badge_quality_text: 0x6EE7B7,
            badge_fast_bg: 0x78350F,
            badge_fast_text: 0xFDE68A,
            toast_ok: 0x5EEAD4,
            toast_err: 0xFCA5A5,
            divider: 0x334155,
        }
    } else {
        HudPalette {
            canvas_bg: 0xF0F0F0,
            frame_border: 0xD4D8DF,
            bar_bg: 0xF5F5F5,
            bar_border: 0xDCDCDC,
            text_primary: 0x1E293B,
            text_muted: 0x64748B,
            btn_bg: 0xFAFAFA,
            btn_hover: 0xEAEAEA,
            btn_active: 0xDFDFDF,
            btn_border: 0xCCCCCC,
            btn_disabled_text: 0x94A3B8,
            btn_toggled_bg: 0xE0F2FE,
            btn_toggled_hover: 0xBAE6FD,
            btn_toggled_border: 0x38BDF8,
            btn_toggled_text: 0x0369A1,
            snap_badge_bg: 0xEFF6FF,
            snap_badge_border: 0x60A5FA,
            snap_badge_text: 0x1D4ED8,
            badge_quality_bg: 0xDCFCE7,
            badge_quality_text: 0x166534,
            badge_fast_bg: 0xFEF3C7,
            badge_fast_text: 0x92400E,
            toast_ok: 0x0F766E,
            toast_err: 0xDC2626,
            divider: 0xCCCCCC,
        }
    }
}

pub(super) struct WatchSessionGuard {
    pub(super) stop: Arc<AtomicBool>,
    pub(super) cleanup_path: Option<PathBuf>,
}

impl Drop for WatchSessionGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(ref path) = self.cleanup_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(super) fn file_signature(path: &Path) -> Option<(Option<SystemTime>, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok(), meta.len()))
}

pub(super) fn spawn_spec_watcher(
    path: PathBuf,
    initial_spec: FigureSpec,
    stop: Arc<AtomicBool>,
    tx: async_channel::Sender<FigureSpec>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("plotato-spec-watcher".to_string())
        .spawn(move || {
            let mut last_sig: Option<(Option<SystemTime>, u64)> = None;
            let mut last_json: Option<String> = None;
            let mut needs_retry = false;

            if let Some(sig) = file_signature(&path)
                && let Ok(json) = std::fs::read_to_string(&path)
                && let Ok(parsed) = FigureSpec::from_json(&json)
            {
                last_sig = Some(sig);
                last_json = Some(json);
                if parsed != initial_spec && tx.send_blocking(parsed).is_err() {
                    return;
                }
            }

            while !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(40));
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let Some(sig) = file_signature(&path) else {
                    continue;
                };
                if !needs_retry && last_sig.as_ref() == Some(&sig) {
                    continue;
                }
                let Ok(json) = std::fs::read_to_string(&path) else {
                    needs_retry = true;
                    continue;
                };
                if last_json.as_deref() == Some(json.as_str()) {
                    last_sig = Some(sig);
                    needs_retry = false;
                    continue;
                }
                let Ok(parsed) = FigureSpec::from_json(&json) else {
                    needs_retry = true;
                    continue;
                };
                last_sig = Some(sig);
                last_json = Some(json);
                needs_retry = false;
                if tx.send_blocking(parsed).is_err() {
                    break;
                }
            }
        })
        .unwrap_or_else(|e| panic!("failed to spawn plotato spec watcher thread: {e}"))
}
