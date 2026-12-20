//! Pure-Rust, display-independent interactive state engine for the MegaPlot desktop viewer.

use std::path::Path;
use std::time::Instant;

use megaplot_core::{
    AxesProjection, AxesSpec, FigureSpec, RenderOptions, ScaleKind, scale_forward, scale_inverse,
};
use megaplot_layout::{AxesLayout, LayoutResult, solve_layout};
use megaplot_render_wgpu::RgbaImage;

use crate::WindowError;

/// Default interactive rendering DPI (200 DPI for crisp HiDPI publication text & lines).
pub const DEFAULT_VIEWER_DPI: f64 = 200.0;

/// Pure-Rust interactive viewer state engine.
///
/// Manages the original and modified [`FigureSpec`], cached [`LayoutResult`],
/// fast/quality GPU rendering mode, cursor readout, 2D pan/zoom, 3D/Globe camera
/// orbit/zoom, and multi-format export without requiring a windowing display.
#[derive(Debug, Clone)]
pub struct ViewerState {
    pub original_spec: FigureSpec,
    pub current_spec: FigureSpec,
    pub layout: LayoutResult,
    pub fast_mode: bool,
    pub dpi: f64,
    pub last_render_ms: f64,
    pub status_message: String,
    pub cursor_readout: Option<String>,
}

impl ViewerState {
    /// Construct a new viewer state from a [`FigureSpec`], solving its initial layout.
    pub fn new(spec: FigureSpec) -> Result<Self, WindowError> {
        let layout = solve_layout(&spec)?;
        Ok(Self {
            original_spec: spec.clone(),
            current_spec: spec,
            layout,
            fast_mode: false,
            dpi: DEFAULT_VIEWER_DPI,
            last_render_ms: 0.0,
            status_message: "Ready".to_string(),
            cursor_readout: None,
        })
    }

    /// Return the active [`RenderOptions`] for interactive frames.
    pub fn render_options(&self) -> RenderOptions {
        let dpi = if self.dpi.is_finite() && self.dpi > 0.0 {
            self.dpi
        } else {
            DEFAULT_VIEWER_DPI
        };
        if self.fast_mode {
            RenderOptions::fast(dpi)
        } else {
            RenderOptions::quality(dpi)
        }
    }

    /// Human-readable active GPU backend label.
    pub fn backend_label(&self) -> &'static str {
        if self.fast_mode {
            "wgpu-fast"
        } else {
            "wgpu-quality"
        }
    }

    /// Render the current figure spec via `wgpu`, updating `layout` and `last_render_ms`.
    pub fn render_frame(&mut self) -> Result<RgbaImage, WindowError> {
        let t0 = Instant::now();
        let layout = solve_layout(&self.current_spec)?;
        let opts = self.render_options();
        let img = megaplot_render_wgpu::render_rgba_with_layout_and_options(
            &self.current_spec,
            &layout,
            &opts,
        )?;
        self.layout = layout;
        self.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(img)
    }

    /// Ultra-fast interactive frame (96 DPI, 1x SDF AA) for smooth 60 FPS panning/orbiting.
    pub fn render_frame_interactive(&mut self) -> Result<RgbaImage, WindowError> {
        let t0 = Instant::now();
        let layout = solve_layout(&self.current_spec)?;
        let opts = RenderOptions::fast(96.0);
        let img = megaplot_render_wgpu::render_rgba_with_layout_and_options(
            &self.current_spec,
            &layout,
            &opts,
        )?;
        self.layout = layout;
        self.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(img)
    }

    /// Apply a drag delta to a locked `axes_id` without running `solve_layout` (O(1) per mouse event).
    pub fn drag_locked(
        &mut self,
        axes_id: usize,
        pb: megaplot_layout::Rect,
        dx_pt: f64,
        dy_pt: f64,
    ) -> bool {
        if !dx_pt.is_finite() || !dy_pt.is_finite() || (dx_pt.abs() < 1e-9 && dy_pt.abs() < 1e-9) {
            return false;
        }
        let fallback_bounds = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.x_bounds, a.y_bounds));
        let Some((fallback_x, fallback_y)) = fallback_bounds else {
            return false;
        };
        let Some(ax) = self.current_spec.axes_mut(axes_id) else {
            return false;
        };
        match &mut ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                let mut azim = cam.azim_deg - dx_pt * 0.6;
                while azim > 180.0 {
                    azim -= 360.0;
                }
                while azim <= -180.0 {
                    azim += 360.0;
                }
                cam.azim_deg = azim;
                cam.elev_deg = (cam.elev_deg + dy_pt * 0.6).clamp(-89.0, 89.0);
                true
            }
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                if pb.width <= 0.0 || pb.height <= 0.0 {
                    return false;
                }
                let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                let mut dtx = -dx_pt / pb.width;
                let mut dty = dy_pt / pb.height;
                if ax.config.invert_x {
                    dtx = -dtx;
                }
                if ax.config.invert_y {
                    dty = -dty;
                }
                let new_x = pan_bounds_scaled(x_bounds, dtx, &ax.config.xscale);
                let new_y = pan_bounds_scaled(y_bounds, dty, &ax.config.yscale);
                if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                    ax.config.xlim = Some(xlim);
                    ax.config.ylim = Some(ylim);
                    true
                } else {
                    false
                }
            }
            AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => {
                false
            }
        }
    }

    /// Return the `axes_id` whose `plot_box` contains canvas point `(x_pt, y_pt)`.
    pub fn hit_test_axes(&self, x_pt: f64, y_pt: f64) -> Option<usize> {
        if !x_pt.is_finite() || !y_pt.is_finite() {
            return None;
        }
        self.layout.axes.iter().find_map(|al| {
            let pb = al.plot_box;
            if pb.width > 0.0
                && pb.height > 0.0
                && x_pt >= pb.x
                && x_pt <= pb.right()
                && y_pt >= pb.y
                && y_pt <= pb.bottom()
            {
                Some(al.axes_id)
            } else {
                None
            }
        })
    }

    /// Update `cursor_readout` for canvas point `(x_pt, y_pt)`.
    pub fn update_cursor(&mut self, x_pt: f64, y_pt: f64) {
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            self.cursor_readout = None;
            return;
        };
        let Some(al) = self.layout.axes.iter().find(|a| a.axes_id == axes_id) else {
            self.cursor_readout = None;
            return;
        };
        let Some(ax) = self.current_spec.axes_ref(axes_id) else {
            self.cursor_readout = None;
            return;
        };

        self.cursor_readout = match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                Some(format!(
                    "elev={:.1}°, azim={:.1}°, dist={:.2}",
                    cam.elev_deg, cam.azim_deg, cam.distance
                ))
            }
            AxesProjection::Cartesian2D => canvas_to_data_2d(al, ax, x_pt, y_pt)
                .map(|(x, y)| format!("x={}, y={}", format_coord(x), format_coord(y))),
            AxesProjection::Wcs(wcs) => canvas_to_data_2d(al, ax, x_pt, y_pt).map(|(px, py)| {
                if let Some((ra, dec)) = wcs.pixel_to_world(px, py) {
                    if wcs.is_equatorial() {
                        format!(
                            "RA={}, Dec={}  (px={:.1}, {:.1})",
                            megaplot_core::format_ra_sexagesimal(ra, 1.0 / 240.0),
                            megaplot_core::format_dec_sexagesimal(dec, 1.0 / 3600.0),
                            px,
                            py
                        )
                    } else {
                        format!("lon={ra:.3}°, lat={dec:+.3}°  (px={px:.1}, {py:.1})")
                    }
                } else {
                    format!("px={px:.1}, py={py:.1}")
                }
            }),
            AxesProjection::Polar => {
                let pb = al.plot_box;
                let dx = x_pt - pb.center_x();
                let dy = pb.center_y() - y_pt;
                let radius = (0.5 * pb.width.min(pb.height) * 0.80).max(1.0);
                let r_frac = (dx.hypot(dy) / radius).clamp(0.0, 2.0);
                let (r_min, r_max) = al.y_bounds;
                let r = r_min + r_frac * (r_max - r_min);
                let theta0_rad = ax.config.polar.theta0_deg.to_radians();
                let theta_dir = if ax.config.polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
                let theta_deg = ((dy.atan2(dx) - theta0_rad) * theta_dir)
                    .to_degrees()
                    .rem_euclid(360.0);
                Some(format!("r={}, θ={:.1}°", format_coord(r), theta_deg))
            }
            AxesProjection::Geo { .. } => {
                let pb = al.plot_box;
                let tx = ((x_pt - pb.x) / pb.width.max(1e-9)).clamp(0.0, 1.0);
                let ty = (1.0 - (y_pt - pb.y) / pb.height.max(1e-9)).clamp(0.0, 1.0);
                let lon = -180.0 + tx * 360.0;
                let lat = -90.0 + ty * 180.0;
                Some(format!("lon={:.1}°, lat={:.1}°", lon, lat))
            }
            AxesProjection::Taylor {
                quadrant, std_max, ..
            } => {
                let (cx, cy, outer_r) =
                    megaplot_render_wgpu::taylor_circle_geometry(al.plot_box, *quadrant);
                let smax = std_max
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or_else(|| al.y_bounds.1.abs().max(1e-12));
                if outer_r > 0.0 {
                    let dx = x_pt - cx;
                    let dy = cy - y_pt;
                    let dist = dx.hypot(dy);
                    let r_data = (dist / outer_r) * smax;
                    let corr = if dist > 1e-12 {
                        let c = (dx / dist).clamp(-1.0, 1.0);
                        if *quadrant == 1 { c.max(0.0) } else { c }
                    } else {
                        1.0
                    };
                    Some(format!("r (std)={}, corr={:.3}", format_coord(r_data), corr))
                } else {
                    None
                }
            }
        };
    }

    /// Zoom the subplot under `(x_pt, y_pt)` by `factor` without running `solve_layout`
    /// (O(1) per scroll event; caller triggers `render_frame_interactive`).
    pub fn zoom_at_fast(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 || (factor - 1.0).abs() < 1e-9 {
            return false;
        }
        let factor = factor.clamp(0.1, 10.0);
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            return false;
        };
        let Some((pb, fallback_x, fallback_y)) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.plot_box, a.x_bounds, a.y_bounds))
        else {
            return false;
        };
        let Some(ax) = self.current_spec.axes_mut(axes_id) else {
            return false;
        };
        match &mut ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                let prev = cam.distance;
                cam.distance = (cam.distance * factor).clamp(0.8, 25.0);
                (cam.distance - prev).abs() > 1e-9
            }
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                if pb.width <= 0.0 || pb.height <= 0.0 {
                    return false;
                }
                let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                let mut tx = ((x_pt - pb.x) / pb.width).clamp(0.0, 1.0);
                let mut ty = (1.0 - (y_pt - pb.y) / pb.height).clamp(0.0, 1.0);
                if ax.config.invert_x {
                    tx = 1.0 - tx;
                }
                if ax.config.invert_y {
                    ty = 1.0 - ty;
                }
                let new_x = zoom_bounds_scaled(x_bounds, tx, factor, &ax.config.xscale);
                let new_y = zoom_bounds_scaled(y_bounds, ty, factor, &ax.config.yscale);
                if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                    ax.config.xlim = Some(xlim);
                    ax.config.ylim = Some(ylim);
                    true
                } else {
                    false
                }
            }
            AxesProjection::Polar => {
                let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                let r_max = (y_bounds.1 * factor).clamp(1e-6, 1e12);
                ax.config.ylim = Some((y_bounds.0.min(0.0), r_max));
                true
            }
            AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => false,
        }
    }

    /// Zoom the subplot under `(x_pt, y_pt)` by `factor` (`< 1.0` zooms in, `> 1.0` zooms out).
    ///
    /// On 2D axes, zooms `xlim`/`ylim` smoothly around the cursor position in scale space.
    /// On 3D / Globe3D axes, adjusts `Camera3D::distance`.
    pub fn zoom_at(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 || (factor - 1.0).abs() < 1e-9 {
            return false;
        }
        let factor = factor.clamp(0.1, 10.0);
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            return false;
        };
        let Some((pb, x_bounds, y_bounds)) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.plot_box, a.x_bounds, a.y_bounds))
        else {
            return false;
        };

        let changed = {
            let Some(ax) = self.current_spec.axes_mut(axes_id) else {
                return false;
            };
            match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    let prev = cam.distance;
                    cam.distance = (cam.distance * factor).clamp(0.8, 25.0);
                    (cam.distance - prev).abs() > 1e-9
                }
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    if pb.width <= 0.0 || pb.height <= 0.0 {
                        return false;
                    }
                    let mut tx = ((x_pt - pb.x) / pb.width).clamp(0.0, 1.0);
                    let mut ty = (1.0 - (y_pt - pb.y) / pb.height).clamp(0.0, 1.0);
                    if ax.config.invert_x {
                        tx = 1.0 - tx;
                    }
                    if ax.config.invert_y {
                        ty = 1.0 - ty;
                    }

                    let new_x = zoom_bounds_scaled(x_bounds, tx, factor, &ax.config.xscale);
                    let new_y = zoom_bounds_scaled(y_bounds, ty, factor, &ax.config.yscale);
                    if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                        ax.config.xlim = Some(xlim);
                        ax.config.ylim = Some(ylim);
                        true
                    } else {
                        false
                    }
                }
                AxesProjection::Polar => {
                    let r_max = (y_bounds.1 * factor).clamp(1e-6, 1e12);
                    ax.config.ylim = Some((y_bounds.0.min(0.0), r_max));
                    true
                }
                AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => false,
            }
        };

        if changed {
            if let Ok(layout) = solve_layout(&self.current_spec) {
                self.layout = layout;
            }
            self.update_cursor(x_pt, y_pt);
        }
        changed
    }

    /// Drag interaction starting at `(start_x_pt, start_y_pt)` with delta `(dx_pt, dy_pt)`.
    ///
    /// On 2D axes, pans `xlim`/`ylim`.
    /// On 3D and Globe3D axes, orbits `Camera3D` (`azim_deg`, `elev_deg`).
    pub fn drag(&mut self, start_x_pt: f64, start_y_pt: f64, dx_pt: f64, dy_pt: f64) -> bool {
        if !dx_pt.is_finite() || !dy_pt.is_finite() || (dx_pt.abs() < 1e-9 && dy_pt.abs() < 1e-9) {
            return false;
        }
        let Some(axes_id) = self.hit_test_axes(start_x_pt, start_y_pt) else {
            return false;
        };
        let Some((pb, x_bounds, y_bounds)) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.plot_box, a.x_bounds, a.y_bounds))
        else {
            return false;
        };

        let changed = {
            let Some(ax) = self.current_spec.axes_mut(axes_id) else {
                return false;
            };
            match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    let mut azim = cam.azim_deg - dx_pt * 0.6;
                    while azim > 180.0 {
                        azim -= 360.0;
                    }
                    while azim <= -180.0 {
                        azim += 360.0;
                    }
                    cam.azim_deg = azim;
                    cam.elev_deg = (cam.elev_deg + dy_pt * 0.6).clamp(-89.0, 89.0);
                    true
                }
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    if pb.width <= 0.0 || pb.height <= 0.0 {
                        return false;
                    }
                    let mut dtx = -dx_pt / pb.width;
                    let mut dty = dy_pt / pb.height;
                    if ax.config.invert_x {
                        dtx = -dtx;
                    }
                    if ax.config.invert_y {
                        dty = -dty;
                    }

                    let new_x = pan_bounds_scaled(x_bounds, dtx, &ax.config.xscale);
                    let new_y = pan_bounds_scaled(y_bounds, dty, &ax.config.yscale);
                    if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                        ax.config.xlim = Some(xlim);
                        ax.config.ylim = Some(ylim);
                        true
                    } else {
                        false
                    }
                }
                AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => {
                    false
                }
            }
        };

        if changed {
            if let Ok(layout) = solve_layout(&self.current_spec) {
                self.layout = layout;
            }
            self.update_cursor(start_x_pt + dx_pt, start_y_pt + dy_pt);
        }
        changed
    }

    /// Restore `current_spec` back to `original_spec`.
    pub fn reset_view(&mut self) {
        self.current_spec = self.original_spec.clone();
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
        self.status_message = "View reset".to_string();
    }

    /// Toggle between `wgpu-fast` (1x analytical SDF AA) and `wgpu-quality` (4x MSAA).
    pub fn toggle_quality(&mut self) {
        self.fast_mode = !self.fast_mode;
        self.status_message = format!("Mode: {}", self.backend_label());
    }

    /// Export the current figure to `.svg`, `.pdf`, `.typ`, `.html`, `.png`, or `.json`.
    pub fn export_to_path(&self, path: &Path) -> Result<String, WindowError> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        let bytes_written = match ext.as_str() {
            "svg" => {
                let svg = megaplot_export_svg::render_svg(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("svg export failed: {e}")))?;
                std::fs::write(path, svg.as_bytes())?;
                svg.len()
            }
            "pdf" => {
                let pdf = megaplot_export_pdf::render_pdf(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("pdf export failed: {e}")))?;
                std::fs::write(path, &pdf)?;
                pdf.len()
            }
            "typ" => {
                let typ = megaplot_export_typst::render_typst(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("typst export failed: {e}")))?;
                std::fs::write(path, typ.as_bytes())?;
                typ.len()
            }
            "html" => {
                let html = megaplot_wasm::render_interactive_html(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("html export failed: {e}")))?;
                std::fs::write(path, html.as_bytes())?;
                html.len()
            }
            "png" => {
                let png = megaplot_render_wgpu::render_png_with_options(
                    &self.current_spec,
                    &RenderOptions::quality(self.dpi),
                )?;
                std::fs::write(path, &png)?;
                png.len()
            }
            "json" => {
                let json = serde_json::to_string_pretty(&self.current_spec)
                    .map_err(|e| WindowError::Window(format!("json export failed: {e}")))?;
                std::fs::write(path, json.as_bytes())?;
                json.len()
            }
            other => {
                return Err(WindowError::Window(format!(
                    "unsupported export format '.{other}' (expected svg, pdf, typ, html, png, json)"
                )));
            }
        };

        Ok(format!(
            "Saved {} ({:.1} KB)",
            path.display(),
            bytes_written as f64 / 1024.0
        ))
    }
}

fn canvas_to_data_2d(al: &AxesLayout, ax: &AxesSpec, x_pt: f64, y_pt: f64) -> Option<(f64, f64)> {
    let pb = al.plot_box;
    if pb.width <= 0.0 || pb.height <= 0.0 {
        return None;
    }
    let mut tx = (x_pt - pb.x) / pb.width;
    let mut ty = 1.0 - (y_pt - pb.y) / pb.height;
    if ax.config.invert_x {
        tx = 1.0 - tx;
    }
    if ax.config.invert_y {
        ty = 1.0 - ty;
    }
    let x = unnormalize_scaled(tx, al.x_bounds.0, al.x_bounds.1, &ax.config.xscale)?;
    let y = unnormalize_scaled(ty, al.y_bounds.0, al.y_bounds.1, &ax.config.yscale)?;
    Some((x, y))
}

fn unnormalize_scaled(t: f64, min: f64, max: f64, scale: &ScaleKind) -> Option<f64> {
    let fmin = scale_forward(min, scale);
    let fmax = scale_forward(max, scale);
    if !fmin.is_finite() || !fmax.is_finite() {
        return None;
    }
    let fv = fmin + t * (fmax - fmin);
    let v = scale_inverse(fv, scale);
    v.is_finite().then_some(v)
}

fn transformed_domain_bounds(scale: &ScaleKind) -> Option<(Option<f64>, Option<f64>)> {
    match scale {
        ScaleKind::Logit => Some((
            Some(scale_forward(1e-6, scale)),
            Some(scale_forward(1.0 - 1e-6, scale)),
        )),
        ScaleKind::SineLat => Some((
            Some(scale_forward(-90.0, scale)),
            Some(scale_forward(90.0, scale)),
        )),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            Some((
                Some(scale_forward(-bound, scale)),
                Some(scale_forward(bound, scale)),
            ))
        }
        ScaleKind::Inverse => Some((None, Some(-1e-12))),
        ScaleKind::Exp { inverse: false, .. } => Some((Some(1e-12), None)),
        ScaleKind::Linear
        | ScaleKind::Log { .. }
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: true, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. } => None,
    }
}

fn finalize_scaled_bounds(v0: f64, v1: f64, scale: &ScaleKind) -> Option<(f64, f64)> {
    if !v0.is_finite() || !v1.is_finite() {
        return None;
    }
    let (v0, v1) = match scale {
        ScaleKind::Logit => (v0.clamp(1e-6, 1.0 - 1e-6), v1.clamp(1e-6, 1.0 - 1e-6)),
        ScaleKind::SineLat => (v0.clamp(-90.0, 90.0), v1.clamp(-90.0, 90.0)),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (v0.clamp(-bound, bound), v1.clamp(-bound, bound))
        }
        ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. } => {
            if v0 <= 0.0 || v1 <= 0.0 {
                return None;
            }
            (v0, v1)
        }
        ScaleKind::Linear
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: false, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. } => (v0, v1),
    };
    if !v0.is_finite() || !v1.is_finite() || v1 <= v0 {
        None
    } else {
        Some((v0, v1))
    }
}

fn zoom_bounds_scaled(
    bounds: (f64, f64),
    anchor_t: f64,
    factor: f64,
    scale: &ScaleKind,
) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let fc = f0 + anchor_t * (f1 - f0);
    let mut nf0 = fc - (fc - f0) * factor;
    let mut nf1 = fc + (f1 - fc) * factor;
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        if let Some(lo) = fmin {
            nf0 = nf0.max(lo);
        }
        if let Some(hi) = fmax {
            let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                (f1 * 0.05).min(hi)
            } else {
                hi
            };
            nf1 = nf1.min(eff_hi);
        }
    }
    let v0 = scale_inverse(nf0, scale);
    let v1 = scale_inverse(nf1, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

fn pan_bounds_scaled(bounds: (f64, f64), delta_t: f64, scale: &ScaleKind) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let mut shift = delta_t * (f1 - f0);
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        let lo_shift = fmin
            .map(|lo| (lo - f0).min(0.0))
            .unwrap_or(f64::NEG_INFINITY);
        let hi_shift = fmax
            .map(|hi| {
                let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                    (f1 * 0.05).min(hi)
                } else {
                    hi
                };
                (eff_hi - f1).max(0.0)
            })
            .unwrap_or(f64::INFINITY);
        shift = shift.clamp(lo_shift, hi_shift);
    }
    let v0 = scale_inverse(f0 + shift, scale);
    let v1 = scale_inverse(f1 + shift, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

fn format_coord(v: f64) -> String {
    let abs = v.abs();
    if abs != 0.0 && !(1e-3..1e5).contains(&abs) {
        format!("{v:.3e}")
    } else if abs >= 100.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}
