//! Unified 3D coordinate frame (`Frame3D`) shared by GPU and CPU renderers.

use crate::camera::Camera3D;
use crate::display_list::DisplayRect;
use crate::scale::{ScaleKind, scale_normalize};
use crate::spec::AxesSpec;
use glam::{Mat4, Vec3, Vec4};

/// Map a single data coordinate `v` along an axis with `limits = (lo, hi)` (or `(hi, lo)`
/// when reversed) and `scale` into the unit-cube interval `[-0.5, 0.5]`.
///
/// Reversed axes (`limits.0 > limits.1`) compute `1.0 - scale_normalize(v, hi, lo, scale)`
/// so inverted-axis coordinates are bit-exact with `1.0 - t` normalization by construction.
#[inline]
fn normalize_axis_coord(v: f64, limits: (f64, f64), scale: &ScaleKind) -> Option<f32> {
    let t = if limits.0 > limits.1 {
        let raw = scale_normalize(v, limits.1, limits.0, scale);
        if !raw.is_finite() {
            return None;
        }
        1.0 - raw
    } else {
        let raw = scale_normalize(v, limits.0, limits.1, scale);
        if !raw.is_finite() {
            return None;
        }
        raw
    };
    Some((t - 0.5) as f32)
}

/// Unified 3D axes transform mapping data coordinates into the normalized unit cube `[-0.5, 0.5]^3`
/// and projecting into axes-fraction `[0, 1]^2` or point-space coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame3D {
    /// 3D camera parameters (elevation, azimuth, distance, field of view, projection mode).
    pub camera: Camera3D,
    /// Plot area rectangle in typographic points (`x`, `y`, `width`, `height`, y-down).
    pub plot_rect_pt: DisplayRect,
    /// Per-axis data limits `[(xmin, xmax), (ymin, ymax), (zmin, zmax)]`.
    ///
    /// Reversed axes are represented by `(hi, lo)` with `hi > lo`.
    pub limits: [(f64, f64); 3],
    /// Per-axis scale transformations `[xscale, yscale, zscale]`.
    pub scales: [ScaleKind; 3],
}

impl Frame3D {
    /// Construct a [`Frame3D`] from axes bounds and inversion flags.
    #[allow(clippy::too_many_arguments)]
    pub fn from_axes_bounds(
        camera: Camera3D,
        plot_rect_pt: DisplayRect,
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        z_bounds: (f64, f64),
        scales: [ScaleKind; 3],
        invert_x: bool,
        invert_y: bool,
    ) -> Self {
        let xlim = if invert_x {
            (x_bounds.1, x_bounds.0)
        } else {
            x_bounds
        };
        let ylim = if invert_y {
            (y_bounds.1, y_bounds.0)
        } else {
            y_bounds
        };
        Self {
            camera,
            plot_rect_pt,
            limits: [xlim, ylim, z_bounds],
            scales,
        }
    }

    /// Construct a [`Frame3D`] from an [`AxesSpec`]'s axis scales and inversion flags
    /// together with solved bounds and viewport rectangle.
    ///
    /// Callers pass `z_bounds` explicitly so each backend preserves its own fallback
    /// when layout `z_bounds` is absent.
    pub fn from_axes_spec(
        camera: Camera3D,
        plot_rect_pt: DisplayRect,
        ax: &AxesSpec,
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        z_bounds: (f64, f64),
    ) -> Self {
        Self::from_axes_bounds(
            camera,
            plot_rect_pt,
            x_bounds,
            y_bounds,
            z_bounds,
            [
                ax.config.xscale.clone(),
                ax.config.yscale.clone(),
                ax.config.zscale.clone(),
            ],
            ax.config.invert_x,
            ax.config.invert_y,
        )
    }

    /// Return `true` when all three axes use [`ScaleKind::Linear`].
    #[inline]
    pub fn is_linear(&self) -> bool {
        self.scales.iter().all(|s| matches!(s, ScaleKind::Linear))
    }

    /// Map a data-space X coordinate into the unit-cube interval `[-0.5, 0.5]`.
    #[inline]
    pub fn norm_x(&self, x: f64) -> Option<f32> {
        normalize_axis_coord(x, self.limits[0], &self.scales[0])
    }

    /// Map a data-space Y coordinate into the unit-cube interval `[-0.5, 0.5]`.
    #[inline]
    pub fn norm_y(&self, y: f64) -> Option<f32> {
        normalize_axis_coord(y, self.limits[1], &self.scales[1])
    }

    /// Map a data-space Z coordinate into the unit-cube interval `[-0.5, 0.5]`.
    #[inline]
    pub fn norm_z(&self, z: f64) -> Option<f32> {
        normalize_axis_coord(z, self.limits[2], &self.scales[2])
    }

    /// Map a data-space point `[x, y, z]` into the normalized unit cube `[-0.5, 0.5]^3`.
    ///
    /// Returns `None` if any coordinate is non-finite or outside its scale domain (for example
    /// non-positive inputs on a log axis).
    #[inline]
    pub fn to_unit(&self, p: [f64; 3]) -> Option<Vec3> {
        Some(Vec3::new(
            self.norm_x(p[0])?,
            self.norm_y(p[1])?,
            self.norm_z(p[2])?,
        ))
    }

    /// Transform a data-space surface normal into unit-cube space via the inverse-transpose
    /// of the linear axis scale matrix `diag(dx, dy, dz)`.
    ///
    /// Callers with nonlinear axis scales should recompute normals from transformed unit-cube
    /// positions instead.
    #[inline]
    pub fn normal_to_unit(&self, n: Vec3) -> Vec3 {
        let dx = (self.limits[0].1 - self.limits[0].0) as f32;
        let dy = (self.limits[1].1 - self.limits[1].0) as f32;
        let dz = (self.limits[2].1 - self.limits[2].0) as f32;
        let scaled = Vec3::new(n.x * dx, n.y * dy, n.z * dz);
        let len = scaled.length();
        if len.is_finite() && len > 1e-12 {
            scaled / len
        } else {
            n.normalize_or_zero()
        }
    }

    /// Combined view-projection matrix mapping unit-cube coordinates to WebGPU clip space (`z in [0, 1]`).
    #[inline]
    pub fn view_proj(&self) -> Mat4 {
        let aspect = (self.plot_rect_pt.width / self.plot_rect_pt.height.max(1.0)) as f32;
        self.camera.view_proj(aspect)
    }

    /// Project a unit-cube point into `[fx, fy, ndc_z]` where `fx` and `fy` are axes-fraction
    /// coordinates (`x=0` left, `x=1` right, `y=0` bottom, `y=1` top) matching
    /// [`crate::CoordSpace::AxesFraction`], and `ndc_z` is WebGPU depth in `[0, 1]`.
    #[inline]
    pub fn to_axes_fraction(&self, unit: Vec3) -> [f64; 3] {
        self.to_axes_fraction_with_vp(self.view_proj(), unit)
    }

    /// Project a unit-cube point into `[fx, fy, ndc_z]` using a precomputed `vp = self.view_proj()`.
    #[inline]
    pub fn to_axes_fraction_with_vp(&self, vp: Mat4, unit: Vec3) -> [f64; 3] {
        let clip: Vec4 = vp * unit.extend(1.0);
        let w = if clip.w.abs() < 1e-6 { 1e-6 } else { clip.w };
        let ndc_x = (clip.x / w) as f64;
        let ndc_y = (clip.y / w) as f64;
        let ndc_z = (clip.z / w) as f64;
        [ndc_x * 0.5 + 0.5, ndc_y * 0.5 + 0.5, ndc_z]
    }

    /// Project a unit-cube point into typographic point coordinates `[px, py, ndc_z]` (y-down),
    /// matching [`Camera3D::project_normalized`] bit-for-bit.
    #[inline]
    pub fn project_pt(&self, unit: Vec3) -> [f64; 3] {
        self.project_pt_with_vp(self.view_proj(), unit)
    }

    /// Project a unit-cube point into typographic point coordinates `[px, py, ndc_z]` using a
    /// precomputed `vp = self.view_proj()` matrix (bit-identical to [`Self::project_pt`]).
    #[inline]
    pub fn project_pt_with_vp(&self, vp: Mat4, unit: Vec3) -> [f64; 3] {
        let clip: Vec4 = vp * unit.extend(1.0);
        let w = if clip.w.abs() < 1e-6 { 1e-6 } else { clip.w };
        let ndc_x = (clip.x / w) as f64;
        let ndc_y = (clip.y / w) as f64;
        let ndc_z = (clip.z / w) as f64;
        let sx = self.plot_rect_pt.x + (ndc_x * 0.5 + 0.5) * self.plot_rect_pt.width;
        let sy = self.plot_rect_pt.y + (0.5 - ndc_y * 0.5) * self.plot_rect_pt.height;
        [sx, sy, ndc_z]
    }

    /// Homogeneous camera eye vector matching the GPU `Scene3DUniform::eye_h` convention:
    /// `w = 1` with eye position for perspective cameras, or `w = 0` with unit eye direction
    /// (pointing from origin toward the camera) for orthographic cameras.
    #[inline]
    pub fn eye_h(&self) -> Vec4 {
        let eye = self.camera.eye_position();
        if self.camera.orthographic {
            eye.normalize_or_zero().extend(0.0)
        } else {
            eye.extend(1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legacy_norm(v: f64, bounds: (f64, f64), scale: &ScaleKind, invert: bool) -> Option<f32> {
        let mut t = scale_normalize(v, bounds.0, bounds.1, scale);
        if !t.is_finite() {
            return None;
        }
        if invert {
            t = 1.0 - t;
        }
        Some((t - 0.5) as f32)
    }

    #[test]
    fn frame3d_large_grid_f32_bit_exact_identity() {
        let pb = DisplayRect::new(36.25, 24.5, 420.0, 315.0);
        let cam_persp = Camera3D {
            elev_deg: 28.0,
            azim_deg: -55.0,
            distance: 2.6,
            fov_deg: 38.0,
            orthographic: false,
        };
        let cam_ortho = Camera3D {
            elev_deg: 35.0,
            azim_deg: 125.0,
            distance: 3.0,
            fov_deg: 40.0,
            orthographic: true,
        };

        struct GridConfig {
            cam: Camera3D,
            xb: (f64, f64),
            yb: (f64, f64),
            zb: (f64, f64),
            scales: [ScaleKind; 3],
            inv_x: bool,
            inv_y: bool,
            inv_z: bool,
        }

        // 8 axis/scale/inversion configurations x 250,000 samples = 2,000,000 coordinate checks
        // covering linear, log10, log2, normal, reversed-x, reversed-y, and reversed-z.
        let configs = [
            GridConfig {
                cam: cam_persp.clone(),
                xb: (-12.5, 37.5),
                yb: (0.0, 100.0),
                zb: (-1.0, 1.0),
                scales: [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
                inv_x: false,
                inv_y: false,
                inv_z: false,
            },
            GridConfig {
                cam: cam_persp.clone(),
                xb: (-12.5, 37.5),
                yb: (0.0, 100.0),
                zb: (-1.0, 1.0),
                scales: [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
                inv_x: true,
                inv_y: false,
                inv_z: false,
            },
            GridConfig {
                cam: cam_persp.clone(),
                xb: (-12.5, 37.5),
                yb: (0.0, 100.0),
                zb: (-1.0, 1.0),
                scales: [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
                inv_x: false,
                inv_y: true,
                inv_z: false,
            },
            GridConfig {
                cam: cam_ortho.clone(),
                xb: (-12.5, 37.5),
                yb: (0.0, 100.0),
                zb: (-5.0, 15.0),
                scales: [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
                inv_x: false,
                inv_y: false,
                inv_z: true,
            },
            GridConfig {
                cam: cam_persp.clone(),
                xb: (0.1, 10_000.0),
                yb: (1.0, 1000.0),
                zb: (2.0, 1024.0),
                scales: [
                    ScaleKind::Log { base: 10.0 },
                    ScaleKind::Log { base: 10.0 },
                    ScaleKind::Log { base: 2.0 },
                ],
                inv_x: false,
                inv_y: false,
                inv_z: false,
            },
            GridConfig {
                cam: cam_persp,
                xb: (0.1, 10_000.0),
                yb: (1.0, 1000.0),
                zb: (2.0, 1024.0),
                scales: [
                    ScaleKind::Log { base: 10.0 },
                    ScaleKind::Log { base: 10.0 },
                    ScaleKind::Log { base: 2.0 },
                ],
                inv_x: true,
                inv_y: true,
                inv_z: false,
            },
            GridConfig {
                cam: cam_ortho.clone(),
                xb: (0.1, 10_000.0),
                yb: (-50.0, 50.0),
                zb: (1.0, 1000.0),
                scales: [
                    ScaleKind::Log { base: 10.0 },
                    ScaleKind::Linear,
                    ScaleKind::Log { base: 10.0 },
                ],
                inv_x: true,
                inv_y: false,
                inv_z: true,
            },
            GridConfig {
                cam: cam_ortho,
                xb: (-100.0, 100.0),
                yb: (0.01, 100.0),
                zb: (1.0, 256.0),
                scales: [
                    ScaleKind::Linear,
                    ScaleKind::Log { base: 10.0 },
                    ScaleKind::Log { base: 2.0 },
                ],
                inv_x: true,
                inv_y: true,
                inv_z: true,
            },
        ];

        const SAMPLES_PER_CONFIG: usize = 250_000;
        let mut total_checked = 0usize;
        for (cfg_idx, cfg) in configs.iter().enumerate() {
            let z_lim = if cfg.inv_z {
                (cfg.zb.1, cfg.zb.0)
            } else {
                cfg.zb
            };
            let frame = Frame3D::from_axes_bounds(
                cfg.cam.clone(),
                pb,
                cfg.xb,
                cfg.yb,
                z_lim,
                cfg.scales.clone(),
                cfg.inv_x,
                cfg.inv_y,
            );
            let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((cfg_idx as u64 + 1) * 0xBF58_476D);
            let mut next_u01 = || -> f64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 11) as f64) / ((1u64 << 53) as f64)
            };
            for i in 0..SAMPLES_PER_CONFIG {
                let ux = next_u01();
                let uy = next_u01();
                let uz = next_u01();
                // Span across [lo, hi] while keeping positive values on log axes.
                let x = cfg.xb.0 + (cfg.xb.1 - cfg.xb.0) * ux;
                let y = cfg.yb.0 + (cfg.yb.1 - cfg.yb.0) * uy;
                let z = cfg.zb.0 + (cfg.zb.1 - cfg.zb.0) * uz;

                let exp_x = legacy_norm(x, cfg.xb, &cfg.scales[0], cfg.inv_x).unwrap();
                let exp_y = legacy_norm(y, cfg.yb, &cfg.scales[1], cfg.inv_y).unwrap();
                let exp_z = legacy_norm(z, cfg.zb, &cfg.scales[2], cfg.inv_z).unwrap();

                let got_x = frame.norm_x(x).unwrap();
                let got_y = frame.norm_y(y).unwrap();
                let got_z = frame.norm_z(z).unwrap();
                assert_eq!(got_x.to_bits(), exp_x.to_bits());
                assert_eq!(got_y.to_bits(), exp_y.to_bits());
                assert_eq!(got_z.to_bits(), exp_z.to_bits());

                let got_unit = frame.to_unit([x, y, z]).unwrap();
                assert_eq!(got_unit.x.to_bits(), exp_x.to_bits());
                assert_eq!(got_unit.y.to_bits(), exp_y.to_bits());
                assert_eq!(got_unit.z.to_bits(), exp_z.to_bits());

                if i % 4 == 0 {
                    let got_pt = frame.project_pt(got_unit);
                    let exp_pt = cfg
                        .cam
                        .project_normalized(got_unit, pb.x, pb.y, pb.width, pb.height);
                    assert_eq!(got_pt[0].to_bits(), exp_pt[0].to_bits());
                    assert_eq!(got_pt[1].to_bits(), exp_pt[1].to_bits());
                    assert_eq!(got_pt[2].to_bits(), exp_pt[2].to_bits());
                }
                total_checked += 1;
            }
        }
        assert_eq!(total_checked, 2_000_000);
    }
}
