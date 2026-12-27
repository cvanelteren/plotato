//! Unified 3D coordinate frame (`Frame3D`) shared by GPU and CPU renderers.

use crate::camera::Camera3D;
use crate::display_list::DisplayRect;
use crate::scale::{ScaleKind, scale_normalize};
use glam::{Mat4, Vec3, Vec4};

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

    /// Return `true` when all three axes use [`ScaleKind::Linear`].
    #[inline]
    pub fn is_linear(&self) -> bool {
        self.scales.iter().all(|s| matches!(s, ScaleKind::Linear))
    }

    /// Map a data-space point `[x, y, z]` into the normalized unit cube `[-0.5, 0.5]^3`.
    ///
    /// Returns `None` if any coordinate is non-finite or outside its scale domain (for example
    /// non-positive inputs on a log axis).
    #[inline]
    pub fn to_unit(&self, p: [f64; 3]) -> Option<Vec3> {
        let nx = scale_normalize(p[0], self.limits[0].0, self.limits[0].1, &self.scales[0]);
        let ny = scale_normalize(p[1], self.limits[1].0, self.limits[1].1, &self.scales[1]);
        let nz = scale_normalize(p[2], self.limits[2].0, self.limits[2].1, &self.scales[2]);
        if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
            return None;
        }
        Some(Vec3::new(
            (nx - 0.5) as f32,
            (ny - 0.5) as f32,
            (nz - 0.5) as f32,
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
        let clip: Vec4 = self.view_proj() * unit.extend(1.0);
        let w = if clip.w.abs() < 1e-6 { 1e-6 } else { clip.w };
        let ndc_x = (clip.x / w) as f64;
        let ndc_y = (clip.y / w) as f64;
        let ndc_z = (clip.z / w) as f64;
        [ndc_x * 0.5 + 0.5, ndc_y * 0.5 + 0.5, ndc_z]
    }

    /// Project a unit-cube point into typographic point coordinates `[px, py, ndc_z]` (y-down),
    /// matching [`Camera3D::project_normalized`].
    #[inline]
    pub fn project_pt(&self, unit: Vec3) -> [f64; 3] {
        let [fx, fy, depth] = self.to_axes_fraction(unit);
        [
            self.plot_rect_pt.x + fx * self.plot_rect_pt.width,
            self.plot_rect_pt.y + (1.0 - fy) * self.plot_rect_pt.height,
            depth,
        ]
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
