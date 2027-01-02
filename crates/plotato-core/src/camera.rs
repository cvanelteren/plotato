use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Camera3D {
    /// Elevation angle in degrees (default `28.0`).
    pub elev_deg: f64,
    /// Azimuth angle in degrees (default `-55.0`).
    pub azim_deg: f64,
    /// Distance from origin in normalized cube units (default `2.85`).
    pub distance: f64,
    /// Vertical field-of-view in degrees (default `38.0`).
    pub fov_deg: f64,
    pub orthographic: bool,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            elev_deg: 28.0,
            azim_deg: -55.0,
            distance: 2.85,
            fov_deg: 38.0,
            orthographic: false,
        }
    }
}

impl Camera3D {
    pub fn eye_position(&self) -> Vec3 {
        let elev = (self.elev_deg as f32).to_radians();
        let azim = (self.azim_deg as f32).to_radians();
        let d = (self.distance as f32).max(0.1);
        Vec3::new(
            d * elev.cos() * azim.cos(),
            d * elev.cos() * azim.sin(),
            d * elev.sin(),
        )
    }

    /// Right-handed look-at view matrix (camera looks from `eye` toward origin, up = +Z).
    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye_position();
        let target = Vec3::ZERO;
        let up = if (self.elev_deg.abs() - 90.0).abs() < 1e-3 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let f = (target - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Mat4::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    /// Right-handed projection matrix mapping view space to WebGPU NDC (`z in [0, 1]`).
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let aspect = aspect.max(0.1);
        let near = 0.05_f32;
        let far = 50.0_f32;
        if self.orthographic {
            let s = 1.05_f32;
            let (rx, ry) = if aspect >= 1.0 {
                (s * aspect, s)
            } else {
                (s, s / aspect)
            };
            let r = rx;
            let l = -rx;
            let t = ry;
            let b = -ry;
            Mat4::from_cols(
                Vec4::new(2.0 / (r - l), 0.0, 0.0, 0.0),
                Vec4::new(0.0, 2.0 / (t - b), 0.0, 0.0),
                Vec4::new(0.0, 0.0, -1.0 / (far - near), 0.0),
                Vec4::new(
                    -(r + l) / (r - l),
                    -(t + b) / (t - b),
                    -near / (far - near),
                    1.0,
                ),
            )
        } else {
            let fov = (self.fov_deg as f32).to_radians().clamp(0.1, 2.8);
            let f = 1.0 / (0.5 * fov).tan();
            let (sx, sy) = if aspect >= 1.0 {
                (f / aspect, f)
            } else {
                (f, f * aspect)
            };
            Mat4::from_cols(
                Vec4::new(sx, 0.0, 0.0, 0.0),
                Vec4::new(0.0, sy, 0.0, 0.0),
                Vec4::new(0.0, 0.0, far / (near - far), -1.0),
                Vec4::new(0.0, 0.0, (far * near) / (near - far), 0.0),
            )
        }
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Project a normalized `[-0.5, 0.5]^3` point into `(screen_x, screen_y, ndc_depth)`.
    pub fn project_normalized(
        &self,
        p: Vec3,
        viewport_x: f64,
        viewport_y: f64,
        viewport_w: f64,
        viewport_h: f64,
    ) -> [f64; 3] {
        let aspect = (viewport_w / viewport_h.max(1.0)) as f32;
        let clip: Vec4 = self.view_proj(aspect) * p.extend(1.0);
        let w = if clip.w.abs() < 1e-6 { 1e-6 } else { clip.w };
        let ndc_x = (clip.x / w) as f64;
        let ndc_y = (clip.y / w) as f64;
        let ndc_z = (clip.z / w) as f64;
        let sx = viewport_x + (ndc_x * 0.5 + 0.5) * viewport_w;
        let sy = viewport_y + (0.5 - ndc_y * 0.5) * viewport_h;
        [sx, sy, ndc_z]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat3;

    #[test]
    fn view_matrix_is_right_handed_orthonormal() {
        let cam = Camera3D::default();
        let v = cam.view_matrix();
        let rot = Mat3::from_mat4(v);
        let det = rot.determinant();
        assert!((det - 1.0).abs() < 1e-5, "expected det=+1, got {det}");
        // Orthogonal: R^T * R = I
        let id = rot.transpose() * rot;
        assert!((id - Mat3::IDENTITY).abs_diff_eq(Mat3::ZERO, 1e-5));
    }

    #[test]
    fn projection_depth_in_zero_one_for_unit_cube() {
        for ortho in [false, true] {
            let cam = Camera3D {
                orthographic: ortho,
                ..Camera3D::default()
            };
            for &x in &[-0.5_f32, 0.0, 0.5] {
                for &y in &[-0.5_f32, 0.0, 0.5] {
                    for &z in &[-0.5_f32, 0.0, 0.5] {
                        let [sx, sy, ndc_z] =
                            cam.project_normalized(Vec3::new(x, y, z), 0.0, 0.0, 800.0, 600.0);
                        assert!(sx.is_finite() && sy.is_finite());
                        assert!(
                            (0.0..=1.0).contains(&ndc_z),
                            "ortho={ortho} depth={ndc_z} out of [0,1]"
                        );
                    }
                }
            }
            // Closer point to eye should have smaller depth than farther point.
            let eye_dir = cam.eye_position().normalize();
            let near_pt = eye_dir * 0.4;
            let far_pt = -eye_dir * 0.4;
            let d_near = cam.project_normalized(near_pt, 0.0, 0.0, 800.0, 600.0)[2];
            let d_far = cam.project_normalized(far_pt, 0.0, 0.0, 800.0, 600.0)[2];
            assert!(d_near < d_far, "d_near={d_near} should be < d_far={d_far}");
        }
    }

    #[test]
    fn orthographic_preserves_parallel_xy_scaling() {
        let ortho = Camera3D {
            elev_deg: 0.0,
            azim_deg: 0.0,
            distance: 2.6,
            orthographic: true,
            ..Camera3D::default()
        };
        // Two points with same y, z and different x (depth along eye axis): screen y must match.
        let p_front = ortho.project_normalized(Vec3::new(0.4, 0.25, 0.25), 0.0, 0.0, 400.0, 400.0);
        let p_back = ortho.project_normalized(Vec3::new(-0.4, 0.25, 0.25), 0.0, 0.0, 400.0, 400.0);
        assert!((p_front[0] - p_back[0]).abs() < 1e-5);
        assert!((p_front[1] - p_back[1]).abs() < 1e-5);

        // Perspective foreshortening: closer point projects further from center than farther point.
        let persp = Camera3D {
            orthographic: false,
            ..ortho
        };
        let pf = persp.project_normalized(Vec3::new(0.4, 0.25, 0.25), 0.0, 0.0, 400.0, 400.0);
        let pb = persp.project_normalized(Vec3::new(-0.4, 0.25, 0.25), 0.0, 0.0, 400.0, 400.0);
        assert!((pf[0] - 200.0).abs() > (pb[0] - 200.0).abs());
    }

    #[test]
    fn pole_handling_at_plus_minus_ninety_degrees() {
        for elev in [90.0, -90.0, 89.9999, -89.9999] {
            let cam = Camera3D {
                elev_deg: elev,
                azim_deg: -55.0,
                ..Camera3D::default()
            };
            let v = cam.view_matrix();
            let vp = cam.view_proj(1.33);
            assert!(v.to_cols_array().iter().all(|x| x.is_finite()));
            assert!(vp.to_cols_array().iter().all(|x| x.is_finite()));
            let rot = Mat3::from_mat4(v);
            assert!((rot.determinant() - 1.0).abs() < 1e-4);
            let p = cam.project_normalized(Vec3::new(0.1, 0.2, 0.3), 0.0, 0.0, 640.0, 480.0);
            assert!(p.iter().all(|x| x.is_finite()));
            assert!((0.0..=1.0).contains(&p[2]));
        }
    }

    #[test]
    fn non_positive_distance_stays_finite() {
        for dist in [0.0, -5.0] {
            let cam = Camera3D {
                distance: dist,
                ..Camera3D::default()
            };
            let v = cam.view_matrix();
            let vp = cam.view_proj(1.5);
            assert!(v.to_cols_array().iter().all(|x| x.is_finite()));
            assert!(vp.to_cols_array().iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn default_camera_fits_unit_cube_for_all_views_and_aspects() {
        for &elev in &[-45.0, 0.0, 25.0, 28.0, 45.0, 75.0] {
            for &azim in &[
                -60.0, 0.0, 45.0, 60.0, 90.0, 135.0, 150.0, 225.0, 240.0, 315.0,
            ] {
                let cam = Camera3D {
                    elev_deg: elev,
                    azim_deg: azim,
                    ..Camera3D::default()
                };
                for &(w, h) in &[(180.0, 240.0), (200.0, 200.0), (300.0, 200.0)] {
                    for &x in &[-0.5_f32, 0.5] {
                        for &y in &[-0.5_f32, 0.5] {
                            for &z in &[-0.5_f32, 0.5] {
                                let [sx, sy, _] =
                                    cam.project_normalized(Vec3::new(x, y, z), 0.0, 0.0, w, h);
                                assert!(
                                    sx >= 0.0 && sx <= w && sy >= 0.0 && sy <= h,
                                    "corner ({x},{y},{z}) projected outside viewport ({w}x{h}) at elev={elev} azim={azim}: ({sx},{sy})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
