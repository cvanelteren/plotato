//! Shoemake hybrid sphere+hyperbolic arcball 3D orbit, camera octant tracking,
//! FOV/dolly zoom, and `CameraLink` propagation across 3D/Globe3D subplots.

use std::collections::HashMap;

use plotato_core::reactive::resolve_camera_link_peers;
use plotato_core::{AxesProjection, Camera3D, FigureSpec};
use plotato_layout::Rect;

#[derive(Debug, Clone, Copy)]
struct Vec3f64 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3f64 {
    const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }

    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }

    fn normalize(self) -> Option<Self> {
        let len = self.norm();
        if len.is_finite() && len > 1e-12 {
            Some(self.scale(1.0 / len))
        } else {
            None
        }
    }
}

/// Wrap an azimuth angle in degrees into `(-180.0, 180.0]`.
pub(crate) fn wrap_azimuth_deg(mut azim_deg: f64) -> f64 {
    while azim_deg > 180.0 {
        azim_deg -= 360.0;
    }
    while azim_deg <= -180.0 {
        azim_deg += 360.0;
    }
    if azim_deg == -0.0 { 0.0 } else { azim_deg }
}

/// Project a canvas point onto Shoemake's hybrid unit sphere + hyperbolic sheet
/// centered on `pb` with inscribed disk radius `0.5 * min(pb.width, pb.height)`.
fn project_to_arcball(pb: Rect, pt: (f64, f64)) -> Option<Vec3f64> {
    if pb.width <= 0.0 || pb.height <= 0.0 || !pt.0.is_finite() || !pt.1.is_finite() {
        return None;
    }
    let radius = 0.5 * pb.width.min(pb.height);
    if radius <= 1e-9 {
        return None;
    }
    let nx = (pt.0 - pb.center_x()) / radius;
    let ny = -(pt.1 - pb.center_y()) / radius;
    let d2 = nx * nx + ny * ny;
    let nz = if d2 <= 0.5 {
        (1.0 - d2).sqrt()
    } else {
        0.5 / d2.sqrt()
    };
    Vec3f64::new(nx, ny, nz).normalize()
}

/// Rotate vector `p` by the minimal-arc unit quaternion taking unit vector `from` to `to`.
fn rotate_by_arc(from: Vec3f64, to: Vec3f64, p: Vec3f64) -> Vec3f64 {
    let dot = from.dot(to).clamp(-1.0, 1.0);
    if dot > 1.0 - 1e-12 {
        return p;
    }
    if dot < -1.0 + 1e-12 {
        // 180-degree rotation around any axis orthogonal to `from`.
        let ortho = if from.x.abs() < 0.9 {
            Vec3f64::new(1.0, 0.0, 0.0)
        } else {
            Vec3f64::new(0.0, 1.0, 0.0)
        };
        let Some(axis) = from.cross(ortho).normalize() else {
            return p;
        };
        let proj = axis.scale(2.0 * axis.dot(p));
        return Vec3f64::new(proj.x - p.x, proj.y - p.y, proj.z - p.z);
    }

    let qv = from.cross(to);
    let qw = 1.0 + dot;
    let q_len = (qv.dot(qv) + qw * qw).sqrt();
    if !q_len.is_finite() || q_len <= 1e-12 {
        return p;
    }
    let qv = qv.scale(1.0 / q_len);
    let qw = qw / q_len;
    let t = qv.cross(p).scale(2.0);
    p.add(t.scale(qw)).add(qv.cross(t))
}

/// Orbit `cam` smoothly using Shoemake's hybrid sphere+hyperbolic virtual trackball.
///
/// Maps `(prev_pt, cur_pt)` inside `pb` to view-space arcball vectors, computes the incremental
/// camera-eye rotation quaternion, and writes back pole-clamped `elev_deg` in `[-89.5, 89.5]`
/// and wrapped `azim_deg` in `(-180.0, 180.0]`.
pub(crate) fn orbit_camera_arcball(
    cam: &mut Camera3D,
    pb: Rect,
    prev_pt: (f64, f64),
    cur_pt: (f64, f64),
) -> bool {
    if !prev_pt.0.is_finite()
        || !prev_pt.1.is_finite()
        || !cur_pt.0.is_finite()
        || !cur_pt.1.is_finite()
    {
        return false;
    }
    if (cur_pt.0 - prev_pt.0).hypot(cur_pt.1 - prev_pt.1) < 1e-9 {
        return false;
    }

    let Some(v0) = project_to_arcball(pb, prev_pt) else {
        return false;
    };
    let Some(v1) = project_to_arcball(pb, cur_pt) else {
        return false;
    };

    let elev_rad = cam.elev_deg.to_radians();
    let azim_rad = cam.azim_deg.to_radians();
    let eye_dir = Vec3f64::new(
        elev_rad.cos() * azim_rad.cos(),
        elev_rad.cos() * azim_rad.sin(),
        elev_rad.sin(),
    );
    let forward = eye_dir.scale(-1.0);
    let world_up = if (cam.elev_deg.abs() - 90.0).abs() < 1e-3 {
        Vec3f64::new(0.0, 1.0, 0.0)
    } else {
        Vec3f64::new(0.0, 0.0, 1.0)
    };
    let Some(right) = forward.cross(world_up).normalize() else {
        return false;
    };
    let up = right.cross(forward);

    // Map view-space trackball endpoints into world space.
    let w0 = right
        .scale(v0.x)
        .add(up.scale(v0.y))
        .add(eye_dir.scale(v0.z));
    let w1 = right
        .scale(v1.x)
        .add(up.scale(v1.y))
        .add(eye_dir.scale(v1.z));

    // Dragging the scene from w0 -> w1 orbits the camera eye in the opposite sense (w1 -> w0).
    let Some(next_eye) = rotate_by_arc(w1, w0, eye_dir).normalize() else {
        return false;
    };

    let next_elev = next_eye
        .z
        .clamp(-1.0, 1.0)
        .asin()
        .to_degrees()
        .clamp(-89.5, 89.5);
    let horiz = next_eye.x.hypot(next_eye.y);
    let next_azim = if horiz > 1e-9 {
        wrap_azimuth_deg(next_eye.y.atan2(next_eye.x).to_degrees())
    } else {
        wrap_azimuth_deg(cam.azim_deg)
    };

    let changed =
        (next_elev - cam.elev_deg).abs() > 1e-12 || (next_azim - cam.azim_deg).abs() > 1e-12;
    cam.elev_deg = next_elev;
    cam.azim_deg = next_azim;
    changed
}

/// Adjust 3D dolly distance smoothly (plain scroll on 3D / Globe3D axes).
pub(crate) fn zoom_camera_distance(cam: &mut Camera3D, factor: f64) -> bool {
    if !factor.is_finite() || factor <= 0.0 {
        return false;
    }
    let prev = cam.distance;
    cam.distance = (cam.distance * factor).clamp(1.1, 12.0);
    (cam.distance - prev).abs() > 1e-9
}

/// Adjust 3D perspective field-of-view smoothly (Shift + scroll on 3D / Globe3D axes).
pub(crate) fn zoom_camera_fov(cam: &mut Camera3D, factor: f64) -> bool {
    if !factor.is_finite() || factor <= 0.0 || cam.orthographic {
        return false;
    }
    let prev = cam.fov_deg;
    cam.fov_deg = (cam.fov_deg * factor).clamp(12.0, 75.0);
    (cam.fov_deg - prev).abs() > 1e-9
}

/// Return the camera eye sign octant matching `tessellate/axes_3d.rs` back-pane selection.
pub(crate) fn camera_eye_octant(cam: &Camera3D) -> (bool, bool, bool) {
    let eye = cam.eye_position();
    (eye.x >= 0.0, eye.y >= 0.0, eye.z >= 0.0)
}

/// Collect current eye octants for every 3D and Globe3D subplot in `spec`.
pub(crate) fn collect_3d_octants(spec: &FigureSpec) -> HashMap<usize, (bool, bool, bool)> {
    let mut out = HashMap::new();
    for ax in &spec.axes {
        match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                out.insert(ax.id, camera_eye_octant(cam));
            }
            _ => {}
        }
    }
    out
}

/// Propagate `source_axes_id`'s 3D/Globe3D camera angles (and optional distance/FOV) to
/// all linked peers declared in `InteractiveSpec::camera_links`.
pub(crate) fn propagate_camera_links(spec: &mut FigureSpec, source_axes_id: usize) -> Vec<usize> {
    let Some(src_cam) = spec
        .axes_ref(source_axes_id)
        .and_then(|ax| match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                Some(cam.clone())
            }
            _ => None,
        })
    else {
        return Vec::new();
    };

    let peers = resolve_camera_link_peers(spec, source_axes_id);
    if peers.is_empty() {
        return Vec::new();
    }

    let mut updated = Vec::with_capacity(peers.len());
    for (peer_id, sync_distance, sync_fov) in peers {
        let Some(peer_ax) = spec.axes_mut(peer_id) else {
            continue;
        };
        match &mut peer_ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                cam.elev_deg = src_cam.elev_deg;
                cam.azim_deg = src_cam.azim_deg;
                if sync_distance {
                    cam.distance = src_cam.distance;
                }
                if sync_fov {
                    cam.fov_deg = src_cam.fov_deg;
                }
                updated.push(peer_id);
            }
            _ => {}
        }
    }
    updated
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::CameraLinkSpec;

    fn test_rect() -> Rect {
        Rect {
            x: 100.0,
            y: 50.0,
            width: 400.0,
            height: 300.0,
        }
    }

    #[test]
    fn arcball_orbit_is_isotropic_and_respects_drag_direction() {
        let pb = test_rect();
        let cx = pb.center_x();
        let cy = pb.center_y();

        // Dragging right decreases azimuth; dragging left increases azimuth by the same magnitude.
        let mut cam_r = Camera3D {
            elev_deg: 0.0,
            azim_deg: 0.0,
            distance: 2.6,
            ..Camera3D::default()
        };
        let mut cam_l = cam_r.clone();
        assert!(orbit_camera_arcball(
            &mut cam_r,
            pb,
            (cx, cy),
            (cx + 40.0, cy)
        ));
        assert!(orbit_camera_arcball(
            &mut cam_l,
            pb,
            (cx, cy),
            (cx - 40.0, cy)
        ));
        assert!(cam_r.azim_deg < 0.0);
        assert!(cam_l.azim_deg > 0.0);
        assert!((cam_r.azim_deg.abs() - cam_l.azim_deg.abs()).abs() < 1e-6);

        // Isotropic sensitivity: identical pixel delta horizontally vs vertically at elev=0
        // rotates by the exact same angular magnitude even on a non-square 400x300 subplot.
        let mut cam_d = Camera3D {
            elev_deg: 0.0,
            azim_deg: 0.0,
            distance: 2.6,
            ..Camera3D::default()
        };
        assert!(orbit_camera_arcball(
            &mut cam_d,
            pb,
            (cx, cy),
            (cx, cy + 40.0)
        ));
        assert!(cam_d.elev_deg > 0.0);
        assert!((cam_d.elev_deg.abs() - cam_r.azim_deg.abs()).abs() < 1e-6);
    }

    #[test]
    fn arcball_clamps_poles_and_handles_outer_hyperbolic_sheet_smoothly() {
        let pb = test_rect();
        let cx = pb.center_x();
        let cy = pb.center_y();
        let mut cam = Camera3D {
            elev_deg: 80.0,
            azim_deg: -45.0,
            distance: 2.5,
            ..Camera3D::default()
        };

        for _ in 0..8 {
            orbit_camera_arcball(&mut cam, pb, (cx, cy), (cx, cy + 120.0));
            assert!(cam.elev_deg.is_finite() && cam.azim_deg.is_finite());
            assert!(cam.elev_deg <= 89.5 && cam.elev_deg >= -89.5);
        }

        // Dragging outside the inscribed disk (d^2 > 0.5) remains finite and continuous.
        let mut outer = Camera3D::default();
        assert!(orbit_camera_arcball(
            &mut outer,
            pb,
            (pb.right() + 20.0, pb.y + 10.0),
            (pb.right() + 60.0, pb.y + 40.0),
        ));
        assert!(outer.elev_deg.is_finite() && outer.azim_deg.is_finite());
    }

    #[test]
    fn fov_zoom_distance_zoom_and_octant_detection() {
        let mut cam = Camera3D {
            elev_deg: 25.0,
            azim_deg: 35.0,
            distance: 2.6,
            fov_deg: 38.0,
            orthographic: false,
        };
        assert_eq!(camera_eye_octant(&cam), (true, true, true));

        // Flip azimuth into negative X octant
        cam.azim_deg = 135.0;
        assert_eq!(camera_eye_octant(&cam), (false, true, true));

        // FOV zoom clamps cleanly inside [12, 75]
        assert!(zoom_camera_fov(&mut cam, 0.1));
        assert!((cam.fov_deg - 12.0).abs() < 1e-9);
        assert!(zoom_camera_fov(&mut cam, 100.0));
        assert!((cam.fov_deg - 75.0).abs() < 1e-9);

        // Orthographic camera ignores FOV zoom
        cam.orthographic = true;
        assert!(!zoom_camera_fov(&mut cam, 0.5));

        // Distance zoom clamps cleanly inside [1.1, 12.0]
        assert!(zoom_camera_distance(&mut cam, 0.1));
        assert!((cam.distance - 1.1).abs() < 1e-9);
        assert!(zoom_camera_distance(&mut cam, 50.0));
        assert!((cam.distance - 12.0).abs() < 1e-9);
    }

    #[test]
    fn camera_link_propagation_respects_sync_distance_and_sync_fov() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 42.0,
            azim_deg: -110.0,
            distance: 3.4,
            fov_deg: 28.0,
            orthographic: false,
        });
        fig.axes[1].projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 10.0,
            azim_deg: 15.0,
            distance: 2.0,
            fov_deg: 50.0,
            orthographic: false,
        });
        fig.interactive_mut().camera_links.push(CameraLinkSpec {
            id: "cam_sync".to_string(),
            axes_ids: vec![0, 1],
            sync_distance: true,
            sync_fov: false,
        });

        let updated = propagate_camera_links(&mut fig, 0);
        assert_eq!(updated, vec![1]);
        if let AxesProjection::ThreeD(peer) = &fig.axes[1].projection {
            assert!((peer.elev_deg - 42.0).abs() < 1e-9);
            assert!((peer.azim_deg - (-110.0)).abs() < 1e-9);
            assert!((peer.distance - 3.4).abs() < 1e-9);
            assert!(
                (peer.fov_deg - 50.0).abs() < 1e-9,
                "sync_fov=false must preserve peer FOV"
            );
        } else {
            panic!("expected ThreeD peer");
        }
    }
}
