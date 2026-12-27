//! Unit tests for `scene3d`: `Frame3D`, `material`, `transfer`, `lower`, and `flatten`.

use super::*;
use crate::camera::Camera3D;
use crate::display_list::DisplayRect;
use crate::norm::ColorNorm;
use crate::scale::{ScaleKind, scale_normalize};
use crate::spec::{
    AxesProjection, FigureSpec, ImageCubeLayer, Interpolation, IsosurfaceLayer, LayerColor,
    LayerCommon, LayerSpec, Lighting, MeshLayer, PointsLayer, RasterPolicy, ScalarGrid3, ScalarMap,
    Scene3DOptions, Shading, SliceAxis, SliceView, VolumeLayer, VolumeMode, WireStyle,
};
use glam::{Vec3, Vec4};
use plotato_style::{Color, Colormap};
use std::sync::Arc;

/// Reference formula matching the legacy `Mapper3D` implementations in SVG, wgpu, and cpu_direct.
#[allow(clippy::too_many_arguments)]
fn legacy_mapper_project(
    cam: &Camera3D,
    pb: DisplayRect,
    p: [f64; 3],
    xb: (f64, f64),
    yb: (f64, f64),
    zb: (f64, f64),
    scales: &[ScaleKind; 3],
    invert_x: bool,
    invert_y: bool,
) -> Option<(Vec3, [f64; 3])> {
    let mut nx = scale_normalize(p[0], xb.0, xb.1, &scales[0]);
    let mut ny = scale_normalize(p[1], yb.0, yb.1, &scales[1]);
    let nz = scale_normalize(p[2], zb.0, zb.1, &scales[2]);
    if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
        return None;
    }
    if invert_x {
        nx = 1.0 - nx;
    }
    if invert_y {
        ny = 1.0 - ny;
    }
    let unit = Vec3::new((nx - 0.5) as f32, (ny - 0.5) as f32, (nz - 0.5) as f32);
    let proj = cam.project_normalized(unit, pb.x, pb.y, pb.width, pb.height);
    Some((unit, proj))
}

#[test]
fn frame3d_matches_legacy_mappers_within_1e_6() {
    let pb = DisplayRect::new(42.5, 28.0, 360.0, 270.0);
    let configs = [
        // Perspective linear
        (
            Camera3D {
                elev_deg: 28.0,
                azim_deg: -55.0,
                distance: 2.6,
                fov_deg: 38.0,
                orthographic: false,
            },
            (-10.0, 20.0),
            (0.0, 100.0),
            (-5.0, 5.0),
            [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
            false,
            false,
            vec![
                [-10.0, 0.0, -5.0],
                [5.0, 50.0, 0.0],
                [20.0, 100.0, 5.0],
                [-2.5, 73.2, 1.8],
            ],
        ),
        // Orthographic linear
        (
            Camera3D {
                elev_deg: 35.0,
                azim_deg: 40.0,
                distance: 3.1,
                fov_deg: 42.0,
                orthographic: true,
            },
            (0.0, 1.0),
            (-2.0, 4.0),
            (10.0, 30.0),
            [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
            false,
            false,
            vec![[0.0, -2.0, 10.0], [0.25, 1.5, 22.0], [1.0, 4.0, 30.0]],
        ),
        // Perspective log axes
        (
            Camera3D {
                elev_deg: 22.0,
                azim_deg: -120.0,
                distance: 2.8,
                fov_deg: 36.0,
                orthographic: false,
            },
            (1.0, 1000.0),
            (0.1, 100.0),
            (2.0, 64.0),
            [
                ScaleKind::Log { base: 10.0 },
                ScaleKind::Log { base: 10.0 },
                ScaleKind::Log { base: 2.0 },
            ],
            false,
            false,
            vec![
                [1.0, 0.1, 2.0],
                [10.0, 1.0, 8.0],
                [316.2, 42.0, 32.0],
                [1000.0, 100.0, 64.0],
            ],
        ),
        // Reversed X and Y axes (both perspective and orthographic)
        (
            Camera3D {
                elev_deg: 18.0,
                azim_deg: 135.0,
                distance: 2.4,
                fov_deg: 40.0,
                orthographic: false,
            },
            (1.0, 100.0),
            (-50.0, 50.0),
            (0.0, 10.0),
            [
                ScaleKind::Log { base: 10.0 },
                ScaleKind::Linear,
                ScaleKind::Linear,
            ],
            true,
            true,
            vec![
                [1.0, -50.0, 0.0],
                [10.0, 0.0, 5.0],
                [50.0, 25.0, 9.0],
                [100.0, 50.0, 10.0],
            ],
        ),
        (
            Camera3D {
                elev_deg: 45.0,
                azim_deg: -30.0,
                distance: 2.9,
                fov_deg: 38.0,
                orthographic: true,
            },
            (-5.0, 15.0),
            (1.0, 1000.0),
            (-1.0, 1.0),
            [
                ScaleKind::Linear,
                ScaleKind::Log { base: 10.0 },
                ScaleKind::Linear,
            ],
            true,
            true,
            vec![[-5.0, 1.0, -1.0], [5.0, 31.6, 0.2], [15.0, 1000.0, 1.0]],
        ),
    ];

    for (cam, xb, yb, zb, scales, inv_x, inv_y, pts) in configs {
        let frame =
            Frame3D::from_axes_bounds(cam.clone(), pb, xb, yb, zb, scales.clone(), inv_x, inv_y);
        for p in pts {
            let (ref_unit, ref_pt) =
                legacy_mapper_project(&cam, pb, p, xb, yb, zb, &scales, inv_x, inv_y).unwrap();
            let got_unit = frame.to_unit(p).unwrap();
            assert!(
                (got_unit - ref_unit).length() < 1e-6,
                "unit mismatch for {p:?}: got={got_unit:?}, ref={ref_unit:?}"
            );
            let got_pt = frame.project_pt(got_unit);
            for k in 0..3 {
                assert!(
                    (got_pt[k] - ref_pt[k]).abs() < 1e-6,
                    "proj[{k}] mismatch for {p:?}: got={}, ref={}",
                    got_pt[k],
                    ref_pt[k]
                );
            }
            let [fx, fy, depth] = frame.to_axes_fraction(got_unit);
            assert!((pb.x + fx * pb.width - ref_pt[0]).abs() < 1e-6);
            assert!((pb.y + (1.0 - fy) * pb.height - ref_pt[1]).abs() < 1e-6);
            assert!((depth - ref_pt[2]).abs() < 1e-6);
        }
    }

    // Domain rejection on log axis returns None.
    let log_frame = Frame3D::from_axes_bounds(
        Camera3D::default(),
        pb,
        (1.0, 100.0),
        (0.0, 1.0),
        (0.0, 1.0),
        [
            ScaleKind::Log { base: 10.0 },
            ScaleKind::Linear,
            ScaleKind::Linear,
        ],
        false,
        false,
    );
    assert!(log_frame.to_unit([0.0, 0.5, 0.5]).is_none());
    assert!(log_frame.to_unit([-2.0, 0.5, 0.5]).is_none());
    assert!(log_frame.to_unit([f64::NAN, 0.5, 0.5]).is_none());
}

#[test]
fn frame3d_normal_to_unit_preserves_orthogonality_and_eye_h_sign() {
    let frame = Frame3D {
        camera: Camera3D {
            elev_deg: 28.0,
            azim_deg: -55.0,
            distance: 2.6,
            fov_deg: 38.0,
            orthographic: false,
        },
        plot_rect_pt: DisplayRect::new(0.0, 0.0, 400.0, 300.0),
        limits: [(0.0, 100.0), (0.0, 10.0), (0.0, 2.0)],
        scales: [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
    };

    // Plane x + 2y + 3z = 0 in data space has normal (1, 2, 3) and tangent t = (-2, 1, 0)
    let n_data = Vec3::new(1.0, 2.0, 3.0);
    let p0 = frame.to_unit([0.0, 0.0, 0.0]).unwrap();
    let p1 = frame.to_unit([-2.0, 1.0, 0.0]).unwrap();
    let p2 = frame.to_unit([-3.0, 0.0, 1.0]).unwrap();
    let n_unit = frame.normal_to_unit(n_data);
    assert!((n_unit.length() - 1.0).abs() < 1e-6);
    assert!(n_unit.dot(p1 - p0).abs() < 1e-6);
    assert!(n_unit.dot(p2 - p0).abs() < 1e-6);

    // Perspective eye_h: w == 1, ray_dir points from eye toward p.
    let eh_p = frame.eye_h();
    assert_eq!(eh_p.w, 1.0);
    let d_p = ray_dir_from_eye(Vec3::ZERO, eh_p);
    assert!((d_p - (-frame.camera.eye_position().normalize())).length() < 1e-6);

    // Orthographic eye_h: w == 0, ray_dir points from camera toward origin at every p.
    let mut ortho = frame.clone();
    ortho.camera.orthographic = true;
    let eh_o = ortho.eye_h();
    assert_eq!(eh_o.w, 0.0);
    let d_o = ray_dir_from_eye(Vec3::new(0.3, -0.2, 0.4), eh_o);
    assert!((d_o - (-ortho.camera.eye_position().normalize())).length() < 1e-6);
}

#[test]
fn shade_studio_and_octahedral_normals() {
    let lighting = Lighting::default();
    let eye_h = Vec4::new(0.0, 0.0, 2.6, 1.0);
    let rgb = Vec3::new(0.2, 0.5, 0.8);
    let p = Vec3::ZERO;

    // Two-sided normal flip: +n and -n produce identical studio lighting.
    let n = Vec3::new(0.2, -0.3, 0.9).normalize();
    let c_pos = shade_studio(rgb, n, p, eye_h, &lighting);
    let c_neg = shade_studio(rgb, -n, p, eye_h, &lighting);
    assert!((c_pos - c_neg).length() < 1e-6);

    // Zero normal returns unlit rgb safely.
    assert_eq!(shade_studio(rgb, Vec3::ZERO, p, eye_h, &lighting), rgb);

    // Octahedral normal encode/decode round-trip over both z >= 0 and z < 0 hemispheres.
    let dirs = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(0.3, 0.5, 0.8).normalize(),
        Vec3::new(-0.7, 0.4, -0.6).normalize(),
        Vec3::new(0.2, -0.9, -0.3).normalize(),
    ];
    for d in dirs {
        let enc = oct_encode_snorm16(d);
        let dec = oct_decode_snorm16(enc);
        assert!(
            (dec - d).length() < 1e-3,
            "oct round-trip failed for {d:?}: enc={enc:?}, dec={dec:?}"
        );
    }
}

#[test]
fn transfer_table_length_and_step_size_opacity_correction() {
    let cmap = Colormap::by_name("Viridis").unwrap();
    let opacity = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]];
    let t1 = TransferTable::build(&cmap, &ColorNorm::Linear, 0.0, 10.0, &opacity, 1.0, 1.0);
    let t2 = TransferTable::build(&cmap, &ColorNorm::Linear, 0.0, 10.0, &opacity, 0.5, 1.0);

    assert_eq!(t1.entries().len(), TRANSFER_TABLE_LEN);
    assert_eq!(t1.to_rgba8_bytes().len(), TRANSFER_TABLE_LEN * 4);

    let mid1 = t1.sample(0.5);
    let mid2 = t2.sample(0.5);
    let expected_a2 = 1.0 - (1.0 - mid1[3] as f64).powf(0.5);
    assert!((mid2[3] as f64 - expected_a2).abs() < 1e-3);
    assert!((t1.sample(0.0)[3]).abs() < 1e-5);
    assert!((t1.sample(1.0)[3] - 1.0).abs() < 1e-5);
}

#[test]
fn lower_mesh_points_volume_and_flatten_stub_errors() {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    let frame = Frame3D {
        camera: Camera3D::default(),
        plot_rect_pt: DisplayRect::new(0.0, 0.0, 400.0, 300.0),
        limits: [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        scales: [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
    };

    // Mesh with wireframe deduplication (2 triangles sharing diagonal -> 5 unique edges).
    let mesh = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]),
        indices: Arc::from([[0, 1, 2], [0, 2, 3]]),
        normals: None,
        color: LayerColor::Solid {
            color: Color::from_rgba8(60, 120, 220, 255),
        },
        shading: Shading::Smooth,
        wireframe: Some(WireStyle {
            color: Color::BLACK,
            width_pt: 0.75,
            alpha: 1.0,
        }),
        common: LayerCommon::default(),
    });
    let lowered_mesh = lower_layer(&spec, &mesh, &frame).unwrap();
    assert_eq!(lowered_mesh.meshes.len(), 1);
    assert_eq!(lowered_mesh.meshes[0].indices.len(), 2);
    assert_eq!(lowered_mesh.lines.len(), 1);
    assert_eq!(lowered_mesh.lines[0].segments.len(), 5);

    // Flatten mesh within vector budget produces vector polygons + wireframe polylines.
    let dl_vec = flatten(&lowered_mesh, &frame, &Scene3DOptions::default(), "svg").unwrap();
    assert!(!dl_vec.is_empty());
    assert!(
        dl_vec
            .commands
            .iter()
            .any(|c| matches!(c, crate::display_list::PaintCmd::Polygon { .. }))
    );

    // Flatten with RasterPolicy::Always emits a single native-DPI Raster command.
    let dl_ras = flatten(
        &lowered_mesh,
        &frame,
        &Scene3DOptions {
            rasterize: RasterPolicy::Always,
            raster_dpi: 300.0,
            ..Scene3DOptions::default()
        },
        "svg",
    )
    .unwrap();
    assert_eq!(dl_ras.commands.len(), 1);
    assert!(matches!(
        dl_ras.commands[0],
        crate::display_list::PaintCmd::Raster { .. }
    ));

    // Empty scene flattens to empty DisplayList.
    assert!(
        flatten(
            &SceneContent::default(),
            &frame,
            &Scene3DOptions::default(),
            "svg"
        )
        .unwrap()
        .is_empty()
    );

    // Points with NaN point skipped cleanly.
    let pts = LayerSpec::Points(PointsLayer {
        positions: Arc::from([[0.2, 0.3, 0.4], [f32::NAN, 0.5, 0.5], [0.8, 0.7, 0.6]]),
        color: LayerColor::Mapped {
            values: Arc::from([0.0_f32, 0.5, 1.0]),
            map: ScalarMap::default(),
        },
        radius_pt: 4.0,
        radii_pt: None,
        common: LayerCommon::default(),
    });
    let lowered_pts = lower_layer(&spec, &pts, &frame).unwrap();
    assert_eq!(lowered_pts.points[0].positions.len(), 2);

    // Volume shares Arc zero-copy and rejects RasterPolicy::Never.
    let grid = ScalarGrid3::from_vec(
        vec![0.0, f32::NAN, 0.5, 1.0, 0.2, 0.3, 0.4, 0.9],
        [2, 2, 2],
        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    );
    let vol = LayerSpec::Volume(VolumeLayer {
        data: grid.clone(),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [1.0, 1.0]],
        mode: VolumeMode::Alpha,
        quality: 2.0,
        common: LayerCommon::default(),
    });
    let lowered_vol = lower_layer(&spec, &vol, &frame).unwrap();
    assert!(Arc::ptr_eq(
        &lowered_vol.volumes[0].data.values,
        &grid.values
    ));
    assert!(lowered_vol.volumes[0].has_nan);
    let never_err = flatten(
        &lowered_vol,
        &frame,
        &Scene3DOptions {
            rasterize: RasterPolicy::Never,
            ..Scene3DOptions::default()
        },
        "pdf",
    )
    .unwrap_err()
    .to_string();
    assert!(
        never_err.contains("volume") && never_err.contains("pdf"),
        "err={never_err}"
    );

    // Both Isosurface (skipping cells with NaN corners) and Cube lower cleanly.
    let iso = LayerSpec::Isosurface(IsosurfaceLayer {
        data: grid,
        levels: vec![0.5],
        color: LayerColor::Solid {
            color: Color::BLACK,
        },
        shading: Shading::Smooth,
        common: LayerCommon::default(),
    });
    assert!(lower_layer(&spec, &iso, &frame).is_ok());

    let cube = LayerSpec::Cube(ImageCubeLayer {
        data: Arc::from(vec![1.0_f32; 8]),
        dims: [1, 2, 2, 2],
        extent: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        view: SliceView {
            axis: SliceAxis::Z,
            index: 0,
            time: 0,
        },
        map: ScalarMap::default(),
        interpolation: Interpolation::Bilinear,
        common: LayerCommon::default(),
    });
    let lowered_cube = lower_layer(&spec, &cube, &frame).unwrap();
    assert_eq!(lowered_cube.meshes.len(), 1);
    assert_eq!(lowered_cube.meshes[0].shading, Shading::Unlit);
    assert_eq!(lowered_cube.meshes[0].indices.len(), 2);
}
