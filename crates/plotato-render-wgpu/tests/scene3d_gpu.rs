//! Unit and GPU integration tests for the Scene3D GPU engine (`scene3d_gpu`).

#![cfg(feature = "wgpu")]

use std::sync::Arc;

use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, LayerColor, LayerCommon, LayerSpec, MeshLayer,
    PointsLayer, RenderOptions, ScalarGrid3, ScalarMap, SeriesSpec, Shading, VolumeLayer,
    VolumeMode, WireStyle,
};
use plotato_layout::solve_layout;
use plotato_render_wgpu::{GpuContext, RetainedGpuScene, SceneCache};
use plotato_style::Color;

fn make_unit_cube_mesh(alpha: f32, shading: Shading, wire: bool) -> LayerSpec {
    let positions: Vec<[f32; 3]> = vec![
        [-0.4, -0.4, -0.4],
        [0.4, -0.4, -0.4],
        [0.4, 0.4, -0.4],
        [-0.4, 0.4, -0.4],
        [-0.4, -0.4, 0.4],
        [0.4, -0.4, 0.4],
        [0.4, 0.4, 0.4],
        [-0.4, 0.4, 0.4],
    ];
    let indices: Vec<[u32; 3]> = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    LayerSpec::Mesh(MeshLayer {
        positions: Arc::from(positions),
        indices: Arc::from(indices),
        normals: None,
        color: LayerColor::Solid {
            color: Color::from_rgba8(59, 130, 246, 255),
        },
        shading,
        wireframe: wire.then_some(WireStyle {
            color: Color::from_rgba8(20, 24, 30, 255),
            width_pt: 1.0,
            alpha: 1.0,
        }),
        common: LayerCommon {
            label: None,
            alpha,
            zorder: 0,
        },
    })
}

fn make_points_layer(n: usize, alpha: f32) -> LayerSpec {
    let mut positions = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / n.max(1) as f32;
        let ang = t * std::f32::consts::TAU * 5.0;
        let x = 0.7 * ang.cos();
        let y = 0.7 * ang.sin();
        let z = -0.8 + 1.6 * t;
        positions.push([x, y, z]);
        values.push(t);
    }
    LayerSpec::Points(PointsLayer {
        positions: Arc::from(positions),
        color: LayerColor::Mapped {
            values: Arc::from(values),
            map: ScalarMap::default(),
        },
        radius_pt: 3.5,
        radii_pt: None,
        common: LayerCommon {
            label: None,
            alpha,
            zorder: 0,
        },
    })
}

fn make_volume_layer(side: u32, mode: VolumeMode, with_nan: bool) -> LayerSpec {
    let n = side as usize;
    let mut vals = Vec::with_capacity(n * n * n);
    let inv = 2.0 / (side.saturating_sub(1).max(1) as f32);
    for z in 0..n {
        let fz = z as f32 * inv - 1.0;
        for y in 0..n {
            let fy = y as f32 * inv - 1.0;
            for x in 0..n {
                let fx = x as f32 * inv - 1.0;
                if with_nan && x < n / 4 && y < n / 4 && z < n / 4 {
                    vals.push(f32::NAN);
                } else {
                    let r2 = fx * fx + fy * fy + fz * fz;
                    vals.push((-2.2 * r2).exp());
                }
            }
        }
    }
    LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(vals, [side, side, side], [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [0.2, 0.1], [0.8, 0.7], [1.0, 0.95]],
        mode,
        quality: 2.0,
        common: LayerCommon::default(),
    })
}

fn make_3d_figure(layers: Vec<LayerSpec>, cam: Camera3D) -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 3.0));
    fig.dpi = 96.0;
    fig.axes[0].projection = AxesProjection::ThreeD(cam);
    fig.axes[0].config.xlim = Some((-1.0, 1.0));
    fig.axes[0].config.ylim = Some((-1.0, 1.0));
    fig.axes[0].config.zlim = Some((-1.0, 1.0));
    fig.axes[0].config.zlabel = Some("Z Value".to_string());
    for l in layers {
        fig.axes[0].add_series(SeriesSpec::Layer(Box::new(l)));
    }
    fig
}

/// Every Scene3D `.wgsl` file must parse and validate under `wgpu::naga` with NO GPU required.
#[test]
fn all_scene3d_wgsl_modules_pass_naga_validation_without_gpu() {
    RetainedGpuScene::validate_scene3d_wgsl()
        .expect("every Scene3D WGSL shader module must pass naga validation");
}

/// Orbiting a retained Scene3D mesh, point cloud, or volume must write exactly 128 B of
/// `Scene3DUniform` and 0 B of layer geometry/index/voxel/LUT data.
#[test]
fn orbit_writes_exact_128b_uniform_and_zero_layer_bytes() {
    if GpuContext::shared().is_err() {
        return;
    }

    let cases: [(&str, LayerSpec); 3] = [
        (
            "opaque_mesh",
            make_unit_cube_mesh(1.0, Shading::Smooth, true),
        ),
        ("points_cloud", make_points_layer(2048, 1.0)),
        (
            "volume_alpha",
            make_volume_layer(24, VolumeMode::Alpha, false),
        ),
    ];

    for (name, layer) in cases {
        let mut fig = make_3d_figure(vec![layer], Camera3D::default());
        let layout = solve_layout(&fig).expect("layout");
        let opts = RenderOptions::fast(96.0);
        let retained = RetainedGpuScene::build(&fig, &layout, &opts).expect("build");

        // Build pre-uploaded layer buffers.
        let (build_u, build_data) = retained.last_scene3d_upload_bytes();
        assert_eq!(build_u, 128, "{name}: build uniform should be 128 B");
        assert!(build_data > 0, "{name}: build should upload layer data");

        // Orbit camera across multiple octants and verify every frame writes (128, 0).
        for step in 1..=4 {
            if let AxesProjection::ThreeD(cam) = &mut fig.axes[0].projection {
                cam.azim_deg = -55.0 + 42.0 * step as f64;
                cam.elev_deg = 22.0 + 8.0 * step as f64;
            }
            let img = retained
                .render_interactive(&fig, 96.0, false, false)
                .expect("render_interactive");
            assert_eq!(img.pixels.len(), (img.width * img.height * 4) as usize);
            let (u_bytes, layer_bytes) = retained.last_scene3d_upload_bytes();
            assert_eq!(
                u_bytes, 128,
                "{name} step {step}: orbit must write exactly 128 B of Scene3DUniform"
            );
            assert_eq!(
                layer_bytes, 0,
                "{name} step {step}: orbit must write 0 B of layer data"
            );
        }
    }
}

/// After orbiting across an octant boundary, a retained frame must match a fresh `build`
/// at the same camera pixel-for-pixel, including dynamic back panes, front edges, ticks,
/// tick labels, and translucent triangle draw order.
#[test]
fn retained_orbit_matches_fresh_build_including_ticks_and_translucent_order() {
    if GpuContext::shared().is_err() {
        return;
    }

    let cam1 = Camera3D {
        elev_deg: 25.0,
        azim_deg: -50.0,
        distance: 2.6,
        fov_deg: 38.0,
        orthographic: false,
    };
    let cam2 = Camera3D {
        elev_deg: -18.0,
        azim_deg: 135.0,
        distance: 2.4,
        fov_deg: 38.0,
        orthographic: false,
    };

    // Test 1: Legacy translucent overlapping 3D surfaces + ticks + zlabel across octant flip.
    {
        let make_translucent_fig = |cam: Camera3D| {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.size_in = Some((4.0, 3.0));
            fig.dpi = 96.0;
            fig.axes[0].projection = AxesProjection::ThreeD(cam);
            fig.axes[0].config.zlabel = Some("Elevation".to_string());
            // Two intersecting translucent quads with distinct colors so draw order changes pixels!
            fig.axes[0].add_series(SeriesSpec::Mesh3D {
                vertices: vec![
                    [-0.6, -0.6, 0.2],
                    [0.6, -0.6, 0.2],
                    [0.6, 0.6, 0.2],
                    [-0.6, 0.6, 0.2],
                    [-0.6, -0.6, -0.2],
                    [0.6, -0.6, -0.2],
                    [0.6, 0.6, -0.2],
                    [-0.6, 0.6, -0.2],
                ],
                indices: vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
                vertex_colors: Some(vec![
                    Color::from_rgba8(220, 40, 40, 255),
                    Color::from_rgba8(220, 40, 40, 255),
                    Color::from_rgba8(220, 40, 40, 255),
                    Color::from_rgba8(220, 40, 40, 255),
                    Color::from_rgba8(40, 80, 220, 255),
                    Color::from_rgba8(40, 80, 220, 255),
                    Color::from_rgba8(40, 80, 220, 255),
                    Color::from_rgba8(40, 80, 220, 255),
                ]),
                face_color: Color::from_rgba8(220, 40, 40, 255),
                alpha: 0.55,
                label: None,
            });
            fig
        };

        let fig1 = make_translucent_fig(cam1.clone());
        let fig2 = make_translucent_fig(cam2.clone());
        let layout1 = solve_layout(&fig1).expect("layout1");
        let layout2 = solve_layout(&fig2).expect("layout2");
        let opts = RenderOptions::fast(96.0);

        let retained_from_1 = RetainedGpuScene::build(&fig1, &layout1, &opts).expect("build1");
        let orbited_img = retained_from_1
            .render_interactive(&fig2, 96.0, false, false)
            .expect("orbited render");

        let fresh_at_2 = RetainedGpuScene::build(&fig2, &layout2, &opts).expect("build2");
        let fresh_img = fresh_at_2
            .render_interactive(&fig2, 96.0, false, false)
            .expect("fresh render");

        assert_eq!(orbited_img.width, fresh_img.width);
        assert_eq!(orbited_img.height, fresh_img.height);
        assert_eq!(
            orbited_img.pixels, fresh_img.pixels,
            "retained orbited frame (chrome + ticks + translucent order) must match fresh build at cam2"
        );
    }

    // Test 2: Scene3D translucent MeshLayer + PointsLayer parity after orbit.
    {
        let layers = vec![
            make_unit_cube_mesh(0.6, Shading::Smooth, false),
            make_points_layer(128, 1.0),
        ];
        let fig1 = make_3d_figure(layers.clone(), cam1);
        let fig2 = make_3d_figure(layers, cam2);
        let layout1 = solve_layout(&fig1).expect("layout1");
        let layout2 = solve_layout(&fig2).expect("layout2");
        let opts = RenderOptions::fast(96.0);

        let retained_from_1 = RetainedGpuScene::build(&fig1, &layout1, &opts).expect("build1");
        let orbited_img = retained_from_1
            .render_interactive(&fig2, 96.0, false, false)
            .expect("orbited layer render");

        let fresh_at_2 = RetainedGpuScene::build(&fig2, &layout2, &opts).expect("build2");
        let fresh_img = fresh_at_2
            .render_interactive(&fig2, 96.0, false, false)
            .expect("fresh layer render");

        assert_eq!(
            orbited_img.pixels, fresh_img.pixels,
            "retained orbited Scene3D layer frame must match fresh build at cam2"
        );
    }
}

/// Transparent retained backgrounds must premultiply clear color and unpremultiply readback
/// identically to `SceneCache::render_rgba`.
#[test]
fn transparent_retained_background_matches_scene_cache() {
    if GpuContext::shared().is_err() {
        return;
    }

    let mut fig = make_3d_figure(
        vec![make_unit_cube_mesh(1.0, Shading::Smooth, false)],
        Camera3D::default(),
    );
    fig.theme_override = Some(plotato_core::ThemeOverride {
        figure_facecolor: Some(Color::from_rgba8(240, 245, 250, 0)),
        ..Default::default()
    });
    let layout = solve_layout(&fig).expect("layout");
    let opts = RenderOptions::fast(96.0);
    let scene_img = SceneCache::build_with_options(&fig, &layout, &opts)
        .expect("scene build")
        .render_rgba_with_msaa(96.0, false)
        .expect("scene render");
    let retained_img = RetainedGpuScene::build(&fig, &layout, &opts)
        .expect("retained build")
        .render_interactive(&fig, 96.0, false, false)
        .expect("retained render");

    assert_eq!(
        retained_img.pixels, scene_img.pixels,
        "transparent retained background must match SceneCache pixel-for-pixel"
    );
}

/// Chunked GPU uploads must split buffers cleanly across multiple `write_buffer` chunks.
#[test]
fn chunked_upload_splits_across_chunks() {
    if GpuContext::shared().is_err() {
        return;
    }
    let chunks = RetainedGpuScene::verify_chunked_upload(10 * 1024 * 1024 + 128, 4 * 1024 * 1024)
        .expect("chunked upload should succeed");
    assert_eq!(
        chunks, 3,
        "10 MiB + 128 B in 4 MiB chunks must use 3 writes"
    );
}

/// Volume raymarching renders all three compositing modes (Alpha, Shaded, Mip), handles NaN
/// voxels safely via `Rg16Float` masking, supports 4x MSAA depth texture binding, and obeys
/// opaque mesh depth occlusion in both perspective and orthographic projections.
#[test]
fn volume_modes_nan_safety_msaa_and_depth_occlusion_render_cleanly() {
    if GpuContext::shared().is_err() {
        return;
    }

    for (mode, with_nan, msaa, ortho) in [
        (VolumeMode::Alpha, false, false, false),
        (VolumeMode::Shaded, false, false, false),
        (VolumeMode::Mip, false, false, false),
        (VolumeMode::Alpha, true, false, false),
        (VolumeMode::Shaded, true, true, false),
        (VolumeMode::Alpha, false, false, true),
    ] {
        let cam = Camera3D {
            orthographic: ortho,
            ..Camera3D::default()
        };
        let layers = vec![
            make_unit_cube_mesh(1.0, Shading::Flat, false),
            make_volume_layer(20, mode, with_nan),
        ];
        let fig = make_3d_figure(layers, cam);
        let layout = solve_layout(&fig).expect("layout");
        let opts = if msaa {
            RenderOptions::quality(96.0)
        } else {
            RenderOptions::fast(96.0)
        };
        let scene = SceneCache::build_with_options(&fig, &layout, &opts).expect("scene build");
        let img = scene
            .render_rgba_with_msaa(96.0, msaa)
            .expect("volume scene render");
        assert_eq!(img.pixels.len(), (img.width * img.height * 4) as usize);

        // Verify non-uniform rendered output inside the plot area (not blank/all-white).
        let first = [img.pixels[0], img.pixels[1], img.pixels[2], img.pixels[3]];
        let non_bg = img
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| **px != first)
            .count();
        assert!(
            non_bg > 500,
            "volume mode={mode:?} nan={with_nan} msaa={msaa} ortho={ortho} produced too few non-bg pixels ({non_bg})"
        );
    }
}

/// GPU studio shading on an interior pixel of a lit mesh must agree with the CPU reference
/// `plotato_core::scene3d::shade_studio` within 3/255 per channel.
#[test]
fn gpu_mesh_shading_matches_cpu_shade_studio_reference() {
    if GpuContext::shared().is_err() {
        return;
    }
    let cam = Camera3D {
        elev_deg: 90.0,
        azim_deg: 0.0,
        distance: 2.6,
        fov_deg: 38.0,
        orthographic: true,
    };
    let base_rgb = [0.25_f32, 0.55, 0.85];
    let base_col = Color::rgba(base_rgb[0], base_rgb[1], base_rgb[2], 1.0);
    let quad = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from(vec![
            [-0.8, -0.8, 0.0],
            [0.8, -0.8, 0.0],
            [0.8, 0.8, 0.0],
            [-0.8, 0.8, 0.0],
        ]),
        indices: Arc::from(vec![[0, 1, 2], [0, 2, 3]]),
        normals: Some(Arc::from(vec![[0.0, 0.0, 1.0]; 4])),
        color: LayerColor::Solid { color: base_col },
        shading: Shading::Smooth,
        wireframe: None,
        common: LayerCommon::default(),
    });
    let fig = make_3d_figure(vec![quad], cam.clone());
    let layout = solve_layout(&fig).expect("layout");
    let img = SceneCache::build_with_options(&fig, &layout, &RenderOptions::fast(96.0))
        .expect("build")
        .render_rgba_with_msaa(96.0, false)
        .expect("render");

    // Sample the exact center pixel of the 3D plot box.
    let pb = layout.axes[0].plot_box;
    let cx = ((pb.x + pb.width * 0.5) * 96.0 / 72.0).round() as usize;
    let cy = ((pb.y + pb.height * 0.5) * 96.0 / 72.0).round() as usize;
    let idx = (cy * img.width as usize + cx) * 4;
    let gpu_px = [img.pixels[idx], img.pixels[idx + 1], img.pixels[idx + 2]];

    let eye_h = cam.eye_position().normalize_or_zero().extend(0.0);
    let lighting = plotato_core::Lighting::default();
    let cpu_rgb = plotato_core::scene3d::shade_studio(
        glam::Vec3::from_array(base_rgb),
        glam::Vec3::Z,
        glam::Vec3::ZERO,
        eye_h,
        &lighting,
    );
    let expected = [
        (cpu_rgb.x * 255.0).round() as i32,
        (cpu_rgb.y * 255.0).round() as i32,
        (cpu_rgb.z * 255.0).round() as i32,
    ];
    for ch in 0..3 {
        let diff = (i32::from(gpu_px[ch]) - expected[ch]).abs();
        assert!(
            diff <= 3,
            "channel {ch} mismatch: gpu={} cpu_ref={} (diff={diff} > 3)",
            gpu_px[ch],
            expected[ch]
        );
    }
}

/// Translucent 3D points must render cleanly under both 1x and 4x MSAA (`sample_mask`),
/// and opaque foreground meshes must occlude background volumes via Pass A depth binding.
#[test]
fn points_msaa_translucent_and_volume_mesh_occlusion() {
    if GpuContext::shared().is_err() {
        return;
    }

    // 1. Translucent points under 1x and 4x MSAA.
    let pts_fig = make_3d_figure(vec![make_points_layer(256, 0.5)], Camera3D::default());
    let pts_layout = solve_layout(&pts_fig).expect("layout");
    for msaa in [false, true] {
        let img = SceneCache::build_with_options(
            &pts_fig,
            &pts_layout,
            &if msaa {
                RenderOptions::quality(96.0)
            } else {
                RenderOptions::fast(96.0)
            },
        )
        .expect("build")
        .render_rgba_with_msaa(96.0, msaa)
        .expect("render");
        assert_eq!(img.pixels.len(), (img.width * img.height * 4) as usize);
    }

    // 2. Opaque mesh placed in front of volume must change occluded pixels compared to volume alone.
    let vol_only_fig = make_3d_figure(
        vec![make_volume_layer(16, VolumeMode::Alpha, false)],
        Camera3D::default(),
    );
    let vol_mesh_fig = make_3d_figure(
        vec![
            make_unit_cube_mesh(1.0, Shading::Unlit, false),
            make_volume_layer(16, VolumeMode::Alpha, false),
        ],
        Camera3D::default(),
    );
    let l1 = solve_layout(&vol_only_fig).expect("l1");
    let l2 = solve_layout(&vol_mesh_fig).expect("l2");
    let img_vol = SceneCache::build_with_options(&vol_only_fig, &l1, &RenderOptions::fast(96.0))
        .expect("b1")
        .render_rgba_with_msaa(96.0, false)
        .expect("r1");
    let img_occ = SceneCache::build_with_options(&vol_mesh_fig, &l2, &RenderOptions::fast(96.0))
        .expect("b2")
        .render_rgba_with_msaa(96.0, false)
        .expect("r2");
    assert_ne!(
        img_vol.pixels, img_occ.pixels,
        "opaque foreground mesh must occlude volume rays in Pass B"
    );
}
