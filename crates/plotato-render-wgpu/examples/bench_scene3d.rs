//! Benchmark for the Scene3D GPU engine reporting GPU pass time and total frame time separately.
//!
//! Run with:
//! `cargo run --release -p plotato-render-wgpu --example bench_scene3d`

use std::sync::Arc;
use std::time::Instant;

use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, LayerColor, LayerCommon, LayerSpec, MeshLayer,
    PointsLayer, RenderOptions, ScalarGrid3, ScalarMap, SeriesSpec, Shading, VolumeLayer,
    VolumeMode,
};
use plotato_layout::solve_layout;
use plotato_render_wgpu::RetainedGpuScene;
use plotato_style::Color;

fn make_3d_fig(width_in: f64, height_in: f64, layer: LayerSpec) -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((width_in, height_in));
    fig.dpi = 100.0;
    fig.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    fig.axes[0].add_series(SeriesSpec::Layer(Box::new(layer)));
    fig
}

fn bench_workload(name: &str, mut fig: FigureSpec, msaa: bool) {
    let dpi = 100.0;
    let layout = solve_layout(&fig).expect("solve_layout");
    let opts = if msaa {
        RenderOptions::quality(dpi)
    } else {
        RenderOptions::fast(dpi)
    };
    let t_build = Instant::now();
    let retained = RetainedGpuScene::build(&fig, &layout, &opts).expect("RetainedGpuScene::build");
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    // Warmup both paths
    let _ = retained
        .benchmark_scene3d_gpu_pass_ms(&fig, dpi, msaa)
        .expect("warmup pass");
    let _ = retained
        .render_interactive(&fig, dpi, msaa, true)
        .expect("warmup frame");

    let reps = 15usize;
    let mut gpu_times = Vec::with_capacity(reps);
    let mut frame_times = Vec::with_capacity(reps);
    let mut last_uploads = (0u64, 0u64);

    for i in 0..reps {
        if let AxesProjection::ThreeD(cam) = &mut fig.axes[0].projection {
            cam.azim_deg = -55.0 + 2.5 * (i as f64 + 1.0);
            cam.elev_deg = 28.0 + 0.3 * (i as f64 + 1.0);
        }
        let gpu_ms = retained
            .benchmark_scene3d_gpu_pass_ms(&fig, dpi, msaa)
            .expect("gpu pass");
        gpu_times.push(gpu_ms);
        last_uploads = retained.last_scene3d_upload_bytes();

        let t0 = Instant::now();
        let _ = retained
            .render_interactive(&fig, dpi, msaa, true)
            .expect("full frame");
        frame_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    gpu_times.sort_by(|a, b| a.total_cmp(b));
    frame_times.sort_by(|a, b| a.total_cmp(b));
    let gpu_med = gpu_times[reps / 2];
    let frame_med = frame_times[reps / 2];
    let aa_tag = if msaa { "4x" } else { "1x" };
    println!(
        "{name:30} [{aa_tag}] | build {build_ms:7.2} ms | gpu pass {gpu_med:6.2} ms | total frame {frame_med:6.2} ms ({:5.1} FPS) | orbit upload ({}B u, {}B data)",
        1000.0 / frame_med.max(1e-6),
        last_uploads.0,
        last_uploads.1,
    );
}

fn build_points_1m() -> LayerSpec {
    let n = 1_000_000usize;
    let mut positions = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    };
    for _ in 0..n {
        let x = next_f32();
        let y = next_f32();
        let z = (x * 2.5).sin() * (y * 2.5).cos() * 0.6 + next_f32() * 0.25;
        positions.push([x, y, z]);
        values.push(z);
    }
    LayerSpec::Points(PointsLayer {
        positions: Arc::from(positions),
        color: LayerColor::Mapped {
            values: Arc::from(values),
            map: ScalarMap::default(),
        },
        radius_pt: 1.5,
        radii_pt: None,
        common: LayerCommon::default(),
    })
}

fn build_mesh_1m() -> LayerSpec {
    let side = 1000usize;
    let mut positions = Vec::with_capacity(side * side);
    let mut values = Vec::with_capacity(side * side);
    for r in 0..side {
        let y = -1.0 + 2.0 * (r as f32) / ((side - 1) as f32);
        for c in 0..side {
            let x = -1.0 + 2.0 * (c as f32) / ((side - 1) as f32);
            let z = (x * 4.0).sin() * (y * 4.0).cos() * 0.5;
            positions.push([x, y, z]);
            values.push(z);
        }
    }
    let mut indices = Vec::with_capacity((side - 1) * (side - 1) * 2);
    for r in 0..(side - 1) {
        for c in 0..(side - 1) {
            let a = (r * side + c) as u32;
            let b = a + 1;
            let d = ((r + 1) * side + c) as u32;
            let e = d + 1;
            indices.push([a, b, e]);
            indices.push([a, e, d]);
        }
    }
    LayerSpec::Mesh(MeshLayer {
        positions: Arc::from(positions),
        indices: Arc::from(indices),
        normals: None,
        color: LayerColor::Mapped {
            values: Arc::from(values),
            map: ScalarMap::default(),
        },
        shading: Shading::Smooth,
        wireframe: None,
        common: LayerCommon::default(),
    })
}

fn build_volume_grid(side: u32, mode: VolumeMode, quality: f32) -> LayerSpec {
    let n = side as usize;
    let mut vals = Vec::with_capacity(n * n * n);
    let inv = 2.0 / (side.saturating_sub(1).max(1) as f32);
    for z in 0..n {
        let fz = z as f32 * inv - 1.0;
        for y in 0..n {
            let fy = y as f32 * inv - 1.0;
            for x in 0..n {
                let fx = x as f32 * inv - 1.0;
                let r2 = fx * fx + fy * fy + fz * fz;
                vals.push((-2.5 * r2).exp());
            }
        }
    }
    LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(vals, [side, side, side], [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [0.25, 0.05], [0.7, 0.45], [1.0, 0.9]],
        mode,
        quality,
        common: LayerCommon {
            label: None,
            alpha: 1.0,
            zorder: 0,
        },
    })
}

fn main() {
    println!("Scene3D GPU Benchmark (1200x800 canvas: 12.0 x 8.0 in at 100 DPI)");
    println!(
        "-----------------------------------------------------------------------------------------------"
    );

    let pts = build_points_1m();
    bench_workload("1M points", make_3d_fig(12.0, 8.0, pts.clone()), false);
    bench_workload("1M points", make_3d_fig(12.0, 8.0, pts), true);

    let mesh = build_mesh_1m();
    bench_workload(
        "1M verts / 2M tris mesh",
        make_3d_fig(12.0, 8.0, mesh.clone()),
        false,
    );
    bench_workload(
        "1M verts / 2M tris mesh",
        make_3d_fig(12.0, 8.0, mesh),
        true,
    );

    for (label, mode) in [
        ("256^3 volume MIP (q=2)", VolumeMode::Mip),
        ("256^3 volume Alpha (q=2)", VolumeMode::Alpha),
        ("256^3 volume Shaded (q=2)", VolumeMode::Shaded),
    ] {
        let vol = build_volume_grid(256, mode, 2.0);
        bench_workload(label, make_3d_fig(12.0, 8.0, vol), false);
    }

    // Small sanity case with solid mesh + wireframe
    let _ = Color::from_rgba8(64, 140, 240, 255);
}
