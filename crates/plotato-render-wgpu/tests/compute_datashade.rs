//! Integration tests for GPU compute datashader (`GpuPointBinner`), WGSL naga validation,
//! and 4D `ImageCube` slice parity against CPU reference rendering.

#![cfg(feature = "wgpu")]

use plotato_core::cube::{cube_resolved_limits, cube_slice_to_image_series, extract_cube_slice};
use plotato_core::datashade::binner::{
    MAX_GPU_STD_POINTS, Q_COORD_MAX, RetainedPointCloud, aggregate_points_with_binner,
};
use plotato_core::datashade::{
    DatashadeAgg, DatashadeConfig, FixedPointJob, PointBinner, aggregate_points,
};
use plotato_core::{
    ColorNorm, FigureSpec, ImageCubeLayer, Interpolation, LayerCommon, ScalarMap, ScaleKind,
    SeriesSpec, SliceAxis, SliceView,
};
use plotato_render_wgpu::compute::{
    GpuPointBinner, GpuSliceRenderer, render_slice_cpu_rgba, validate_bin_wgsl, validate_slice_wgsl,
};
use plotato_render_wgpu::render_rgba_cpu;
use std::sync::Arc;

#[test]
fn naga_validates_compute_and_slice_wgsl_without_gpu() {
    validate_bin_wgsl().expect("bin.wgsl must pass naga validation");
    validate_slice_wgsl().expect("slice.wgsl must pass naga validation");
}

#[test]
fn every_slice_axis_exports_identical_pixels_to_image_from_extracted_plane() {
    let (nt, nz, ny, nx) = (2usize, 4usize, 6usize, 8usize);
    let mut data = Vec::with_capacity(nt * nz * ny * nx);
    for t in 0..nt {
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let v = (t as f32) * 100.0
                        + (z as f32) * 20.0
                        + (y as f32) * 3.5
                        + (x as f32) * 0.75;
                    data.push(v);
                }
            }
        }
    }

    let base_cube = ImageCubeLayer {
        data: Arc::from(data),
        dims: [nt as u32, nz as u32, ny as u32, nx as u32],
        extent: [-2.0, 6.0, 0.0, 12.0, 1.0, 9.0],
        view: SliceView::default(),
        map: ScalarMap {
            colormap: "Viridis".into(),
            norm: ColorNorm::Linear,
            vmin: None,
            vmax: None,
        },
        interpolation: Interpolation::Nearest,
        common: LayerCommon {
            label: Some("cube_test".into()),
            alpha: 1.0,
            zorder: 0,
        },
    };
    let (cube_vmin, cube_vmax) = cube_resolved_limits(&base_cube);

    for (axis, index, time) in [
        (SliceAxis::X, 0, 0),
        (SliceAxis::X, 7, 1),
        (SliceAxis::Y, 2, 0),
        (SliceAxis::Y, 5, 1),
        (SliceAxis::Z, 0, 0),
        (SliceAxis::Z, 3, 1),
    ] {
        let mut cube = base_cube.clone();
        cube.view = SliceView { axis, index, time };

        let from_cube = cube_slice_to_image_series(&cube).unwrap();
        let slice = extract_cube_slice(&cube).unwrap();
        let manual_image = SeriesSpec::Image {
            data: slice.values,
            nrows: slice.nrows,
            ncols: slice.ncols,
            extent: Some(slice.extent),
            colormap: cube.map.colormap.clone(),
            vmin: Some(cube_vmin),
            vmax: Some(cube_vmax),
            origin_lower: true,
            interpolation: cube.interpolation,
            alpha: cube.common.alpha,
            label: cube.common.label.clone(),
            zorder: cube.common.zorder,
        };

        let mut fig_a = FigureSpec::subplots(1, 1);
        fig_a.axes[0].series.push(from_cube);
        let mut fig_b = FigureSpec::subplots(1, 1);
        fig_b.axes[0].series.push(manual_image);

        let img_a = render_rgba_cpu(&fig_a, 96.0).unwrap();
        let img_b = render_rgba_cpu(&fig_b, 96.0).unwrap();
        assert_eq!(img_a.width, img_b.width);
        assert_eq!(img_a.height, img_b.height);
        assert_eq!(
            img_a.pixels, img_b.pixels,
            "pixel mismatch for axis={axis:?}, index={index}, time={time}"
        );
    }
}

fn try_gpu_binner() -> Option<GpuPointBinner> {
    match GpuPointBinner::shared() {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skipping GPU-execution assertion (no adapter available): {e}");
            None
        }
    }
}

/// Generate deterministic lattice coordinates that sit exactly on the u32 quantization lattice
/// (so GPU and CPU cell assignments match identically without 2^-32 boundary perturbation).
fn lattice_points(
    n: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut next_u32 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };

    let mut x = Vec::with_capacity(n + 8);
    let mut y = Vec::with_capacity(n + 8);
    let mut vals = Vec::with_capacity(n + 8);

    // Explicitly exercise both range edges and corners.
    let edge_pts = [
        (x_bounds.0, y_bounds.0, -42.5_f32),
        (x_bounds.1, y_bounds.0, 0.0_f32),
        (x_bounds.0, y_bounds.1, 13.25_f32),
        (x_bounds.1, y_bounds.1, 127.75_f32),
        (x_bounds.0, 0.5 * (y_bounds.0 + y_bounds.1), -0.0_f32),
        (x_bounds.1, 0.5 * (y_bounds.0 + y_bounds.1), f32::NAN),
    ];
    for &(px, py, pv) in &edge_pts {
        x.push(px);
        y.push(py);
        vals.push(f64::from(pv));
    }

    let dx = x_bounds.1 - x_bounds.0;
    let dy = y_bounds.1 - y_bounds.0;
    for _ in 0..n {
        // Place points safely on quantization lattice away from exact cell boundaries.
        let qx = (next_u32() % (Q_COORD_MAX - 10)) + 5;
        let qy = (next_u32() % (Q_COORD_MAX - 10)) + 5;
        let fx = x_bounds.0 + (f64::from(qx) / f64::from(Q_COORD_MAX)) * dx;
        let fy = y_bounds.0 + (f64::from(qy) / f64::from(Q_COORD_MAX)) * dy;
        let raw_v = ((next_u32() as i32) as f32) / 1e6;
        x.push(fx);
        y.push(fy);
        vals.push(f64::from(raw_v));
    }
    (x, y, vals)
}

#[test]
fn gpu_compute_count_any_min_max_sum_mean_std_and_fallback_parity() {
    let Some(binner) = try_gpu_binner() else {
        return;
    };

    let x_bounds = (-10.0, 20.0);
    let y_bounds = (-5.0, 15.0);
    let (x, y, vals) = lattice_points(25_000, x_bounds, y_bounds);
    let (nx, ny) = (64, 48);

    // 1. Count and Any: exact parity on quantization lattice including both edges.
    for agg in [DatashadeAgg::Count, DatashadeAgg::Any] {
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range: Some(x_bounds),
            y_range: Some(y_bounds),
            agg,
            ..DatashadeConfig::default()
        };
        let cpu = aggregate_points(&x, &y, None, &cfg).unwrap();
        let gpu = aggregate_points_with_binner(&x, &y, None, &cfg, Some(&binner)).unwrap();
        assert_eq!(gpu.total_binned, cpu.total_binned, "agg={agg}");
        assert_eq!(gpu.counts, cpu.counts, "agg={agg}");
        assert_eq!(gpu.values.len(), cpu.values.len());
        for (i, (g, c)) in gpu.values.iter().zip(cpu.values.iter()).enumerate() {
            assert_eq!(g.is_nan(), c.is_nan(), "agg={agg} cell={i}");
            if g.is_finite() {
                assert_eq!(*g, *c, "agg={agg} cell={i}");
            }
        }
    }

    // 2. Min and Max: exact value equality for f32 input (Section 6.2 requirement).
    for agg in [DatashadeAgg::Min, DatashadeAgg::Max] {
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range: Some(x_bounds),
            y_range: Some(y_bounds),
            agg,
            ..DatashadeConfig::default()
        };
        let cpu = aggregate_points(&x, &y, Some(&vals), &cfg).unwrap();
        let gpu = aggregate_points_with_binner(&x, &y, Some(&vals), &cfg, Some(&binner)).unwrap();
        assert_eq!(gpu.total_binned, cpu.total_binned, "agg={agg}");
        assert_eq!(gpu.counts, cpu.counts, "agg={agg}");
        for (i, (g, c)) in gpu.values.iter().zip(cpu.values.iter()).enumerate() {
            assert_eq!(g.is_nan(), c.is_nan(), "agg={agg} cell={i}");
            if g.is_finite() {
                assert_eq!(
                    *g as f32, *c as f32,
                    "Min/Max exact f32 mismatch for agg={agg} cell={i}: gpu={g} cpu={c}"
                );
            }
        }
    }

    // 3. Sum, Mean, Std: bounded within Section 6.2 quantization tolerances.
    let finite_vals: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    let val_span = finite_vals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - finite_vals.iter().copied().fold(f64::INFINITY, f64::min);

    for agg in [DatashadeAgg::Sum, DatashadeAgg::Mean, DatashadeAgg::Std] {
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range: Some(x_bounds),
            y_range: Some(y_bounds),
            agg,
            ..DatashadeConfig::default()
        };
        let cpu = aggregate_points(&x, &y, Some(&vals), &cfg).unwrap();
        let gpu = aggregate_points_with_binner(&x, &y, Some(&vals), &cfg, Some(&binner)).unwrap();
        assert_eq!(gpu.total_binned, cpu.total_binned, "agg={agg}");
        assert_eq!(gpu.counts, cpu.counts, "agg={agg}");
        for (i, (&g, &c)) in gpu.values.iter().zip(cpu.values.iter()).enumerate() {
            assert_eq!(g.is_nan(), c.is_nan(), "agg={agg} cell={i}");
            if g.is_finite() {
                let err = (g - c).abs();
                let tol = match agg {
                    DatashadeAgg::Mean => val_span * 2.0_f64.powi(-24),
                    DatashadeAgg::Sum => (gpu.counts[i] as f64) * val_span * 2.0_f64.powi(-24),
                    DatashadeAgg::Std => val_span * 2.0_f64.powi(-19),
                    _ => 0.0,
                };
                assert!(
                    err <= tol,
                    "agg={agg} cell={i}: gpu={g} cpu={c} err={err} > tol={tol}"
                );
            }
        }
    }

    // 4. RetainedPointCloud::rebin across zoom window on GPU matches CPU.
    let cloud = RetainedPointCloud::new(
        Arc::from(x.as_slice()),
        Arc::from(y.as_slice()),
        None,
        ScaleKind::Linear,
        ScaleKind::Linear,
        DatashadeAgg::Count,
    )
    .unwrap();
    let zoom = ((-2.0, 12.0), (0.0, 10.0));
    let zoom_cfg = DatashadeConfig {
        nx: 40,
        ny: 30,
        agg: DatashadeAgg::Count,
        ..DatashadeConfig::default()
    };
    let gpu_zoom = cloud.rebin(Some(&binner), zoom, &zoom_cfg).unwrap();
    let cpu_zoom = cloud.rebin(None, zoom, &zoom_cfg).unwrap();
    // Counts conserve across zoom; total difference <= small boundary tolerance
    assert_eq!(gpu_zoom.x_bounds, zoom.0);
    assert_eq!(gpu_zoom.y_bounds, zoom.1);
    assert_eq!(gpu_zoom.counts.len(), cpu_zoom.counts.len());
    assert!(
        gpu_zoom.total_binned.abs_diff(cpu_zoom.total_binned) <= 2,
        "gpu={} cpu={}",
        gpu_zoom.total_binned,
        cpu_zoom.total_binned
    );

    // 5. Unsupported jobs return Ok(None) cleanly without panicking.
    let pts_dummy = [[0u32, 0u32]];
    let zero_span_job = FixedPointJob {
        points_q: &pts_dummy,
        values_q: None,
        q_lo: [0, 0],
        q_span: [0, 100],
        dims: [10, 10],
        agg: DatashadeAgg::Count,
        val_range: (0.0, 1.0),
    };
    assert!(binner.bin(&zero_span_job).unwrap().is_none());

    let missing_vals_job = FixedPointJob {
        points_q: &pts_dummy,
        values_q: None,
        q_lo: [0, 0],
        q_span: [100, 100],
        dims: [10, 10],
        agg: DatashadeAgg::Sum,
        val_range: (0.0, 1.0),
    };
    assert!(binner.bin(&missing_vals_job).unwrap().is_none());

    // Oversized Std point count (> 2^24) returns Ok(None) cleanly.
    let huge_pts = vec![[0u32, 0u32]; MAX_GPU_STD_POINTS + 1];
    let huge_vals = vec![0u32; MAX_GPU_STD_POINTS + 1];
    let oversized_std_job = FixedPointJob {
        points_q: &huge_pts,
        values_q: Some(&huge_vals),
        q_lo: [0, 0],
        q_span: [100, 100],
        dims: [10, 10],
        agg: DatashadeAgg::Std,
        val_range: (0.0, 1.0),
    };
    assert!(binner.bin(&oversized_std_job).unwrap().is_none());
}

#[test]
fn gpu_slice_renderer_matches_cpu_and_uses_lru_prefetch_cache() {
    let Ok(mut renderer) = GpuSliceRenderer::shared() else {
        return;
    };
    let spec = FigureSpec::subplots(1, 1);
    let (nt, nz, ny, nx) = (2usize, 8usize, 16usize, 16usize);
    let mut data = Vec::with_capacity(nt * nz * ny * nx);
    for t in 0..nt {
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let v = 1.0 + (t * 200 + z * 25 + y * 2 + x) as f32;
                    data.push(v);
                }
            }
        }
    }

    let mut cube = ImageCubeLayer {
        data: Arc::from(data),
        dims: [nt as u32, nz as u32, ny as u32, nx as u32],
        extent: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        view: SliceView {
            axis: SliceAxis::Z,
            index: 3,
            time: 0,
        },
        map: ScalarMap {
            colormap: "Viridis".into(),
            norm: ColorNorm::Linear,
            vmin: None,
            vmax: None,
        },
        interpolation: Interpolation::Nearest,
        common: LayerCommon::default(),
    };

    // Linear norm GPU vs CPU within 1/255 per channel.
    let gpu_img = renderer.render_slice_rgba(&spec, &cube, 32, 32).unwrap();
    let cpu_img = render_slice_cpu_rgba(&spec, &cube, 32, 32).unwrap();
    assert_eq!(gpu_img.pixels.len(), cpu_img.pixels.len());
    for (i, (&g, &c)) in gpu_img.pixels.iter().zip(cpu_img.pixels.iter()).enumerate() {
        assert!(
            g.abs_diff(c) <= 1,
            "Linear slice pixel diff at byte {i}: gpu={g} cpu={c}"
        );
    }

    // Neighbor z=4 was prefetched on the first render; scrubbing to z=4 and back to z=3
    // does not re-upload z=3 or z=4.
    let uploads_after_first = renderer.upload_count();
    cube.view.index = 4;
    let _ = renderer.render_slice_rgba(&spec, &cube, 32, 32).unwrap();
    // Only z=6 needed prefetching (z=2,3,4,5 were already resident!).
    assert!(renderer.upload_count() <= uploads_after_first + 1);
    let uploads_before_back = renderer.upload_count();
    cube.view.index = 3;
    let _ = renderer.render_slice_rgba(&spec, &cube, 32, 32).unwrap();
    assert_eq!(
        renderer.upload_count(),
        uploads_before_back,
        "scrubbing back to resident plane must perform zero uploads"
    );

    // Log norm GPU vs CPU within 1/255 per channel.
    cube.map.norm = ColorNorm::Log;
    let gpu_log = renderer.render_slice_rgba(&spec, &cube, 32, 32).unwrap();
    let cpu_log = render_slice_cpu_rgba(&spec, &cube, 32, 32).unwrap();
    for (i, (&g, &c)) in gpu_log.pixels.iter().zip(cpu_log.pixels.iter()).enumerate() {
        assert!(
            g.abs_diff(c) <= 1,
            "Log slice pixel diff at byte {i}: gpu={g} cpu={c}"
        );
    }

    // Non-Linear/Log norm (Power) uses CPU fallback and is byte-identical.
    cube.map.norm = ColorNorm::Power { gamma: 0.5 };
    let gpu_pow = renderer.render_slice_rgba(&spec, &cube, 32, 32).unwrap();
    let cpu_pow = render_slice_cpu_rgba(&spec, &cube, 32, 32).unwrap();
    assert_eq!(gpu_pow.pixels, cpu_pow.pixels);
}
