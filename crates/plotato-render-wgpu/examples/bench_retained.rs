use std::time::Instant;

use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, Interpolation, RenderOptions, SeriesSpec,
};
use plotato_layout::solve_layout;
use plotato_render_wgpu::RetainedGpuScene;
use plotato_style::{Color, LineStyle, MarkerShape};

fn bench_case<F>(name: &str, mut fig: FigureSpec, mut mutate: F)
where
    F: FnMut(&mut FigureSpec, usize),
{
    let layout = solve_layout(&fig).unwrap();
    let opts = RenderOptions::quality(200.0);
    let t_build = Instant::now();
    let retained = RetainedGpuScene::build(&fig, &layout, &opts).unwrap();
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    // Warmup
    let _ = retained
        .render_interactive(&fig, 110.0, false, true)
        .unwrap();

    let reps = 20usize;
    let mut times = Vec::with_capacity(reps);
    for i in 0..reps {
        mutate(&mut fig, i);
        let t0 = Instant::now();
        let _ = retained
            .render_interactive(&fig, 110.0, false, true)
            .unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let med = times[reps / 2];
    let min = times[0];
    println!(
        "{name:30} | build {build_ms:6.2} ms | pan/orbit median {med:5.2} ms (min {min:5.2} ms -> {:4.0} FPS)",
        1000.0 / med
    );
}

fn main() {
    // 1. 3-col line(1000)
    {
        let mut fig = FigureSpec::subplots(1, 3);
        let x: Vec<f64> = (0..1000).map(|i| i as f64 / 999.0).collect();
        let y: Vec<f64> = x.iter().map(|&v| (v * 12.0).sin()).collect();
        fig.add_line(0, x, y, None).unwrap();
        bench_case("3-col line(1000)", fig, |f, i| {
            let s = 0.01 * i as f64;
            f.axes[0].config.xlim = Some((s, 1.0 + s));
            f.axes[0].config.ylim = Some((-1.1 + s * 0.2, 1.1 + s * 0.2));
        });
    }

    // 2. 3-col imshow(1000x1000)
    {
        let mut fig = FigureSpec::subplots(1, 3);
        let n = 1000usize;
        let data: Vec<f64> = (0..n * n)
            .map(|k| ((k % n) as f64 * 0.01).sin() * ((k / n) as f64 * 0.01).cos())
            .collect();
        fig.axes[0].add_series(SeriesSpec::Image {
            data,
            nrows: n,
            ncols: n,
            extent: None,
            colormap: "viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        bench_case("3-col imshow(1000x1000)", fig, |f, i| {
            let s = 5.0 * i as f64;
            f.axes[0].config.xlim = Some((s, 800.0 + s));
            f.axes[0].config.ylim = Some((s, 800.0 + s));
        });
    }

    // 3. 3-col contourf(1000x1000)
    {
        let mut fig = FigureSpec::subplots(1, 3);
        let n = 1000usize;
        let gx: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let gy = gx.clone();
        let mut z = Vec::with_capacity(n * n);
        for &y in &gy {
            for &x in &gx {
                z.push(x.sin() * y.cos());
            }
        }
        fig.axes[0].add_series(SeriesSpec::Contour {
            x: gx,
            y: gy,
            z,
            nrows: n,
            ncols: n,
            levels: (0..10).map(|i| -1.0 + 2.0 * i as f64 / 9.0).collect(),
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "viridis".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        bench_case("3-col contourf(1000x1000)", fig, |f, i| {
            let s = 0.05 * i as f64;
            f.axes[0].config.xlim = Some((-2.5 + s, 2.5 + s));
            f.axes[0].config.ylim = Some((-2.5 + s, 2.5 + s));
        });
    }

    // 4. 3-col scatter(100k)
    {
        let mut fig = FigureSpec::subplots(1, 3);
        let n = 100_000usize;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut seed = 123456789u64;
        for _ in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            x.push(((seed >> 33) as f64) / ((1u64 << 31) as f64));
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            y.push(((seed >> 33) as f64) / ((1u64 << 31) as f64));
        }
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x,
            y,
            sizes: vec![9.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.7,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        bench_case("3-col scatter(100k)", fig, |f, i| {
            let s = 0.01 * i as f64;
            f.axes[0].config.xlim = Some((0.1 + s, 0.8 + s));
            f.axes[0].config.ylim = Some((0.1 + s, 0.8 + s));
        });
    }

    // 5. 3-col line(100k) random non-monotonic
    {
        let mut fig = FigureSpec::subplots(1, 3);
        let n = 100_000usize;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut seed = 987654321u64;
        for _ in 0..n {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            x.push(((seed >> 33) as f64) / ((1u64 << 31) as f64));
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            y.push(((seed >> 33) as f64) / ((1u64 << 31) as f64));
        }
        fig.axes[0].add_series(SeriesSpec::Line {
            x,
            y,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 0.6,
            step: plotato_core::StepMode::None,
            label: None,
            zorder: 2,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        bench_case("3-col line(100k) random", fig, |f, i| {
            let s = 0.01 * i as f64;
            f.axes[0].config.xlim = Some((0.1 + s, 0.8 + s));
            f.axes[0].config.ylim = Some((0.1 + s, 0.8 + s));
        });
    }

    // 6. surface3d(1000x1000) orbit
    {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
        let n = 1000usize;
        let gx: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let gy = gx.clone();
        let mut z = Vec::with_capacity(n * n);
        for &y in &gy {
            for &x in &gx {
                z.push(x.sin() * y.cos());
            }
        }
        fig.axes[0].add_series(SeriesSpec::Surface3D {
            x: gx,
            y: gy,
            z,
            nrows: n,
            ncols: n,
            colormap: "viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            wireframe: false,
            label: None,
            vertex_colors: None,
        });
        bench_case("surface3d(1000x1000) orbit", fig, |f, i| {
            if let AxesProjection::ThreeD(cam) = &mut f.axes[0].projection {
                cam.azim_deg = -45.0 + 3.0 * i as f64;
                cam.elev_deg = 25.0 + 0.5 * i as f64;
            }
        });
    }

    // 7. Globe3D orbit
    {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#D8EAF6").unwrap(),
            land_color: Color::from_hex("#EDEAE2").unwrap(),
            show_borders: true,
            show_rivers: true,
        };
        bench_case("Globe3D (borders+rivers) orbit", fig, |f, i| {
            if let AxesProjection::Globe3D { camera, .. } = &mut f.axes[0].projection {
                camera.azim_deg = -30.0 + 4.0 * i as f64;
                camera.elev_deg = 20.0 + 0.5 * i as f64;
            }
        });
    }

    // 8. Native Rust FITS WCS (1000x1000 18° rotated) pan+zoom with live curved celestial grid
    {
        let mut fig = FigureSpec::subplots(1, 1);
        let theta = 18.0_f64.to_radians();
        let sc = 0.004;
        fig.axes[0].projection = AxesProjection::Wcs(plotato_core::WcsSpec {
            projection: plotato_core::WcsProjection::Tan,
            crpix: [500.0, 500.0],
            crval: [180.0, 30.0],
            cd: [
                [-sc * theta.cos(), sc * theta.sin()],
                [sc * theta.sin(), sc * theta.cos()],
            ],
            ..Default::default()
        });
        let n = 1000usize;
        let data: Vec<f64> = (0..n * n)
            .map(|k| {
                let x = (k % n) as f64 - 500.0;
                let y = (k / n) as f64 - 500.0;
                (-(x * x + y * y) / (2.0 * 95.0 * 95.0)).exp()
            })
            .collect();
        fig.axes[0].add_series(SeriesSpec::Image {
            data,
            nrows: n,
            ncols: n,
            extent: None,
            colormap: "viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        bench_case("WCS FITS (1000x1000 rot) pan", fig, |f, i| {
            let s = 8.0 * i as f64;
            f.axes[0].config.xlim = Some((50.0 + s, 750.0 + s));
            f.axes[0].config.ylim = Some((50.0 + s, 750.0 + s));
        });
    }
}
