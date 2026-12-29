#![cfg(feature = "wgpu")]

use std::sync::Arc;

use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, GeoProjection, IsosurfaceLayer, LayerColor, LayerCommon,
    LayerSpec, MeshLayer, PointsLayer, PolarConfig, RenderOptions, ScalarGrid3, ScalarMap,
    SeriesSpec, Shading, StepMode, VolumeLayer, VolumeMode, WireStyle,
};
use plotato_layout::solve_layout;
use plotato_render_wgpu::{RetainedGpuScene, is_gpu_unavailable_error, render_rgba};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

#[test]
fn scene3d_gpu_benchmark_covers_mesh_points_volume_and_isosurface_layers() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.size_in = Some((8.0, 4.0));

    let mut grid_vals = Vec::with_capacity(64);
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                let dx = x as f32 / 3.0 - 0.5;
                let dy = y as f32 / 3.0 - 0.5;
                let dz = z as f32 / 3.0 - 0.5;
                grid_vals.push(1.0 - (dx * dx + dy * dy + dz * dz).sqrt() * 2.0);
            }
        }
    }
    let grid = ScalarGrid3::from_vec(grid_vals, [4, 4, 4], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);

    // Panel 0: Mesh + Points + Isosurface
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series
            .push(SeriesSpec::Layer(Box::new(LayerSpec::Mesh(MeshLayer {
                positions: Arc::from([
                    [0.0f32, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.5, 1.0, 0.5],
                    [0.5, 0.2, 1.0],
                ]),
                indices: Arc::from([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]]),
                normals: None,
                color: LayerColor::Mapped {
                    values: Arc::from([0.0f32, 0.3, 0.7, 1.0]),
                    map: ScalarMap::default(),
                },
                shading: Shading::Smooth,
                wireframe: Some(WireStyle {
                    color: Color::BLACK,
                    width_pt: 0.8,
                    alpha: 0.8,
                }),
                common: LayerCommon::default(),
            }))));
        ax.series.push(SeriesSpec::Layer(Box::new(LayerSpec::Points(
            PointsLayer {
                positions: Arc::from([[0.2f32, 0.2, 0.2], [0.8, 0.8, 0.8]]),
                color: LayerColor::Solid {
                    color: Color::from_hex("#ef4444").unwrap(),
                },
                radius_pt: 4.0,
                radii_pt: Some(Arc::from([3.0f32, 5.0])),
                common: LayerCommon::default(),
            },
        ))));
        ax.series
            .push(SeriesSpec::Layer(Box::new(LayerSpec::Isosurface(
                IsosurfaceLayer {
                    data: grid.clone(),
                    levels: vec![0.35],
                    color: LayerColor::Mapped {
                        values: Arc::from([0.35f32]),
                        map: ScalarMap::default(),
                    },
                    shading: Shading::Flat,
                    common: LayerCommon::default(),
                },
            ))));
    }

    // Panel 1: Volume (Shaded)
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Layer(Box::new(LayerSpec::Volume(
            VolumeLayer {
                data: grid,
                map: ScalarMap::default(),
                opacity: vec![[0.0, 0.0], [0.5, 0.4], [1.0, 0.9]],
                mode: VolumeMode::Shaded,
                quality: 1.5,
                common: LayerCommon::default(),
            },
        ))));
    }

    let layout = solve_layout(&fig).unwrap();
    let opts = RenderOptions::quality(72.0);
    let retained = match RetainedGpuScene::build(&fig, &layout, &opts) {
        Ok(r) => r,
        Err(e) if is_gpu_unavailable_error(&e) => return,
        Err(e) => panic!("RetainedGpuScene::build failed: {e:?}"),
    };

    for msaa in [false, true] {
        match retained.benchmark_scene3d_gpu_pass_ms(&fig, 72.0, msaa) {
            Ok(ms) => assert!(ms.is_finite() && ms >= 0.0),
            Err(e) if is_gpu_unavailable_error(&e) => return,
            Err(e) => panic!("benchmark_scene3d_gpu_pass_ms(msaa={msaa}) failed: {e:?}"),
        }
    }

    // Also render full RGBA frame through GPU pipeline
    match render_rgba(&fig, 72.0) {
        Ok(img) => {
            assert!(img.width > 50 && img.height > 50);
            let first = &img.pixels[0..4];
            assert!(
                img.pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|px| px.as_slice() != first),
                "GPU rendered 3D scene must not be blank"
            );
        }
        Err(e) if is_gpu_unavailable_error(&e) => {}
        Err(e) => panic!("unexpected render_rgba error on 3D layers: {e:?}"),
    }
}

#[test]
fn polar_and_geo_basic_series_cover_all_variants_in_wgpu() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.size_in = Some((10.0, 5.0));

    // Panel 0: Polar with Line (step + markers), Scatter (c_values + edge), Bar (bottoms + hatch), FillBetween, ErrorBar
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            ..PolarConfig::default()
        };
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            y: vec![1.0, 2.5, 1.8, 3.2, 2.1, 1.4],
            color: Color::from_hex("#2563eb").unwrap(),
            linewidth: 1.4,
            linestyle: LineStyle::Dashed,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Diamond,
            markersize: 5.0,
            markerfacecolor: Some(Color::WHITE),
            markeredgecolor: Some(Color::from_hex("#2563eb").unwrap()),
            markeredgewidth: Some(1.0),
            alpha: 0.9,
            label: Some("PLine".into()),
            zorder: 2,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.series.push(SeriesSpec::Scatter {
            x: vec![0.5, 2.5, 4.5],
            y: vec![2.0, 3.5, 2.8],
            sizes: vec![28.0, 36.0, 24.0],
            color: Color::from_hex("#dc2626").unwrap(),
            c_values: Some(vec![0.1, 0.5, 0.9]),
            colormap: Some("Plasma".into()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::Star,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.95,
            label: Some("PScat".into()),
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
        ax.series.push(SeriesSpec::Bar {
            positions: vec![0.8, 2.2, 3.8],
            heights: vec![1.5, 2.0, 1.2],
            bottoms: Some(vec![0.5, 0.4, 0.6]),
            width: 0.4,
            horizontal: false,
            color: Color::from_hex("#16a34a").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.7,
            label: Some("PBar".into()),
            category_labels: None,
            hatch: HatchPattern::Slash,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.5, 3.0, 4.5],
            y1: vec![0.5, 0.8, 0.6, 0.7],
            y2: vec![1.5, 2.0, 1.6, 1.8],
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.35,
            edgecolor: Some(Color::from_hex("#1d4ed8").unwrap()),
            edgewidth: 0.6,
            label: None,
            hatch: HatchPattern::None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![1.2, 3.2],
            y: vec![2.4, 2.9],
            xerr: Some(vec![0.15, 0.15]),
            yerr: Some(vec![0.4, 0.5]),
            xerr_low: Some(vec![0.15, 0.15]),
            yerr_low: Some(vec![0.4, 0.5]),
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#475569").unwrap()),
            linewidth: 1.0,
            elinewidth: Some(1.0),
            capsize: 3.0,
            capthick: Some(1.0),
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 4,
        });
    }

    // Panel 1: Geo with antimeridian-crossing Line + markers, Scatter c_values, FillBetween, ErrorBar
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Robinson);
        ax.series.push(SeriesSpec::Line {
            x: vec![160.0, 175.0, -170.0, -150.0, -70.0, 10.0],
            y: vec![20.0, 25.0, 22.0, 15.0, 40.0, 48.0],
            color: Color::from_hex("#2563eb").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Square,
            markersize: 4.5,
            markerfacecolor: Some(Color::WHITE),
            markeredgecolor: Some(Color::BLACK),
            markeredgewidth: Some(0.8),
            alpha: 1.0,
            label: Some("Pacific".into()),
            zorder: 2,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.series.push(SeriesSpec::Scatter {
            x: vec![-100.0, 0.0, 100.0],
            y: vec![-20.0, 10.0, 35.0],
            sizes: vec![24.0, 36.0, 28.0],
            color: Color::from_hex("#ef4444").unwrap(),
            c_values: Some(vec![1.0, 2.0, 3.0]),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(4.0),
            marker: MarkerShape::TriangleUp,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.9,
            label: Some("GeoPts".into()),
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![-40.0, 0.0, 40.0],
            y1: vec![-15.0, -10.0, -15.0],
            y2: vec![15.0, 20.0, 15.0],
            color: Color::from_hex("#bbf7d0").unwrap(),
            alpha: 0.4,
            edgecolor: Some(Color::from_hex("#15803d").unwrap()),
            edgewidth: 0.6,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
    }

    match render_rgba(&fig, 72.0) {
        Ok(img) => {
            assert!(img.width > 100 && img.height > 100);
            let first = &img.pixels[0..4];
            assert!(
                img.pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|px| px.as_slice() != first),
                "GPU rendered polar/geo scene must not be blank"
            );
        }
        Err(e) if is_gpu_unavailable_error(&e) => {}
        Err(e) => panic!("render_rgba polar/geo failed: {e:?}"),
    }
}
