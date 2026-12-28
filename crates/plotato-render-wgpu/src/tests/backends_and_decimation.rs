use super::*;

#[test]
fn swappable_fast_vs_quality_backends() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![1.0, 3.0, 2.0, 4.0],
        Some("Line"),
    )
    .unwrap();
    fig.add_scatter(0, vec![0.5, 1.5, 2.5], vec![2.0, 2.8, 3.2], Some("Pts"))
        .unwrap();

    let fast = WgpuFastBackend;
    let quality = WgpuQualityBackend;
    assert_eq!(fast.kind(), BackendKind::WgpuFast);
    assert_eq!(fast.name(), "wgpu-fast");
    assert_eq!(quality.kind(), BackendKind::WgpuQuality);
    assert_eq!(quality.name(), "wgpu-quality");

    let opts = RenderOptions::fast(120.0);
    let out_fast = fast.render(&fig, &opts).unwrap();
    let out_quality = quality.render(&fig, &opts).unwrap();

    let RenderOutput::Png(png_fast) = out_fast else {
        panic!("expected RenderOutput::Png from WgpuFastBackend");
    };
    let RenderOutput::Png(png_quality) = out_quality else {
        panic!("expected RenderOutput::Png from WgpuQualityBackend");
    };
    assert_eq!(&png_fast[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png_quality[..8], b"\x89PNG\r\n\x1a\n");
    assert!(png_fast.len() > 200);
    assert!(png_quality.len() > 200);

    let rgba_fast = render_rgba_with_options(&fig, &RenderOptions::fast(120.0)).unwrap();
    let rgba_quality = render_rgba_with_options(&fig, &RenderOptions::quality(120.0)).unwrap();
    assert_eq!(rgba_fast.width, rgba_quality.width);
    assert_eq!(rgba_fast.height, rgba_quality.height);
    assert!(count_non_bg_pixels(&rgba_fast, [255, 255, 255, 255]) > 300);
    assert!(count_non_bg_pixels(&rgba_quality, [255, 255, 255, 255]) > 300);

    // Caller-supplied RenderOptions fields are preserved by both backends
    let custom_opts = RenderOptions {
        dpi: 120.0,
        msaa: false,
        decimate_lines: false,
        instanced_markers: false,
    };
    assert_eq!(normalize_render_options(&fig, &custom_opts), custom_opts);

    let fallback_dpi_opts = RenderOptions {
        dpi: f64::NAN,
        msaa: true,
        decimate_lines: false,
        instanced_markers: false,
    };
    assert_eq!(
        normalize_render_options(&fig, &fallback_dpi_opts),
        RenderOptions {
            dpi: fig.dpi,
            msaa: true,
            decimate_lines: false,
            instanced_markers: false,
        }
    );

    let RenderOutput::Png(custom_fast) = fast.render(&fig, &custom_opts).unwrap() else {
        panic!("expected RenderOutput::Png");
    };
    let RenderOutput::Png(custom_quality) = quality.render(&fig, &custom_opts).unwrap() else {
        panic!("expected RenderOutput::Png");
    };
    assert_eq!(custom_fast, custom_quality);
}

#[test]
fn gpu_instanced_10k_scatter_single_draw_call_and_zero_poly_tessellation() {
    let mut fig_empty = FigureSpec::subplots(1, 1);
    fig_empty
        .axes_mut(0)
        .unwrap()
        .set_xlim(0.0, 1.0)
        .set_ylim(0.0, 1.0);
    let layout_empty = solve_layout(&fig_empty).unwrap();
    let cache_empty =
        SceneCache::build_with_options(&fig_empty, &layout_empty, &RenderOptions::fast(120.0))
            .unwrap();

    let n = 10_000usize;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| 0.5 + 0.4 * ((i as f64 * 0.037).sin()))
        .collect();
    let cs: Vec<f64> = xs.clone();

    let mut fig = FigureSpec::subplots(1, 1);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
        ax.add_series(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![12.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            c_values: Some(cs),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::Diamond,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.4,
            alpha: 0.85,
            label: Some("10k".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    let opts = RenderOptions::fast(120.0);
    let cache = SceneCache::build_with_options(&fig, &layout, &opts).unwrap();

    // Zero CPU polygon tessellation for scatter points!
    assert_eq!(cache.vertices_2d.len(), cache_empty.vertices_2d.len());
    assert_eq!(cache.marker_instances.len(), n);
    let marker_batches: Vec<_> = cache
        .items
        .iter()
        .filter_map(|it| match it {
            SceneItem::BatchMarkers(bm) => Some(bm),
            _ => None,
        })
        .collect();
    assert_eq!(marker_batches.len(), 1);
    assert_eq!(marker_batches[0].instance_range, 0..(n as u32));

    let img = cache.render_rgba_with_msaa(120.0, opts.msaa).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 1500);

    // Also test all 9 SDF marker shapes under instanced mode (1x and 4x MSAA)
    let mut fig_shapes = FigureSpec::subplots(1, 1);
    let shapes = [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::Diamond,
        MarkerShape::TriangleUp,
        MarkerShape::TriangleDown,
        MarkerShape::Plus,
        MarkerShape::Cross,
        MarkerShape::Star,
        MarkerShape::Hexagon,
    ];
    let ax_s = fig_shapes.axes_mut(0).unwrap();
    for (i, &shape) in shapes.iter().enumerate() {
        ax_s.add_series(SeriesSpec::Scatter {
            x: vec![i as f64],
            y: vec![1.0],
            sizes: vec![64.0],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: shape,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.8,
            alpha: 1.0,
            label: None,
            zorder: i as i32,
            source_len: None,
            source_indices: None,
        });
    }
    let img_1x = render_rgba_with_options(&fig_shapes, &RenderOptions::fast(100.0)).unwrap();
    let img_4x = render_rgba_with_options(&fig_shapes, &RenderOptions::quality(100.0)).unwrap();
    assert!(count_non_bg_pixels(&img_1x, [255, 255, 255, 255]) > 400);
    assert!(count_non_bg_pixels(&img_4x, [255, 255, 255, 255]) > 400);
}

#[test]
fn decimate_100k_line_preserves_spikes_and_reduces_vertices() {
    let n = 100_000usize;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let mut ys: Vec<f64> = vec![0.0; n];
    // Inject a sharp spike in the middle and a sharp trough near 0.75
    ys[n / 2] = 10.0;
    ys[(3 * n) / 4] = -10.0;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, xs, ys, Some("100k")).unwrap();
    let layout = solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;
    let dpi = 120.0;
    let plot_width_px = pt_to_px(pb.width, dpi).ceil() as usize;

    let cache_dec =
        SceneCache::build_with_options(&fig, &layout, &RenderOptions::fast(dpi)).unwrap();
    let cache_full = SceneCache::build_with_options(
        &fig,
        &layout,
        &RenderOptions {
            dpi,
            msaa: false,
            decimate_lines: false,
            instanced_markers: true,
        },
    )
    .unwrap();

    // Decimated vertex buffer is orders of magnitude smaller than 100k full polyline (~400k verts)
    assert!(
        cache_dec.vertices_2d.len() < plot_width_px * 16 + 200,
        "expected decimated vertices << {}, got {}",
        plot_width_px * 16 + 200,
        cache_dec.vertices_2d.len()
    );
    assert!(cache_full.vertices_2d.len() > 200_000);

    let img = cache_dec.render_rgba_with_msaa(dpi, false).unwrap();
    // Verify the sharp upward spike at y=10 near the top of plot_box is rendered!
    let cx = pt_to_px(pb.center_x(), dpi).round() as u32;
    let top_y = pt_to_px(pb.y + 4.0, dpi).round() as u32;
    let bot_y = pt_to_px(pb.y + pb.height * 0.35, dpi).round() as u32;
    let mut spike_px = 0usize;
    for py in top_y..=bot_y {
        for px in (cx.saturating_sub(4))..=(cx + 4).min(img.width - 1) {
            let idx = ((py * img.width + px) * 4) as usize;
            if img.pixels[idx] < 230 || img.pixels[idx + 1] < 230 || img.pixels[idx + 2] < 230 {
                spike_px += 1;
            }
        }
    }
    assert!(
        spike_px > 5,
        "expected min/max decimation to preserve vertical spike, found {spike_px} px"
    );
}

#[test]
fn polar_geo_robinson_and_globe3d_render_cleanly() {
    use plotato_core::GeoProjection;
    use std::f64::consts::TAU;

    let mut fig = FigureSpec::subplots(1, 3).with_suptitle("Polar, Geo & Globe3D");

    // 0: Polar
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar");
        let th: Vec<f64> = (0..=64).map(|i| TAU * (i as f64 / 64.0)).collect();
        let r: Vec<f64> = th.iter().map(|&t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
        ax.add_series(SeriesSpec::FillBetween {
            x: th.clone(),
            y1: vec![0.2; th.len()],
            y2: r.clone(),
            color: Color::from_hex("#2b5b84").unwrap(),
            alpha: 0.25,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 0,
        });
        ax.add_series(SeriesSpec::Line {
            x: th,
            y: r,
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.add_series(SeriesSpec::Bar {
            positions: vec![0.5, 2.0, 4.0],
            heights: vec![0.8, 1.2, 0.6],
            bottoms: None,
            width: 0.35,
            horizontal: false,
            color: Color::from_hex("#c85a32").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.6,
            label: None,
            category_labels: None,
            hatch: HatchPattern::None,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI],
            y: vec![1.5, 1.0, 0.5],
            sizes: vec![24.0],
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
    }

    // 1: Geo Robinson
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#cde5f5").unwrap()),
            land_color: Some(Color::from_hex("#d9d2c5").unwrap()),
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        ax.set_title("Robinson Map");
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -0.1, 139.7],
            y: vec![40.7, 51.5, 35.7],
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            step: StepMode::None,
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
        ax.add_series(SeriesSpec::Scatter {
            x: vec![-74.0, -0.1, 139.7, 151.2],
            y: vec![40.7, 51.5, 35.7, -33.9],
            sizes: vec![28.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Star,
            edgecolor: Some(Color::WHITE),
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
        ax.add_series(SeriesSpec::Quiver {
            x: vec![-30.0, 60.0],
            y: vec![15.0, -15.0],
            u: vec![10.0, -10.0],
            v: vec![5.0, 8.0],
            color: Color::from_hex("#2a7b76").unwrap(),
            scale: None,
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 4,
        });
    }

    // 2: Globe3D (Hardware Z-buffer)
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 20.0,
                azim_deg: 15.0,
                distance: 2.2,
                fov_deg: 38.0,
                orthographic: false,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#4a89bd").unwrap(),
            land_color: Color::from_hex("#87a96b").unwrap(),
            show_borders: false,
            show_rivers: false,
        };
        ax.set_title("3D Globe");
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, 15.0, -74.0],
            y: vec![51.5, 48.0, 40.7],
            sizes: vec![36.0],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -40.0, 0.0, 30.0],
            y: vec![40.7, 48.0, 51.5, 30.0],
            label: None,
            color: Color::from_hex("#d4a03c").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    let img = render_rgba_with_options(&fig, &RenderOptions::fast(110.0)).unwrap();
    for al in &layout.axes {
        let pb = al.plot_box;
        let x0 = pt_to_px(pb.x, 110.0).floor() as u32;
        let y0 = pt_to_px(pb.y, 110.0).floor() as u32;
        let x1 = (pt_to_px(pb.right(), 110.0).ceil() as u32).min(img.width);
        let y1 = (pt_to_px(pb.bottom(), 110.0).ceil() as u32).min(img.height);
        let mut non_white = 0usize;
        for py in y0..y1 {
            for px in x0..x1 {
                let idx = ((py * img.width + px) * 4) as usize;
                if img.pixels[idx] < 250 || img.pixels[idx + 1] < 250 || img.pixels[idx + 2] < 250 {
                    non_white += 1;
                }
            }
        }
        assert!(
            non_white > 400,
            "subplot {} appears empty (non_white={non_white})",
            al.axes_id
        );
    }
}
