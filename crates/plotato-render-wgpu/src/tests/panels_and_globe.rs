use super::*;

#[test]
fn twin_axes_panels_hexbin_stem_pie_streamplot_patches_and_mathtext() {
    use plotato_core::{AxesSpec, ColorNorm, GridCell, PanelSpec, PatchSpec};

    let mut fig =
        FigureSpec::subplots(2, 2).with_suptitle(r"Suite: $\alpha^2 + \beta_0 \le \infty$");

    // Subplot 0: twin_x + twin_y + panel + mathtext + ColorNorm::Log colorbar
    {
        let mut tx = AxesSpec::new(
            100,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx.set_ylabel(r"Twin Y ($\mu$m)");
        tx.add_line(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![100.0, 250.0, 180.0, 400.0],
            Some("TwinX"),
            &Theme::ultraplot(),
        );

        let mut ty = AxesSpec::new(
            101,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ty.set_xlabel("Top X");
        ty.add_line(
            vec![10.0, 20.0, 30.0],
            vec![1.0, 2.0, 1.5],
            Some("TwinY"),
            &Theme::ultraplot(),
        );

        let mut panel_ax = AxesSpec::new(
            102,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        panel_ax.set_xlabel("Hist");
        panel_ax.add_histogram(
            vec![0.5, 1.0, 1.1, 1.5, 2.0, 2.2, 2.8],
            4,
            None,
            &Theme::ultraplot(),
        );

        let ax = fig.axes_mut(0).unwrap();
        ax.set_title(r"$\Delta E$ & Twins")
            .set_xlabel(r"$x_0$ (m)")
            .set_ylabel(r"$\gamma$ (s$^{-1}$)");
        ax.add_line(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 2.5, 1.8, 3.2],
            Some("Main"),
            &Theme::ultraplot(),
        );
        ax.twin_x = Some(Box::new(tx));
        ax.twin_y = Some(Box::new(ty));
        ax.panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 32.0,
            pad_pt: 6.0,
            axes: Box::new(panel_ax),
            share: true,
        });
    }

    // Subplot 1: HexBin with ColorNorm::Log + Log colorbar
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("HexBin LogNorm");
        ax.config.color_norm = ColorNorm::Log;
        let mut hx = Vec::new();
        let mut hy = Vec::new();
        for i in 0..400 {
            let t = i as f64 * 0.13;
            hx.push((t.sin() * (i as f64 / 400.0)) * 2.0);
            hy.push((t.cos() * (i as f64 / 400.0)) * 2.0);
        }
        ax.add_series(SeriesSpec::HexBin {
            x: hx,
            y: hy,
            gridsize: 8,
            colormap: "Fire".into(),
            vmin: Some(1.0),
            vmax: Some(20.0),
            norm: ColorNorm::Log,
            alpha: 0.95,
            label: None,
            zorder: 1,
        });
        fig.add_colorbar(
            GuideTarget::Axes(1),
            Side::Right,
            "Fire",
            1.0,
            20.0,
            Some("Count"),
        );
    }

    // Subplot 2: Stem + all 8 PatchSpec variants
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.set_title("Stem & Patches");
        ax.set_xlim(-0.5, 5.5).set_ylim(-1.0, 4.5);
        ax.add_series(SeriesSpec::Stem {
            x: vec![0.5, 1.5, 2.5, 3.5, 4.5],
            y: vec![1.2, 2.8, 1.9, 3.4, 2.1],
            baseline: 0.0,
            line_color: Color::from_hex("#2b5b84").unwrap(),
            marker_color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.3,
            markersize: 5.5,
            alpha: 1.0,
            label: Some("Stems".into()),
            zorder: 2,
        });
        ax.add_patch(PatchSpec::HLine {
            y: 2.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#7a8288").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::VLine {
            x: 2.5,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#7a8288").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Dotted,
            alpha: 0.8,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::HSpan {
            ymin: 0.2,
            ymax: 0.8,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#2a7b76").unwrap(),
            alpha: 0.15,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 1.0,
            xmax: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#d4a03c").unwrap(),
            alpha: 0.15,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: 3.0,
            y: 0.4,
            width: 0.8,
            height: 0.8,
            facecolor: Color::from_hex("#7e5a82").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Circle {
            cx: 1.0,
            cy: 3.3,
            radius: 0.45,
            facecolor: Color::from_hex("#d4a03c").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.6,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[3.8, 2.8], [4.6, 3.6], [4.2, 3.9], [3.5, 3.4]],
            facecolor: Color::from_hex("#2a7b76").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        ax.add_patch(PatchSpec::Arrow {
            x: 3.5,
            y: 3.4,
            xytext: [2.2, 3.9],
            text: Some("Peak".into()),
            color: Color::from_hex("#22252A").unwrap(),
            linewidth: 1.1,
            head_length: 4.5,
            head_width: 3.0,
            font_size: Some(8.0),
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            zorder: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
        });
    }

    // Subplot 3: Pie + StreamPlot (wait: test Pie & StreamPlot in 2 separate subplots by expanding to 2x3 or using 2 figures)
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.set_title("StreamPlot");
        let g = 10usize;
        let xs: Vec<f64> = (0..g)
            .map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64))
            .collect();
        let ys = xs.clone();
        let mut u = Vec::with_capacity(g * g);
        let mut v = Vec::with_capacity(g * g);
        for &yv in &ys {
            for &xv in &xs {
                u.push(-yv);
                v.push(xv);
            }
        }
        ax.add_series(SeriesSpec::StreamPlot {
            x: xs,
            y: ys,
            u,
            v,
            nrows: g,
            ncols: g,
            density: 0.6,
            color: None,
            colormap: Some("Viridis".into()),
            linewidth: 1.1,
            arrow_size: 1.0,
            alpha: 1.0,
            label: Some("Vortex".into()),
            zorder: 1,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            density_y: None,
            linewidth_field: None,
        });
    }

    let img = render_rgba_with_options(&fig, &RenderOptions::fast(110.0)).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 4000);
    let png = encode_png(&img).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    // Pie standalone figure
    let mut fig_pie = FigureSpec::subplots(1, 1);
    {
        let ax = fig_pie.axes_mut(0).unwrap();
        ax.set_title("Pie Chart");
        ax.add_series(SeriesSpec::Pie {
            values: vec![35.0, 25.0, 20.0, 20.0],
            labels: vec![
                "Alpha".into(),
                "Beta".into(),
                "Gamma".into(),
                "Delta".into(),
            ],
            colors: vec![],
            explode: vec![0.08, 0.0, 0.0, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 1.0,
            zorder: 1,
        });
    }
    let pie_img = render_rgba_with_options(&fig_pie, &RenderOptions::quality(110.0)).unwrap();
    assert!(count_non_bg_pixels(&pie_img, [255, 255, 255, 255]) > 2000);
}

#[test]
fn wide_aspect_circle_markers_stay_circular_and_decimation_handles_edge_cases() {
    use crate::tessellate::{DataMapper2D, decimate_line_minmax};
    use plotato_core::{ColorNorm, ScaleKind};
    use plotato_layout::Rect;

    // 1. Wide 8x2 inch figure: instanced SDF circle must have equal pixel width and height
    let mut fig = FigureSpec::subplots(1, 1).with_size_in(8.0, 2.0);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        ax.add_series(SeriesSpec::Scatter {
            x: vec![5.0],
            y: vec![5.0],
            sizes: vec![400.0], // diameter 20pt -> radius 10pt
            color: Color::from_rgba8(220, 20, 20, 255),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
        // Also verify TwoSlope colorbar renders cleanly on GPU
        ax.config.color_norm = ColorNorm::TwoSlope { vcenter: 0.0 };
    }
    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "BuRd",
        -1.0,
        3.0,
        Some("Delta"),
    );

    let img = render_rgba_with_options(&fig, &RenderOptions::fast(144.0)).unwrap();
    let mut min_x = u32::MAX;
    let mut max_x = 0u32;
    let mut min_y = u32::MAX;
    let mut max_y = 0u32;
    for py in 0..img.height {
        for px in 0..img.width {
            let idx = ((py * img.width + px) * 4) as usize;
            let r = img.pixels[idx];
            let g = img.pixels[idx + 1];
            let b = img.pixels[idx + 2];
            // Isolate the red scatter circle (not the colorbar)
            if px < img.width * 3 / 4 && r > 180 && g < 80 && b < 80 {
                min_x = min_x.min(px);
                max_x = max_x.max(px);
                min_y = min_y.min(py);
                max_y = max_y.max(py);
            }
        }
    }
    assert!(max_x > min_x && max_y > min_y, "circle marker not found");
    let w = (max_x - min_x + 1) as i32;
    let h = (max_y - min_y + 1) as i32;
    assert!(
        (w - h).abs() <= 2,
        "circle marker distorted on 4:1 aspect figure: width={w}px, height={h}px"
    );

    // 2. decimate_line_minmax rejects non-monotonic and NaN lines cleanly,
    //    and picks the exact entering anchor when duplicate x values lie left of plot_box
    let pb = Rect::new(10.0, 10.0, 50.0, 50.0);
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: (2.0, 8.0),
        y_bounds: (0.0, 10.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    let n = 500usize;
    let mut non_mono_x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 5.0 + 5.0).collect();
    let y_vals: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
    assert!(decimate_line_minmax(&non_mono_x, &y_vals, &mapper, 72.0).is_none());

    non_mono_x = (0..n).map(|i| i as f64 * 0.02).collect();
    let mut nan_y = y_vals.clone();
    nan_y[10] = f64::NAN;
    assert!(decimate_line_minmax(&non_mono_x, &nan_y, &mapper, 72.0).is_none());

    // Duplicate x=0.0 outside left boundary with y=0.0 then y=10.0: anchor must be y=10.0 (py = pb.y = 10.0)
    let mut x_dup = vec![0.0, 0.0];
    let mut y_dup = vec![0.0, 10.0];
    for i in 0..300 {
        x_dup.push(2.0 + 6.0 * (i as f64 / 299.0));
        y_dup.push(5.0);
    }
    let dec = decimate_line_minmax(&x_dup, &y_dup, &mapper, 72.0).unwrap();
    assert!(
        (dec[0].1 - pb.y).abs() < 1e-6,
        "expected entering anchor at y=10.0 (py=10.0), got {:?}",
        dec[0]
    );
}

#[test]
fn globe3d_textured_shader_horizon_ring_and_multi_subplot_depth() {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Dual Globes");

    // Subplot 0: Perspective globe centered on Atlantic/Europe with default-transparent fallback
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 25.0,
                azim_deg: 10.0,
                distance: 2.2,
                fov_deg: 38.0,
                orthographic: false,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::TRANSPARENT,
            land_color: Color::TRANSPARENT,
            show_borders: false,
            show_rivers: false,
        };
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -40.0, 0.0, 20.0],
            y: vec![40.7, 45.0, 51.5, 48.0],
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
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
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, -74.0],
            y: vec![51.5, 40.7],
            sizes: vec![30.0],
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
    }

    // Subplot 1: Orthographic globe with explicit ocean/land colors
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 15.0,
                azim_deg: 110.0,
                distance: 2.5,
                fov_deg: 38.0,
                orthographic: true,
            },
            show_coastlines: true,
            show_graticules: false,
            ocean_color: Color::from_hex("#DCEBF7").unwrap(),
            land_color: Color::from_hex("#D5DEC8").unwrap(),
            show_borders: false,
            show_rivers: false,
        };
    }

    let layout = solve_layout(&fig).unwrap();
    let cache =
        SceneCache::build_with_options(&fig, &layout, &RenderOptions::quality(110.0)).unwrap();
    let globe_batches = cache
        .items
        .iter()
        .filter(|it| matches!(it, SceneItem::BatchGlobe(_)))
        .count();
    assert_eq!(globe_batches, 2, "expected 2 BatchGlobe items");

    for msaa in [false, true] {
        let img = cache.render_rgba_with_msaa(110.0, msaa).unwrap();
        for al in &layout.axes {
            let pb = al.plot_box;
            let x0 = pt_to_px(pb.x, 110.0).floor() as u32;
            let y0 = pt_to_px(pb.y, 110.0).floor() as u32;
            let x1 = (pt_to_px(pb.right(), 110.0).ceil() as u32).min(img.width);
            let y1 = (pt_to_px(pb.bottom(), 110.0).ceil() as u32).min(img.height);
            let mut non_white = 0usize;
            let mut distinct_bright = 0usize;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = ((py * img.width + px) * 4) as usize;
                    let r = img.pixels[idx];
                    let g = img.pixels[idx + 1];
                    let b = img.pixels[idx + 2];
                    if r < 250 || g < 250 || b < 250 {
                        non_white += 1;
                        if r > 170 && g > 170 && b > 170 {
                            distinct_bright += 1;
                        }
                    }
                }
            }
            assert!(
                non_white > 1000 && distinct_bright > 800,
                "globe subplot {} (msaa={msaa}) should render bright textured sphere (non_white={non_white}, bright={distinct_bright})",
                al.axes_id
            );
        }
    }
}
