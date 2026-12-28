use super::*;

#[test]
fn scissor_clipping_and_text_labels_and_scene_cache_multi_dpi() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Clip & Text Check");
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        ax.set_xlabel("Horizontal Axis")
            .set_ylabel("Vertical Label");
        // Line shoots far beyond xlim/ylim; scissor rect must clip it strictly to plot_box.
        ax.add_series(SeriesSpec::Line {
            x: vec![-50.0, 5.0, 50.0],
            y: vec![-50.0, 5.0, 50.0],
            label: None,
            color: Color::from_rgba8(220, 20, 20, 255),
            linewidth: 4.0,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Hexagon,
            markersize: 6.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 0,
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
    let cache = SceneCache::build(&fig, &layout).unwrap();

    let img_lo = cache.render_rgba(72.0).unwrap();
    let img_hi = cache.render_rgba(144.0).unwrap();
    assert_eq!(
        img_lo.width,
        pt_to_px(layout.figure_width_pt, 72.0).round().max(1.0) as u32
    );
    assert_eq!(
        img_lo.height,
        pt_to_px(layout.figure_height_pt, 72.0).round().max(1.0) as u32
    );
    assert_eq!(
        img_hi.width,
        pt_to_px(layout.figure_width_pt, 144.0).round().max(1.0) as u32
    );
    assert_eq!(
        img_hi.height,
        pt_to_px(layout.figure_height_pt, 144.0).round().max(1.0) as u32
    );

    // Verify top-left corner pixel (0,0) in margin stays white (no unclipped red line bleed)
    assert_eq!(&img_hi.pixels[0..4], &[255, 255, 255, 255]);

    // Verify rotated ylabel region actually contains dark text pixels
    let ylabel = layout.axes[0].ylabel.as_ref().unwrap();
    let cx = pt_to_px(ylabel.x, 144.0).round() as i32;
    let cy = pt_to_px(ylabel.y, 144.0).round() as i32;
    let mut dark_text_px = 0usize;
    for py in (cy - 40).max(0)..=(cy + 40).min(img_hi.height as i32 - 1) {
        for px in (cx - 12).max(0)..=(cx + 12).min(img_hi.width as i32 - 1) {
            let idx = ((py as u32 * img_hi.width + px as u32) * 4) as usize;
            if img_hi.pixels[idx] < 200 && img_hi.pixels[idx + 1] < 200 {
                dark_text_px += 1;
            }
        }
    }
    assert!(
        dark_text_px > 20,
        "expected rotated ylabel pixels, found {dark_text_px}"
    );
}

#[test]
fn dark_theme_and_all_marker_shapes() {
    let mut fig = FigureSpec::subplots(1, 1).with_theme(Theme::dark());
    let shapes = [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::TriangleUp,
        MarkerShape::TriangleDown,
        MarkerShape::Diamond,
        MarkerShape::Plus,
        MarkerShape::Cross,
        MarkerShape::Star,
        MarkerShape::Hexagon,
    ];
    let ax = fig.axes_mut(0).unwrap();
    for (i, &shape) in shapes.iter().enumerate() {
        ax.add_series(SeriesSpec::Scatter {
            x: vec![i as f64],
            y: vec![(i % 3) as f64 + 1.0],
            sizes: vec![36.0],
            color: Color::from_hex("#d4a03c").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: shape,
            edgecolor: Some(Color::WHITE),
            edgewidth: 0.7,
            alpha: 1.0,
            label: None,
            zorder: i as i32,
            source_len: None,
            source_indices: None,
        });
    }
    let img = render_rgba(&fig, 100.0).unwrap();
    let bg = Theme::dark().figure_facecolor.to_rgba8();
    assert!(count_non_bg_pixels(&img, bg) > 200);
}

#[test]
fn viewport_and_scissor_clamping_never_exceeds_framebuffer() {
    use crate::scene::{rect_to_scissor, rect_to_viewport_and_scissor};
    use plotato_layout::Rect;

    let bad_rects = [
        Rect {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 10.0,
        },
        Rect {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 0.0,
        },
        Rect {
            x: -50.0,
            y: -50.0,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: 500.0,
            y: 500.0,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: f64::NAN,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: 0.0,
            y: f64::INFINITY,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: 0.0,
            y: 0.0,
            width: -5.0,
            height: 10.0,
        },
    ];
    for r in bad_rects {
        assert!(rect_to_scissor(r, 150.0, 200, 150).is_none());
        assert!(rect_to_viewport_and_scissor(r, 150.0, 200, 150).is_none());
    }
    assert!(
        rect_to_scissor(
            Rect {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0
            },
            150.0,
            0,
            100
        )
        .is_none()
    );

    // Partially out-of-bounds and boundary rects must clamp strictly within framebuffer
    let edge_rects = [
        Rect {
            x: -10.0,
            y: -10.0,
            width: 100.0,
            height: 80.0,
        },
        Rect {
            x: 80.0,
            y: 50.0,
            width: 200.0,
            height: 200.0,
        },
        Rect {
            x: 95.99,
            y: 71.99,
            width: 5.0,
            height: 5.0,
        },
        Rect {
            x: 0.123456,
            y: 0.654321,
            width: 95.876544,
            height: 71.345679,
        },
    ];
    for r in edge_rects {
        let (vx, vy, vw, vh, sx, sy, sw, sh) =
            rect_to_viewport_and_scissor(r, 150.0, 200, 150).expect("partially visible rect");
        assert!(vx >= 0.0 && vy >= 0.0 && vw > 0.0 && vh > 0.0);
        assert!(vx + vw <= 200.0_f32, "vx={vx} vw={vw} exceeds 200");
        assert!(vy + vh <= 150.0_f32, "vy={vy} vh={vh} exceeds 150");
        assert!(sw > 0 && sh > 0);
        assert!(sx + sw <= 200 && sy + sh <= 150);
    }
}

#[test]
fn multi_subplot_3d_isolated_depth_buffers() {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Dual 3D Subplots");
    // Left subplot: red horizontal plane intersecting blue tilted plane
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 25.0,
            azim_deg: -45.0,
            distance: 2.3,
            fov_deg: 38.0,
            orthographic: false,
        });
        ax0.set_title("Left 3D");
        ax0.config.xlim = Some((-1.0, 1.0));
        ax0.config.ylim = Some((-1.0, 1.0));
        ax0.config.zlim = Some((-1.0, 1.0));
        ax0.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.8, -0.8, 0.0],
                [0.8, -0.8, 0.0],
                [0.8, 0.8, 0.0],
                [-0.8, 0.8, 0.0],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(220, 40, 40, 255),
            alpha: 1.0,
            label: None,
        });
        ax0.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.8, -0.8, -0.8],
                [0.8, -0.8, 0.8],
                [0.8, 0.8, 0.8],
                [-0.8, 0.8, -0.8],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(35, 95, 220, 255),
            alpha: 1.0,
            label: None,
        });
    }
    // Right subplot: green wave surface with different camera
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 40.0,
            azim_deg: 35.0,
            distance: 2.4,
            fov_deg: 38.0,
            orthographic: false,
        });
        ax1.set_title("Right 3D");
        let n = 8usize;
        let xs: Vec<f64> = (0..n)
            .map(|i| -1.0 + 2.0 * (i as f64 / (n - 1) as f64))
            .collect();
        let ys = xs.clone();
        let mut zs = Vec::with_capacity(n * n);
        for &y in &ys {
            for &x in &xs {
                zs.push((x * 2.0).sin() * (y * 2.0).cos());
            }
        }
        ax1.add_series(SeriesSpec::Surface3D {
            x: xs,
            y: ys,
            z: zs,
            nrows: n,
            ncols: n,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            wireframe: true,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        });
    }

    let dpi = 100.0;
    let layout = solve_layout(&fig).unwrap();
    let img = render_rgba_with_layout(&fig, &layout, dpi).unwrap();

    // Both left and right 3D plot boxes must contain rendered non-background geometry
    for al in &layout.axes {
        let pb = al.plot_box;
        let x0 = pt_to_px(pb.x, dpi).floor() as u32;
        let y0 = pt_to_px(pb.y, dpi).floor() as u32;
        let x1 = (pt_to_px(pb.right(), dpi).ceil() as u32).min(img.width);
        let y1 = (pt_to_px(pb.bottom(), dpi).ceil() as u32).min(img.height);
        let mut colored = 0usize;
        for py in y0..y1 {
            for px in x0..x1 {
                let idx = ((py * img.width + px) * 4) as usize;
                let (r, g, b) = (img.pixels[idx], img.pixels[idx + 1], img.pixels[idx + 2]);
                if r.abs_diff(g) > 25 || g.abs_diff(b) > 25 || r.abs_diff(b) > 25 {
                    colored += 1;
                }
            }
        }
        assert!(
            colored > 150,
            "3D subplot {} missing rendered color pixels (found {colored})",
            al.axes_id
        );
    }
}

#[test]
fn nan_inf_empty_and_extreme_dashed_line_safety() {
    let mut fig = FigureSpec::subplots(1, 2);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        // Extreme off-screen dashed line (must clip and finish immediately without OOM/hang)
        ax.add_series(SeriesSpec::Line {
            x: vec![-1e9, 5.0, 1e9, f64::NAN, f64::INFINITY],
            y: vec![-1e9, 5.0, 1e9, f64::NAN, f64::NEG_INFINITY],
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Scatter with mismatched shorter `sizes` slice and NaN entries
        ax.add_series(SeriesSpec::Scatter {
            x: vec![1.0, 2.0, 3.0, f64::NAN, 5.0],
            y: vec![2.0, f64::INFINITY, 4.0, 5.0, 6.0],
            sizes: vec![16.0, 25.0], // intentionally shorter than x.len()
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: f32::NAN,
            label: None,
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
        // Empty series
        ax.add_series(SeriesSpec::Line {
            x: vec![],
            y: vec![],
            label: None,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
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
    }
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::ThreeD(Camera3D::default());
        ax1.add_series(SeriesSpec::Scatter3D {
            x: vec![0.0, 1.0, f64::NAN, 2.0],
            y: vec![0.0, 1.0, 1.0, f64::INFINITY],
            z: vec![0.0, 1.0, 1.0, 2.0],
            sizes: vec![16.0, 25.0], // intentionally shorter than x.len()
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
        });
    }

    let png = render_png(&fig, 96.0).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}
