use super::*;

#[test]
fn streamplot_arrowhead_proportions_and_short_streamline_threshold() {
    use crate::tessellate::{DataMapper2D, MeshBuilder2D};
    use crate::tessellate_v2::tessellate_streamplot;
    use plotato_core::{ColorNorm, ScaleKind};
    use plotato_layout::Rect;

    // Helper: run tessellate_streamplot with given plot_box size and arrow_size,
    // returning (total_triangle_count, body_triangle_count_without_arrows)
    let run_case = |box_size_pt: f64, arrow_size: f64| -> usize {
        let pb = Rect::new(0.0, 0.0, box_size_pt, box_size_pt);
        let mapper = DataMapper2D {
            plot_box: pb,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            xscale: &ScaleKind::Linear,
            yscale: &ScaleKind::Linear,
            invert_x: false,
            invert_y: false,
        };
        let g = 8usize;
        let xs: Vec<f64> = (0..g)
            .map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64))
            .collect();
        let ys = xs.clone();
        let u = vec![1.0; g * g];
        let v = vec![0.0; g * g];
        let spec = FigureSpec::default();
        let mut b2 = MeshBuilder2D::new(200.0, 200.0);
        let mark = plotato_core::marks::StreamPlotMark {
            x: &xs,
            y: &ys,
            u: &u,
            v: &v,
            nrows: g,
            ncols: g,
            density: 0.5,
            density_y: None,
            color: Some(Color::from_hex("#2b5b84").unwrap()),
            colormap: None,
            linewidth: 1.0,
            arrow_size,
            alpha: 1.0,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            linewidth_field: None,
        };
        tessellate_streamplot(
            &mut b2,
            &spec,
            &mark,
            &ColorNorm::Linear,
            &mapper,
            &Theme::ultraplot(),
        )
        .unwrap();
        b2.indices.len() / 3
    };

    // Tiny 8x8 pt plot box -> every streamline < 12.0 pt, so ZERO arrowheads should be added
    let tris_tiny_no_arrow = run_case(8.0, 0.0);
    let tris_tiny_with_arrow = run_case(8.0, 4.0);
    assert_eq!(
        tris_tiny_no_arrow, tris_tiny_with_arrow,
        "streamlines shorter than 12pt must not emit arrowheads"
    );

    // Normal 200x200 pt plot box -> each streamline >= 12.0 pt emits exactly 1 triangle (3 verts)
    let tris_normal_no_arrow = run_case(200.0, 0.0);
    let tris_normal_with_arrow = run_case(200.0, 100.0);
    assert!(tris_normal_with_arrow > tris_normal_no_arrow);

    // Verify clamped arrowhead size even with huge arrow_size=100.0:
    // head_len is clamped to 6.5pt, head_w = 6.5 * 0.62 = 4.03pt
    let pb = Rect::new(0.0, 0.0, 200.0, 200.0);
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    let g = 8usize;
    let xs: Vec<f64> = (0..g)
        .map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64))
        .collect();
    let ys = xs.clone();
    let u = vec![1.0; g * g];
    let v = vec![0.0; g * g];
    let spec = FigureSpec::default();
    let make_mark = |arrow_size: f64| plotato_core::marks::StreamPlotMark {
        x: &xs,
        y: &ys,
        u: &u,
        v: &v,
        nrows: g,
        ncols: g,
        density: 0.5,
        density_y: None,
        color: Some(Color::from_hex("#2b5b84").unwrap()),
        colormap: None,
        linewidth: 1.0,
        arrow_size,
        alpha: 1.0,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    };
    let mut b2_base = MeshBuilder2D::new(200.0, 200.0);
    tessellate_streamplot(
        &mut b2_base,
        &spec,
        &make_mark(0.0),
        &ColorNorm::Linear,
        &mapper,
        &Theme::ultraplot(),
    )
    .unwrap();
    let mut b2_arrow = MeshBuilder2D::new(200.0, 200.0);
    tessellate_streamplot(
        &mut b2_arrow,
        &spec,
        &make_mark(100.0),
        &ColorNorm::Linear,
        &mapper,
        &Theme::ultraplot(),
    )
    .unwrap();
    // Check exact arrowhead count = 1 triangle (3 verts) per streamline,
    // and check the last streamline's arrowhead triangle dimensions:
    // head_len clamped to 6.5pt, head_w = 6.5 * 0.62 = 4.03pt.
    let streamlines = plotato_core::compute_streamlines(&xs, &ys, &u, &v, g, g, 0.5);
    assert!(!streamlines.is_empty());
    assert_eq!(
        b2_arrow.verts.len() - b2_base.verts.len(),
        streamlines.len() * 3,
        "expected exactly 1 arrowhead triangle (3 verts) per streamline"
    );
    assert_eq!(
        b2_arrow.indices.len() - b2_base.indices.len(),
        streamlines.len() * 3,
        "expected exactly 1 arrowhead triangle (3 indices) per streamline"
    );
    let n_verts = b2_arrow.verts.len();
    let tip = b2_arrow.verts[n_verts - 3].pos;
    let b0 = b2_arrow.verts[n_verts - 2].pos;
    let b1 = b2_arrow.verts[n_verts - 1].pos;
    let base_mid = [0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1])];
    let len = (tip[0] - base_mid[0]).hypot(tip[1] - base_mid[1]);
    let width = (b0[0] - b1[0]).hypot(b0[1] - b1[1]);
    assert!(
        (len - 6.5).abs() < 0.05,
        "expected clamped head_len=6.5, got {len}"
    );
    assert!(
        (width - 6.5 * 0.62).abs() < 0.05,
        "expected head_w=4.03, got {width}"
    );
}

#[test]
fn hatch_patterns_all_7_variants_rect_and_polygon_strict_clipping() {
    use crate::tessellate::MeshBuilder2D;
    use crate::tessellate_v3::{push_hatch_polygon, push_hatch_rect};
    use plotato_core::PatchSpec;

    let all_hatches = [
        HatchPattern::Slash,
        HatchPattern::BackSlash,
        HatchPattern::Cross,
        HatchPattern::Plus,
        HatchPattern::Horizontal,
        HatchPattern::Vertical,
        HatchPattern::Dots,
    ];

    // 1. Direct strict geometric clipping check on rect and concave polygon
    let rx = 20.0;
    let ry = 30.0;
    let rw = 60.0;
    let rh = 40.0;
    let col = [0.1, 0.1, 0.1, 1.0];
    for hatch in all_hatches {
        let mut b2 = MeshBuilder2D::new(200.0, 200.0);
        push_hatch_rect(&mut b2, rx, ry, rw, rh, hatch, col);
        assert!(
            !b2.verts.is_empty() && !b2.indices.is_empty(),
            "hatch {hatch:?} emitted no rect geometry"
        );
        for v in &b2.verts {
            assert!(
                v.pos[0] >= (rx as f32) - 0.5
                    && v.pos[0] <= (rx + rw) as f32 + 0.5
                    && v.pos[1] >= (ry as f32) - 0.5
                    && v.pos[1] <= (ry + rh) as f32 + 0.5,
                "rect hatch {hatch:?} leaked outside bounds: {:?}",
                v.pos
            );
        }
    }

    // Concave L-shaped polygon
    let poly = [
        (20.0, 20.0),
        (100.0, 20.0),
        (100.0, 50.0),
        (55.0, 50.0),
        (55.0, 100.0),
        (20.0, 100.0),
    ];
    for hatch in all_hatches {
        let mut b2 = MeshBuilder2D::new(200.0, 200.0);
        push_hatch_polygon(&mut b2, &poly, hatch, col);
        assert!(
            !b2.verts.is_empty() && !b2.indices.is_empty(),
            "hatch {hatch:?} emitted no polygon geometry"
        );
        for v in &b2.verts {
            assert!(
                v.pos[0] >= 19.4 && v.pos[0] <= 100.6 && v.pos[1] >= 19.4 && v.pos[1] <= 100.6,
                "poly hatch {hatch:?} leaked outside bbox: {:?}",
                v.pos
            );
            // Must stay out of the concave cutout [56, 100] x [51, 100]
            assert!(
                !(v.pos[0] > 56.0 && v.pos[1] > 51.0),
                "poly hatch {hatch:?} leaked into concave notch: {:?}",
                v.pos
            );
        }
    }

    // 2. End-to-end GPU render across Bar, Histogram, BoxPlot, FillBetween, and all hatched PatchSpecs
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Hatching Suite");
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Bars, Hist, Box");
        for (i, &h) in all_hatches.iter().enumerate() {
            ax.add_series(SeriesSpec::Bar {
                positions: vec![i as f64],
                heights: vec![2.0 + 0.3 * i as f64],
                bottoms: None,
                width: 0.7,
                horizontal: false,
                color: Color::from_hex("#DCEBF7").unwrap(),
                edgecolor: Some(Color::from_hex("#22252A").unwrap()),
                edgewidth: 0.6,
                alpha: 1.0,
                label: None,
                category_labels: None,
                hatch: h,
                zorder: 1,
            });
        }
        ax.add_series(SeriesSpec::Histogram {
            values: vec![0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5, 1.8, 2.0],
            bins: 4,
            range: Some((0.0, 2.5)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#FDE6D8").unwrap(),
            edgecolor: Some(Color::from_hex("#c85a32").unwrap()),
            alpha: 0.7,
            label: None,
            hatch: HatchPattern::Slash,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("B".into()),
                values: vec![0.4, 0.8, 1.1, 1.4, 1.9, 2.3],
            }],
            positions: vec![7.5],
            width: 0.7,
            horizontal: false,
            show_fliers: false,
            show_means: false,
            color: Color::from_hex("#E0F2F1").unwrap(),
            edgecolor: Color::from_hex("#2a7b76").unwrap(),
            alpha: 0.85,
            label: None,
            hatch: HatchPattern::Cross,
            zorder: 3,
        });
    }
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("FillBetween & Patches");
        ax.add_series(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y1: vec![0.2, 0.5, 0.4, 0.8],
            y2: vec![1.2, 1.7, 1.5, 1.9],
            color: Color::from_hex("#DCEBF7").unwrap(),
            alpha: 0.8,
            edgecolor: Some(Color::from_hex("#2b5b84").unwrap()),
            edgewidth: 0.7,
            label: None,
            hatch: HatchPattern::BackSlash,
            zorder: 1,
        });
        ax.add_patch(PatchSpec::HSpan {
            ymin: 2.1,
            ymax: 2.6,
            xmin_frac: 0.05,
            xmax_frac: 0.45,
            color: Color::from_hex("#FFF3CD").unwrap(),
            alpha: 0.85,
            edgecolor: Some(Color::from_hex("#22252A").unwrap()),
            label: None,
            hatch: HatchPattern::Horizontal,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 2.2,
            xmax: 2.8,
            ymin_frac: 0.55,
            ymax_frac: 0.95,
            color: Color::from_hex("#E2D9F3").unwrap(),
            alpha: 0.85,
            edgecolor: Some(Color::from_hex("#7e5a82").unwrap()),
            label: None,
            hatch: HatchPattern::Vertical,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: 0.2,
            y: 2.7,
            width: 1.0,
            height: 0.9,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            hatch: HatchPattern::Plus,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Circle {
            cx: 1.7,
            cy: 3.1,
            radius: 0.4,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            hatch: HatchPattern::Dots,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[3.1, 2.0], [3.9, 2.2], [3.7, 3.2], [3.0, 2.9]],
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            hatch: HatchPattern::Slash,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    let img = render_rgba(&fig, 110.0).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 2500);
}

#[test]
fn barbs_tricolor_and_tricontour_render() {
    let mut fig = FigureSpec::subplots(1, 3).with_suptitle("Barbs, TriColor, TriContour");

    // 0: Wind Barbs covering calm (< 2.5), half (5), full (10), pennant (50)
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Wind Barbs");
        ax.add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            u: vec![1.0, 5.0, 10.0, 25.0, -35.0],
            v: vec![0.5, 0.0, 10.0, 15.0, 45.0],
            color: Color::from_hex("#22252A").unwrap(),
            length_pt: 16.0,
            linewidth: 0.9,
            alpha: 1.0,
            label: Some("Wind".into()),
            zorder: 1,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        });
    }

    // 1: TriColor with auto-Delaunay and optional wireframe edges
    let x = vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let z = vec![0.0, 0.5, 1.0, 0.5, 1.5, 0.8, 1.0, 0.8, 0.2];
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("TriColor");
        ax.add_series(SeriesSpec::TriColor {
            x: x.clone(),
            y: y.clone(),
            z: z.clone(),
            triangles: None,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            edgecolor: Some(Color::from_hex("#22252A").unwrap()),
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
    }

    // 2: TriContour filled bands + overlaid contour lines
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.set_title("TriContour");
        ax.add_series(SeriesSpec::TriContour {
            x: x.clone(),
            y: y.clone(),
            z: z.clone(),
            triangles: None,
            levels: vec![0.2, 0.5, 0.8, 1.1, 1.4],
            filled: true,
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            linewidth: 0.8,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles: None,
            levels: vec![0.5, 0.8, 1.1],
            filled: false,
            colormap: "Greys".into(),
            vmin: Some(0.0),
            vmax: Some(1.5),
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    for opts in [RenderOptions::fast(110.0), RenderOptions::quality(110.0)] {
        let img = render_rgba_with_options(&fig, &opts).unwrap();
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
                    if img.pixels[idx] < 245
                        || img.pixels[idx + 1] < 245
                        || img.pixels[idx + 2] < 245
                    {
                        non_white += 1;
                    }
                }
            }
            assert!(
                non_white > 150,
                "subplot {} should render visible pixels (non_white={non_white})",
                al.axes_id
            );
        }
    }
}

#[test]
fn insets_and_secondary_axes_all_four_sides_render() {
    use plotato_core::{AxesSpec, GridCell};

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        vec![0.1, 0.9, 2.4, 2.6, 1.2, 0.4],
        Some("Host"),
    )
    .unwrap();

    let mut inset_ax = AxesSpec::new(
        100,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    inset_ax.add_line(
        vec![1.8, 2.0, 2.5, 3.0, 3.2],
        vec![2.1, 2.4, 2.7, 2.6, 2.3],
        None,
        &Theme::ultraplot(),
    );
    inset_ax.config.xlim = Some((1.8, 3.2));
    inset_ax.config.ylim = Some((2.0, 2.8));
    inset_ax.config.facecolor = Some(Color::from_hex("#F8FAFC").unwrap());

    let ax = fig.axes_mut(0).unwrap();
    ax.set_xlabel("Primary X").set_ylabel("Primary Y");
    ax.insets.push(InsetSpec {
        bounds_frac: [0.55, 0.52, 0.40, 0.42],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::from_hex("#c85a32").unwrap(),
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });

    for (side, lbl) in [
        (Side::Top, "Sec Top"),
        (Side::Right, "Sec Right"),
        (Side::Bottom, "Sec Bottom"),
        (Side::Left, "Sec Left"),
    ] {
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side,
            tick_values: vec![0.5, 1.5, 2.5],
            tick_labels: vec!["A".into(), "B".into(), "C".into()],
            label: Some(lbl.into()),
        });
    }

    let layout = solve_layout(&fig).unwrap();
    assert_eq!(layout.axes[0].insets.len(), 1);
    assert!(layout.axes[0].insets[0].indicator_rect.is_some());
    assert_eq!(layout.axes[0].insets[0].connectors.len(), 2);
    assert_eq!(layout.axes[0].secondary_axes.len(), 4);

    let cache = SceneCache::build(&fig, &layout).unwrap();
    // Secondary axis labels + ticks must produce TextLabels on all 4 sides
    for expected in [
        "Sec Top",
        "Sec Right",
        "Sec Bottom",
        "Sec Left",
        "A",
        "B",
        "C",
    ] {
        assert!(
            cache.labels.iter().any(|l| l.text == expected),
            "missing secondary axis label `{expected}` in SceneCache::labels"
        );
    }

    let img = cache.render_rgba(120.0).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 1500);
}
