use plotato::{Figure, GeoProjection};
use plotato_core::{
    AnnotationSpec, AxesProjection, BoxGroupData, Camera3D, ColorNorm, ColorbarExtend, FigureSpec,
    Interpolation, PatchSpec, PolarConfig, SeriesSpec, StepMode, ViolinGroupData, ViolinSide,
};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign,
};

fn hex(s: &str) -> Color {
    Color::from_hex(s).unwrap()
}

fn build_kitchen_sink_spec() -> FigureSpec {
    let mut fig = FigureSpec::subplots(3, 5);
    fig.size_in = Some((16.0, 10.0));
    fig.suptitle = Some("All-Backends Coverage Matrix".into());

    // 0: All 24 markers (Scatter)
    {
        let ax = fig.axes_mut(0).unwrap();
        #[rustfmt::skip]
        let markers = {
            use MarkerShape::*;
            [
                Circle, Square, TriangleUp, TriangleDown, TriangleLeft, TriangleRight, Diamond,
                HalfCircleLeft, Pentagon, Hexagon, Octagon, Star, Plus, PlusFilled, Cross, XFilled,
                Point, Pixel, HLine, VLine, TriDown, TriUp, TriLeft, TriRight,
            ]
        };
        for (i, m) in markers.iter().enumerate() {
            ax.series.push(SeriesSpec::Scatter {
                x: vec![(i % 6) as f64],
                y: vec![(i / 6) as f64],
                sizes: vec![32.0],
                color: hex("#2563eb"),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: *m,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.7,
                alpha: 0.9,
                label: None,
                zorder: 2,
                source_len: None,
                source_indices: None,
            });
        }
    }

    // 1: Pie
    fig.axes_mut(1).unwrap().series.push(SeriesSpec::Pie {
        values: vec![40.0, 35.0, 25.0],
        labels: vec!["X".into(), "Y".into(), "Z".into()],
        colors: vec![hex("#2563eb"), hex("#dc2626"), hex("#16a34a")],
        explode: vec![0.0, 0.08, 0.0],
        start_angle_deg: 30.0,
        show_pct: true,
        alpha: 0.9,
        zorder: 1,
    });

    // 2: Stem + ErrorBar + FillBetween + Step Line
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.series.push(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![1.0, 2.5, 1.6, 3.0],
            baseline: 0.0,
            line_color: Color::from_hex("#2563eb").unwrap(),
            marker_color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.2,
            markersize: 5.0,
            alpha: 1.0,
            label: Some("Stem".into()),
            zorder: 2,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y1: vec![0.3, 0.8, 0.5, 1.0],
            y2: vec![1.2, 2.7, 1.9, 3.2],
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.3,
            edgecolor: Some(Color::from_hex("#2563eb").unwrap()),
            edgewidth: 0.6,
            label: None,
            hatch: HatchPattern::Slash,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.5, 1.5, 2.5],
            y: vec![1.5, 2.2, 2.0],
            xerr: Some(vec![0.1; 3]),
            yerr: Some(vec![0.3; 3]),
            xerr_low: Some(vec![0.1; 3]),
            yerr_low: Some(vec![0.3; 3]),
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#334155").unwrap()),
            linewidth: 1.0,
            elinewidth: Some(1.0),
            capsize: 3.0,
            capthick: Some(1.0),
            marker: MarkerShape::Diamond,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![0.5, 1.2, 0.9, 2.1],
            color: Color::from_hex("#0f766e").unwrap(),
            linewidth: 1.1,
            linestyle: LineStyle::DashDot,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            label: None,
            zorder: 4,
            step: StepMode::Mid,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    // 3: Quiver + Barbs
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.series.push(SeriesSpec::Quiver {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            u: vec![0.8, -0.5, 0.4],
            v: vec![0.5, 0.7, -0.3],
            color: Color::from_hex("#2563eb").unwrap(),
            scale: None,
            linewidth: 1.1,
            head_length: 6.0,
            head_width: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Barbs {
            x: vec![0.5, 1.5, 2.5],
            y: vec![1.5, 0.5, 1.5],
            u: vec![2.0, 15.0, 55.0],
            v: vec![1.0, 10.0, 5.0],
            color: Color::from_hex("#dc2626").unwrap(),
            length_pt: 14.0,
            linewidth: 0.9,
            alpha: 1.0,
            label: None,
            zorder: 2,
            increments: None,
            flip_barb: None,
            c_values: Some(vec![2.0, 18.0, 55.0]),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(60.0),
        });
    }

    // 4: StreamPlot
    {
        let xs = vec![0.0, 1.0, 2.0, 3.0];
        let ys = vec![0.0, 1.0, 2.0, 3.0];
        let mut u = Vec::new();
        let mut v = Vec::new();
        for &yv in &ys {
            for &xv in &xs {
                u.push(-(yv - 1.5));
                v.push(xv - 1.5);
            }
        }
        fig.axes_mut(4)
            .unwrap()
            .series
            .push(SeriesSpec::StreamPlot {
                x: xs,
                y: ys,
                u,
                v,
                nrows: 4,
                ncols: 4,
                density: 1.0,
                color: None,
                colormap: Some("Plasma".into()),
                linewidth: 1.0,
                arrow_size: 5.0,
                alpha: 0.9,
                label: None,
                zorder: 1,
                vmin: None,
                vmax: None,
                linewidth_range: Some((0.6, 2.0)),
                density_y: None,
                linewidth_field: None,
            });
    }

    // 5: HexBin
    {
        let mut hx = Vec::new();
        let mut hy = Vec::new();
        for i in 0..60 {
            let t = i as f64 * 0.17;
            hx.push((t * 1.3).sin() * 2.0);
            hy.push((t * 0.9).cos() * 2.0);
        }
        fig.axes_mut(5).unwrap().series.push(SeriesSpec::HexBin {
            x: hx,
            y: hy,
            gridsize: 7,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
    }

    // 6: TriColor + TriContour
    {
        let ax = fig.axes_mut(6).unwrap();
        let tx = vec![0.0, 1.0, 2.0, 0.5, 1.5, 1.0];
        let ty = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0];
        let tz = vec![0.0, 0.5, 0.2, 0.8, 0.9, 1.0];
        ax.series.push(SeriesSpec::TriColor {
            x: tx.clone(),
            y: ty.clone(),
            z: tz.clone(),
            triangles: None,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.4,
            alpha: 0.85,
            label: None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::TriContour {
            x: tx,
            y: ty,
            z: tz,
            triangles: None,
            levels: vec![0.3, 0.6, 0.85],
            filled: false,
            colormap: "Plasma".into(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
    }

    // 7: QuadMesh (curvilinear) + Contour (filled & lines)
    {
        let ax = fig.axes_mut(7).unwrap();
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0, 0.1, 1.1, 2.1, 0.0, 1.0, 2.0],
            y_edges: vec![0.0, 0.1, 0.0, 1.0, 1.1, 1.0, 2.0, 2.1, 2.0],
            z: vec![0.1, 0.5, 0.8, 0.3],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            edgecolor: Some(Color::BLACK),
            linewidth: Some(0.4),
            alpha: 0.8,
            label: None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.5, 0.2, 0.4, 1.0, 0.6, 0.1, 0.7, 0.3],
            nrows: 3,
            ncols: 3,
            levels: vec![0.3, 0.7],
            filled: false,
            extend: ColorbarExtend::Both,
            colormap: "Plasma".into(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    // 8: BoxPlot + ViolinPlot + Histogram
    {
        let ax = fig.axes_mut(8).unwrap();
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![1.0, 2.0],
            groups: vec![
                BoxGroupData {
                    values: vec![1.0, 1.5, 2.0, 2.5, 5.0],
                    label: Some("A".into()),
                },
                BoxGroupData {
                    values: vec![2.0, 2.4, 3.0, 3.4, 4.0],
                    label: Some("B".into()),
                },
            ],
            width: 0.35,
            horizontal: false,
            show_fliers: true,
            show_means: true,
            color: Color::from_hex("#60a5fa").unwrap(),
            edgecolor: Color::BLACK,
            alpha: 0.8,
            label: None,
            hatch: HatchPattern::Cross,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![3.0],
            groups: vec![ViolinGroupData {
                values: vec![1.0, 1.8, 2.2, 2.8, 3.4, 4.0],
                label: Some("V".into()),
            }],
            width: 0.45,
            horizontal: false,
            side: ViolinSide::Both,
            show_box: true,
            show_median: true,
            color: Color::from_hex("#34d399").unwrap(),
            edgecolor: Color::BLACK,
            alpha: 0.75,
            label: None,
            zorder: 2,
        });
    }

    // 9: All PatchSpec variants (HLine, VLine, HSpan, VSpan, Rect, Circle, Polygon, Arrow with clip_text)
    {
        let ax = fig.axes_mut(9).unwrap();
        ax.config.xlim = Some((0.0, 4.0));
        ax.config.ylim = Some((0.0, 4.0));
        ax.patches.push(PatchSpec::HLine {
            y: 2.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 0.8,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: None,
            zorder: Some(1),
            dash_pattern: None,
            dash_offset: None,
        });
        ax.patches.push(PatchSpec::VLine {
            x: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 0.8,
            linestyle: LineStyle::Dotted,
            alpha: 0.8,
            label: None,
            zorder: Some(1),
            dash_pattern: None,
            dash_offset: None,
        });
        ax.patches.push(PatchSpec::HSpan {
            ymin: 0.5,
            ymax: 1.2,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#dbeafe").unwrap(),
            alpha: 0.4,
            edgecolor: Some(Color::from_hex("#2563eb").unwrap()),
            label: None,
            hatch: HatchPattern::Horizontal,
            linewidth: Some(0.6),
            zorder: Some(0),
        });
        ax.patches.push(PatchSpec::VSpan {
            xmin: 2.5,
            xmax: 3.3,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#dcfce7").unwrap(),
            alpha: 0.4,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::Vertical,
            linewidth: None,
            zorder: Some(0),
        });
        ax.patches.push(PatchSpec::Rect {
            x: 0.3,
            y: 2.3,
            width: 1.0,
            height: 1.0,
            facecolor: Color::from_hex("#fde047").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.6,
            hatch: HatchPattern::Dots,
            zorder: Some(2),
        });
        ax.patches.push(PatchSpec::Circle {
            cx: 3.0,
            cy: 3.0,
            radius: 0.5,
            facecolor: Color::from_hex("#f472b6").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.6,
            hatch: HatchPattern::Plus,
            zorder: Some(2),
        });
        ax.patches.push(PatchSpec::Polygon {
            points: vec![[1.2, 0.3], [2.2, 0.3], [1.7, 1.5]],
            facecolor: Color::from_hex("#a78bfa").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.6,
            hatch: HatchPattern::BackSlash,
            zorder: Some(2),
            exclude_from_bounds: false,
        });
        ax.patches.push(PatchSpec::Arrow {
            x: 3.0,
            y: 3.0,
            xytext: [0.8, 0.8],
            text: Some("Target".into()),
            color: Color::BLACK,
            linewidth: 1.2,
            head_length: 7.0,
            head_width: 4.5,
            font_size: Some(8.5),
            clip_text: Some("Target".into()),
            clip_ha: Some(TextAlign::Center),
            clip_va: Some(TextVAlign::Center),
            clip_pad_pt: Some(2.0),
            clip_rotation_deg: Some(15.0),
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: Some(4),
        });
        ax.annotations.push(AnnotationSpec {
            text: "Note".into(),
            x: 1.5,
            y: 3.4,
            color: Some(Color::BLACK),
            font_size: Some(8.0),
            align: TextAlign::Center,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
            italic: false,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 2.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            clip_on: None,
            font_family: None,
        });
    }

    // 10: Polar with Line, Scatter, Bar, FillBetween, ErrorBar, Patches
    {
        let ax = fig.axes_mut(10).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.config.polar = PolarConfig {
            thetalim: Some((0.0, 270.0)),
            ..PolarConfig::default()
        };
        ax.series.push(SeriesSpec::Bar {
            positions: vec![0.4, 1.4, 2.4],
            heights: vec![3.0, 5.0, 4.0],
            bottoms: None,
            width: 0.35,
            horizontal: false,
            color: Color::from_hex("#3b82f6").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.75,
            label: None,
            category_labels: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.4, 1.4, 2.4],
            y: vec![3.2, 5.2, 4.2],
            xerr: None,
            yerr: Some(vec![0.4; 3]),
            xerr_low: None,
            yerr_low: Some(vec![0.4; 3]),
            color: Color::BLACK,
            ecolor: Some(Color::BLACK),
            linewidth: 1.0,
            elinewidth: Some(1.0),
            capsize: 3.0,
            capthick: Some(1.0),
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        ax.patches.push(PatchSpec::Circle {
            cx: 1.0,
            cy: 2.5,
            radius: 0.5,
            facecolor: Color::from_hex("#f59e0b").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.6,
            hatch: HatchPattern::None,
            zorder: Some(3),
        });
    }

    // 11: Geo Robinson with GeoRaster + Contour + Quiver + Barbs + Line + Scatter + Polygon
    {
        let ax = fig.axes_mut(11).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Robinson);
        ax.series.push(SeriesSpec::GeoRaster {
            values: vec![1.0, 2.0, 3.0, 4.0],
            rgba: None,
            nrows: 2,
            ncols: 2,
            x_bounds: (-90.0, 90.0),
            y_bounds: (-45.0, 45.0),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(5.0),
            interpolation: Interpolation::Bilinear,
            alpha: 0.75,
            label: None,
            zorder: 0,
            source_crs: None,
            affine: None,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![-60.0, 0.0, 60.0],
            y: vec![-30.0, 0.0, 30.0],
            z: vec![0.0, 0.5, 1.0, 0.2, 0.8, 0.4, 0.1, 0.6, 0.9],
            nrows: 3,
            ncols: 3,
            levels: vec![0.3, 0.7],
            filled: true,
            extend: ColorbarExtend::Neither,
            colormap: "Plasma".into(),
            vmin: None,
            vmax: None,
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.5,
            label: None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Quiver {
            x: vec![-40.0, 0.0, 40.0],
            y: vec![-15.0, 15.0, 0.0],
            u: vec![10.0, -8.0, 6.0],
            v: vec![5.0, 8.0, -5.0],
            color: Color::BLACK,
            scale: None,
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 3.5,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Barbs {
            x: vec![-30.0, 30.0],
            y: vec![20.0, -20.0],
            u: vec![15.0, 30.0],
            v: vec![5.0, -10.0],
            color: Color::from_hex("#dc2626").unwrap(),
            length_pt: 12.0,
            linewidth: 0.9,
            alpha: 1.0,
            label: None,
            zorder: 3,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        });
        ax.patches.push(PatchSpec::Polygon {
            points: vec![[-20.0, -10.0], [20.0, -10.0], [20.0, 10.0], [-20.0, 10.0]],
            facecolor: Color::from_hex("#22c55e").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.4,
            hatch: HatchPattern::None,
            zorder: Some(4),
            exclude_from_bounds: false,
        });
    }

    // 12: Geo Orthographic with QuadMesh + GeoMesh
    {
        let ax = fig.axes_mut(12).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        });
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![-30.0, 0.0, 30.0],
            y_edges: vec![0.0, 20.0, 40.0],
            z: vec![0.2, 0.8, 0.5, 0.9],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            edgecolor: None,
            linewidth: None,
            alpha: 0.8,
            label: None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::GeoMesh {
            lons: vec![-15.0, 15.0, 15.0, -15.0],
            lats: vec![-15.0, -15.0, 5.0, 5.0],
            cell_offsets: vec![0, 4],
            values: vec![0.6],
            colormap: "Plasma".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            edgecolor: Some(Color::BLACK),
            linewidth: Some(0.5),
            alpha: 0.7,
            label: None,
            zorder: 2,
        });
    }

    // 13: 3D Surface + Scatter3D + Line3D + Mesh3D
    {
        let ax = fig.axes_mut(13).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.1, 0.6, 0.4, 0.9],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 0.9,
            label: None,
            vertex_colors: None,
        });
        ax.series.push(SeriesSpec::Scatter3D {
            x: vec![0.2, 0.8],
            y: vec![0.3, 0.7],
            z: vec![0.7, 1.0],
            sizes: vec![24.0, 32.0],
            color: Color::from_hex("#ef4444").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
        });
        ax.series.push(SeriesSpec::Line3D {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            z: vec![0.2, 0.9],
            color: Color::BLACK,
            linewidth: 1.4,
            alpha: 1.0,
            label: None,
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.series.push(SeriesSpec::Mesh3D {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.5]],
            indices: vec![[0, 1, 2]],
            vertex_colors: None,
            face_color: Color::from_hex("#38bdf8").unwrap(),
            alpha: 0.7,
            label: None,
        });
    }

    // 14: Image + Histogram
    {
        let ax = fig.axes_mut(14).unwrap();
        ax.series.push(SeriesSpec::Image {
            data: vec![0.1, 0.5, 0.8, 0.2],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 2.0, 0.0, 2.0]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Bilinear,
            alpha: 0.8,
            label: None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::Histogram {
            values: vec![0.2, 0.5, 0.7, 1.1, 1.4, 1.8],
            bins: 4,
            range: Some((0.0, 2.0)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#f59e0b").unwrap(),
            edgecolor: Some(Color::BLACK),
            alpha: 0.6,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
    }

    fig
}

#[test]
fn kitchen_sink_renders_across_svg_pdf_typst_html_and_wgpu_tessellation() {
    use std::io::Cursor;

    let spec = build_kitchen_sink_spec();
    let fig = Figure::from_spec(spec.clone());

    let svg = fig.to_svg().unwrap();
    assert!(svg.starts_with("<svg") && svg.contains("</svg>"));
    assert!(
        svg.contains("<path")
            && svg.contains("<circle")
            && svg.contains("All-Backends Coverage Matrix")
    );

    let pdf = fig.to_pdf().unwrap();
    assert!(pdf.starts_with(b"%PDF-1.") && pdf.windows(5).any(|w| w == b"%%EOF"));
    assert!(pdf.windows(5).any(|w| w == b"/Page") && pdf.windows(9).any(|w| w == b"/Contents"));

    let typ = fig.to_typst().unwrap();
    assert!(typ.contains("All-Backends Coverage Matrix"));
    assert!(typ.contains("format: \"svg\"") || typ.contains("image("));

    let html = fig.to_html().unwrap();
    assert!(html.contains("<html") && html.contains("<script") && html.contains("<svg"));

    let check_cpu_png = || {
        let png_bytes = fig.to_png_cpu(72.0).unwrap();
        let mut reader = png::Decoder::new(Cursor::new(&png_bytes))
            .read_info()
            .expect("valid CPU PNG");
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).expect("decodable CPU PNG");
        assert!(info.width > 100 && info.height > 100);
        let px = &buf[..info.buffer_size()];
        let bpp = info.color_type.samples() * (info.bit_depth as usize / 8);
        assert!(px.chunks_exact(bpp).any(|p| p != &px[..bpp]));
    };

    #[cfg(feature = "wgpu")]
    match plotato_render_wgpu::render_rgba(&spec, 72.0) {
        Ok(img) => {
            assert!(img.width > 100 && img.height > 100);
            let first = &img.pixels[0..4];
            assert!(img.pixels.as_chunks::<4>().0.iter().any(|p| p != first));
        }
        Err(e) if plotato_render_wgpu::is_gpu_unavailable_error(&e) => check_cpu_png(),
        Err(e) => panic!("unexpected render_rgba error: {e:?}"),
    }
    #[cfg(not(feature = "wgpu"))]
    check_cpu_png();
}
