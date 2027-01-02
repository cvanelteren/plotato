use plotato_core::{
    AnnotationSpec, AxesProjection, BoxGroupData, Camera3D, ColorNorm, ColorbarExtend, FigureSpec,
    GeoProjection, Interpolation, PatchSpec, SeriesSpec, StepMode, ViolinGroupData, ViolinSide,
};
use plotato_export_pdf::render_pdf_with_layout;
use plotato_layout::solve_layout;
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

#[test]
fn pdf_renders_all_2d_geo_and_3d_series_types_and_mathtext() {
    let mut fig = FigureSpec::subplots(3, 4);
    fig.size_in = Some((14.0, 10.0));
    fig.suptitle = Some(r"PDF 2D Suite: $\alpha + \beta^2 = \frac{1}{2}$".into());

    // 0: Pie
    fig.axes_mut(0).unwrap().series.push(SeriesSpec::Pie {
        values: vec![35.0, 25.0, 40.0],
        labels: vec!["Alpha".into(), "Beta".into(), "Gamma".into()],
        colors: vec![
            Color::from_hex("#2563eb").unwrap(),
            Color::from_hex("#dc2626").unwrap(),
            Color::from_hex("#16a34a").unwrap(),
        ],
        explode: vec![0.0, 0.08, 0.0],
        start_angle_deg: 45.0,
        show_pct: true,
        alpha: 0.9,
        zorder: 1,
    });

    // 1: Stem + ErrorBar + FillBetween
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.series.push(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![1.0, 2.5, 1.8, 3.2],
            baseline: 0.0,
            line_color: Color::from_hex("#2563eb").unwrap(),
            marker_color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.2,
            markersize: 5.0,
            alpha: 1.0,
            label: Some("Stem".into()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y1: vec![0.4, 1.0, 0.8, 1.4],
            y2: vec![1.2, 2.8, 2.0, 3.5],
            color: Color::from_hex("#93c5fd").unwrap(),
            edgecolor: Some(Color::from_hex("#2563eb").unwrap()),
            edgewidth: 0.8,
            alpha: 0.35,
            label: Some("Band".into()),
            zorder: 0,
            hatch: HatchPattern::Slash,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![1.0, 2.5, 1.8, 3.2],
            xerr: Some(vec![0.1; 4]),
            yerr: Some(vec![0.2, 0.3, 0.25, 0.4]),
            xerr_low: Some(vec![0.1; 4]),
            yerr_low: Some(vec![0.2, 0.3, 0.25, 0.4]),
            color: Color::from_hex("#0f172a").unwrap(),
            ecolor: Some(Color::from_hex("#475569").unwrap()),
            linewidth: 1.0,
            elinewidth: Some(1.0),
            capsize: 3.5,
            capthick: Some(1.0),
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Err".into()),
            zorder: 2,
        });
    }

    // 2: Quiver + Barbs
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.series.push(SeriesSpec::Quiver {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            u: vec![0.5, -0.4, 0.3],
            v: vec![0.4, 0.6, -0.2],
            color: Color::from_hex("#2563eb").unwrap(),
            scale: None,
            linewidth: 1.0,
            head_length: 6.0,
            head_width: 4.0,
            alpha: 1.0,
            label: Some("Q".into()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Barbs {
            x: vec![0.5, 1.5, 2.5],
            y: vec![1.5, 0.5, 1.5],
            u: vec![5.0, 20.0, 55.0],
            v: vec![0.0, 10.0, 5.0],
            color: Color::from_hex("#dc2626").unwrap(),
            length_pt: 14.0,
            linewidth: 0.9,
            alpha: 1.0,
            label: Some("B".into()),
            zorder: 2,
            increments: None,
            flip_barb: None,
            c_values: Some(vec![5.0, 22.0, 55.0]),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(60.0),
        });
    }

    // 3: StreamPlot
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
        fig.axes_mut(3)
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
                linewidth_range: Some((0.5, 2.0)),
                density_y: None,
                linewidth_field: None,
            });
    }

    // 4: HexBin
    {
        let mut hx = Vec::new();
        let mut hy = Vec::new();
        for i in 0..80 {
            let t = i as f64 * 0.13;
            hx.push((t * 1.7).sin() * 2.0 + (i % 5) as f64 * 0.2);
            hy.push((t * 1.1).cos() * 2.0 + (i % 7) as f64 * 0.15);
        }
        fig.axes_mut(4).unwrap().series.push(SeriesSpec::HexBin {
            x: hx,
            y: hy,
            gridsize: 8,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
    }

    // 5: TriColor + TriContour
    {
        let ax = fig.axes_mut(5).unwrap();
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
            edgecolor: Some(Color::from_hex("#1e293b").unwrap()),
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
            levels: vec![0.25, 0.5, 0.75],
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

    // 6: BoxPlot + ViolinPlot
    {
        let ax = fig.axes_mut(6).unwrap();
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![1.0, 2.0],
            groups: vec![
                BoxGroupData {
                    values: vec![1.0, 1.5, 2.0, 2.2, 2.8, 5.5],
                    label: Some("G1".into()),
                },
                BoxGroupData {
                    values: vec![2.0, 2.4, 2.9, 3.1, 3.6, 4.0],
                    label: Some("G2".into()),
                },
            ],
            width: 0.35,
            color: Color::from_hex("#60a5fa").unwrap(),
            edgecolor: Color::from_hex("#1e3a8a").unwrap(),
            show_fliers: true,
            show_means: true,
            horizontal: false,
            alpha: 0.8,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![3.0],
            groups: vec![ViolinGroupData {
                values: vec![1.2, 1.6, 2.1, 2.5, 2.9, 3.3, 3.8],
                label: Some("V1".into()),
            }],
            width: 0.5,
            color: Color::from_hex("#34d399").unwrap(),
            edgecolor: Color::from_hex("#065f46").unwrap(),
            show_box: true,
            show_median: true,
            horizontal: false,
            side: ViolinSide::Both,
            alpha: 0.7,
            label: None,
            zorder: 2,
        });
    }

    // 7: Histogram + Hatched patches + Arrow + Mathtext annotations
    {
        let ax = fig.axes_mut(7).unwrap();
        ax.series.push(SeriesSpec::Histogram {
            values: vec![1.0, 1.2, 1.4, 2.0, 2.1, 2.5, 3.0, 3.8],
            bins: 5,
            range: Some((0.5, 4.5)),
            density: true,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#8b5cf6").unwrap(),
            edgecolor: Some(Color::BLACK),
            alpha: 0.7,
            label: Some("Hist".into()),
            zorder: 1,
            hatch: HatchPattern::Cross,
        });
        ax.patches.push(PatchSpec::Rect {
            x: 1.0,
            y: 0.1,
            width: 1.0,
            height: 0.3,
            facecolor: Color::from_hex("#fde047").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.8,
            alpha: 0.6,
            hatch: HatchPattern::Vertical,
            zorder: Some(3),
        });
        ax.patches.push(PatchSpec::Arrow {
            x: 3.0,
            y: 0.5,
            xytext: [1.0, 0.2],
            text: Some("Peak".into()),
            color: Color::BLACK,
            linewidth: 1.0,
            head_length: 6.0,
            head_width: 4.0,
            font_size: None,
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: Some(4),
        });
        ax.annotations.push(AnnotationSpec {
            text: r"$\sum_{i=1}^n x_i \leq \infty$ (±°µ)".into(),
            x: 2.0,
            y: 0.5,
            color: None,
            font_size: Some(9.0),
            align: plotato_style::TextAlign::Center,
            valign: plotato_style::TextVAlign::Baseline,
            font_weight: plotato_style::FontWeight::Bold,
            italic: true,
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

    // 8: Contour (lines) + Image
    {
        let ax = fig.axes_mut(8).unwrap();
        ax.series.push(SeriesSpec::Image {
            data: vec![0.1, 0.4, 0.7, 0.2, 0.5, 0.9, 0.3, 0.6, 1.0],
            nrows: 3,
            ncols: 3,
            extent: Some([0.0, 3.0, 0.0, 3.0]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            interpolation: Interpolation::Bilinear,
            origin_lower: true,
            alpha: 0.85,
            zorder: 0,
            label: None,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![0.5, 1.5, 2.5],
            y: vec![0.5, 1.5, 2.5],
            z: vec![0.1, 0.4, 0.7, 0.2, 0.5, 0.9, 0.3, 0.6, 1.0],
            nrows: 3,
            ncols: 3,
            levels: vec![0.3, 0.6, 0.8],
            filled: false,
            colormap: "Plasma".into(),
            vmin: None,
            vmax: None,
            extend: ColorbarExtend::Both,
            linewidth: 1.0,
            linewidths: None,
            linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed]),
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    // 9: Geo axes with GeoRaster, Contour, Line, Polygon patch
    {
        let ax = fig.axes_mut(9).unwrap();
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
            alpha: 0.8,
            zorder: 0,
            label: None,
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
            colormap: "Plasma".into(),
            vmin: None,
            vmax: None,
            extend: ColorbarExtend::Neither,
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.6,
            label: None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Line {
            x: vec![-74.0, 0.0, 139.7],
            y: vec![40.7, 51.5, 35.7],
            color: Color::from_hex("#ef4444").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            label: Some("Route".into()),
            zorder: 2,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.patches.push(PatchSpec::Polygon {
            points: vec![[-30.0, -15.0], [30.0, -15.0], [30.0, 15.0], [-30.0, 15.0]],
            facecolor: Color::from_hex("#22c55e").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.4,
            hatch: HatchPattern::None,
            zorder: Some(3),
            exclude_from_bounds: false,
        });
    }

    // 10: 3D axes with Surface3D, Scatter3D, Line3D
    {
        let ax = fig.axes_mut(10).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            y: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            z: vec![0.0, 0.5, 0.2, 0.4, 1.0, 0.6, 0.1, 0.7, 0.3],
            nrows: 3,
            ncols: 3,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 0.9,
            label: Some("Surf".into()),
            vertex_colors: None,
        });
        ax.series.push(SeriesSpec::Scatter3D {
            x: vec![0.2, 1.0, 1.8],
            y: vec![0.3, 1.2, 1.7],
            z: vec![0.8, 1.2, 0.9],
            sizes: vec![24.0, 36.0, 28.0],
            color: Color::from_hex("#ef4444").unwrap(),
            c_values: Some(vec![0.1, 0.5, 0.9]),
            colormap: Some("Plasma".into()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 1.0,
            label: Some("Pts3D".into()),
        });
        ax.series.push(SeriesSpec::Line3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.2, 1.1, 0.5],
            color: Color::from_hex("#0f172a").unwrap(),
            linewidth: 1.5,
            alpha: 1.0,
            label: Some("Line3D".into()),
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
        });
    }

    // 11: 3D axes with wireframe Surface3D + Mesh3D
    {
        let ax = fig.axes_mut(11).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.1, 0.6, 0.4, 0.9],
            nrows: 2,
            ncols: 2,
            colormap: "Plasma".into(),
            vmin: None,
            vmax: None,
            wireframe: true,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        });
        ax.series.push(SeriesSpec::Mesh3D {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.8]],
            indices: vec![[0, 1, 2]],
            vertex_colors: Some(vec![
                Color::from_hex("#ef4444").unwrap(),
                Color::from_hex("#22c55e").unwrap(),
                Color::from_hex("#3b82f6").unwrap(),
            ]),
            face_color: Color::from_hex("#64748b").unwrap(),
            alpha: 0.85,
            label: Some("Mesh".into()),
        });
    }

    let layout = solve_layout(&fig).unwrap();
    let pdf = render_pdf_with_layout(&fig, &layout).unwrap();
    assert!(pdf.starts_with(b"%PDF-1."));
    assert!(pdf.windows(5).any(|w| w == b"%%EOF"));
    assert!(pdf.windows(5).any(|w| w == b"/Page") && pdf.windows(9).any(|w| w == b"/Contents"));
    assert!(
        pdf.windows(8).any(|w| w == b"/XObject") || pdf.windows(6).any(|w| w == b"/Image"),
        "expected raster image XObject for Image/GeoRaster series in PDF"
    );

    // Decompress content streams and verify real PDF vector/text/image drawing operators exist.
    use std::io::Read;
    let mut pos = 0usize;
    let mut found_path = false;
    let mut found_paint = false;
    let mut found_image_do = false;
    while let Some(rel) = pdf[pos..].windows(6).position(|w| w == b"stream") {
        let mut s_start = pos + rel + 6;
        if pdf.get(s_start) == Some(&b'\r') {
            s_start += 1;
        }
        if pdf.get(s_start) == Some(&b'\n') {
            s_start += 1;
        }
        let Some(end_rel) = pdf[s_start..].windows(9).position(|w| w == b"endstream") else {
            break;
        };
        let mut raw = &pdf[s_start..s_start + end_rel];
        while raw.ends_with(b"\n") || raw.ends_with(b"\r") {
            raw = &raw[..raw.len() - 1];
        }
        let mut dec = Vec::new();
        let mut z = flate2::read::ZlibDecoder::new(raw);
        let buf = if z.read_to_end(&mut dec).is_ok() && !dec.is_empty() {
            dec
        } else {
            raw.to_vec()
        };
        let text = String::from_utf8_lossy(&buf);
        for line in text.lines() {
            let t = line.trim();
            if t.ends_with(" m") || t.ends_with(" l") || t.ends_with(" re") {
                found_path = true;
            }
            if matches!(t, "S" | "s" | "f" | "F" | "f*" | "B" | "B*" | "b" | "b*")
                || t.ends_with(" S")
                || t.ends_with(" f")
                || t.ends_with(" f*")
                || t.ends_with(" B")
            {
                found_paint = true;
            }
            if t.ends_with(" Do") {
                found_image_do = true;
            }
        }
        pos = s_start + end_rel + 9;
    }
    assert!(
        found_path && found_paint && found_image_do,
        "decompressed PDF content stream must contain path, paint, and image XObject Do operators (path={found_path}, paint={found_paint}, do={found_image_do})"
    );
}
