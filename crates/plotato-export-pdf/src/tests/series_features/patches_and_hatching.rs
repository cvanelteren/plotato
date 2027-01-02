use super::*;

#[test]
fn hexbin_stem_pie_streamplot_patches_color_norm_and_mathtext_render() {
    use plotato_core::{ColorNorm, PatchSpec};

    let mut fig = FigureSpec::subplots(2, 3)
        .with_suptitle(r"$\Delta \text{Energy}$ ($\alpha \rightarrow \beta$, $10^{-3}$ eV)");

    // 0: HexBin + Log ColorNorm + Colorbar with Log norm
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title(r"HexBin ($\log_{10}$ norm)")
            .set_xlabel(r"$x$ ($\mu$m)")
            .set_ylabel(r"$y$ ($\mu$m)");
        ax.config.color_norm = ColorNorm::Log;
        let mut hx = Vec::new();
        let mut hy = Vec::new();
        for i in 0..50 {
            let t = i as f64 * 0.2;
            hx.push((t * 0.7).sin() * 2.0 + (i % 5) as f64 * 0.2);
            hy.push((t * 1.1).cos() * 2.0 + (i % 3) as f64 * 0.2);
        }
        ax.add_series(SeriesSpec::HexBin {
            x: hx,
            y: hy,
            gridsize: 8,
            colormap: "Viridis".to_string(),
            vmin: Some(1.0),
            vmax: Some(10.0),
            norm: ColorNorm::Log,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
    }
    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "Viridis",
        1.0,
        10.0,
        Some(r"Count ($N$)"),
    );

    // 1: Stem + all 8 PatchSpec variants + TwoSlope norm on Scatter
    if let Some(ax) = fig.axes_mut(1) {
        ax.set_title(r"Stem & Patches ($\pm\sigma$)");
        ax.config.color_norm = ColorNorm::TwoSlope { vcenter: 0.0 };
        ax.add_series(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![1.2, -0.8, 2.4, 1.5, -0.4],
            baseline: 0.0,
            line_color: Color::from_hex("#2b5b84").unwrap(),
            marker_color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.2,
            markersize: 4.5,
            alpha: 1.0,
            label: Some(r"$\psi_n$".to_string()),
            zorder: 2,
        });
        ax.add_patch(PatchSpec::HLine {
            y: 1.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 0.8,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: Some("Threshold".to_string()),
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::VLine {
            x: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#2a7b76").unwrap(),
            linewidth: 0.8,
            linestyle: LineStyle::Dotted,
            alpha: 0.8,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::HSpan {
            ymin: -0.5,
            ymax: 0.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#d4a03c").unwrap(),
            alpha: 0.18,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 0.5,
            xmax: 1.5,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#7e5a82").unwrap(),
            alpha: 0.15,
            edgecolor: Some(Color::from_hex("#7e5a82").unwrap()),
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: 2.6,
            y: 0.2,
            width: 0.7,
            height: 0.9,
            facecolor: Color::from_hex("#2a7b76").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.35,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Circle {
            cx: 3.5,
            cy: 1.5,
            radius: 0.35,
            facecolor: Color::from_hex("#c85a32").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.4,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[0.2, 1.5], [0.8, 1.5], [0.5, 2.2]],
            facecolor: Color::from_hex("#2b5b84").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.4,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        ax.add_patch(PatchSpec::Arrow {
            x: 2.0,
            y: 2.4,
            xytext: [1.1, 2.1],
            text: Some(r"$\text{Peak } x^2$".to_string()),
            color: Color::BLACK,
            linewidth: 0.9,
            head_length: 5.0,
            head_width: 3.5,
            font_size: Some(7.5),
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

    // 2: Pie with explode + show_pct + mathtext labels
    if let Some(ax) = fig.axes_mut(2) {
        ax.set_title("Pie Chart");
        ax.add_series(SeriesSpec::Pie {
            values: vec![42.0, 28.0, 18.0, 12.0],
            labels: vec![
                r"$\alpha$".to_string(),
                r"$\beta$".to_string(),
                r"$\gamma$".to_string(),
                "Other".to_string(),
            ],
            colors: vec![],
            explode: vec![0.08, 0.0, 0.0, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 0.95,
            zorder: 1,
        });
    }

    // 3: StreamPlot (colormapped with Boundary norm)
    if let Some(ax) = fig.axes_mut(3) {
        ax.set_title("StreamPlot (Boundary norm)");
        ax.config.color_norm = ColorNorm::Boundary(vec![0.0, 0.5, 1.0, 2.0]);
        let nx = 6usize;
        let ny = 6usize;
        let xs: Vec<f64> = (0..nx)
            .map(|i| -1.0 + 2.0 * i as f64 / (nx - 1) as f64)
            .collect();
        let ys: Vec<f64> = (0..ny)
            .map(|j| -1.0 + 2.0 * j as f64 / (ny - 1) as f64)
            .collect();
        let mut u = Vec::with_capacity(nx * ny);
        let mut v = Vec::with_capacity(nx * ny);
        for &y in &ys {
            for &x in &xs {
                u.push(-y);
                v.push(x);
            }
        }
        ax.add_series(SeriesSpec::StreamPlot {
            x: xs,
            y: ys,
            u,
            v,
            nrows: ny,
            ncols: nx,
            density: 0.7,
            color: None,
            colormap: Some("Plasma".to_string()),
            linewidth: 1.0,
            arrow_size: 1.0,
            alpha: 0.9,
            label: Some("Vortex".to_string()),
            zorder: 1,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            density_y: None,
            linewidth_field: None,
        });
    }

    // 4: StreamPlot (uniform color)
    if let Some(ax) = fig.axes_mut(4) {
        ax.set_title("StreamPlot (Uniform)");
        let xs = vec![0.0, 1.0, 2.0];
        let ys = vec![0.0, 1.0, 2.0];
        let u = vec![1.0; 9];
        let v = vec![0.5; 9];
        ax.add_series(SeriesSpec::StreamPlot {
            x: xs,
            y: ys,
            u,
            v,
            nrows: 3,
            ncols: 3,
            density: 0.6,
            color: Some(Color::from_hex("#2b5b84").unwrap()),
            colormap: None,
            linewidth: 1.1,
            arrow_size: 1.1,
            alpha: 1.0,
            label: None,
            zorder: 1,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            density_y: None,
            linewidth_field: None,
        });
    }

    // 5: Image with TwoSlope ColorNorm + colorbar
    if let Some(ax) = fig.axes_mut(5) {
        ax.set_title(r"$T_{max} \approx 10^2$");
        ax.config.color_norm = ColorNorm::TwoSlope { vcenter: 0.0 };
        ax.add_series(SeriesSpec::Image {
            data: vec![-2.0, -1.0, 0.0, 1.0, 4.0, 8.0, -0.5, 0.5, 2.0],
            nrows: 3,
            ncols: 3,
            extent: Some([0.0, 3.0, 0.0, 3.0]),
            colormap: "BuRd".to_string(),
            vmin: Some(-2.0),
            vmax: Some(8.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
    }
    fig.add_colorbar(
        GuideTarget::Axes(5),
        Side::Bottom,
        "BuRd",
        -2.0,
        8.0,
        Some(r"$\Delta T$"),
    );

    assert_eq!(
        plotato_style::format_mathtext(r"$\alpha \rightarrow \beta, 10^{-3}$"),
        "α → β, 10⁻³"
    );
    let pdf = render_pdf(&fig).expect("v0.2.0 feature suite PDF should render");
    assert_valid_pdf(&pdf);
}

#[test]
fn v030_hatching_series_and_patches_produce_valid_pdf() {
    use plotato_core::PatchSpec;

    let mut fig = FigureSpec::subplots(2, 2).with_suptitle("v0.3.0 Hatching Patterns");

    // Subplot 0: Bar with Slash + FillBetween with Dots
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Hatched Bars & Fill");
        ax.add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0, 2.0],
            heights: vec![2.0, 3.5, 1.8],
            bottoms: None,
            width: 0.55,
            horizontal: false,
            color: Color::from_hex("#2b5b84").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.7,
            label: Some("Slash Bar".to_string()),
            category_labels: None,
            hatch: HatchPattern::Slash,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::FillBetween {
            x: vec![-0.4, 0.5, 1.5, 2.4],
            y1: vec![1.0, 1.4, 1.2, 0.9],
            y2: vec![0.2, 0.3, 0.25, 0.15],
            color: Color::from_hex("#d4a03c").unwrap(),
            alpha: 0.35,
            edgecolor: Some(Color::from_hex("#22252A").unwrap()),
            edgewidth: 0.6,
            label: Some("Dots Band".to_string()),
            hatch: HatchPattern::Dots,
            zorder: 2,
        });
    }

    // Subplot 1: Histogram with Cross
    if let Some(ax) = fig.axes_mut(1) {
        ax.set_title("Hatched Histogram");
        ax.add_series(SeriesSpec::Histogram {
            values: vec![0.2, 0.4, 0.5, 0.8, 1.1, 1.3, 1.7, 1.9, 2.2, 2.5],
            bins: 4,
            range: None,
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#2a7b76").unwrap(),
            edgecolor: Some(Color::BLACK),
            alpha: 0.65,
            label: Some("Cross Hist".to_string()),
            hatch: HatchPattern::Cross,
            zorder: 1,
        });
    }

    // Subplot 2: BoxPlot with Plus
    if let Some(ax) = fig.axes_mut(2) {
        ax.set_title("Hatched BoxPlot");
        ax.add_series(SeriesSpec::BoxPlot {
            groups: vec![
                BoxGroupData {
                    label: Some("A".to_string()),
                    values: vec![1.0, 1.4, 1.8, 2.1, 2.5, 3.0],
                },
                BoxGroupData {
                    label: Some("B".to_string()),
                    values: vec![1.5, 2.0, 2.4, 2.8, 3.2, 3.8],
                },
            ],
            positions: vec![0.0, 1.0],
            width: 0.5,
            horizontal: false,
            show_fliers: true,
            show_means: true,
            color: Color::from_hex("#c85a32").unwrap(),
            edgecolor: Color::BLACK,
            alpha: 0.6,
            label: Some("Plus Box".to_string()),
            hatch: HatchPattern::Plus,
            zorder: 1,
        });
    }

    // Subplot 3: Hatched PatchSpec::{Rect, Circle, Polygon, HSpan, VSpan}
    if let Some(ax) = fig.axes_mut(3) {
        ax.set_title("Hatched Patches");
        ax.config.xlim = Some((0.0, 4.0));
        ax.config.ylim = Some((0.0, 4.0));
        ax.add_patch(PatchSpec::HSpan {
            ymin: 0.2,
            ymax: 0.9,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#d4a03c").unwrap(),
            alpha: 0.25,
            edgecolor: Some(Color::BLACK),
            label: None,
            hatch: HatchPattern::Horizontal,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 0.2,
            xmax: 0.9,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#7e5a82").unwrap(),
            alpha: 0.25,
            edgecolor: Some(Color::BLACK),
            label: None,
            hatch: HatchPattern::Vertical,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: 1.2,
            y: 1.2,
            width: 1.0,
            height: 1.0,
            facecolor: Color::from_hex("#2b5b84").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.4,
            hatch: HatchPattern::BackSlash,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Circle {
            cx: 3.0,
            cy: 2.8,
            radius: 0.6,
            facecolor: Color::from_hex("#c85a32").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.45,
            hatch: HatchPattern::Dots,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[2.2, 0.5], [3.6, 0.5], [2.9, 1.8]],
            facecolor: Color::from_hex("#2a7b76").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.45,
            hatch: HatchPattern::Cross,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    let pdf = render_pdf(&fig).expect("hatched v0.3.0 PDF should render");
    assert_valid_pdf(&pdf);
}
