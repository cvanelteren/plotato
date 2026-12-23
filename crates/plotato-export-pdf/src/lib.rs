//! Publication PDF exporter for Plotato powered by `krilla`.

mod draw;
mod font;

use krilla::page::PageSettings;
use krilla::{Document, SerializeSettings};
use plotato_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput, TextMode};
use plotato_layout::{LayoutError, LayoutResult, solve_layout_with_text_mode};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PdfError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] plotato_style::StyleError),
    #[error("pdf generation error: {0}")]
    Generation(String),
}

/// Pluggable PDF rendering backend powered by `krilla`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PdfBackend;

impl RenderBackend for PdfBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Pdf
    }

    fn name(&self) -> &'static str {
        "pdf"
    }

    fn render(&self, spec: &FigureSpec, _options: &RenderOptions) -> Result<RenderOutput, String> {
        render_pdf(spec)
            .map(RenderOutput::Pdf)
            .map_err(|e| e.to_string())
    }
}

pub fn render_pdf(spec: &FigureSpec) -> Result<Vec<u8>, PdfError> {
    render_pdf_with_compression(spec, true)
}

#[inline]
fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

/// Render `spec` to PDF bytes, optionally disabling Flate content-stream compression
/// (`compress = false`) for faster export at the cost of larger output size.
pub fn render_pdf_with_compression(spec: &FigureSpec, compress: bool) -> Result<Vec<u8>, PdfError> {
    let eff_mode = native_fallback_text_mode(spec.text_mode);
    let layout = solve_layout_with_text_mode(spec, eff_mode)?;
    render_pdf_with_layout_and_compression(spec, &layout, compress)
}

pub fn render_pdf_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<Vec<u8>, PdfError> {
    render_pdf_with_layout_and_compression(spec, layout, true)
}

/// Render `spec` with a pre-solved `layout` to PDF bytes, controlling Flate content-stream
/// compression via `compress`.
pub fn render_pdf_with_layout_and_compression(
    spec: &FigureSpec,
    layout: &LayoutResult,
    compress: bool,
) -> Result<Vec<u8>, PdfError> {
    let width = layout.figure_width_pt as f32;
    let height = layout.figure_height_pt as f32;
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Err(PdfError::Generation(format!(
            "invalid page dimensions: {}x{} pt",
            layout.figure_width_pt, layout.figure_height_pt
        )));
    }

    let page_settings = PageSettings::from_wh(width, height).ok_or_else(|| {
        PdfError::Generation(format!(
            "krilla rejected page dimensions: {width}x{height} pt"
        ))
    })?;

    let _pdf_text_mode_guard =
        font::ActivePdfTextModeGuard::set(native_fallback_text_mode(spec.text_mode));
    let family_spec = layout.theme.font_families.join(", ");
    let fonts = font::load_fonts_for_family(&family_spec)?;

    let serialize_settings = SerializeSettings {
        compress_content_streams: compress,
        ..SerializeSettings::default()
    };
    let mut document = Document::new_with(serialize_settings);
    {
        let mut page = document.start_page_with(page_settings);
        let mut surface = page.surface();
        draw::render_page(&mut surface, spec, layout, fonts)?;
        surface.finish();
        page.finish();
    }

    document
        .finish()
        .map_err(|e| PdfError::Generation(format!("krilla finish failed: {e:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{
        AbcConfig, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D, GuideTarget,
        Interpolation, LegendLocation, ScaleKind, SeriesSpec, Side, StepMode, ViolinGroupData,
    };
    use plotato_layout::solve_layout;
    use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign};

    #[test]
    fn single_line_plot_produces_valid_pdf_header_and_trailer() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Line Check");
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, f64::NAN, 3.0, 4.0],
            vec![0.5, 1.5, 1.0, f64::NAN, 2.2, 3.1],
            Some("Signal"),
        )
        .unwrap();
        if let Some(ax) = fig.axes_mut(0) {
            ax.set_title("Sub").set_xlabel("X (s)").set_ylabel("Y (mV)");
            ax.config.grid_x = Some(true);
            ax.config.grid_y = Some(true);
        }
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

        let pdf = render_pdf(&fig).expect("render_pdf should succeed");
        assert!(
            pdf.len() > 200,
            "PDF output unexpectedly small: {}",
            pdf.len()
        );
        assert!(pdf.starts_with(b"%PDF-"), "missing %PDF- header");
        let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
        assert!(tail.contains("%%EOF"), "missing %%EOF trailer in: {tail:?}");
    }

    #[test]
    fn uncompressed_fast_pdf_mode_produces_valid_pdf_with_matching_page_count() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Fast PDF Check");
        let xs: Vec<f64> = (0..500).map(|i| i as f64 * 0.02).collect();
        let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        fig.add_line(0, xs, ys, Some("Wave")).unwrap();

        let pdf_compressed = render_pdf_with_compression(&fig, true).unwrap();
        let pdf_uncompressed = render_pdf_with_compression(&fig, false).unwrap();

        assert!(pdf_compressed.starts_with(b"%PDF-"));
        assert!(pdf_uncompressed.starts_with(b"%PDF-"));
        let tail_u =
            String::from_utf8_lossy(&pdf_uncompressed[pdf_uncompressed.len().saturating_sub(64)..]);
        assert!(
            tail_u.contains("%%EOF"),
            "missing %%EOF trailer in uncompressed PDF: {tail_u:?}"
        );
        // Both are single-page PDFs with matching `/Count 1`
        let c_str = String::from_utf8_lossy(&pdf_compressed);
        let u_str = String::from_utf8_lossy(&pdf_uncompressed);
        assert!(c_str.contains("/Count 1"));
        assert!(u_str.contains("/Count 1"));
        assert!(
            pdf_uncompressed.len() > pdf_compressed.len(),
            "uncompressed PDF ({}) should be larger than compressed PDF ({})",
            pdf_uncompressed.len(),
            pdf_compressed.len()
        );
    }

    #[test]
    fn dense_100k_line_pdf_compression_modes() {
        let mut fig = FigureSpec::subplots(1, 1);
        let n = 100_000usize;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.0001).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| (x * 4.0).sin() + 0.25 * (x * 23.0).cos())
            .collect();
        fig.add_line(0, xs, ys, None).unwrap();
        fig.axes_mut(0).unwrap().set_title("100k PDF");

        // Warmup
        let _ = render_pdf_with_compression(&fig, true).unwrap();
        let _ = render_pdf_with_compression(&fig, false).unwrap();

        let mut t_comp = Vec::with_capacity(3);
        let mut len_comp = 0usize;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let b = render_pdf_with_compression(&fig, true).unwrap();
            t_comp.push(t0.elapsed().as_secs_f64() * 1000.0);
            len_comp = b.len();
            assert!(b.starts_with(b"%PDF-"));
        }
        let mut t_raw = Vec::with_capacity(3);
        let mut len_raw = 0usize;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let b = render_pdf_with_compression(&fig, false).unwrap();
            t_raw.push(t0.elapsed().as_secs_f64() * 1000.0);
            len_raw = b.len();
            assert!(b.starts_with(b"%PDF-"));
        }
        t_comp.sort_by(f64::total_cmp);
        t_raw.sort_by(f64::total_cmp);
        eprintln!(
            "[pdf-100k] compress=true: median={:.2}ms ({len_comp} bytes) | compress=false: median={:.2}ms ({len_raw} bytes)",
            t_comp[1], t_raw[1]
        );
        assert!(len_raw > len_comp);
    }

    #[test]
    #[ignore]
    fn bench_wave2_100k_pdf_deflate() {
        let mut fig = FigureSpec::subplots(1, 1);
        let n = 100_000usize;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.0001).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| (x * 4.0).sin() + 0.25 * (x * 23.0).cos())
            .collect();
        fig.add_line(0, xs, ys, None).unwrap();
        fig.axes_mut(0).unwrap().set_title("100k PDF");

        // Warmup
        let _ = render_pdf_with_compression(&fig, true).unwrap();

        let runs = 7usize;
        let mut t_comp = Vec::with_capacity(runs);
        let mut last_bytes = Vec::new();
        for _ in 0..runs {
            let t0 = std::time::Instant::now();
            let b = render_pdf_with_compression(&fig, true).unwrap();
            t_comp.push(t0.elapsed().as_secs_f64() * 1000.0);
            last_bytes = b;
        }
        t_comp.sort_by(f64::total_cmp);
        if let Ok(out_path) = std::env::var("PLOTATO_BENCH_PDF_OUT") {
            std::fs::write(&out_path, &last_bytes).unwrap();
        }
        eprintln!(
            "[BENCH pdf_100k compress=true] median={:.2}ms | min={:.2}ms | bytes={}",
            t_comp[runs / 2],
            t_comp[0],
            last_bytes.len()
        );
    }

    #[test]
    fn multi_subplot_scientific_figure_with_3d_renders_cleanly() {
        let mut fig = FigureSpec::subplots(2, 3)
            .with_suptitle("Multi-Modal Scientific Benchmark")
            .with_abc(AbcConfig::default());

        // Subplot 0: Lines (step + dashes + markers) + Scatter with colormap
        if let Some(ax) = fig.axes_mut(0) {
            ax.set_title("Lines & Scatter")
                .set_xlabel("Time (s)")
                .set_ylabel("Amplitude");
            ax.add_series(SeriesSpec::Line {
                x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
                y: vec![1.0, 2.4, 1.8, 3.2, 2.9],
                label: Some("Step Dashed".to_string()),
                color: Color::from_hex("#2b5b84").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::TriangleUp,
                markersize: 4.5,
                alpha: 0.9,
                step: StepMode::Post,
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
                x: vec![0.5, 1.5, 2.5, 3.5],
                y: vec![1.2, 2.0, 2.7, 3.0],
                sizes: vec![20.0, 36.0, 49.0, 25.0],
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: Some(vec![0.1, 0.4, 0.7, 1.0]),
                colormap: Some("Viridis".to_string()),
                vmin: Some(0.0),
                vmax: Some(1.0),
                marker: MarkerShape::Circle,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.95,
                label: Some("Samples".to_string()),
                zorder: 3,
                source_len: None,
                source_indices: None,
            });
            ax.add_annotation(AnnotationSpec {
                text: "Peak".to_string(),
                x: 0.5,
                y: 0.85,
                color: None,
                font_size: None,
                align: TextAlign::Center,
                valign: Default::default(),
                font_weight: Default::default(),
                linespacing: None,
                in_axes_fraction: true,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
            });
        }
        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            None,
            Some("Series"),
        );

        let theme = fig.theme.clone();
        // Subplot 1: Bars + FillBetween + ErrorBar
        if let Some(ax) = fig.axes_mut(1) {
            ax.set_title("Bars & Error");
            ax.add_bar(
                vec![0.0, 1.0, 2.0],
                vec![3.2, 4.5, 2.8],
                0.5,
                Some("Mean"),
                &theme,
            );
            ax.add_series(SeriesSpec::ErrorBar {
                x: vec![0.0, 1.0, 2.0],
                y: vec![3.2, 4.5, 2.8],
                xerr: None,
                yerr: Some(vec![0.4, 0.6, 0.3]),
                color: Color::BLACK,
                linewidth: 1.0,
                capsize: 3.0,
                xerr_low: None,
                yerr_low: None,
                ecolor: None,
                elinewidth: None,
                capthick: None,
                marker: MarkerShape::Diamond,
                markersize: 3.5,
                alpha: 1.0,
                label: None,
                zorder: 4,
            });
        }

        // Subplot 2: Heatmap (Image) + Colorbar
        if let Some(ax) = fig.axes_mut(2) {
            ax.set_title("Heatmap");
            let mut data = Vec::with_capacity(16);
            for r in 0..4 {
                for c in 0..4 {
                    data.push((r * 4 + c) as f64);
                }
            }
            ax.add_series(SeriesSpec::Image {
                data,
                nrows: 4,
                ncols: 4,
                extent: Some([0.0, 4.0, 0.0, 4.0]),
                colormap: "Fire".to_string(),
                vmin: Some(0.0),
                vmax: Some(15.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
        }
        fig.add_colorbar(
            GuideTarget::Axes(2),
            Side::Right,
            "Fire",
            0.0,
            15.0,
            Some("Intensity"),
        );

        // Subplot 3: Histogram + FillBetween
        if let Some(ax) = fig.axes_mut(3) {
            ax.set_title("Distribution")
                .set_xlabel("Value")
                .set_ylabel("Count");
            ax.add_histogram(
                vec![0.2, 0.5, 0.7, 1.1, 1.2, 1.4, 1.8, 2.1, 2.3, 2.8],
                5,
                Some("Hist"),
                &theme,
            );
            ax.add_fill_between(
                vec![0.0, 1.0, 2.0, 3.0],
                vec![0.5, 1.2, 1.5, 0.4],
                vec![0.0, 0.2, 0.3, 0.0],
                Some("Band"),
                &theme,
            );
        }

        // Subplot 4: BoxPlot + ViolinPlot
        if let Some(ax) = fig.axes_mut(4) {
            ax.set_title("Box & Violin");
            ax.add_series(SeriesSpec::ViolinPlot {
                groups: vec![ViolinGroupData {
                    label: Some("A".to_string()),
                    values: vec![1.0, 1.5, 1.7, 2.0, 2.1, 2.4, 3.0],
                }],
                positions: vec![0.0],
                width: 0.6,
                horizontal: false,
                side: plotato_core::ViolinSide::Both,
                show_box: true,
                show_median: true,
                color: Color::from_hex("#2a7b76").unwrap(),
                edgecolor: Color::from_hex("#22252A").unwrap(),
                alpha: 0.7,
                label: None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::BoxPlot {
                groups: vec![BoxGroupData {
                    label: Some("B".to_string()),
                    values: vec![1.2, 1.8, 2.0, 2.3, 2.6, 4.5],
                }],
                positions: vec![1.0],
                width: 0.5,
                horizontal: false,
                show_fliers: true,
                show_means: true,
                color: Color::from_hex("#d4a03c").unwrap(),
                edgecolor: Color::from_hex("#22252A").unwrap(),
                alpha: 0.85,
                label: None,
                hatch: HatchPattern::None,
                zorder: 2,
            });
        }

        // Subplot 5: 3D Surface + Line3D
        if let Some(ax) = fig.axes_mut(5) {
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
            ax.set_title("3D Surface").set_xlabel("X").set_ylabel("Y");
            ax.config.zlabel = Some("Z".to_string());
            let nx = 10usize;
            let ny = 10usize;
            let xs: Vec<f64> = (0..nx)
                .map(|i| -1.0 + 2.0 * i as f64 / (nx - 1) as f64)
                .collect();
            let ys: Vec<f64> = (0..ny)
                .map(|j| -1.0 + 2.0 * j as f64 / (ny - 1) as f64)
                .collect();
            let mut zs = Vec::with_capacity(nx * ny);
            for &y in &ys {
                for &x in &xs {
                    zs.push((x * x + y * y).cos());
                }
            }
            ax.add_series(SeriesSpec::Surface3D {
                x: xs,
                y: ys,
                z: zs,
                nrows: ny,
                ncols: nx,
                colormap: "Viridis".to_string(),
                vmin: None,
                vmax: None,
                wireframe: true,
                alpha: 0.95,
                label: None,
            });
            ax.add_series(SeriesSpec::Line3D {
                x: vec![-1.0, 0.0, 1.0],
                y: vec![-1.0, 0.0, 1.0],
                z: vec![0.0, 1.1, 0.0],
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.8,
                alpha: 1.0,
                label: None,
            });
        }

        let pdf = render_pdf(&fig).expect("complex multi-subplot PDF should render");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 2000);
    }

    #[test]
    fn quadmesh_contour_quiver_and_log_scale_render_cleanly() {
        let mut fig = FigureSpec::subplots(1, 2);

        if let Some(ax) = fig.axes_mut(0) {
            ax.set_title("Contour & Quiver");
            let xs: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0];
            let ys: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0];
            let mut zs = Vec::with_capacity(16);
            for &y in &ys {
                for &x in &xs {
                    zs.push((x - 1.5_f64).powi(2) + (y - 1.5_f64).powi(2));
                }
            }
            ax.add_series(SeriesSpec::Contour {
                x: xs.clone(),
                y: ys.clone(),
                z: zs.clone(),
                nrows: 4,
                ncols: 4,
                levels: vec![0.5, 1.5, 2.5, 3.5],
                filled: true,
                extend: plotato_core::ColorbarExtend::Neither,
                colormap: "Ice".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.5),
                linewidth: 0.8,
                linestyles: None,
                alpha: 0.85,
                label: None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::Contour {
                x: xs,
                y: ys,
                z: zs,
                nrows: 4,
                ncols: 4,
                levels: vec![1.0, 2.0, 3.0],
                filled: false,
                extend: plotato_core::ColorbarExtend::Neither,
                colormap: "Greys".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.5),
                linewidth: 0.8,
                linestyles: None,
                alpha: 1.0,
                label: None,
                zorder: 2,
            });
            ax.add_series(SeriesSpec::Quiver {
                x: vec![0.5, 1.5, 2.5],
                y: vec![0.5, 1.5, 2.5],
                u: vec![0.4, -0.3, 0.2],
                v: vec![0.3, 0.5, -0.4],
                color: Color::BLACK,
                scale: None,
                linewidth: 1.0,
                head_length: 3.0,
                head_width: 2.0,
                alpha: 1.0,
                label: None,
                zorder: 3,
            });
        }

        if let Some(ax) = fig.axes_mut(1) {
            ax.set_title("QuadMesh + Log");
            ax.config.yscale = ScaleKind::Log { base: 10.0 };
            ax.add_series(SeriesSpec::QuadMesh {
                x_edges: vec![0.0, 1.0, 2.0],
                y_edges: vec![1.0, 10.0, 100.0],
                z: vec![0.2, 0.8, 0.5, 0.9],
                nrows: 2,
                ncols: 2,
                colormap: "Plasma".to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                alpha: 1.0,
                edgecolor: None,
                linewidth: None,
                label: None,
                zorder: 1,
            });
        }

        let pdf = render_pdf(&fig).expect("contour/quiver/quadmesh/log PDF should render");
        assert!(pdf.starts_with(b"%PDF-"));
    }

    #[test]
    fn scatter3d_mesh3d_horizontal_variants_and_outer_guides_render() {
        let mut fig = FigureSpec::subplots(1, 2).with_suptitle("3D Mesh & Horizontal");
        let theme = fig.theme.clone();

        if let Some(ax) = fig.axes_mut(0) {
            ax.set_title("Horizontal + Rotated Ticks")
                .set_xlabel("Magnitude")
                .set_ylabel("Group");
            ax.config.tick_rotation_x = 45.0;
            ax.add_series(SeriesSpec::Bar {
                positions: vec![0.0, 1.0],
                heights: vec![2.5, 4.0],
                bottoms: None,
                width: 0.4,
                horizontal: true,
                color: Color::from_hex("#2b5b84").unwrap(),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.9,
                label: Some("Horiz Bar".to_string()),
                category_labels: None,
                hatch: HatchPattern::None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::BoxPlot {
                groups: vec![BoxGroupData {
                    label: Some("G1".to_string()),
                    values: vec![1.0, 2.0, 2.5, 3.0, 3.8],
                }],
                positions: vec![2.0],
                width: 0.4,
                horizontal: true,
                show_fliers: true,
                show_means: true,
                color: Color::from_hex("#7e5a82").unwrap(),
                edgecolor: Color::BLACK,
                alpha: 0.8,
                label: Some("Horiz Box".to_string()),
                hatch: HatchPattern::None,
                zorder: 2,
            });
            ax.add_series(SeriesSpec::Line {
                x: vec![0.5, 1.5, 2.5, 3.5],
                y: vec![0.2, 0.8, 1.4, 2.0],
                label: Some("Markers".to_string()),
                color: theme.cycle.color_at(1),
                linewidth: 1.2,
                linestyle: LineStyle::DashDot,
                marker: MarkerShape::Star,
                markersize: 5.0,
                alpha: 1.0,
                step: StepMode::Mid,
                zorder: 3,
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

        if let Some(ax) = fig.axes_mut(1) {
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
            ax.set_title("Scatter3D & Mesh3D")
                .set_xlabel("X")
                .set_ylabel("Y");
            ax.config.zlabel = Some("Z".to_string());
            ax.add_series(SeriesSpec::Mesh3D {
                vertices: vec![
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.5, 1.0, 0.0],
                    [0.5, 0.5, 1.0],
                ],
                indices: vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
                vertex_colors: Some(vec![
                    Color::from_hex("#2b5b84").unwrap(),
                    Color::from_hex("#c85a32").unwrap(),
                    Color::from_hex("#2a7b76").unwrap(),
                    Color::from_hex("#d4a03c").unwrap(),
                ]),
                face_color: Color::from_hex("#2b5b84").unwrap(),
                alpha: 0.85,
                label: Some("Tetra".to_string()),
            });
            ax.add_series(SeriesSpec::Scatter3D {
                x: vec![0.2, 0.8, 0.5],
                y: vec![0.2, 0.3, 0.9],
                z: vec![0.4, 0.6, 0.8],
                sizes: vec![18.0, 25.0, 32.0],
                color: Color::BLACK,
                c_values: Some(vec![0.0, 0.5, 1.0]),
                colormap: Some("Plasma".to_string()),
                vmin: Some(0.0),
                vmax: Some(1.0),
                alpha: 1.0,
                label: Some("Pts3D".to_string()),
            });
        }

        fig.add_colorbar(
            GuideTarget::Axes(1),
            Side::Bottom,
            "Plasma",
            0.0,
            1.0,
            Some("Scale"),
        );
        fig.add_legend(
            GuideTarget::Figure,
            LegendLocation::OuterTop,
            None,
            Some("All"),
        );

        let layout = solve_layout(&fig).expect("layout should solve");
        let pdf =
            render_pdf_with_layout(&fig, &layout).expect("render_pdf_with_layout should pass");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 2000);
    }

    fn assert_valid_pdf(pdf: &[u8]) {
        assert!(
            pdf.len() > 250,
            "PDF output unexpectedly small: {}",
            pdf.len()
        );
        assert!(pdf.starts_with(b"%PDF-"), "missing %PDF- header");
        let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
        assert!(tail.contains("%%EOF"), "missing %%EOF trailer in: {tail:?}");
    }

    #[test]
    fn pdf_backend_trait_renders_valid_pdf() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Wave"))
            .unwrap();
        let backend = PdfBackend;
        assert_eq!(backend.kind(), BackendKind::Pdf);
        assert_eq!(backend.name(), "pdf");
        let out = backend
            .render(&fig, &RenderOptions::default())
            .expect("PdfBackend::render should succeed");
        match out {
            RenderOutput::Pdf(bytes) => assert_valid_pdf(&bytes),
            other => panic!("expected RenderOutput::Pdf, got {other:?}"),
        }
    }

    #[test]
    fn polar_projection_and_polar_series_produce_valid_pdf() {
        use std::f64::consts::TAU;
        let mut fig = FigureSpec::subplots(1, 1);
        if let Some(ax) = fig.axes_mut(0) {
            ax.projection = AxesProjection::Polar;
            ax.set_title("Polar Rose & Bars");
            let n = 64usize;
            let theta: Vec<f64> = (0..=n).map(|i| TAU * i as f64 / n as f64).collect();
            let r: Vec<f64> = theta.iter().map(|&t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
            let r_lo: Vec<f64> = vec![0.2; n + 1];
            ax.add_series(SeriesSpec::FillBetween {
                x: theta.clone(),
                y1: r.clone(),
                y2: r_lo,
                color: Color::from_hex("#2b5b84").unwrap(),
                alpha: 0.25,
                edgecolor: None,
                edgewidth: 0.0,
                label: Some("Band".to_string()),
                hatch: HatchPattern::None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::Line {
                x: theta,
                y: r,
                label: Some("Rose".to_string()),
                color: Color::from_hex("#2b5b84").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 3.0,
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
            ax.add_series(SeriesSpec::Bar {
                positions: vec![0.4, 1.8, 3.5],
                heights: vec![0.8, 1.2, 0.9],
                bottoms: Some(vec![0.1, 0.1, 0.1]),
                width: 0.35,
                horizontal: false,
                color: Color::from_hex("#c85a32").unwrap(),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.5,
                alpha: 0.75,
                label: Some("Sectors".to_string()),
                category_labels: None,
                hatch: HatchPattern::None,
                zorder: 0,
            });
            ax.add_series(SeriesSpec::Scatter {
                x: vec![0.0, 1.57, 3.14],
                y: vec![1.5, 1.0, 0.5],
                sizes: vec![24.0],
                color: Color::from_hex("#2a7b76").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Diamond,
                edgecolor: Some(Color::WHITE),
                edgewidth: 0.5,
                alpha: 1.0,
                label: None,
                zorder: 3,
                source_len: None,
                source_indices: None,
            });
        }
        let pdf = render_pdf(&fig).expect("polar PDF should render");
        assert_valid_pdf(&pdf);
    }

    #[test]
    fn geo_and_globe3d_projections_produce_valid_pdf() {
        let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Geo & Globe3D");
        if let Some(ax) = fig.axes_mut(0) {
            ax.projection = AxesProjection::Geo {
                projection: plotato_core::GeoProjection::Robinson,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
                land_color: Some(Color::from_hex("#e8e2d5").unwrap()),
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
            };
            ax.set_title("Robinson World");
            ax.add_series(SeriesSpec::Line {
                x: vec![-74.0, -0.1, 139.7],
                y: vec![40.7, 51.5, 35.7],
                label: Some("Flight".to_string()),
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::Circle,
                markersize: 4.0,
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
                sizes: vec![25.0],
                color: Color::from_hex("#2b5b84").unwrap(),
                c_values: Some(vec![1.0, 2.0, 3.0, 4.0]),
                colormap: Some("Fire".to_string()),
                vmin: Some(1.0),
                vmax: Some(4.0),
                marker: MarkerShape::Circle,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.5,
                alpha: 0.95,
                label: None,
                zorder: 3,
                source_len: None,
                source_indices: None,
            });
        }
        if let Some(ax) = fig.axes_mut(1) {
            ax.projection = AxesProjection::Globe3D {
                camera: Camera3D {
                    elev_deg: 25.0,
                    azim_deg: -30.0,
                    ..Camera3D::default()
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Color::from_hex("#2b5b84").unwrap(),
                land_color: Color::from_hex("#7ea870").unwrap(),
                show_borders: false,
                show_rivers: false,
            };
            ax.set_title("3D Globe");
            ax.add_series(SeriesSpec::Line {
                x: vec![-74.0, -0.1, 31.2],
                y: vec![40.7, 51.5, 30.0],
                label: None,
                color: Color::from_hex("#d4a03c").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::Circle,
                markersize: 3.5,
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

        let pdf = render_pdf(&fig).expect("geo & globe3d PDF should render");
        assert_valid_pdf(&pdf);

        // Also verify Orthographic land-fill horizon clipping path
        let mut ortho_fig = FigureSpec::subplots(1, 1);
        ortho_fig.axes[0].projection = AxesProjection::Geo {
            projection: plotato_core::GeoProjection::Orthographic {
                center_lon: -20.0,
                center_lat: 35.0,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
            land_color: Some(Color::from_hex("#ded8ca").unwrap()),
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
        };
        let ortho_pdf = render_pdf(&ortho_fig).expect("orthographic geo PDF should render");
        assert_valid_pdf(&ortho_pdf);

        // Verify Globe3D honors camera elev_deg/azim_deg and Scatter overlays
        let mut g1 = FigureSpec::subplots(1, 1);
        g1.axes[0].projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 20.0,
                azim_deg: 10.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_rgba8(216, 234, 246, 255),
            land_color: Color::from_rgba8(213, 222, 200, 255),
            show_borders: false,
            show_rivers: false,
        };
        g1.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![0.0, 170.0],
            y: vec![20.0, 20.0],
            sizes: vec![25.0],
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
        let g1_pdf = render_pdf(&g1).expect("globe3d view 1 PDF should render");
        assert_valid_pdf(&g1_pdf);

        let mut g2 = g1.clone();
        if let AxesProjection::Globe3D { ref mut camera, .. } = g2.axes[0].projection {
            camera.elev_deg = -40.0;
            camera.azim_deg = -130.0;
        }
        let g2_pdf = render_pdf(&g2).expect("globe3d view 2 PDF should render");
        assert_valid_pdf(&g2_pdf);
        assert_ne!(g1_pdf, g2_pdf);
    }

    #[test]
    fn twin_axes_and_recursive_panels_produce_valid_pdf() {
        use plotato_core::{AxesSpec, GridCell, PanelSpec};

        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.theme.clone();
        if let Some(ax) = fig.axes_mut(0) {
            ax.set_title("Twins & Panels")
                .set_xlabel("X")
                .set_ylabel("Left Y");
            ax.add_line(
                vec![0.0, 1.0, 2.0, 3.0],
                vec![1.0, 4.0, 2.0, 5.0],
                Some("Primary"),
                &theme,
            );

            let mut tx = AxesSpec::new(
                101,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            tx.set_ylabel("Right Y ($10^{-3}$)");
            tx.add_series(SeriesSpec::Line {
                x: vec![0.0, 1.0, 2.0, 3.0],
                y: vec![100.0, 250.0, 180.0, 320.0],
                label: Some("TwinX".to_string()),
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.4,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::Square,
                markersize: 3.5,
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
            ax.twin_x = Some(Box::new(tx));

            let mut ty = AxesSpec::new(
                102,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            ty.set_xlabel("Top X");
            ty.add_series(SeriesSpec::Line {
                x: vec![10.0, 20.0, 30.0, 40.0],
                y: vec![2.0, 3.5, 3.0, 4.5],
                label: Some("TwinY".to_string()),
                color: Color::from_hex("#2a7b76").unwrap(),
                linewidth: 1.2,
                linestyle: LineStyle::Dotted,
                marker: MarkerShape::None,
                markersize: 3.0,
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
            ax.twin_y = Some(Box::new(ty));

            let mut panel_ax = AxesSpec::new(
                201,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            panel_ax.set_xlabel("Hist");
            panel_ax.add_histogram(vec![1.2, 1.8, 2.3, 3.1, 3.8, 4.2, 4.6], 4, None, &theme);
            ax.panels.push(PanelSpec {
                side: Side::Right,
                width_pt: 36.0,
                pad_pt: 6.0,
                axes: Box::new(panel_ax),
                share: true,
            });

            let mut top_panel = AxesSpec::new(
                202,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            top_panel.add_bar(
                vec![0.0, 1.0, 2.0, 3.0],
                vec![1.0, 2.0, 1.5, 2.5],
                0.6,
                None,
                &theme,
            );
            ax.panels.push(PanelSpec {
                side: Side::Top,
                width_pt: 28.0,
                pad_pt: 6.0,
                axes: Box::new(top_panel),
                share: true,
            });
        }

        let pdf = render_pdf(&fig).expect("twin + panels PDF should render");
        assert_valid_pdf(&pdf);
    }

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

    #[test]
    fn v030_barbs_tricolor_tricontour_insets_and_secondary_axes_produce_valid_pdf() {
        use plotato_core::{AbcLocation, AxesSpec, GridCell, InsetSpec, SecondaryAxisSpec};

        let mut fig = FigureSpec::subplots(2, 2)
            .with_suptitle("v0.3.0 Barbs, Triangulation, Insets & Secondary Axes")
            .with_abc(AbcConfig {
                loc: AbcLocation::OuterLeft,
                ..AbcConfig::default()
            });
        fig.grid.align_row_titles = true;
        let theme = fig.theme.clone();

        // Subplot 0: Barbs (calm, half, full, pennant) + Inset + SecondaryAxes
        if let Some(ax) = fig.axes_mut(0) {
            ax.set_title("Wind Barbs + Inset + SecAxis")
                .set_xlabel("X (km)")
                .set_ylabel("Y (km)");
            ax.add_series(SeriesSpec::Barbs {
                x: vec![0.0, 1.0, 2.0, 3.0],
                y: vec![0.5, 1.5, 2.5, 3.0],
                u: vec![0.5, 5.0, 12.0, 45.0],
                v: vec![0.5, 0.0, 8.0, 30.0],
                color: Color::from_hex("#22252A").unwrap(),
                length_pt: 14.0,
                linewidth: 0.85,
                alpha: 1.0,
                label: Some("Wind".to_string()),
                zorder: 2,
            });
            ax.config.secondary_axes.push(SecondaryAxisSpec {
                side: Side::Top,
                tick_values: vec![0.0, 1.5, 3.0],
                tick_labels: vec!["0 m".into(), "1500 m".into(), "3000 m".into()],
                label: Some("Distance (m)".into()),
            });
            ax.config.secondary_axes.push(SecondaryAxisSpec {
                side: Side::Right,
                tick_values: vec![0.5, 1.5, 2.5],
                tick_labels: vec!["Low".into(), "Mid".into(), "High".into()],
                label: Some("Altitude".into()),
            });

            let mut inset_ax = AxesSpec::new(
                901,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            inset_ax.set_title("Zoom");
            inset_ax.add_line(
                vec![0.8, 1.2, 1.6, 2.2],
                vec![1.2, 1.8, 2.1, 2.6],
                None,
                &theme,
            );
            // Nested recursive inset
            let mut nested_ax = AxesSpec::new(
                902,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            nested_ax.add_line(vec![1.0, 1.5], vec![1.4, 2.0], None, &theme);
            inset_ax.insets.push(InsetSpec {
                bounds_frac: [0.55, 0.12, 0.38, 0.35],
                indicate_zoom: true,
                indicator_color: Color::from_hex("#c85a32").unwrap(),
                indicator_linewidth: None,
                indicator_facecolor: None,
                indicator_dashed: true,
                axes: Box::new(nested_ax),
            });

            ax.insets.push(InsetSpec {
                bounds_frac: [0.52, 0.50, 0.42, 0.42],
                indicate_zoom: true,
                indicator_color: Color::from_hex("#2b5b84").unwrap(),
                indicator_linewidth: None,
                indicator_facecolor: None,
                indicator_dashed: false,
                axes: Box::new(inset_ax),
            });
        }

        // Unstructured point cloud for TriColor + TriContour
        let pts_x: Vec<f64> = vec![0.0, 1.0, 2.0, 0.2, 1.1, 1.9, 0.5, 1.5, 1.0];
        let pts_y: Vec<f64> = vec![0.0, 0.1, 0.0, 1.0, 0.9, 1.1, 2.0, 2.0, 1.4];
        let pts_z: Vec<f64> = pts_x
            .iter()
            .zip(&pts_y)
            .map(|(&x, &y)| (x - 1.0).powi(2) + (y - 1.0).powi(2))
            .collect();

        // Subplot 1: TriColor (auto-Delaunay + mesh edges) + Bottom/Left SecondaryAxes
        if let Some(ax) = fig.axes_mut(1) {
            ax.set_title("TriColor (Delaunay)")
                .set_xlabel("X")
                .set_ylabel("Y");
            ax.add_series(SeriesSpec::TriColor {
                x: pts_x.clone(),
                y: pts_y.clone(),
                z: pts_z.clone(),
                triangles: None,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(2.2),
                edgecolor: Some(Color::BLACK.with_alpha(0.35)),
                edgewidth: 0.4,
                alpha: 0.95,
                label: Some("Mesh".to_string()),
                zorder: 1,
            });
            ax.config.secondary_axes.push(SecondaryAxisSpec {
                side: Side::Bottom,
                tick_values: vec![0.0, 1.0, 2.0],
                tick_labels: vec!["West".into(), "Center".into(), "East".into()],
                label: Some("Sector".into()),
            });
            ax.config.secondary_axes.push(SecondaryAxisSpec {
                side: Side::Left,
                tick_values: vec![0.0, 1.0, 2.0],
                tick_labels: vec!["S".into(), "M".into(), "N".into()],
                label: Some("Band".into()),
            });
        }

        // Subplot 2: TriContour filled + line overlay
        if let Some(ax) = fig.axes_mut(2) {
            ax.set_title("TriContour (Filled + Lines)");
            ax.add_series(SeriesSpec::TriContour {
                x: pts_x.clone(),
                y: pts_y.clone(),
                z: pts_z.clone(),
                triangles: None,
                levels: vec![0.1, 0.5, 1.0, 1.5, 2.0],
                filled: true,
                colormap: "Plasma".to_string(),
                vmin: Some(0.0),
                vmax: Some(2.2),
                linewidth: 0.8,
                alpha: 0.9,
                label: None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::TriContour {
                x: pts_x,
                y: pts_y,
                z: pts_z,
                triangles: None,
                levels: vec![0.4, 0.9, 1.4],
                filled: false,
                colormap: "Greys".to_string(),
                vmin: Some(0.0),
                vmax: Some(2.2),
                linewidth: 0.9,
                alpha: 1.0,
                label: Some("Iso".to_string()),
                zorder: 2,
            });
        }

        // Subplot 3: Geo Orthographic + Globe3D with borders & rivers
        if let Some(ax) = fig.axes_mut(3) {
            ax.projection = AxesProjection::Globe3D {
                camera: Camera3D {
                    elev_deg: 25.0,
                    azim_deg: 15.0,
                    ..Camera3D::default()
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Color::from_hex("#dcebf7").unwrap(),
                land_color: Color::from_hex("#e5e1d5").unwrap(),
                show_borders: true,
                show_rivers: true,
            };
            ax.set_title("Globe3D (Borders & Rivers)");
        }

        let pdf = render_pdf(&fig).expect("v0.3.0 full suite PDF should render");
        assert_valid_pdf(&pdf);

        // Also verify Geo Orthographic with borders, rivers, and 20-deg graticules
        let mut geo_fig = FigureSpec::subplots(1, 1);
        geo_fig.axes[0].projection = AxesProjection::Geo {
            projection: plotato_core::GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 20.0,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
            land_color: Some(Color::from_hex("#ded8ca").unwrap()),
            show_borders: true,
            show_rivers: true,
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
        };
        let geo_pdf = render_pdf(&geo_fig).expect("orthographic borders/rivers PDF should render");
        assert_valid_pdf(&geo_pdf);
    }

    #[test]
    fn extra_titles_colorbar_extend_taylor_wcs_and_new_geo_projections_render() {
        use plotato_core::{
            ColorbarExtend, GeoProjection, GuideSpec, WcsBeamSpec, WcsOverlaySpec, WcsScalebarSpec,
            WcsSpec,
        };
        use plotato_style::{Color, LineStyle, MarkerShape, TextAlign};

        // 1. Extra titles + ColorbarExtend (Min, Max, Both) + horizontal Both
        let mut fig = FigureSpec::subplots(2, 2).with_suptitle("Wave 2 PDF Features");
        if let Some(ax0) = fig.axes_mut(0) {
            ax0.set_title("Center");
            ax0.config.ltitle = Some("LeftT".to_string());
            ax0.config.rtitle = Some("RightT".to_string());
            ax0.config.ultitle = Some("UL".to_string());
            ax0.config.uctitle = Some("UC".to_string());
            ax0.config.urtitle = Some("UR".to_string());
            ax0.config.lltitle = Some("LL".to_string());
            ax0.config.lctitle = Some("LC".to_string());
            ax0.config.lrtitle = Some("LR".to_string());
            ax0.add_series(SeriesSpec::Image {
                data: (0..16).map(|v| v as f64).collect(),
                nrows: 4,
                ncols: 4,
                extent: None,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(15.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Right,
            colormap: "Viridis".to_string(),
            vmin: 0.0,
            vmax: 15.0,
            label: Some("Both".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Both,
            inset: None,
            norm: None,
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Bottom,
            colormap: "Fire".to_string(),
            vmin: 0.0,
            vmax: 1.0,
            label: Some("Min".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Min,
            inset: None,
            norm: None,
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });

        // 2. Taylor quadrant 1 & quadrant 2
        if let Some(ax1) = fig.axes_mut(1) {
            ax1.projection = AxesProjection::Taylor {
                quadrant: 1,
                std_max: Some(1.6),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            };
            ax1.set_title("Taylor Q1");
            ax1.add_series(SeriesSpec::Scatter {
                x: vec![1.0, 0.8 * 0.9, 1.2 * 0.6],
                y: vec![0.0, 0.8 * (1.0_f64 - 0.81).sqrt(), 1.2 * 0.8],
                sizes: vec![24.0; 3],
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Star,
                edgecolor: None,
                edgewidth: 0.5,
                alpha: 1.0,
                label: Some("Models".to_string()),
                zorder: 2,
                source_len: None,
                source_indices: None,
            });
            ax1.annotations.push(AnnotationSpec {
                text: "Ref".to_string(),
                x: 1.0,
                y: 0.05,
                in_axes_fraction: false,
                font_size: Some(7.5),
                color: None,
                align: TextAlign::Center,
                valign: Default::default(),
                font_weight: Default::default(),
                linespacing: None,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
            });
        }
        if let Some(ax2) = fig.axes_mut(2) {
            ax2.projection = AxesProjection::Taylor {
                quadrant: 2,
                std_max: None,
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            };
            ax2.set_title("Taylor Q2");
            ax2.add_series(SeriesSpec::Line {
                x: vec![-0.4, 0.2, 0.9],
                y: vec![0.8, 1.1, 0.5],
                label: None,
                color: Color::from_hex("#2b5b84").unwrap(),
                linewidth: 1.3,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::Circle,
                markersize: 4.0,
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

        // 3. Full WCS with grid_linestyle, grid_linewidth, overlays, beam, scalebar
        if let Some(ax3) = fig.axes_mut(3) {
            let mut wcs = WcsSpec {
                grid_linestyle: "-.".to_string(),
                grid_linewidth: 0.85,
                beam: Some(WcsBeamSpec {
                    major_deg: 0.15,
                    minor_deg: 0.08,
                    pa_deg: 35.0,
                    corner: "bottom left".to_string(),
                    facecolor_hex: None,
                    edgecolor_hex: None,
                    frame: true,
                    pad_frac: 0.05,
                }),
                scalebar: Some(WcsScalebarSpec {
                    length_deg: 0.5,
                    label: None,
                    corner: "bottom right".to_string(),
                    color_hex: None,
                    linewidth: 1.8,
                    frame: true,
                    pad_frac: 0.05,
                }),
                ..WcsSpec::default()
            };
            wcs.overlays.push(WcsOverlaySpec {
                frame: "GALACTIC".to_string(),
                show_grid: true,
                grid_color_hex: Some("#FFD166".to_string()),
                grid_alpha: 0.75,
                grid_linestyle: ":".to_string(),
                grid_linewidth: 0.7,
                spacing_lon_deg: None,
                spacing_lat_deg: None,
                formatter_lon: plotato_core::WcsTickFormat::DecimalDeg,
                formatter_lat: plotato_core::WcsTickFormat::DecimalDeg,
                show_top_ticks: true,
                show_right_ticks: true,
                label_lon: Some("GLON".to_string()),
                label_lat: Some("GLAT".to_string()),
            });
            ax3.projection = AxesProjection::Wcs(wcs);
            ax3.set_title("WCS Full");
            ax3.add_series(SeriesSpec::Image {
                data: (0..64 * 64).map(|v| (v % 32) as f64).collect(),
                nrows: 64,
                ncols: 64,
                extent: Some([-0.5, 255.5, -0.5, 255.5]),
                colormap: "Inferno".to_string(),
                vmin: None,
                vmax: None,
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(3),
            side: Side::Top,
            colormap: "Inferno".to_string(),
            vmin: 0.0,
            vmax: 31.0,
            label: None,
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Max,
            inset: None,
            norm: None,
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });

        let pdf = render_pdf(&fig).expect("Wave 2 PDF features should render");
        assert_valid_pdf(&pdf);

        // 4. All 6 new GeoProjection variants
        for proj in [
            GeoProjection::Hammer,
            GeoProjection::Aitoff,
            GeoProjection::Sinusoidal,
            GeoProjection::EckertIV,
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        ] {
            let mut gfig = FigureSpec::subplots(1, 1);
            gfig.axes[0].projection = AxesProjection::Geo {
                projection: proj,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
                land_color: Some(Color::from_hex("#ded8ca").unwrap()),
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
            };
            let gpdf = render_pdf(&gfig).expect("new GeoProjection variant PDF should render");
            assert_valid_pdf(&gpdf);
        }
    }

    #[test]
    fn wave_b_new_scales_and_eight_geo_projections_pdf() {
        use plotato_core::{AxesProjection, GeoProjection, ScaleKind};

        let mut fig = FigureSpec::subplots(2, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        fig.add_line(
            0,
            vec![0.02, 0.25, 0.5, 0.75, 0.98],
            vec![0.05, 0.3, 0.5, 0.7, 0.95],
            None,
        )
        .unwrap();
        fig.axes[0].config.xscale = ScaleKind::Logit;
        fig.axes[0].config.yscale = ScaleKind::Logit;

        fig.add_line(
            1,
            vec![-16.0, -4.0, 0.0, 4.0, 16.0],
            vec![0.0, 4.0, 9.0, 16.0, 25.0],
            None,
        )
        .unwrap();
        fig.axes[1].config.xscale = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };
        fig.axes[1].config.yscale = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };

        fig.add_line(2, vec![1.0, 2.0, 5.0, 10.0], vec![1.0, 2.0, 4.0, 8.0], None)
            .unwrap();
        fig.axes[2].config.xscale = ScaleKind::Inverse;
        fig.axes[2].config.yscale = ScaleKind::Inverse;

        fig.add_line(3, vec![0.0, 1.0, 2.0], vec![-60.0, 0.0, 60.0], None)
            .unwrap();
        fig.axes[3].config.yscale = ScaleKind::SineLat;

        fig.add_line(4, vec![0.0, 1.0, 2.0], vec![-70.0, 0.0, 70.0], None)
            .unwrap();
        fig.axes[4].config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };

        let pdf = render_pdf(&fig).expect("PDF with new ScaleKinds should render");
        assert_valid_pdf(&pdf);

        for proj in [
            GeoProjection::KavrayskiyVII { center_lon: 0.0 },
            GeoProjection::WinkelTripel { center_lon: 0.0 },
            GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
            GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
            GeoProjection::NorthPolarLaea { center_lon: 0.0 },
            GeoProjection::SouthPolarLaea { center_lon: 0.0 },
            GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
            GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
            GeoProjection::Healpix { center_lon: 0.0 },
            GeoProjection::Spilhaus,
            GeoProjection::ObliqueMercator {
                center_lon: 0.0,
                center_lat: 0.0,
                azimuth_deg: 45.0,
            },
            GeoProjection::NaturalEarth { center_lon: 0.0 },
            GeoProjection::NaturalEarthII { center_lon: 0.0 },
            GeoProjection::WagnerIV { center_lon: 0.0 },
            GeoProjection::WagnerVII { center_lon: 0.0 },
            GeoProjection::Bonne {
                center_lon: 0.0,
                std_parallel: 40.0,
            },
            GeoProjection::TwoPointEquidistant {
                lon1: -60.0,
                lat1: 30.0,
                lon2: 60.0,
                lat2: 30.0,
            },
        ] {
            let mut gfig = FigureSpec::subplots(1, 1);
            gfig.axes[0].projection = AxesProjection::Geo {
                projection: proj,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: None,
                land_color: Some(Color::from_hex("#d9e3d8").unwrap()),
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim: None,
                latlim: None,
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: true,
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
            };
            let gpdf = render_pdf(&gfig).expect("new GeoProjection PDF should render");
            assert_valid_pdf(&gpdf);
        }

        // Logicle biexponential scale PDF rendering
        let mut lfig = FigureSpec::subplots(1, 1);
        lfig.add_line(
            0,
            vec![-300.0, 0.0, 100.0, 10_000.0, 200_000.0],
            vec![-100.0, 0.0, 500.0, 25_000.0, 150_000.0],
            Some("Logicle"),
        )
        .unwrap();
        lfig.axes[0].config.xscale = ScaleKind::logicle_default();
        lfig.axes[0].config.yscale = ScaleKind::logicle_default();
        let lpdf = render_pdf(&lfig).expect("PDF with Logicle scale should render");
        assert_valid_pdf(&lpdf);
    }

    #[test]
    fn wave2_scales_norms_custom_cmap_per_axis_legend_annotations_and_geo_overlays_pdf() {
        use plotato_core::{
            AxesProjection, ColorNorm, ColorbarExtend, GeoProjection, GuideSpec, GuideTarget,
            LegendEntry, LegendLocation, LegendSwatchKind, ScaleKind, ThemeOverride,
        };
        use plotato_style::TickDirection;

        let mut fig = FigureSpec::subplots(2, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // Custom colormap & effective theme override
        fig.custom_colormaps.insert(
            "MyCustom".to_string(),
            vec![
                [30, 60, 140, 255],
                [80, 180, 200, 255],
                [240, 210, 80, 255],
                [210, 60, 50, 255],
            ],
        );
        fig.theme_override = Some(ThemeOverride {
            axes_facecolor: Some(Color::from_hex("#FAFAFC").unwrap()),
            axes_grid: Some(true),
            tick_direction: Some(TickDirection::InOut),
            ..Default::default()
        });

        // 0: New ScaleKinds (Symlog with linscale, Exp, Cutoff, Asinh) + per-axis formatting + styled Annotation
        fig.add_line(
            0,
            vec![-10.0, -1.0, 0.0, 1.0, 10.0],
            vec![-5.0, -0.5, 0.0, 0.5, 5.0],
            Some("Curve"),
        )
        .unwrap();
        if let Some(ax0) = fig.axes_mut(0) {
            ax0.config.xscale = ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 0.5,
                base: 10.0,
            };
            ax0.config.yscale = ScaleKind::Asinh { linear_width: 0.5 };
            ax0.config.grid_minor_x = Some(true);
            ax0.config.grid_minor_y = Some(true);
            ax0.config.tick_rotation_x = 30.0;
            ax0.config.tick_rotation_y = 45.0;
            ax0.config.tick_label_size_x = Some(7.5);
            ax0.config.tick_label_size_y = Some(7.5);
            ax0.config.tick_dir_x = Some(TickDirection::In);
            ax0.config.tick_dir_y = Some(TickDirection::Out);
            ax0.config.x_tick_loc = Some(Side::Top);
            ax0.config.y_tick_loc = Some(Side::Right);
            ax0.config.x_bounds = Some((-8.0, 8.0));
            ax0.config.y_bounds = Some((-4.0, 4.0));
            ax0.add_annotation(AnnotationSpec {
                text: "Styled Note".to_string(),
                x: 0.5,
                y: 0.5,
                color: Some(Color::from_hex("#1E293B").unwrap()),
                font_size: Some(8.5),
                align: TextAlign::Center,
                valign: Default::default(),
                font_weight: Default::default(),
                linespacing: None,
                in_axes_fraction: true,
                rotation_deg: 15.0,
                border_color: Some(Color::WHITE),
                border_width: 1.2,
                bbox_facecolor: Some(Color::from_hex("#FEF3C7").unwrap()),
                bbox_edgecolor: Some(Color::from_hex("#D97706").unwrap()),
                bbox_pad: 2.5,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
            });
        }

        // 1: Exp + Cutoff scales + zero/center spines + custom legend items
        fig.add_line(
            1,
            vec![0.5, 1.0, 2.0, 3.0],
            vec![-1.0, 0.0, 1.0, 2.0],
            Some("ExpCut"),
        )
        .unwrap();
        if let Some(ax1) = fig.axes_mut(1) {
            ax1.config.xscale = ScaleKind::Exp {
                a: 2.0,
                b: 1.0,
                c: 1.0,
                inverse: false,
            };
            ax1.config.yscale = ScaleKind::Cutoff {
                thresholds: vec![0.0, 1.0],
                scales: vec![1.0, 2.0, 0.5],
            };
            ax1.config.x_spine_loc = Some("zero".to_string());
            ax1.config.y_spine_loc = Some("center".to_string());
        }
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(1),
            loc: LegendLocation::UpperLeft,
            entries: vec![
                LegendEntry {
                    label: "Markers".to_string(),
                    color: Color::from_hex("#2563EB").unwrap(),
                    kind: LegendSwatchKind::Marker {
                        marker: MarkerShape::Diamond,
                    },
                    markersize: Some(6.0),
                    edgecolor: Some(Color::BLACK),
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
                LegendEntry {
                    label: "Hatched".to_string(),
                    color: Color::from_hex("#10B981").unwrap(),
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: Some(Color::from_hex("#065F46").unwrap()),
                    hatch: Some(HatchPattern::Slash),
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
            ],
            title: Some("Custom".to_string()),
            ncols: None,
            frameon: Some(true),
            fontsize: Some(7.5),
            order: None,
            center: false,
            alphabetize: false,
            reverse: false,
            facecolor: Some(Color::from_hex("#F8FAFC").unwrap()),
            edgecolor: Some(Color::from_hex("#475569").unwrap()),
            frame_alpha: Some(0.9),
            align: plotato_core::GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        });

        // 2: ColorNorm::Discrete + custom colormap + reversed colorbar with draw_edges & tick_loc
        if let Some(ax2) = fig.axes_mut(2) {
            ax2.config.color_norm = ColorNorm::Discrete {
                boundaries: vec![0.0, 2.0, 5.0, 10.0, 20.0],
                inner: Box::new(ColorNorm::Linear),
            };
            ax2.add_series(SeriesSpec::Image {
                data: (0..16).map(|i| i as f64 * 1.25).collect(),
                nrows: 4,
                ncols: 4,
                extent: Some([0.0, 4.0, 0.0, 4.0]),
                colormap: "MyCustom".to_string(),
                vmin: Some(0.0),
                vmax: Some(20.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(2),
            side: Side::Right,
            colormap: "MyCustom_r".to_string(),
            vmin: 0.0,
            vmax: 20.0,
            label: Some("Discrete".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Both,
            inset: None,
            norm: Some(ColorNorm::Discrete {
                boundaries: vec![0.0, 2.0, 5.0, 10.0, 20.0],
                inner: Box::new(ColorNorm::Linear),
            }),
            length_frac: Some(0.85),
            draw_edges: true,
            reverse: true,
            tick_loc: Some(Side::Left),
            locator: None,
            formatter: None,
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });

        // 3: ColorNorm::SymLog + Diverging + Segmented + Power
        if let Some(ax3) = fig.axes_mut(3) {
            ax3.config.color_norm = ColorNorm::Diverging {
                vcenter: 0.0,
                fair: true,
            };
            ax3.add_series(SeriesSpec::Image {
                data: vec![-2.0, -1.0, 0.0, 4.0],
                nrows: 2,
                ncols: 2,
                extent: Some([0.0, 2.0, 0.0, 2.0]),
                colormap: "Viridis".to_string(),
                vmin: Some(-2.0),
                vmax: Some(4.0),
                origin_lower: true,
                interpolation: Interpolation::Bilinear,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(3),
            side: Side::Bottom,
            colormap: "Viridis".to_string(),
            vmin: -10.0,
            vmax: 10.0,
            label: Some("SymLog".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Neither,
            inset: None,
            norm: Some(ColorNorm::SymLog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            }),
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: Some(Side::Top),
            locator: None,
            formatter: None,
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });

        // 4: Geo Robinson with Image + QuadMesh + Contour (filled + lines) across antimeridian
        if let Some(ax4) = fig.axes_mut(4) {
            ax4.projection = AxesProjection::Geo {
                projection: GeoProjection::Robinson,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: None,
                land_color: None,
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
            };
            ax4.config.color_norm = ColorNorm::Segmented(vec![0.0, 0.2, 0.7, 1.0]);
            ax4.add_series(SeriesSpec::Image {
                data: (0..18 * 36).map(|k| ((k % 36) as f64) / 35.0).collect(),
                nrows: 18,
                ncols: 36,
                extent: Some([0.0, 360.0, -90.0, 90.0]),
                colormap: "MyCustom".to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 0.75,
                label: None,
                zorder: 1,
            });
            ax4.add_series(SeriesSpec::QuadMesh {
                x_edges: vec![-180.0, -90.0, 0.0, 90.0, 180.0],
                y_edges: vec![-60.0, 0.0, 60.0],
                z: vec![0.1, 0.3, 0.6, 0.9, 0.2, 0.5, 0.7, 0.8],
                nrows: 2,
                ncols: 4,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                alpha: 0.5,
                edgecolor: None,
                linewidth: None,
                label: None,
                zorder: 2,
            });
        }

        // 5: Geo Orthographic with Contour (filled + line) + Power ColorNorm
        if let Some(ax5) = fig.axes_mut(5) {
            ax5.projection = AxesProjection::Geo {
                projection: GeoProjection::Orthographic {
                    center_lon: -30.0,
                    center_lat: 20.0,
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: None,
                land_color: None,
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
            };
            ax5.config.color_norm = ColorNorm::Power { gamma: 0.7 };
            let nx = 12usize;
            let ny = 9usize;
            let xs: Vec<f64> = (0..nx)
                .map(|i| -180.0 + 360.0 * i as f64 / (nx - 1) as f64)
                .collect();
            let ys: Vec<f64> = (0..ny)
                .map(|j| -80.0 + 160.0 * j as f64 / (ny - 1) as f64)
                .collect();
            let mut zs = Vec::with_capacity(nx * ny);
            for &lat in &ys {
                for &lon in &xs {
                    zs.push((lon.to_radians().cos() * lat.to_radians().cos()).abs());
                }
            }
            ax5.add_series(SeriesSpec::Contour {
                x: xs.clone(),
                y: ys.clone(),
                z: zs.clone(),
                nrows: ny,
                ncols: nx,
                levels: Vec::new(),
                filled: true,
                extend: plotato_core::ColorbarExtend::Neither,
                colormap: "Fire".to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                linewidth: 0.8,
                linestyles: None,
                alpha: 0.65,
                label: None,
                zorder: 1,
            });
            ax5.add_series(SeriesSpec::Contour {
                x: xs,
                y: ys,
                z: zs,
                nrows: ny,
                ncols: nx,
                levels: vec![0.25, 0.5, 0.75],
                filled: false,
                extend: plotato_core::ColorbarExtend::Neither,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                linewidth: 0.9,
                linestyles: None,
                alpha: 1.0,
                label: None,
                zorder: 2,
            });
        }

        let pdf = render_pdf(&fig).expect("Wave 2 comprehensive PDF should render");
        assert_valid_pdf(&pdf);
    }

    #[test]
    fn tier2_regional_geo_polar_sector_taylor_q3_q4_and_locators_pdf() {
        use plotato_core::{
            AxesProjection, ColorbarExtend, FormatterSpec, GeoProjection, GuideSpec, GuideTarget,
            LocatorSpec, PolarConfig,
        };

        let mut fig = FigureSpec::subplots(2, 3).with_suptitle("Tier 2 PDF Suite");
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: Regional Geo with labels, DMS, lakes, custom colors, rectangular boundary
        if let Some(ax0) = fig.axes_mut(0) {
            ax0.projection = AxesProjection::Geo {
                projection: GeoProjection::LambertConformal {
                    center_lon: -95.0,
                    center_lat: 39.0,
                    std_parallels: (33.0, 45.0),
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_rgba8(210, 230, 245, 255)),
                land_color: Some(Color::from_rgba8(240, 236, 224, 255)),
                show_borders: true,
                show_rivers: true,
                center_lon: -95.0,
                lonlim: Some((-130.0, -60.0)),
                latlim: Some((20.0, 55.0)),
                boundinglat: None,
                lon_step: Some(15.0),
                lat_step: Some(10.0),
                show_labels: true,
                show_lon_labels: Some(true),
                show_lat_labels: Some(true),
                dms: true,
                show_lakes: true,
                round_boundary: false,
                show_minor_graticules: Some(true),
                coast_color: Some(Color::BLACK),
                border_color: Some(Color::from_rgba8(120, 120, 120, 255)),
                river_color: Some(Color::from_rgba8(40, 110, 180, 255)),
                lake_color: Some(Color::from_rgba8(150, 195, 230, 255)),
                show_innerborders: false,
                innerborders_color: None,
            };
            ax0.set_title("North America Regional + Lakes");
            ax0.add_series(SeriesSpec::Scatter {
                x: vec![-122.4, -87.6, -74.0],
                y: vec![37.8, 41.9, 40.7],
                sizes: vec![24.0; 3],
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.5,
                alpha: 1.0,
                label: None,
                zorder: 3,
                source_len: None,
                source_indices: None,
            });
        }

        // 1: NorthPolarStereo with boundinglat + round boundary + rim labels
        if let Some(ax1) = fig.axes_mut(1) {
            ax1.projection = AxesProjection::Geo {
                projection: GeoProjection::NorthPolarStereo { center_lon: 0.0 },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_rgba8(218, 235, 248, 255)),
                land_color: Some(Color::from_rgba8(232, 228, 218, 255)),
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim: None,
                latlim: None,
                boundinglat: Some(60.0),
                lon_step: Some(45.0),
                lat_step: Some(10.0),
                show_labels: false,
                show_lon_labels: Some(true),
                show_lat_labels: Some(false),
                dms: false,
                show_lakes: true,
                round_boundary: true,
                show_minor_graticules: Some(false),
                coast_color: None,
                border_color: None,
                river_color: None,
                lake_color: None,
                show_innerborders: false,
                innerborders_color: None,
            };
            ax1.set_title("Arctic Round Polar");
        }

        // 2: Polar sector/compass with PolarConfig
        if let Some(ax2) = fig.axes_mut(2) {
            ax2.projection = AxesProjection::Polar;
            ax2.config.polar = PolarConfig {
                theta0_deg: 90.0,
                theta_dir: -1.0,
                thetalim: Some((0.0, 180.0)),
                r0: Some(-10.0),
                r_label_pos_deg: 45.0,
                show_r_border: false,
                r_scale_log: false,
                theta_step_deg: Some(30.0),
                theta_label: Some("Azimuth".to_string()),
                r_label: Some("Gain (dB)".to_string()),
            };
            ax2.set_title("Polar Compass Sector");
            ax2.add_series(SeriesSpec::Line {
                x: (0..=18).map(|k| (k as f64 * 10.0).to_radians()).collect(),
                y: (0..=18)
                    .map(|k| -8.0 + 16.0 * (k as f64 * 10.0).to_radians().sin())
                    .collect(),
                label: None,
                color: Color::from_hex("#2b5b84").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 0.0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 2,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        }

        // 3: Polar log-radius + annular offset (ylim > r0) + border
        if let Some(ax3) = fig.axes_mut(3) {
            ax3.projection = AxesProjection::Polar;
            ax3.config.ylim = Some((2.0, 100.0));
            ax3.config.polar = PolarConfig {
                theta0_deg: 0.0,
                theta_dir: 1.0,
                thetalim: None,
                r0: Some(1.0),
                r_label_pos_deg: 30.0,
                show_r_border: true,
                r_scale_log: true,
                theta_step_deg: Some(60.0),
                theta_label: Some("Theta".to_string()),
                r_label: Some("Log R".to_string()),
            };
            ax3.set_title("Polar Log Annulus");
            ax3.add_series(SeriesSpec::Line {
                x: (0..=24).map(|k| (k as f64 * 15.0).to_radians()).collect(),
                y: (0..=24).map(|k| 3.0 + 3.5 * k as f64).collect(),
                label: None,
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.4,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::Circle,
                markersize: 3.0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 2,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        }

        // 4: Taylor Q3 with theta_unit = "deg", custom corr_ticks & corr_label
        if let Some(ax4) = fig.axes_mut(4) {
            ax4.projection = AxesProjection::Taylor {
                quadrant: 3,
                std_max: Some(1.8),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: vec![0.0, 0.5, 0.866, 1.0, -0.5, -1.0],
                theta_unit: Some("deg".to_string()),
                corr_label: Some("Phase Angle (deg)".to_string()),
            };
            ax4.set_title("Taylor Q3 (deg)");
            ax4.add_series(SeriesSpec::Scatter {
                x: vec![0.8, -0.6, -0.5],
                y: vec![0.6, 0.8, -0.7],
                sizes: vec![20.0; 3],
                color: Color::from_hex("#2a7b76").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.5,
                alpha: 1.0,
                label: None,
                zorder: 2,
                source_len: None,
                source_indices: None,
            });
        }

        // 5: Taylor Q4 with theta_unit = "rad" + declarative Locator/Formatter on separate figure too
        if let Some(ax5) = fig.axes_mut(5) {
            ax5.projection = AxesProjection::Taylor {
                quadrant: 4,
                std_max: Some(2.0),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: vec![0.0, 0.5, 0.8, 0.95],
                theta_unit: Some("rad".to_string()),
                corr_label: Some("Correlation (rad)".to_string()),
            };
            ax5.set_title("Taylor Q4 (rad)");
            ax5.add_series(SeriesSpec::Scatter {
                x: vec![1.0, -0.9, 0.7],
                y: vec![0.5, -0.6, -0.8],
                sizes: vec![22.0; 3],
                color: Color::from_hex("#7b3294").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Diamond,
                edgecolor: None,
                edgewidth: 0.5,
                alpha: 1.0,
                label: None,
                zorder: 2,
                source_len: None,
                source_indices: None,
            });
        }

        let pdf = render_pdf(&fig).expect("Tier 2 Geo/Polar/Taylor PDF should render");
        assert_valid_pdf(&pdf);

        // Also test shifted Robinson (center_lon = 180) + declarative LocatorSpec/FormatterSpec
        let mut fig2 = FigureSpec::subplots(1, 2);
        fig2.grid.share_x = plotato_core::ShareMode::None;
        fig2.grid.share_y = plotato_core::ShareMode::None;
        fig2.axes[0].projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(218, 235, 248, 255)),
            land_color: Some(Color::from_rgba8(230, 224, 212, 255)),
            show_borders: false,
            show_rivers: false,
            center_lon: 180.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: Some(60.0),
            lat_step: Some(30.0),
            show_labels: true,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: true,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
        };
        fig2.add_line(1, vec![0.0, 0.5, 1.0], vec![0.0, 50.0, 100.0], None)
            .unwrap();
        fig2.axes[1].config.xlim = Some((0.0, 1.0));
        fig2.axes[1].config.ylim = Some((0.0, 100.0));
        fig2.axes[1].config.x_locator = Some(LocatorSpec::Multiple {
            base: 0.25,
            offset: 0.0,
        });
        fig2.axes[1].config.x_formatter = Some(FormatterSpec::Percent {
            xmax: 1.0,
            decimals: Some(0),
            symbol: "%".to_string(),
        });
        fig2.axes[1].config.y_locator = Some(LocatorSpec::Linear { numticks: 5 });
        fig2.axes[1].config.y_formatter = Some(FormatterSpec::Simple {
            precision: Some(1),
            zerotrim: false,
            prefix: String::new(),
            suffix: " K".to_string(),
        });
        fig2.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(1),
            side: Side::Right,
            colormap: "Viridis".to_string(),
            vmin: 0.0,
            vmax: 1.0,
            label: Some("Ratio".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Neither,
            inset: None,
            norm: None,
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: Some(LocatorSpec::Linear { numticks: 3 }),
            formatter: Some(FormatterSpec::Percent {
                xmax: 1.0,
                decimals: Some(0),
                symbol: "%".to_string(),
            }),
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });

        let pdf2 = render_pdf(&fig2).expect("Shifted Geo + Locator/Formatter PDF should render");
        assert_valid_pdf(&pdf2);
    }

    #[test]
    fn visual_parity_five_fixes_pdf() {
        use plotato_core::{
            AbcConfig, AbcLocation, AxesProjection, AxesSpec, GridCell, InsetSpec, PolarConfig,
            SeriesSpec,
        };
        use plotato_geo::GeoProjection;
        use plotato_style::Theme;

        let theme = Theme::ultraplot();
        let mut fig = FigureSpec::subplots(2, 2);
        fig.size_in = Some((7.0, 5.0));
        fig.abc = Some(AbcConfig {
            style: "a.".into(),
            loc: AbcLocation::UpperLeftInner,
        });

        let accent = Color::from_hex("#1234aa").unwrap();
        let ind_fc = Color::from_rgba8(0xee, 0xdd, 0x33, 100);
        let geo_col = Color::from_hex("#aa2255").unwrap();
        let polar_col = Color::from_hex("#227744").unwrap();

        // 0: Cartesian 4-spine color= + inner abc white halo + styled inset
        {
            let cell = GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            };
            let mut inset_ax = AxesSpec::new(201, cell);
            inset_ax.add_line(vec![1.0, 2.0], vec![1.0, 2.0], None, &theme);

            let ax0 = fig.axes_mut(0).unwrap();
            ax0.config.x_color = Some(accent);
            ax0.config.y_color = Some(accent);
            ax0.add_line(vec![0.0, 3.0], vec![0.0, 3.0], None, &theme);
            ax0.insets.push(InsetSpec {
                bounds_frac: [0.55, 0.55, 0.35, 0.35],
                indicate_zoom: true,
                indicator_color: Color::from_hex("#cc4411").unwrap(),
                indicator_linewidth: Some(1.6),
                indicator_facecolor: Some(ind_fc),
                indicator_dashed: false,
                axes: Box::new(inset_ax),
            });
        }

        // 1: Geo border & tick labels honoring x_color/y_color
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.projection = AxesProjection::Geo {
                projection: GeoProjection::PlateCarree,
                center_lon: 0.0,
                show_coastlines: true,
                ocean_color: None,
                land_color: None,
                show_graticules: true,
                show_borders: false,
                show_rivers: false,
                show_labels: true,
                lon_step: Some(60.0),
                lat_step: Some(30.0),
                lonlim: None,
                latlim: None,
                boundinglat: None,
                show_lon_labels: Some(true),
                show_lat_labels: Some(true),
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
            };
            ax1.config.x_color = Some(geo_col);
            ax1.config.y_color = Some(geo_col);
        }

        // 2: Polar annular hole (r0 < r_min) + x_color/y_color + small-radius thinning
        {
            let ax2 = fig.axes_mut(2).unwrap();
            ax2.projection = AxesProjection::Polar;
            ax2.config.ylim = Some((0.0, 20.0));
            ax2.config.x_color = Some(polar_col);
            ax2.config.y_color = Some(polar_col);
            ax2.config.polar = PolarConfig {
                r0: Some(-10.0),
                r_label: Some("R".into()),
                ..PolarConfig::default()
            };
            ax2.add_line(
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                vec![0.0, 5.0, 10.0, 15.0, 18.0, 20.0],
                None,
                &theme,
            );
        }

        // 3: contourf out-of-range band fill clamping
        {
            let ax3 = fig.axes_mut(3).unwrap();
            let x = vec![0.0, 1.0, 2.0, 3.0];
            let y = vec![0.0, 1.0, 2.0, 3.0];
            let mut z = Vec::with_capacity(16);
            for r in 0..4 {
                for c in 0..4 {
                    z.push(-1.0 + (r * 4 + c) as f64 * (3.0 / 15.0));
                }
            }
            ax3.add_series(SeriesSpec::Contour {
                x,
                y,
                z,
                nrows: 4,
                ncols: 4,
                levels: vec![0.25, 0.5, 0.75],
                filled: true,
                extend: plotato_core::ColorbarExtend::Both,
                colormap: "Viridis".into(),
                vmin: Some(0.25),
                vmax: Some(0.75),
                linewidth: 0.8,
                linestyles: None,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }

        let pdf = render_pdf(&fig).expect("visual parity 5-fix PDF should render");
        assert_valid_pdf(&pdf);
    }

    #[test]
    fn pdf_zoomed_huge_hatched_patch_is_clamped_and_fast() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        // Huge zoomed patches spanning 2e7 in data coords while zoomed into [0, 10]
        ax.add_patch(plotato_core::PatchSpec::Rect {
            x: -1.0e7,
            y: -1.0e7,
            width: 2.0e7,
            height: 2.0e7,
            facecolor: Color::from_hex("#DBEAFE").unwrap(),
            edgecolor: Some(Color::from_hex("#1D4ED8").unwrap()),
            edgewidth: 0.8,
            alpha: 0.6,
            hatch: HatchPattern::Slash,
            zorder: None,
        });
        ax.add_patch(plotato_core::PatchSpec::Rect {
            x: -5.0e6,
            y: -5.0e6,
            width: 1.0e7,
            height: 1.0e7,
            facecolor: Color::from_hex("#DCFCE7").unwrap(),
            edgecolor: Some(Color::from_hex("#15803D").unwrap()),
            edgewidth: 0.8,
            alpha: 0.5,
            hatch: HatchPattern::Dots,
            zorder: None,
        });
        ax.add_patch(plotato_core::PatchSpec::Polygon {
            points: vec![
                [-1.0e7, -1.0e7],
                [1.0e7, -1.0e7],
                [1.0e7, 1.0e7],
                [-1.0e7, 1.0e7],
            ],
            facecolor: Color::from_hex("#FEF3C7").unwrap(),
            edgecolor: Some(Color::from_hex("#B45309").unwrap()),
            edgewidth: 0.8,
            alpha: 0.4,
            hatch: HatchPattern::Cross,
            zorder: None,
            exclude_from_bounds: false,
        });

        let t0 = std::time::Instant::now();
        let pdf = render_pdf(&fig).expect("zoomed huge hatched patch PDF should render");
        let elapsed = t0.elapsed();
        assert_valid_pdf(&pdf);
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "zoomed huge hatched patch took too long: {elapsed:?}"
        );
        assert!(
            pdf.len() < 500_000,
            "zoomed huge hatched patch PDF unexpectedly bloated: {} bytes",
            pdf.len()
        );
    }

    #[test]
    fn pdf_rotated_annotation_matches_svg_and_wgpu_orientation() {
        let tf = font::annotation_rotation_transform(30.0, 120.0, 80.0)
            .expect("30 deg rotation should produce transform");
        let expected = krilla::geom::Transform::from_rotate_at(30.0, 120.0, 80.0);
        assert_eq!(tf, expected);
        // Verify it is NOT the negated (-30 deg) rotation transform
        let negated = krilla::geom::Transform::from_rotate_at(-30.0, 120.0, 80.0);
        assert_ne!(tf, negated);

        // Also verify end-to-end PDF generation with a rotated annotation renders cleanly
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig.axes_mut(0).unwrap().add_annotation(AnnotationSpec {
            text: "Rotated 30".to_string(),
            x: 0.5,
            y: 0.5,
            color: Some(Color::BLACK),
            font_size: Some(10.0),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 30.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
        });
        let pdf = render_pdf(&fig).expect("rotated annotation PDF should render");
        assert_valid_pdf(&pdf);
    }

    #[test]
    fn contourf_extend_modes_cartesian_and_geo_pdf() {
        use plotato_core::ColorbarExtend;
        use plotato_geo::GeoProjection;

        let make_fig = |geo: bool, z: Vec<f64>, extend: ColorbarExtend| -> FigureSpec {
            let mut fig = FigureSpec::subplots(1, 1);
            let (x, y) = if geo {
                fig.axes[0].projection = AxesProjection::Geo {
                    projection: GeoProjection::PlateCarree,
                    show_coastlines: false,
                    show_graticules: false,
                    ocean_color: None,
                    land_color: None,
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
                    round_boundary: false,
                    show_minor_graticules: Some(false),
                    coast_color: None,
                    border_color: None,
                    river_color: None,
                    lake_color: None,
                    show_innerborders: false,
                    innerborders_color: None,
                };
                (
                    vec![-90.0, -30.0, 30.0, 90.0],
                    vec![-45.0, -15.0, 15.0, 45.0],
                )
            } else {
                (vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0])
            };
            fig.axes[0].add_series(SeriesSpec::Contour {
                x,
                y,
                z,
                nrows: 4,
                ncols: 4,
                levels: vec![0.25, 0.5, 0.75],
                filled: true,
                extend,
                colormap: "Viridis".into(),
                vmin: Some(0.25),
                vmax: Some(0.75),
                linewidth: 0.8,
                linestyles: None,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            fig
        };

        let mixed_z: Vec<f64> = (0..16).map(|i| -1.0 + i as f64 * (3.0 / 15.0)).collect();
        let all_under_z = vec![-2.0; 16];
        let all_over_z = vec![2.0; 16];

        for geo in [false, true] {
            let tag = if geo { "geo" } else { "cartesian" };

            // Mixed data spanning below, inside, and above levels: all 4 modes render distinct PDFs
            let p_neither =
                render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Neither)).unwrap();
            let p_min = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Min)).unwrap();
            let p_max = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Max)).unwrap();
            let p_both = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Both)).unwrap();
            for p in [&p_neither, &p_min, &p_max, &p_both] {
                assert_valid_pdf(p);
            }
            assert_ne!(p_neither, p_min, "{tag}: Min must differ from Neither");
            assert_ne!(p_neither, p_max, "{tag}: Max must differ from Neither");
            assert_ne!(p_min, p_both, "{tag}: Both must differ from Min");
            assert_ne!(p_max, p_both, "{tag}: Both must differ from Max");

            // All values strictly under levels[0]: Neither == Max (unfilled), Min == Both (filled)
            let u_neither =
                render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Neither)).unwrap();
            let u_min =
                render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Min)).unwrap();
            let u_max =
                render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Max)).unwrap();
            let u_both =
                render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Both)).unwrap();
            assert_eq!(
                u_neither, u_max,
                "{tag}: under-only Neither and Max must both leave region unfilled"
            );
            assert_eq!(u_min, u_both, "{tag}: under-only Min and Both must match");
            assert_ne!(
                u_neither, u_min,
                "{tag}: under-only Min must paint under-range region"
            );

            // All values strictly over levels[last]: Neither == Min (unfilled), Max == Both (filled)
            let o_neither =
                render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Neither)).unwrap();
            let o_min =
                render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Min)).unwrap();
            let o_max =
                render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Max)).unwrap();
            let o_both =
                render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Both)).unwrap();
            assert_eq!(
                o_neither, o_min,
                "{tag}: over-only Neither and Min must both leave region unfilled"
            );
            assert_eq!(o_max, o_both, "{tag}: over-only Max and Both must match");
            assert_ne!(
                o_neither, o_max,
                "{tag}: over-only Max must paint over-range region"
            );
        }
    }

    fn assert_valid_pdf_17(pdf: &[u8]) {
        assert!(
            pdf.starts_with(b"%PDF-1.7"),
            "expected %PDF-1.7 header, got {:?}",
            String::from_utf8_lossy(&pdf[..pdf.len().min(16)])
        );
        assert!(
            pdf.len() > 250,
            "PDF output unexpectedly small: {} bytes",
            pdf.len()
        );
        let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
        assert!(tail.contains("%%EOF"), "missing %%EOF trailer in: {tail:?}");
    }

    fn make_geo_fig(projection: plotato_geo::GeoProjection, land: bool) -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Geo {
            projection,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
            land_color: land.then(|| Color::from_hex("#e8e2d5").unwrap()),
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
            show_minor_graticules: Some(false),
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
        };
        fig
    }

    #[test]
    fn geo_barbs_renders_valid_pdf() {
        use plotato_geo::GeoProjection;
        let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
        let mut fig = make_geo_fig(GeoProjection::Robinson, true);
        fig.axes[0].add_series(SeriesSpec::Barbs {
            x: vec![-120.0, -60.0, 0.0, 60.0, 120.0, 30.0],
            y: vec![40.0, 20.0, 0.0, -25.0, 50.0, -10.0],
            // Calm, 5 kt half, 10 kt full, 65 kt pennant+full+half, extreme capped (units <= 200), NaN
            u: vec![0.0, 5.0, 0.0, 50.0, 1.0e9, f64::NAN],
            v: vec![0.0, 0.0, 10.0, 40.0, 0.0, 15.0],
            color: Color::from_hex("#1e293b").unwrap(),
            length_pt: 14.0,
            linewidth: 0.9,
            alpha: 0.95,
            label: Some("Wind Barbs".into()),
            zorder: 2,
        });
        let pdf = render_pdf(&fig).expect("geo Barbs PDF should render");
        assert_valid_pdf_17(&pdf);
        assert_ne!(pdf, base, "geo Barbs must emit visible PDF content");
    }

    #[test]
    fn geo_streamplot_renders_valid_pdf() {
        use plotato_geo::GeoProjection;
        let nx = 10usize;
        let ny = 6usize;
        let xs: Vec<f64> = (0..nx)
            .map(|c| -150.0 + 300.0 * c as f64 / (nx - 1) as f64)
            .collect();
        let ys: Vec<f64> = (0..ny)
            .map(|r| -60.0 + 120.0 * r as f64 / (ny - 1) as f64)
            .collect();
        let mut u = Vec::with_capacity(nx * ny);
        let mut v = Vec::with_capacity(nx * ny);
        for &lat in &ys {
            for &lon in &xs {
                u.push(10.0 + 5.0 * (lat.to_radians()).cos());
                v.push(4.0 * (lon.to_radians()).sin());
            }
        }

        // Uniform color on Robinson
        let base_rob = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
        let mut fig_u = make_geo_fig(GeoProjection::Robinson, true);
        fig_u.axes[0].add_series(SeriesSpec::StreamPlot {
            x: xs.clone(),
            y: ys.clone(),
            u: u.clone(),
            v: v.clone(),
            nrows: ny,
            ncols: nx,
            density: 1.0,
            color: Some(Color::from_hex("#1d4ed8").unwrap()),
            colormap: None,
            linewidth: 1.0,
            arrow_size: 4.5,
            alpha: 0.9,
            label: Some("Uniform Flow".into()),
            zorder: 2,
        });
        let pdf_u = render_pdf(&fig_u).expect("geo uniform StreamPlot PDF should render");
        assert_valid_pdf_17(&pdf_u);
        assert_ne!(pdf_u, base_rob);

        // Speed-colormapped on Orthographic
        let ortho = GeoProjection::Orthographic {
            center_lon: -20.0,
            center_lat: 25.0,
        };
        let base_ortho = render_pdf(&make_geo_fig(ortho, true)).unwrap();
        let mut fig_c = make_geo_fig(ortho, true);
        fig_c.axes[0].add_series(SeriesSpec::StreamPlot {
            x: xs,
            y: ys,
            u,
            v,
            nrows: ny,
            ncols: nx,
            density: 1.0,
            color: None,
            colormap: Some("Viridis".into()),
            linewidth: 1.1,
            arrow_size: 4.5,
            alpha: 0.9,
            label: Some("Colormapped Flow".into()),
            zorder: 2,
        });
        let pdf_c = render_pdf(&fig_c).expect("geo colormapped StreamPlot PDF should render");
        assert_valid_pdf_17(&pdf_c);
        assert_ne!(pdf_c, base_ortho);
    }

    #[test]
    fn geo_fill_between_renders_valid_pdf() {
        use plotato_geo::GeoProjection;
        let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
        let mut fig = make_geo_fig(GeoProjection::Robinson, true);
        // Band spanning across the dateline jump (+170 -> -170) to test dateline splitting
        fig.axes[0].add_series(SeriesSpec::FillBetween {
            x: vec![-120.0, -60.0, 0.0, 60.0, 120.0, 170.0, -170.0, -140.0],
            y1: vec![15.0, 20.0, 18.0, 22.0, 16.0, 14.0, 14.0, 15.0],
            y2: vec![-15.0, -10.0, -12.0, -8.0, -14.0, -16.0, -16.0, -15.0],
            color: Color::from_hex("#2563eb").unwrap(),
            alpha: 0.4,
            edgecolor: Some(Color::from_hex("#1e3a8a").unwrap()),
            edgewidth: 0.8,
            label: Some("ITCZ Band".into()),
            hatch: HatchPattern::Slash,
            zorder: 2,
        });
        let pdf = render_pdf(&fig).expect("geo FillBetween PDF should render");
        assert_valid_pdf_17(&pdf);
        assert_ne!(pdf, base, "geo FillBetween must emit visible PDF content");
    }

    #[test]
    fn geo_tricontour_filled_and_unfilled_render_valid_pdf() {
        use plotato_geo::GeoProjection;
        let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
        // Scattered lon/lat points plus a pair near dateline
        let lon: Vec<f64> = vec![
            -165.0, -110.0, -50.0, 10.0, 70.0, 130.0, 165.0, -140.0, -80.0, -20.0, 40.0, 100.0,
            150.0, -100.0, 0.0, 100.0,
        ];
        let lat: Vec<f64> = vec![
            -40.0, -35.0, -45.0, -30.0, -40.0, -35.0, -42.0, 10.0, 15.0, 5.0, 12.0, 8.0, 18.0,
            55.0, 60.0, 50.0,
        ];
        let z: Vec<f64> = lon
            .iter()
            .zip(&lat)
            .map(|(&lo, &la)| (lo.to_radians()).cos() * (la.to_radians()).cos())
            .collect();

        // Filled TriContour (auto-Delaunay fallback, drawn beneath land)
        let mut fig_f = make_geo_fig(GeoProjection::Robinson, true);
        fig_f.axes[0].add_series(SeriesSpec::TriContour {
            x: lon.clone(),
            y: lat.clone(),
            z: z.clone(),
            triangles: None,
            levels: vec![-0.6, -0.2, 0.2, 0.6],
            filled: true,
            colormap: "Viridis".into(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            linewidth: 0.8,
            alpha: 0.85,
            label: Some("TriContour Filled".into()),
            zorder: 1,
        });
        let pdf_f = render_pdf(&fig_f).expect("geo filled TriContour PDF should render");
        assert_valid_pdf_17(&pdf_f);
        assert_ne!(pdf_f, base);

        // Unfilled TriContour lines with explicit dateline-spanning triangle skipped
        let mut fig_l = make_geo_fig(GeoProjection::Robinson, true);
        fig_l.axes[0].add_series(SeriesSpec::TriContour {
            x: lon,
            y: lat,
            z,
            triangles: None,
            levels: vec![-0.5, 0.0, 0.5],
            filled: false,
            colormap: "Fire".into(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            linewidth: 1.0,
            alpha: 1.0,
            label: Some("TriContour Lines".into()),
            zorder: 2,
        });
        let pdf_l = render_pdf(&fig_l).expect("geo unfilled TriContour PDF should render");
        assert_valid_pdf_17(&pdf_l);
        assert_ne!(pdf_l, base);
        assert_ne!(pdf_f, pdf_l);
    }

    #[test]
    fn geo_tricolor_renders_valid_pdf() {
        use plotato_geo::GeoProjection;
        let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
        let lon = vec![-170.0, -90.0, -10.0, 70.0, 170.0, -130.0, 0.0, 130.0];
        let lat = vec![-30.0, -25.0, -35.0, -20.0, -30.0, 35.0, 45.0, 30.0];
        let z = vec![0.1, 0.3, 0.5, 0.8, 0.2, 0.6, 0.9, 0.4];

        let mut fig = make_geo_fig(GeoProjection::Robinson, true);
        fig.axes[0].add_series(SeriesSpec::TriColor {
            x: lon,
            y: lat,
            z,
            triangles: None,
            colormap: "Plasma".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            edgecolor: Some(Color::from_hex("#334155").unwrap()),
            edgewidth: 0.4,
            alpha: 0.9,
            label: Some("TriColor".into()),
            zorder: 1,
        });
        let pdf = render_pdf(&fig).expect("geo TriColor PDF should render");
        assert_valid_pdf_17(&pdf);
        assert_ne!(pdf, base, "geo TriColor must emit visible PDF content");
    }

    #[test]
    fn geo_hexbin_renders_valid_pdf() {
        use plotato_geo::GeoProjection;
        let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
        let mut lon = Vec::with_capacity(120);
        let mut lat = Vec::with_capacity(120);
        for i in 0..120usize {
            let t = i as f64;
            lon.push(-140.0 + ((t * 37.0) % 280.0));
            lat.push(-55.0 + ((t * 23.0) % 110.0));
        }

        let mut fig = make_geo_fig(GeoProjection::Robinson, true);
        fig.axes[0].add_series(SeriesSpec::HexBin {
            x: lon,
            y: lat,
            gridsize: 12,
            colormap: "Inferno".into(),
            vmin: None,
            vmax: None,
            norm: plotato_core::ColorNorm::Linear,
            alpha: 0.85,
            label: Some("Geo HexBin".into()),
            zorder: 1,
        });
        let pdf = render_pdf(&fig).expect("geo HexBin PDF should render");
        assert_valid_pdf_17(&pdf);
        assert_ne!(pdf, base, "geo HexBin must emit visible PDF content");
    }

    fn make_polar_fig() -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Polar;
        fig
    }

    #[test]
    fn polar_errorbar_renders_valid_pdf() {
        use std::f64::consts::{PI, TAU};
        let base = render_pdf(&make_polar_fig()).unwrap();
        let mut fig = make_polar_fig();
        fig.axes[0].add_series(SeriesSpec::ErrorBar {
            x: vec![0.0, 0.25 * TAU, 0.5 * TAU, 0.75 * TAU],
            y: vec![1.2, 1.8, 1.5, 2.1],
            xerr: Some(vec![0.18, 0.25, PI, 0.12]),
            yerr: Some(vec![0.25, 0.35, 0.20, 0.30]),
            color: Color::from_hex("#b91c1c").unwrap(),
            linewidth: 1.2,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: 4.5,
            alpha: 0.95,
            label: Some("Polar ErrorBar".into()),
            zorder: 2,
        });
        let pdf = render_pdf(&fig).expect("polar ErrorBar PDF should render");
        assert_valid_pdf_17(&pdf);
        assert_ne!(pdf, base, "polar ErrorBar must emit visible PDF content");
    }

    #[test]
    fn polar_stem_renders_valid_pdf() {
        use plotato_core::PolarConfig;
        use std::f64::consts::TAU;
        let base = render_pdf(&make_polar_fig()).unwrap();
        let mut fig = make_polar_fig();
        fig.axes[0].add_series(SeriesSpec::Stem {
            x: (0..8).map(|i| TAU * i as f64 / 8.0).collect(),
            y: vec![0.9, 1.4, 1.1, 1.9, 0.7, 1.6, 1.3, 1.8],
            baseline: 0.4,
            line_color: Color::from_hex("#1d4ed8").unwrap(),
            marker_color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.2,
            markersize: 4.5,
            alpha: 0.95,
            label: Some("Polar Stem".into()),
            zorder: 2,
        });
        let pdf_full = render_pdf(&fig).expect("polar full-circle Stem PDF should render");
        assert_valid_pdf_17(&pdf_full);
        assert_ne!(pdf_full, base);

        // Partial sector stem baseline arc
        let mut fig_sec = make_polar_fig();
        fig_sec.axes[0].config.polar = PolarConfig {
            thetalim: Some((0.0, 180.0)),
            ..PolarConfig::default()
        };
        fig_sec.axes[0].add_series(SeriesSpec::Stem {
            x: vec![0.2, 0.8, 1.5, 2.2, 2.9],
            y: vec![1.0, 1.5, 1.2, 1.8, 1.1],
            baseline: 0.35,
            line_color: Color::from_hex("#0f766e").unwrap(),
            marker_color: Color::from_hex("#0f766e").unwrap(),
            linewidth: 1.0,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        let pdf_sec = render_pdf(&fig_sec).expect("polar sector Stem PDF should render");
        assert_valid_pdf_17(&pdf_sec);
    }

    #[test]
    fn polar_contour_extend_and_lines_render_valid_pdf() {
        use plotato_core::ColorbarExtend;
        use std::f64::consts::TAU;

        let n_th = 16usize;
        let n_r = 6usize;
        let thetas: Vec<f64> = (0..n_th)
            .map(|c| TAU * c as f64 / (n_th - 1) as f64)
            .collect();
        let rs: Vec<f64> = (0..n_r)
            .map(|r| 0.2 + 1.8 * r as f64 / (n_r - 1) as f64)
            .collect();
        let mut z = Vec::with_capacity(n_th * n_r);
        for &rv in &rs {
            for &th in &thetas {
                z.push(rv * (2.0 * th).cos());
            }
        }

        let make_polar_contour = |filled: bool, extend: ColorbarExtend| -> FigureSpec {
            let mut fig = make_polar_fig();
            fig.axes[0].add_series(SeriesSpec::Contour {
                x: thetas.clone(),
                y: rs.clone(),
                z: z.clone(),
                nrows: n_r,
                ncols: n_th,
                levels: vec![-1.0, -0.4, 0.0, 0.4, 1.0],
                filled,
                extend,
                colormap: "Viridis".into(),
                vmin: Some(-1.0),
                vmax: Some(1.0),
                linewidth: 0.9,
                linestyles: None,
                alpha: 0.9,
                label: None,
                zorder: 1,
            });
            fig
        };

        let p_neither = render_pdf(&make_polar_contour(true, ColorbarExtend::Neither)).unwrap();
        let p_min = render_pdf(&make_polar_contour(true, ColorbarExtend::Min)).unwrap();
        let p_max = render_pdf(&make_polar_contour(true, ColorbarExtend::Max)).unwrap();
        let p_both = render_pdf(&make_polar_contour(true, ColorbarExtend::Both)).unwrap();
        for p in [&p_neither, &p_min, &p_max, &p_both] {
            assert_valid_pdf_17(p);
        }
        assert_ne!(
            p_neither, p_min,
            "polar contourf Min must differ from Neither"
        );
        assert_ne!(
            p_neither, p_max,
            "polar contourf Max must differ from Neither"
        );
        assert_ne!(p_min, p_both, "polar contourf Both must differ from Min");
        assert_ne!(p_max, p_both, "polar contourf Both must differ from Max");

        let p_lines = render_pdf(&make_polar_contour(false, ColorbarExtend::Neither)).unwrap();
        assert_valid_pdf_17(&p_lines);
        assert_ne!(p_lines, p_neither);
    }

    #[test]
    fn polar_quiver_renders_valid_pdf() {
        use plotato_core::PolarConfig;
        use std::f64::consts::TAU;
        let base = render_pdf(&make_polar_fig()).unwrap();

        // Auto-scaled polar tangent basis (e_theta, e_r)
        let mut fig = make_polar_fig();
        let thetas: Vec<f64> = (0..8).map(|i| TAU * i as f64 / 8.0).collect();
        fig.axes[0].add_series(SeriesSpec::Quiver {
            x: thetas.clone(),
            y: vec![1.0; 8],
            u: vec![0.5, 0.4, 0.6, 0.3, 0.5, 0.4, 0.6, 0.3],
            v: vec![0.2, -0.1, 0.3, 0.1, -0.2, 0.2, 0.1, -0.1],
            color: Color::from_hex("#0f172a").unwrap(),
            scale: None,
            linewidth: 1.0,
            head_length: 4.5,
            head_width: 3.0,
            alpha: 0.95,
            label: Some("Polar Quiver".into()),
            zorder: 2,
        });
        let pdf_auto = render_pdf(&fig).expect("polar auto-scaled Quiver PDF should render");
        assert_valid_pdf_17(&pdf_auto);
        assert_ne!(pdf_auto, base);

        // Explicit scale + clockwise theta_dir
        let mut fig_cw = make_polar_fig();
        fig_cw.axes[0].config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            ..PolarConfig::default()
        };
        fig_cw.axes[0].add_series(SeriesSpec::Quiver {
            x: thetas,
            y: vec![1.2; 8],
            u: vec![0.4; 8],
            v: vec![0.3; 8],
            color: Color::from_hex("#2563eb").unwrap(),
            scale: Some(0.2),
            linewidth: 0.9,
            head_length: 4.0,
            head_width: 2.8,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        let pdf_cw = render_pdf(&fig_cw).expect("polar CW scaled Quiver PDF should render");
        assert_valid_pdf_17(&pdf_cw);
    }

    #[test]
    fn tufte_spine_bounds_clip_pdf_spines_and_ticks_preserving_limits() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 5.0, 10.0], vec![0.0, 50.0, 100.0], None)
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.0, 10.0));
        ax.config.ylim = Some((0.0, 100.0));
        ax.config.xticks = Some(vec![0.0, 2.0, 5.0, 8.0, 10.0]);
        ax.config.yticks = Some(vec![0.0, 20.0, 50.0, 80.0, 100.0]);

        let pdf_full = render_pdf(&fig).expect("unclipped PDF should render");
        assert_valid_pdf_17(&pdf_full);

        let ax = fig.axes_mut(0).unwrap();
        ax.config.x_bounds = Some((2.0, 8.0));
        ax.config.y_bounds = Some((20.0, 80.0));

        let layout = plotato_layout::solve_layout(&fig).unwrap();
        let al = &layout.axes[0];
        assert_eq!(al.x_bounds, (0.0, 10.0));
        assert_eq!(al.y_bounds, (0.0, 100.0));
        assert_eq!(al.spine_x_bounds, Some((2.0, 8.0)));
        assert_eq!(al.spine_y_bounds, Some((20.0, 80.0)));
        assert_eq!(al.x_ticks.major.len(), 3);
        assert_eq!(al.y_ticks.major.len(), 3);

        let pdf_clipped = render_pdf(&fig).expect("Tufte spine-clipped PDF should render");
        assert_valid_pdf_17(&pdf_clipped);
        assert_ne!(
            pdf_clipped, pdf_full,
            "spine-clipped PDF must differ from unclipped PDF"
        );
    }

    #[test]
    fn custom_dash_capstyle_contour_linestyles_and_rounded_bbox_render_valid_pdf() {
        use plotato_core::ColorbarExtend;
        use plotato_style::{FontWeight, LineCap, LineStyle};

        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 0.5],
            label: None,
            color: Color::from_hex("#1d4e89").unwrap(),
            linewidth: 2.0,
            linestyle: LineStyle::Solid,
            dash_pattern: Some(vec![5.0, 2.5]),
            dash_offset: Some(1.5),
            capstyle: Some(LineCap::Square),
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        fig.axes[0].config.grid_linestyle = Some(LineStyle::Dotted);
        fig.axes[0].config.spine_linewidth = Some(1.4);
        fig.axes[0].add_annotation(AnnotationSpec {
            text: "Rounded PDF".into(),
            x: 1.0,
            y: 0.5,
            color: Some(Color::BLACK),
            font_size: Some(9.0),
            align: TextAlign::Center,
            valign: plotato_style::TextVAlign::Center,
            font_weight: FontWeight::Normal,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: Some(Color::from_hex("#fff4d6").unwrap()),
            bbox_edgecolor: Some(Color::BLACK),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(4.0),
            bbox_linewidth: Some(1.2),
            italic: false,
        });
        fig.axes[1].series.push(SeriesSpec::Contour {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.5, 1.0, 0.5, 1.0, 1.5, 1.0, 1.5, 2.0],
            nrows: 3,
            ncols: 3,
            levels: vec![0.5, 1.0],
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            linewidth: 1.0,
            linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed]),
            alpha: 1.0,
            label: None,
            zorder: 1,
        });

        let pdf_rounded = render_pdf(&fig).expect("custom dash + rounded bbox PDF should render");
        assert_valid_pdf_17(&pdf_rounded);

        // Removing bbox_radius_pt must change PDF output (proving rounded curve path was emitted)
        fig.axes[0].annotations[0].bbox_radius_pt = None;
        let pdf_sharp = render_pdf(&fig).expect("sharp bbox PDF should render");
        assert_valid_pdf_17(&pdf_sharp);
        assert_ne!(pdf_rounded, pdf_sharp);
    }

    #[test]
    fn asymmetric_errorbar_distinct_capthick_odd_dash_and_per_spine_pdf() {
        use plotato_style::LineStyle;

        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![1.0, 2.0],
            y: vec![5.0, 6.0],
            xerr: None,
            yerr: Some(vec![0.8, 1.2]),
            xerr_low: None,
            yerr_low: Some(vec![3.0, 2.5]),
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#cc3300").unwrap()),
            linewidth: 1.5,
            elinewidth: Some(0.2),
            capsize: 4.0,
            capthick: Some(3.0),
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        fig.axes[0].config.spine_lw_left = Some(2.5);
        fig.axes[0].config.grid_linestyle_x = Some(LineStyle::Dashed);
        fig.axes[0].config.grid_linestyle_y = Some(LineStyle::Solid);

        let pdf_asym = render_pdf(&fig).expect("asymmetric errorbar PDF should render");
        assert_valid_pdf_17(&pdf_asym);

        if let SeriesSpec::ErrorBar {
            yerr_low, capthick, ..
        } = &mut fig.axes[0].series[0]
        {
            *yerr_low = None;
            *capthick = Some(0.2);
        }
        let pdf_sym = render_pdf(&fig).expect("symmetric errorbar PDF should render");
        assert_valid_pdf_17(&pdf_sym);
        assert_ne!(pdf_asym, pdf_sym);
    }

    #[test]
    fn errorbar_pdf_connector_line_and_nan_one_sided_arm() {
        // 1. Connecting polyline between (0.3, 0.5) and (0.7, 0.5) when linewidth > 0
        let make_conn_fig = |lw: f64| {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.axes[0].config.xlim = Some((0.0, 1.0));
            fig.axes[0].config.ylim = Some((0.0, 1.0));
            fig.axes[0].series.push(SeriesSpec::ErrorBar {
                x: vec![0.3, 0.7],
                y: vec![0.5, 0.5],
                xerr: None,
                yerr: Some(vec![0.1, 0.1]),
                xerr_low: None,
                yerr_low: None,
                color: Color::from_hex("#1d4e89").unwrap(),
                ecolor: Some(Color::from_hex("#cc3300").unwrap()),
                linewidth: lw,
                elinewidth: Some(1.0),
                capsize: 3.0,
                capthick: Some(1.0),
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            fig
        };
        let pdf_with_line = render_pdf(&make_conn_fig(2.0)).unwrap();
        let pdf_no_line = render_pdf(&make_conn_fig(0.0)).unwrap();
        assert_valid_pdf_17(&pdf_with_line);
        assert_valid_pdf_17(&pdf_no_line);
        assert_ne!(
            pdf_with_line, pdf_no_line,
            "PDF ErrorBar with linewidth > 0 must emit connecting polyline"
        );

        // NaN-splitting connector line
        let mut fig_nan_conn = FigureSpec::subplots(1, 1);
        fig_nan_conn.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![0.1, 0.3, f64::NAN, 0.7, 0.9],
            y: vec![0.5, 0.5, f64::NAN, 0.5, 0.5],
            xerr: None,
            yerr: Some(vec![0.1, 0.1, f64::NAN, 0.1, 0.1]),
            xerr_low: None,
            yerr_low: None,
            color: Color::BLACK,
            ecolor: None,
            linewidth: 1.5,
            elinewidth: None,
            capsize: 3.0,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        assert_valid_pdf_17(&render_pdf(&fig_nan_conn).unwrap());

        // 2. One-sided NaN yerr_low=[NaN] vs symmetric yerr_low=None vs lower-only yerr=[NaN]
        let make_one_sided = |yerr: Option<Vec<f64>>, yerr_low: Option<Vec<f64>>| {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.axes[0].config.xlim = Some((0.0, 1.0));
            fig.axes[0].config.ylim = Some((0.0, 1.0));
            fig.axes[0].series.push(SeriesSpec::ErrorBar {
                x: vec![0.5],
                y: vec![0.5],
                xerr: None,
                yerr,
                xerr_low: None,
                yerr_low,
                color: Color::BLACK,
                ecolor: Some(Color::from_hex("#cc3300").unwrap()),
                linewidth: 0.0,
                elinewidth: Some(1.0),
                capsize: 4.0,
                capthick: Some(1.0),
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            fig
        };
        let pdf_sym = render_pdf(&make_one_sided(Some(vec![0.4]), None)).unwrap();
        let pdf_up = render_pdf(&make_one_sided(Some(vec![0.4]), Some(vec![f64::NAN]))).unwrap();
        let pdf_dn = render_pdf(&make_one_sided(Some(vec![f64::NAN]), Some(vec![0.2]))).unwrap();
        assert_valid_pdf_17(&pdf_sym);
        assert_valid_pdf_17(&pdf_up);
        assert_valid_pdf_17(&pdf_dn);
        assert_ne!(
            pdf_up, pdf_sym,
            "yerr_low=Some([NaN]) must not mirror yerr in PDF"
        );
        assert_ne!(pdf_dn, pdf_sym);
        assert_ne!(pdf_dn, pdf_up);
    }

    #[test]
    fn text_mode_plain_renders_dollars_literally_in_pdf() {
        let mut fig_plain = FigureSpec::subplots(1, 1)
            .with_text_mode(plotato_core::TextMode::Plain)
            .with_suptitle("Cost: $5 to $10");
        fig_plain
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig_plain
            .axes_mut(0)
            .unwrap()
            .set_xlabel(r"Literal $\frac{a}{b}$");

        let mut fig_math = fig_plain.clone();
        fig_math.text_mode = plotato_core::TextMode::MathText;

        let pdf_plain = render_pdf(&fig_plain).unwrap();
        let pdf_math = render_pdf(&fig_math).unwrap();
        assert_valid_pdf_17(&pdf_plain);
        assert_valid_pdf_17(&pdf_math);
        assert_ne!(
            pdf_plain, pdf_math,
            "Plain mode PDF should differ from MathText PDF for strings containing `$...$`"
        );
    }
}
