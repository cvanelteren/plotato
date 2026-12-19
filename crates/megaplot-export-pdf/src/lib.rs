//! Publication PDF exporter for MegaPlot powered by `krilla`.

mod draw;
mod font;

use krilla::Document;
use krilla::page::PageSettings;
use megaplot_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput};
use megaplot_layout::{LayoutError, LayoutResult, solve_layout};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PdfError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] megaplot_style::StyleError),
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
    let layout = solve_layout(spec)?;
    render_pdf_with_layout(spec, &layout)
}

pub fn render_pdf_with_layout(spec: &FigureSpec, layout: &LayoutResult) -> Result<Vec<u8>, PdfError> {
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

    let fonts = font::load_default_fonts()?;

    let mut document = Document::new();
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
    use megaplot_core::{
        AbcConfig, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D, GuideTarget,
        Interpolation, LegendLocation, ScaleKind, SeriesSpec, Side, StepMode, ViolinGroupData,
    };
    use megaplot_style::{Color, LineStyle, MarkerShape, TextAlign};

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
            ax.set_title("Sub")
                .set_xlabel("X (s)")
                .set_ylabel("Y (mV)");
            ax.config.grid_x = Some(true);
            ax.config.grid_y = Some(true);
        }
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

        let pdf = render_pdf(&fig).expect("render_pdf should succeed");
        assert!(pdf.len() > 200, "PDF output unexpectedly small: {}", pdf.len());
        assert!(pdf.starts_with(b"%PDF-"), "missing %PDF- header");
        let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
        assert!(tail.contains("%%EOF"), "missing %%EOF trailer in: {tail:?}");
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
            });
            ax.add_annotation(AnnotationSpec {
                text: "Peak".to_string(),
                x: 0.5,
                y: 0.85,
                color: None,
                font_size: None,
                align: TextAlign::Center,
                in_axes_fraction: true,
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
                zorder: 2,
            });
        }

        // Subplot 5: 3D Surface + Line3D
        if let Some(ax) = fig.axes_mut(5) {
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
            ax.set_title("3D Surface")
                .set_xlabel("X")
                .set_ylabel("Y");
            ax.config.zlabel = Some("Z".to_string());
            let nx = 10usize;
            let ny = 10usize;
            let xs: Vec<f64> = (0..nx).map(|i| -1.0 + 2.0 * i as f64 / (nx - 1) as f64).collect();
            let ys: Vec<f64> = (0..ny).map(|j| -1.0 + 2.0 * j as f64 / (ny - 1) as f64).collect();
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
                colormap: "Ice".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.5),
                linewidth: 0.8,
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
                colormap: "Greys".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.5),
                linewidth: 0.8,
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
        let pdf = render_pdf_with_layout(&fig, &layout).expect("render_pdf_with_layout should pass");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 2000);
    }

    fn assert_valid_pdf(pdf: &[u8]) {
        assert!(pdf.len() > 250, "PDF output unexpectedly small: {}", pdf.len());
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
                projection: megaplot_core::GeoProjection::Robinson,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
                land_color: Some(Color::from_hex("#e8e2d5").unwrap()),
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
            });
        }

        let pdf = render_pdf(&fig).expect("geo & globe3d PDF should render");
        assert_valid_pdf(&pdf);

        // Also verify Orthographic land-fill horizon clipping path
        let mut ortho_fig = FigureSpec::subplots(1, 1);
        ortho_fig.axes[0].projection = AxesProjection::Geo {
            projection: megaplot_core::GeoProjection::Orthographic {
                center_lon: -20.0,
                center_lat: 35.0,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
            land_color: Some(Color::from_hex("#ded8ca").unwrap()),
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
        use megaplot_core::{AxesSpec, GridCell, PanelSpec};

        let mut fig = FigureSpec::subplots(1, 1);
        let theme = fig.theme.clone();
        if let Some(ax) = fig.axes_mut(0) {
            ax.set_title("Twins & Panels")
                .set_xlabel("X")
                .set_ylabel("Left Y");
            ax.add_line(vec![0.0, 1.0, 2.0, 3.0], vec![1.0, 4.0, 2.0, 5.0], Some("Primary"), &theme);

            let mut tx = AxesSpec::new(101, GridCell { row: 0, col: 0, rowspan: 1, colspan: 1 });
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
            });
            ax.twin_x = Some(Box::new(tx));

            let mut ty = AxesSpec::new(102, GridCell { row: 0, col: 0, rowspan: 1, colspan: 1 });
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
            });
            ax.twin_y = Some(Box::new(ty));

            let mut panel_ax = AxesSpec::new(201, GridCell { row: 0, col: 0, rowspan: 1, colspan: 1 });
            panel_ax.set_xlabel("Hist");
            panel_ax.add_histogram(vec![1.2, 1.8, 2.3, 3.1, 3.8, 4.2, 4.6], 4, None, &theme);
            ax.panels.push(PanelSpec {
                side: Side::Right,
                width_pt: 36.0,
                pad_pt: 6.0,
                axes: Box::new(panel_ax),
            });

            let mut top_panel = AxesSpec::new(202, GridCell { row: 0, col: 0, rowspan: 1, colspan: 1 });
            top_panel.add_bar(vec![0.0, 1.0, 2.0, 3.0], vec![1.0, 2.0, 1.5, 2.5], 0.6, None, &theme);
            ax.panels.push(PanelSpec {
                side: Side::Top,
                width_pt: 28.0,
                pad_pt: 6.0,
                axes: Box::new(top_panel),
            });
        }

        let pdf = render_pdf(&fig).expect("twin + panels PDF should render");
        assert_valid_pdf(&pdf);
    }

    #[test]
    fn hexbin_stem_pie_streamplot_patches_color_norm_and_mathtext_render() {
        use megaplot_core::{ColorNorm, PatchSpec};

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
            });
            ax.add_patch(PatchSpec::Circle {
                cx: 3.5,
                cy: 1.5,
                radius: 0.35,
                facecolor: Color::from_hex("#c85a32").unwrap(),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.5,
                alpha: 0.4,
            });
            ax.add_patch(PatchSpec::Polygon {
                points: vec![[0.2, 1.5], [0.8, 1.5], [0.5, 2.2]],
                facecolor: Color::from_hex("#2b5b84").unwrap(),
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 0.4,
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
            let xs: Vec<f64> = (0..nx).map(|i| -1.0 + 2.0 * i as f64 / (nx - 1) as f64).collect();
            let ys: Vec<f64> = (0..ny).map(|j| -1.0 + 2.0 * j as f64 / (ny - 1) as f64).collect();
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
            megaplot_style::format_mathtext(r"$\alpha \rightarrow \beta, 10^{-3}$"),
            "α → β, 10⁻³"
        );
        let pdf = render_pdf(&fig).expect("v0.2.0 feature suite PDF should render");
        assert_valid_pdf(&pdf);
    }
}
