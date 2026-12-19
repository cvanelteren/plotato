//! Publication vector SVG exporter for MegaPlot.

mod axes;
mod geo;
mod guides;
mod markers;
mod polar;
mod scene3d;
mod series2d;
mod util;

use crate::axes::render_axes;
use crate::guides::{render_colorbar, render_legend, write_colorbar_gradient_def};
use crate::util::{push_opacity_attr, push_positioned_text, write_escaped_xml};
use megaplot_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput};
use megaplot_layout::{AxesLayout, LayoutError, LayoutResult, solve_layout};
use std::fmt::Write as _;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SvgError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] megaplot_style::StyleError),
    #[error("image encoding error: {0}")]
    Encoding(String),
}

/// Pluggable SVG [`RenderBackend`] implementation.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgBackend;

impl RenderBackend for SvgBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Svg
    }

    fn name(&self) -> &'static str {
        "svg"
    }

    fn render(&self, spec: &FigureSpec, _options: &RenderOptions) -> Result<RenderOutput, String> {
        let svg = render_svg(spec).map_err(|e| e.to_string())?;
        Ok(RenderOutput::Svg(svg))
    }
}

fn write_axes_clip_defs(out: &mut String, al: &AxesLayout, clip_id: &str) {
    let pb = al.plot_box;
    let _ = writeln!(
        out,
        "<clipPath id=\"{clip_id}\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"/></clipPath>",
        pb.x, pb.y, pb.width, pb.height
    );
    for (p_idx, panel) in al.panels.iter().enumerate() {
        let panel_clip = format!("{clip_id}-p{p_idx}");
        write_axes_clip_defs(out, &panel.axes, &panel_clip);
    }
}

pub fn render_svg(spec: &FigureSpec) -> Result<String, SvgError> {
    let layout = solve_layout(spec)?;
    render_svg_with_layout(spec, &layout)
}

pub fn render_svg_with_layout(spec: &FigureSpec, layout: &LayoutResult) -> Result<String, SvgError> {
    let w = layout.figure_width_pt;
    let h = layout.figure_height_pt;
    let mut out = String::with_capacity(8192);

    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.2}pt\" height=\"{h:.2}pt\" viewBox=\"0 0 {w:.2} {h:.2}\">"
    );

    // <defs>: per-axes (and nested panel) clipPaths and colorbar gradients
    out.push_str("<defs>\n");
    for al in &layout.axes {
        let clip_id = format!("clip-ax-{}", al.axes_id);
        write_axes_clip_defs(&mut out, al, &clip_id);
    }
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        write_colorbar_gradient_def(&mut out, idx, cb)?;
    }
    out.push_str("</defs>\n");

    let font_stack = if spec.theme.font_families.is_empty() {
        "Helvetica, Arial, DejaVu Sans, sans-serif".to_string()
    } else {
        spec.theme.font_families.join(", ")
    };
    out.push_str("<g font-family=\"");
    write_escaped_xml(&mut out, &font_stack);
    out.push_str("\">\n");

    // Figure background
    let fig_bg = spec.theme.figure_facecolor;
    let _ = write!(
        out,
        "<rect x=\"0.00\" y=\"0.00\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"{}\"",
        fig_bg.to_svg_rgb()
    );
    push_opacity_attr(&mut out, "fill-opacity", fig_bg.a);
    out.push_str("/>\n");

    // Axes
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            render_axes(&mut out, ax, al, &spec.theme)?;
        }
    }

    // Colorbars & Legends
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        render_colorbar(&mut out, idx, cb, &spec.theme);
    }
    for leg in &layout.legends {
        render_legend(&mut out, leg, &spec.theme);
    }

    // Spanning labels & Suptitle
    for span_lbl in &layout.span_labels {
        push_positioned_text(&mut out, span_lbl);
    }
    if let Some(suptitle) = &layout.suptitle {
        push_positioned_text(&mut out, suptitle);
    }

    out.push_str("</g>\n</svg>\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use megaplot_core::{
        AbcConfig, AbcLocation, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D,
        GuideTarget, Interpolation, LegendEntry, LegendLocation, LegendSwatchKind, ScaleKind,
        SeriesSpec, Side, StepMode, ViolinGroupData,
    };
    use megaplot_style::{Color, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme};

    #[test]
    fn single_subplot_ultraplot_structure_and_xml_escaping() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("A & B <Test> \"Plot\" '1'");
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Signal & <1>"))
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Title <Main>")
            .set_xlabel("Time (s)")
            .set_ylabel("Value & Units");
        ax.config.grid_x = Some(true);
        ax.config.grid_y = Some(true);
        ax.config.minor_ticks_x = Some(true);
        ax.config.tick_rotation_x = -30.0;
        ax.add_annotation(AnnotationSpec {
            text: "Note: x < 2 & 'ok'".to_string(),
            x: 0.5,
            y: 0.9,
            color: None,
            font_size: None,
            align: TextAlign::Center,
            in_axes_fraction: true,
        });
        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperRight,
            None,
            Some("Legend"),
        );

        let svg = render_svg(&fig).unwrap();
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.contains("clipPath id=\"clip-ax-0\""));
        assert!(svg.contains("font-family=\"Helvetica, Arial, DejaVu Sans, sans-serif\""));
        assert!(svg.contains("dominant-baseline=\"central\""));
        assert!(svg.contains("transform=\"rotate(-90.00,"));
        assert!(svg.contains("transform=\"rotate(-30.00,"));
        assert!(svg.contains("A &amp; B &lt;Test&gt; &quot;Plot&quot; &apos;1&apos;"));
        assert!(svg.contains("Title &lt;Main&gt;"));
        assert!(svg.contains("Signal &amp; &lt;1&gt;"));
        assert!(svg.contains("Note: x &lt; 2 &amp; &apos;ok&apos;"));
        assert!(svg.trim_end().ends_with("</svg>"));
    }

    #[test]
    fn line_nan_splitting_step_modes_and_linestyles() {
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0, f64::NAN, 3.0, 4.0],
            y: vec![1.0, 2.0, 99.0, 3.0, f64::INFINITY],
            label: Some("Gapped".to_string()),
            color: Color::rgb(0.1, 0.3, 0.7),
            linewidth: 1.5,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 0.85,
            step: StepMode::Post,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.5, 1.5, 1.0],
            label: None,
            color: Color::rgb(0.8, 0.2, 0.2),
            linewidth: 1.2,
            linestyle: LineStyle::DashDot,
            marker: MarkerShape::None,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::Mid,
            zorder: 1,
        });

        let svg = render_svg(&fig).unwrap();
        // Two separate M subpaths inside the first line because of NaN/Inf split
        let m_count = svg.matches("M ").count();
        assert!(m_count >= 2, "expected multiple M commands for NaN split, got {m_count}");
        assert!(svg.contains("stroke-dasharray="));
        // Only 3 finite points in first line -> 3 marker circles
        assert_eq!(svg.matches("<circle ").count(), 3);
    }

    #[test]
    fn scatter_all_nine_marker_shapes_and_colormap() {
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
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        for (i, &marker) in shapes.iter().enumerate() {
            ax.add_series(SeriesSpec::Scatter {
                x: vec![i as f64, i as f64 + 0.5],
                y: vec![1.0, 2.0],
                sizes: vec![16.0, 36.0],
                color: Color::rgb(0.2, 0.5, 0.8),
                c_values: Some(vec![0.0, 1.0]),
                colormap: Some("Viridis".to_string()),
                vmin: Some(0.0),
                vmax: Some(1.0),
                marker,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.9,
                label: None,
                zorder: i as i32,
            });
        }
        let svg = render_svg(&fig).unwrap();
        assert!(svg.contains("<circle "));
        assert!(svg.contains("<polygon "));
        assert!(svg.contains("<path d=\"M "));
        assert!(svg.contains("<rect "));
    }

    #[test]
    fn multi_subplot_statistical_and_2d_field_series() {
        let mut fig = FigureSpec::subplots(2, 4)
            .with_suptitle("All 2D Series")
            .with_abc(AbcConfig {
                style: "(a)".to_string(),
                loc: AbcLocation::UpperLeftOuter,
            });
        fig.grid.share_x = megaplot_core::ShareMode::None;
        fig.grid.share_y = megaplot_core::ShareMode::None;

        // 0: Bar (vertical + horizontal)
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0, 2.0],
            heights: vec![3.0, 5.0, 2.0],
            bottoms: Some(vec![0.0, 1.0, 0.0]),
            width: 0.6,
            horizontal: false,
            color: Color::rgb(0.2, 0.4, 0.7),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            label: Some("Bars".to_string()),
            category_labels: Some(vec!["A".into(), "B".into(), "C".into()]),
            zorder: 1,
        });

        // 1: Histogram
        fig.axes_mut(1).unwrap().add_series(SeriesSpec::Histogram {
            values: vec![1.0, 1.2, 1.8, 2.0, 2.5, 2.8, 3.0, 3.5],
            bins: 4,
            range: Some((1.0, 4.0)),
            density: true,
            cumulative: false,
            horizontal: true,
            color: Color::rgb(0.8, 0.4, 0.2),
            edgecolor: Some(Color::BLACK),
            alpha: 0.85,
            label: Some("Hist".to_string()),
            zorder: 1,
        });

        // 2: BoxPlot
        fig.axes_mut(2).unwrap().add_series(SeriesSpec::BoxPlot {
            groups: vec![
                BoxGroupData {
                    label: Some("G1".into()),
                    values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 12.0],
                },
                BoxGroupData {
                    label: Some("G2".into()),
                    values: vec![2.0, 3.0, 4.0, 5.0, 6.0],
                },
            ],
            positions: vec![0.0, 1.0],
            width: 0.5,
            horizontal: false,
            show_fliers: true,
            show_means: true,
            color: Color::rgb(0.2, 0.6, 0.5),
            edgecolor: Color::BLACK,
            alpha: 0.7,
            label: Some("Box".to_string()),
            zorder: 1,
        });

        // 3: ViolinPlot
        fig.axes_mut(3).unwrap().add_series(SeriesSpec::ViolinPlot {
            groups: vec![ViolinGroupData {
                label: Some("V1".into()),
                values: vec![1.0, 1.5, 2.0, 2.1, 2.5, 3.0, 3.8],
            }],
            positions: vec![0.0],
            width: 0.7,
            horizontal: true,
            show_box: true,
            show_median: true,
            color: Color::rgb(0.6, 0.4, 0.7),
            edgecolor: Color::BLACK,
            alpha: 0.75,
            label: Some("Violin".to_string()),
            zorder: 1,
        });

        // 4: FillBetween + ErrorBar
        {
            let ax4 = fig.axes_mut(4).unwrap();
            ax4.add_series(SeriesSpec::FillBetween {
                x: vec![0.0, 1.0, f64::NAN, 3.0, 4.0],
                y1: vec![1.0, 2.0, 0.0, 2.5, 3.0],
                y2: vec![0.0, 0.5, 0.0, 1.0, 1.5],
                color: Color::rgb(0.2, 0.5, 0.8),
                alpha: 0.3,
                edgecolor: Some(Color::rgb(0.1, 0.3, 0.6)),
                edgewidth: 0.5,
                label: Some("Band".to_string()),
                zorder: 1,
            });
            ax4.add_series(SeriesSpec::ErrorBar {
                x: vec![0.5, 1.5, 3.5],
                y: vec![1.0, 1.5, 2.0],
                xerr: Some(vec![0.1, 0.2, 0.1]),
                yerr: Some(vec![0.3, 0.4, 0.2]),
                color: Color::BLACK,
                linewidth: 1.0,
                capsize: 3.0,
                marker: MarkerShape::Diamond,
                markersize: 4.0,
                alpha: 1.0,
                label: Some("Err".to_string()),
                zorder: 2,
            });
        }

        // 5: Image (with base64 PNG verification)
        fig.axes_mut(5).unwrap().add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 2.0, 0.0, 2.0]),
            colormap: "Fire".to_string(),
            vmin: Some(0.0),
            vmax: Some(3.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });

        // 6: QuadMesh
        fig.axes_mut(6).unwrap().add_series(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![1.0, 2.0, 3.0, 4.0],
            nrows: 2,
            ncols: 2,
            colormap: "Ice".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });

        // 7: Contour (filled + lines) & Quiver
        {
            let ax7 = fig.axes_mut(7).unwrap();
            let xs = vec![0.0, 1.0, 2.0];
            let ys = vec![0.0, 1.0, 2.0];
            let zs = vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0];
            ax7.add_series(SeriesSpec::Contour {
                x: xs.clone(),
                y: ys.clone(),
                z: zs.clone(),
                nrows: 3,
                ncols: 3,
                levels: vec![0.5, 1.5, 2.5, 3.5],
                filled: true,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.0),
                linewidth: 1.0,
                alpha: 0.9,
                label: None,
                zorder: 1,
            });
            ax7.add_series(SeriesSpec::Contour {
                x: xs,
                y: ys,
                z: zs,
                nrows: 3,
                ncols: 3,
                levels: vec![1.0, 2.0, 3.0],
                filled: false,
                colormap: "Greys".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.0),
                linewidth: 0.8,
                alpha: 1.0,
                label: None,
                zorder: 2,
            });
            ax7.add_series(SeriesSpec::Quiver {
                x: vec![0.5, 1.5],
                y: vec![0.5, 1.5],
                u: vec![0.4, -0.3],
                v: vec![0.5, 0.4],
                color: Color::BLACK,
                scale: None,
                linewidth: 1.0,
                head_length: 4.0,
                head_width: 3.0,
                alpha: 1.0,
                label: None,
                zorder: 3,
            });
        }

        fig.add_colorbar(
            GuideTarget::Axes(5),
            Side::Right,
            "Fire",
            0.0,
            3.0,
            Some("Intensity"),
        );
        fig.add_colorbar(
            GuideTarget::Axes(6),
            Side::Bottom,
            "Ice",
            1.0,
            4.0,
            Some("Depth"),
        );
        fig.add_legend(
            GuideTarget::Figure,
            LegendLocation::OuterBottom,
            None,
            Some("Series"),
        );

        let svg = render_svg(&fig).unwrap();
        assert!(svg.contains("(a)"));
        assert!(svg.contains("(h)"));
        assert!(svg.contains("image-rendering=\"pixelated\""));
        assert!(svg.contains("<linearGradient id=\"cb-grad-0\""));
        assert!(svg.contains("<linearGradient id=\"cb-grad-1\""));
        // Verify 32 stops per colorbar -> 64 total
        assert_eq!(svg.matches("<stop offset=").count(), 64);

        // Extract and verify base64 PNG header
        let prefix = "href=\"data:image/png;base64,";
        let start = svg.find(prefix).unwrap() + prefix.len();
        let end = svg[start..].find('"').unwrap() + start;
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&svg[start..end])
            .unwrap();
        assert_eq!(&decoded[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn three_d_axes_surface_mesh_scatter_line_and_painters_sort() {
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.set_title("3D Scene")
            .set_xlabel("X")
            .set_ylabel("Y");
        ax.config.zlabel = Some("Z".to_string());

        // 3x3 Surface3D
        ax.add_series(SeriesSpec::Surface3D {
            x: vec![-1.0, 0.0, 1.0],
            y: vec![-1.0, 0.0, 1.0],
            z: vec![0.0, 0.5, 0.0, 0.5, 1.5, 0.5, 0.0, 0.5, 0.0],
            nrows: 3,
            ncols: 3,
            colormap: "BuRd".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.5),
            wireframe: true,
            alpha: 0.95,
            label: None,
        });

        // Mesh3D tetrahedron
        ax.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [0.0, 0.0, 0.2],
                [0.5, 0.0, 0.2],
                [0.25, 0.5, 0.2],
                [0.25, 0.25, 0.9],
            ],
            indices: vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            vertex_colors: None,
            face_color: Color::rgb(0.8, 0.3, 0.2),
            alpha: 0.85,
            label: Some("Tetra".into()),
        });

        // Scatter3D + Line3D
        ax.add_series(SeriesSpec::Scatter3D {
            x: vec![-0.8, 0.8],
            y: vec![-0.8, 0.8],
            z: vec![0.2, 1.2],
            sizes: vec![25.0],
            color: Color::rgb(0.1, 0.6, 0.4),
            c_values: Some(vec![0.0, 1.0]),
            colormap: Some("Viridis".into()),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: Some("Pts3D".into()),
        });
        ax.add_series(SeriesSpec::Line3D {
            x: vec![-0.8, 0.0, f64::NAN, 0.2, 0.8],
            y: vec![-0.8, 0.0, 0.0, 0.2, 0.8],
            z: vec![0.1, 1.0, 0.0, 0.8, 1.4],
            color: Color::BLACK,
            linewidth: 1.4,
            alpha: 1.0,
            label: Some("Line3D".into()),
        });

        let svg = render_svg(&fig).unwrap();
        assert!(svg.contains("3D Scene"));
        assert!(svg.contains("<polygon points="));
        assert!(svg.contains("<circle cx="));
        assert!(svg.contains(">Z</text>"));
    }

    #[test]
    fn shared_axes_span_labels_log_scale_and_legend_frame() {
        let mut fig = FigureSpec::subplots(2, 2);
        fig.theme = Theme::dark();
        fig.theme.legend_frameon = true;
        fig.theme.axes_spines = SpineVisibility {
            left: true,
            bottom: true,
            top: true,
            right: true,
        };
        for i in 0..4 {
            fig.add_line(i, vec![1.0, 10.0, 100.0], vec![1.0, 10.0, 100.0], Some("Growth"))
                .unwrap();
            let ax = fig.axes_mut(i).unwrap();
            ax.set_xlabel("Frequency (Hz)")
                .set_ylabel("Power");
            ax.config.xscale = ScaleKind::Log { base: 10.0 };
            ax.config.yscale = ScaleKind::Log { base: 10.0 };
        }
        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            Some(vec![
                LegendEntry {
                    label: "Line".into(),
                    color: Color::rgb(0.2, 0.5, 0.9),
                    kind: LegendSwatchKind::Line {
                        linewidth: 1.5,
                        linestyle: LineStyle::Dashed,
                        marker: MarkerShape::Star,
                    },
                },
                LegendEntry {
                    label: "Patch".into(),
                    color: Color::rgb(0.9, 0.4, 0.2),
                    kind: LegendSwatchKind::Patch,
                },
            ]),
            Some("Key"),
        );

        let svg = render_svg(&fig).unwrap();
        assert!(svg.contains("Frequency (Hz)"));
        assert!(svg.contains("Power"));
        assert!(svg.contains("#121418"));
        assert!(svg.contains("fill-opacity=\"0.800\""));
    }

    #[test]
    fn invalid_colormap_returns_style_error() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: "NotARealColormap".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        let err = render_svg(&fig).unwrap_err();
        assert!(matches!(err, SvgError::Style(_)));
    }

    #[test]
    fn image_without_extent_matches_layout_plot_box() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::Image {
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            nrows: 2,
            ncols: 3,
            extent: None,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        let layout = solve_layout(&fig).unwrap();
        let pb = layout.axes[0].plot_box;
        let svg = render_svg_with_layout(&fig, &layout).unwrap();
        let expected_attrs = format!(
            "x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" preserveAspectRatio=\"none\"",
            pb.x, pb.y, pb.width, pb.height
        );
        assert!(svg.contains(&expected_attrs));
    }

    fn assert_valid_svg_xml(svg: &str) {
        let trimmed = svg.trim();
        assert!(trimmed.starts_with("<svg "), "missing <svg opening tag");
        assert!(trimmed.ends_with("</svg>"), "missing </svg> closing tag");
        assert!(!trimmed.contains("NaN"), "SVG contains NaN");
        assert!(!trimmed.contains("inf"), "SVG contains lowercase inf");

        let mut stack: Vec<String> = Vec::new();
        let bytes = trimmed.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'<' {
                let end = trimmed[i..]
                    .find('>')
                    .map(|off| i + off)
                    .expect("unclosed XML tag '<'");
                let tag_inner = trimmed[i + 1..end].trim();
                assert!(!tag_inner.is_empty(), "empty XML tag <>");
                if let Some(closing) = tag_inner.strip_prefix('/') {
                    let name = closing.split_whitespace().next().unwrap();
                    let popped = stack.pop().unwrap_or_else(|| {
                        panic!("unexpected closing tag </{name}> with empty stack")
                    });
                    assert_eq!(
                        popped, name,
                        "mismatched XML tag: expected </{popped}>, got </{name}>"
                    );
                } else if !tag_inner.ends_with('/') {
                    let name = tag_inner.split_whitespace().next().unwrap();
                    stack.push(name.to_string());
                }
                i = end + 1;
            } else {
                i += 1;
            }
        }
        assert!(stack.is_empty(), "unclosed XML tags remain: {stack:?}");
    }

    #[test]
    fn svg_backend_implements_render_backend() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![2.0, 4.0], Some("y"))
            .unwrap();
        let backend = SvgBackend;
        assert_eq!(backend.kind(), BackendKind::Svg);
        assert_eq!(backend.name(), "svg");
        let output = backend
            .render(&fig, &RenderOptions::fast(150.0))
            .expect("SvgBackend::render should succeed");
        match output {
            RenderOutput::Svg(svg) => {
                assert_valid_svg_xml(&svg);
                assert!(svg.contains("<path d=\"M "));
            }
            other => panic!("expected RenderOutput::Svg, got {other:?}"),
        }
    }

    #[test]
    fn polar_projection_rings_spokes_degrees_and_series() {
        use std::f64::consts::{FRAC_PI_2, PI};
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar Rose");

        ax.add_series(SeriesSpec::Line {
            x: vec![0.0, FRAC_PI_2, PI, 1.5 * PI],
            y: vec![0.5, 0.8, 0.6, 0.9],
            label: Some("Spiral".into()),
            color: Color::rgb(0.2, 0.4, 0.8),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.4, 2.2],
            y: vec![0.3, 0.7],
            sizes: vec![20.0, 30.0],
            color: Color::rgb(0.8, 0.3, 0.2),
            c_values: Some(vec![0.1, 0.9]),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::Diamond,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.9,
            label: None,
            zorder: 3,
        });
        ax.add_series(SeriesSpec::Bar {
            positions: vec![0.0, FRAC_PI_2, PI],
            heights: vec![0.6, 0.9, 0.4],
            bottoms: Some(vec![0.1, 0.0, 0.2]),
            width: 0.35,
            horizontal: false,
            color: Color::rgb(0.2, 0.7, 0.5),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.65,
            label: Some("Wedges".into()),
            category_labels: None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::FillBetween {
            x: vec![0.0, 0.8, 1.6, 2.4],
            y1: vec![0.4, 0.7, 0.6, 0.8],
            y2: vec![0.2, 0.3, 0.25, 0.35],
            color: Color::rgb(0.5, 0.3, 0.7),
            alpha: 0.25,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            zorder: 0,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        for deg in [0, 45, 90, 135, 180, 225, 270, 315] {
            assert!(svg.contains(&format!(">{deg}°</text>")), "missing {deg}°");
        }
        assert!(svg.contains("-polar\""));
        assert!(svg.contains("A ")); // Polar bar arc wedges
    }

    #[test]
    fn geo_robinson_and_orthographic_projections() {
        use megaplot_geo::GeoProjection;
        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = megaplot_core::ShareMode::None;
        fig.grid.share_y = megaplot_core::ShareMode::None;

        // 0: Robinson
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.projection = AxesProjection::Geo {
                projection: GeoProjection::Robinson,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_rgba8(210, 232, 248, 255)),
                land_color: Some(Color::from_rgba8(228, 224, 210, 255)),
            };
            ax0.set_title("Robinson");
            ax0.add_series(SeriesSpec::Line {
                x: vec![-74.0, -0.1, 139.7],
                y: vec![40.7, 51.5, 35.7],
                label: Some("Flight".into()),
                color: Color::rgb(0.85, 0.2, 0.2),
                linewidth: 1.4,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::Circle,
                markersize: 4.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 2,
            });
            ax0.add_series(SeriesSpec::Scatter {
                x: vec![-122.4, 2.35, 151.2],
                y: vec![37.8, 48.85, -33.9],
                sizes: vec![24.0],
                color: Color::BLACK,
                c_values: Some(vec![10.0, 20.0, 30.0]),
                colormap: Some("Plasma".into()),
                vmin: None,
                vmax: None,
                marker: MarkerShape::Star,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 3,
            });
            ax0.add_series(SeriesSpec::Quiver {
                x: vec![-40.0, 20.0],
                y: vec![20.0, -10.0],
                u: vec![5.0, -4.0],
                v: vec![3.0, 6.0],
                color: Color::rgb(0.1, 0.2, 0.6),
                scale: None,
                linewidth: 1.0,
                head_length: 4.0,
                head_width: 3.0,
                alpha: 0.9,
                label: None,
                zorder: 4,
            });
        }

        // 1: Orthographic
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.projection = AxesProjection::Geo {
                projection: GeoProjection::Orthographic {
                    center_lon: 15.0,
                    center_lat: 25.0,
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: None,
                land_color: None,
            };
            ax1.set_title("Orthographic");
            ax1.add_series(SeriesSpec::Line {
                x: vec![-10.0, 15.0, 35.0, 160.0],
                y: vec![40.0, 25.0, 10.0, -20.0],
                label: None,
                color: Color::rgb(0.9, 0.3, 0.1),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 4.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 1,
            });
        }

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("-geo\""));
        assert!(svg.contains("Robinson"));
        assert!(svg.contains("Orthographic"));
        assert!(svg.contains("stroke-dasharray=\"2.0,2.0\""));
    }

    #[test]
    fn globe_3d_projection_and_lonlat_overlays() {
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 25.0,
                azim_deg: 20.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_rgba8(40, 88, 145, 255),
            land_color: Color::from_rgba8(118, 158, 102, 255),
        };
        ax.set_title("3D Globe");
        ax.add_series(SeriesSpec::Line {
            x: vec![-10.0, 10.0, 30.0, 50.0],
            y: vec![15.0, 25.0, 30.0, 20.0],
            label: None,
            color: Color::from_rgba8(230, 80, 40, 255),
            linewidth: 1.6,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
            markersize: 3.5,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, 25.0],
            y: vec![51.5, 30.0],
            sizes: vec![25.0],
            color: Color::WHITE,
            c_values: Some(vec![0.0, 1.0]),
            colormap: Some("Fire".into()),
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("3D Globe"));
        assert!(svg.contains("<radialGradient"));
        assert!(svg.contains("-globe\""));
        assert!(svg.contains("<path d="));
        assert!(svg.contains("<circle cx="));
        assert!(svg.contains("stroke=\"#4a5568\" stroke-width=\"0.55\""));
        assert!(svg.contains("stroke=\"#22252a\" stroke-width=\"0.85\""));
        assert!(!svg.contains("<polygon points="));

        // Verify camera rotation changes rendered globe geometry and excludes back-hemisphere scatter
        let mut fig2 = FigureSpec::subplots(1, 1);
        let ax2 = fig2.axes_mut(0).unwrap();
        ax2.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: -35.0,
                azim_deg: -140.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_rgba8(40, 88, 145, 255),
            land_color: Color::from_rgba8(118, 158, 102, 255),
        };
        ax2.add_series(SeriesSpec::Scatter {
            x: vec![40.0], // back hemisphere relative to azim -140
            y: vec![40.0],
            sizes: vec![36.0],
            color: Color::rgb(1.0, 0.0, 0.0),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Square,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });
        let svg2 = render_svg(&fig2).unwrap();
        assert_valid_svg_xml(&svg2);
        assert!(!svg2.contains("<rect ") || !svg2.contains("#ff0000"));
        assert_ne!(svg, svg2);
    }

    #[test]
    fn twin_x_twin_y_and_recursive_panels() {
        use megaplot_core::{AxesSpec, GridCell, PanelSpec};

        let theme = Theme::ultraplot();
        let cell = GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        };
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Host with Twins & Panel")
            .set_xlabel("X Host")
            .set_ylabel("Y Host");
        ax.add_line(
            vec![0.0, 1.0, 2.0],
            vec![10.0, 20.0, 15.0],
            Some("Host"),
            &theme,
        );

        let mut tx = AxesSpec::new(0, cell);
        tx.set_ylabel("Right Twin Y");
        tx.add_line(vec![0.0, 1.0, 2.0], vec![100.0, 300.0, 200.0], None, &theme);
        ax.twin_x = Some(Box::new(tx));

        let mut ty = AxesSpec::new(0, cell);
        ty.set_xlabel("Top Twin X");
        ty.add_line(vec![5.0, 10.0, 15.0], vec![12.0, 18.0, 14.0], None, &theme);
        ax.twin_y = Some(Box::new(ty));

        let mut panel_ax = AxesSpec::new(0, cell);
        panel_ax.set_ylabel("Panel Y");
        panel_ax.add_bar(vec![0.0, 1.0], vec![3.0, 7.0], 0.5, None, &theme);
        ax.panels.push(PanelSpec {
            side: Side::Bottom,
            width_pt: 42.0,
            pad_pt: 6.0,
            axes: Box::new(panel_ax),
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("clip-ax-0\""));
        assert!(svg.contains("clip-ax-0-p0\""));
        assert!(svg.contains("Right Twin Y"));
        assert!(svg.contains("Top Twin X"));
        assert!(svg.contains("Panel Y"));
        assert!(svg.contains("text-anchor=\"start\"")); // right twin ticks
    }

    #[test]
    fn hexbin_stem_pie_streamplot_and_all_eight_patches() {
        use megaplot_core::PatchSpec;
        let mut fig = FigureSpec::subplots(2, 3);
        fig.grid.share_x = megaplot_core::ShareMode::None;
        fig.grid.share_y = megaplot_core::ShareMode::None;

        // 0: HexBin with Boundary norm
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::HexBin {
            x: vec![0.1, 0.2, 0.15, 0.8, 0.85, 0.9, 0.5, 0.52, 0.51],
            y: vec![0.1, 0.2, 0.12, 0.8, 0.82, 0.85, 0.5, 0.49, 0.51],
            gridsize: 4,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(4.0),
            norm: megaplot_core::ColorNorm::Boundary(vec![0.0, 1.0, 2.0, 4.0]),
            alpha: 0.9,
            label: Some("Hex".into()),
            zorder: 1,
        });

        // 1: Stem
        fig.axes_mut(1).unwrap().add_series(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![1.0, -0.5, 2.0, 1.2],
            baseline: 0.0,
            line_color: Color::rgb(0.2, 0.4, 0.7),
            marker_color: Color::rgb(0.8, 0.2, 0.2),
            linewidth: 1.2,
            markersize: 5.0,
            alpha: 1.0,
            label: Some("Stem".into()),
            zorder: 1,
        });

        // 2: Pie (explode + pct + mathtext label)
        fig.axes_mut(2).unwrap().add_series(SeriesSpec::Pie {
            values: vec![30.0, 45.0, 25.0],
            labels: vec!["$\\alpha$".into(), "Beta".into(), "$\\gamma$".into()],
            colors: vec![],
            explode: vec![0.0, 0.08, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 1.0,
            zorder: 1,
        });

        // 3: StreamPlot
        let xs = vec![0.0, 1.0, 2.0];
        let ys = vec![0.0, 1.0, 2.0];
        let mut u = Vec::new();
        let mut v = Vec::new();
        for &yy in &ys {
            for &xx in &xs {
                u.push(-yy + 1.0);
                v.push(xx - 1.0);
            }
        }
        fig.axes_mut(3).unwrap().add_series(SeriesSpec::StreamPlot {
            x: xs,
            y: ys,
            u,
            v,
            nrows: 3,
            ncols: 3,
            density: 0.4,
            color: None,
            colormap: Some("Plasma".into()),
            linewidth: 1.1,
            arrow_size: 4.5,
            alpha: 0.9,
            label: Some("Flow".into()),
            zorder: 1,
        });

        // 4: All 8 PatchSpec variants
        {
            let theme = fig.theme.clone();
            let ax4 = fig.axes_mut(4).unwrap();
            ax4.add_line(vec![0.0, 5.0], vec![0.0, 5.0], None, &theme);
            ax4.add_patch(PatchSpec::HLine {
                y: 2.5,
                xmin_frac: 0.0,
                xmax_frac: 1.0,
                color: Color::BLACK,
                linewidth: 1.0,
                linestyle: LineStyle::Dashed,
                alpha: 0.8,
                label: Some("H".into()),
            });
            ax4.add_patch(PatchSpec::VLine {
                x: 2.5,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: Color::BLACK,
                linewidth: 1.0,
                linestyle: LineStyle::Dotted,
                alpha: 0.8,
                label: Some("V".into()),
            });
            ax4.add_patch(PatchSpec::HSpan {
                ymin: 1.0,
                ymax: 2.0,
                xmin_frac: 0.0,
                xmax_frac: 1.0,
                color: Color::rgb(0.2, 0.6, 0.9),
                alpha: 0.2,
                edgecolor: None,
                label: Some("HSpan".into()),
            });
            ax4.add_patch(PatchSpec::VSpan {
                xmin: 1.0,
                xmax: 2.0,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: Color::rgb(0.9, 0.6, 0.2),
                alpha: 0.2,
                edgecolor: None,
                label: None,
            });
            ax4.add_patch(PatchSpec::Rect {
                x: 3.0,
                y: 3.0,
                width: 1.0,
                height: 1.0,
                facecolor: Color::rgb(0.3, 0.7, 0.4),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.7,
                alpha: 0.5,
            });
            ax4.add_patch(PatchSpec::Circle {
                cx: 1.5,
                cy: 3.5,
                radius: 0.4,
                facecolor: Color::rgb(0.8, 0.3, 0.5),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.7,
            });
            ax4.add_patch(PatchSpec::Polygon {
                points: vec![[3.5, 0.5], [4.5, 0.5], [4.0, 1.5]],
                facecolor: Color::rgb(0.6, 0.4, 0.8),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.7,
            });
            ax4.add_patch(PatchSpec::Arrow {
                x: 4.0,
                y: 4.0,
                xytext: [2.0, 3.0],
                text: Some("Peak $\\Delta E$".into()),
                color: Color::BLACK,
                linewidth: 1.2,
                head_length: 5.0,
                head_width: 4.0,
                font_size: Some(8.5),
            });
        }

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("30.0%"));
        assert!(svg.contains("45.0%"));
        assert!(svg.contains(">α</text>"));
        assert!(svg.contains(">γ</text>"));
        assert!(svg.contains("Peak Δ E"));
    }

    #[test]
    fn color_norm_honored_in_series_and_colorbar() {
        use megaplot_core::ColorNorm;

        // Log norm on Image + Colorbar tick placement
        let mut fig = FigureSpec::subplots(1, 3);
        fig.grid.share_x = megaplot_core::ShareMode::None;
        fig.grid.share_y = megaplot_core::ShareMode::None;

        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.config.color_norm = ColorNorm::Log;
            ax0.add_series(SeriesSpec::Image {
                data: vec![1.0, 10.0, 100.0, 1000.0],
                nrows: 2,
                ncols: 2,
                extent: Some([0.0, 2.0, 0.0, 2.0]),
                colormap: "Viridis".into(),
                vmin: Some(1.0),
                vmax: Some(1000.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            fig.add_colorbar(
                GuideTarget::Axes(0),
                Side::Right,
                "Viridis",
                1.0,
                1000.0,
                Some("Log Scale"),
            );
        }

        // TwoSlope norm on Scatter + Colorbar gradient
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.config.color_norm = ColorNorm::TwoSlope { vcenter: 0.0 };
            ax1.add_series(SeriesSpec::Scatter {
                x: vec![0.0, 1.0, 2.0],
                y: vec![0.0, 1.0, 2.0],
                sizes: vec![25.0],
                color: Color::BLACK,
                c_values: Some(vec![-2.0, 0.0, 10.0]),
                colormap: Some("BuRd".into()),
                vmin: Some(-2.0),
                vmax: Some(10.0),
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            fig.add_colorbar(
                GuideTarget::Axes(1),
                Side::Right,
                "BuRd",
                -2.0,
                10.0,
                Some("TwoSlope"),
            );
        }

        // Boundary norm on QuadMesh + Colorbar gradient
        {
            let ax2 = fig.axes_mut(2).unwrap();
            ax2.config.color_norm = ColorNorm::Boundary(vec![0.0, 5.0, 10.0, 20.0]);
            ax2.add_series(SeriesSpec::QuadMesh {
                x_edges: vec![0.0, 1.0, 2.0],
                y_edges: vec![0.0, 1.0, 2.0],
                z: vec![1.0, 7.0, 12.0, 18.0],
                nrows: 2,
                ncols: 2,
                colormap: "Fire".into(),
                vmin: Some(0.0),
                vmax: Some(20.0),
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            fig.add_colorbar(
                GuideTarget::Axes(2),
                Side::Right,
                "Fire",
                0.0,
                20.0,
                Some("Bins"),
            );
        }

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // TwoSlope adds vcenter stop at 16.67% -> > 32 stops on cb 1; Boundary emits 6 stops on cb 2
        assert!(svg.contains("offset=\"16.67%\""));
        assert!(svg.contains("offset=\"25.00%\""));
        assert!(svg.contains("offset=\"50.00%\""));
    }

    #[test]
    fn mathtext_formatting_across_all_text_elements() {
        let mut fig = FigureSpec::subplots(2, 1)
            .with_suptitle("Energy $\\Delta E = h\\nu$ & $x < 2$")
            .with_abc(AbcConfig {
                style: "$\\alpha$".into(),
                loc: AbcLocation::UpperLeftOuter,
            });

        for i in 0..2 {
            fig.add_line(
                i,
                vec![0.0, 1.0],
                vec![1.0, 2.0],
                Some("Signal $\\sigma_{max}$"),
            )
            .unwrap();
            let ax = fig.axes_mut(i).unwrap();
            ax.set_xlabel("Time $\\tau_0$ (s)")
                .set_ylabel("Flux $\\Phi$ (W/m$^2$)");
        }
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.set_title("Spectrum $\\lambda \\ge 500$ nm");
        ax0.add_annotation(AnnotationSpec {
            text: "$\\mu \\pm \\sigma$".into(),
            x: 0.5,
            y: 0.5,
            color: None,
            font_size: None,
            align: TextAlign::Center,
            in_axes_fraction: true,
        });
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.config.xticks = Some(vec![0.0, 1.0]);
        ax1.config.xticklabels = Some(vec!["$t_0$".into(), "$t_1$".into()]);
        fig.add_colorbar(
            GuideTarget::Axes(0),
            Side::Right,
            "Viridis",
            0.0,
            1.0,
            Some("$\\rho$ (kg/m$^3$)"),
        );
        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            None,
            Some("Legend $\\Omega$"),
        );

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("Energy Δ E = hν &amp; x &lt; 2"));
        assert!(svg.contains(">α</text>"));
        assert!(svg.contains("Spectrum λ ≥ 500 nm"));
        assert!(svg.contains("Time τ₀ (s)"));
        assert!(svg.contains("Flux Φ (W/m²)"));
        assert!(svg.contains("Signal σ_(max)") || svg.contains("Signal σ"));
        assert!(svg.contains(">t₀</text>"));
        assert!(svg.contains(">t₁</text>"));
        assert!(svg.contains(">μ ± σ</text>"));
        assert!(svg.contains("ρ (kg/m³)"));
        assert!(svg.contains("Legend Ω"));
    }
}
