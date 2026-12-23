//! Publication vector SVG exporter for Plotato.

mod axes;
mod geo;
mod guides;
mod hatch;
mod markers;
mod polar;
mod scene3d;
mod series2d;
mod util;

use crate::axes::render_axes;
pub use crate::axes::taylor_diagram_rect;
use crate::guides::{render_colorbar, render_legend, write_colorbar_gradient_def};
use crate::hatch::HatchRegistry;
use crate::util::{push_opacity_attr, push_positioned_text, write_escaped_xml};
use plotato_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput, TextMode};
use plotato_layout::{AxesLayout, LayoutError, LayoutResult, solve_layout_with_text_mode};
use std::fmt::Write as _;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SvgError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] plotato_style::StyleError),
    #[error("core error: {0}")]
    Core(plotato_core::CoreError),
    #[error("image encoding error: {0}")]
    Encoding(String),
}

impl From<plotato_core::CoreError> for SvgError {
    fn from(err: plotato_core::CoreError) -> Self {
        match err {
            plotato_core::CoreError::Style(se) => Self::Style(se),
            other => Self::Core(other),
        }
    }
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
    for (i_idx, inset) in al.insets.iter().enumerate() {
        let inset_clip = format!("{clip_id}-i{i_idx}");
        write_axes_clip_defs(out, &inset.axes, &inset_clip);
    }
}

#[inline]
fn native_fallback_text_mode(mode: TextMode) -> TextMode {
    match mode {
        TextMode::Typst => TextMode::Plain,
        other => other,
    }
}

pub fn render_svg(spec: &FigureSpec) -> Result<String, SvgError> {
    let eff_mode = native_fallback_text_mode(spec.text_mode);
    let layout = solve_layout_with_text_mode(spec, eff_mode)?;
    render_svg_with_layout_and_mode(spec, &layout, eff_mode)
}

pub fn render_svg_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, SvgError> {
    render_svg_with_layout_and_mode(spec, layout, native_fallback_text_mode(spec.text_mode))
}

/// Render SVG vector geometry for `plotato-export-typst`'s underlay, preserving
/// `spec.text_mode` (including `TextMode::Typst`) while omitting annotation bbox
/// `<rect>` elements so Typst draws annotation boxes natively around its own measured math/text.
pub fn render_svg_for_typst_underlay(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, SvgError> {
    let _skip_bbox_guard = util::SkipAnnotationBboxGuard::set(true);
    render_svg_with_layout_and_mode(spec, layout, spec.text_mode)
}

fn render_svg_with_layout_and_mode(
    spec: &FigureSpec,
    layout: &LayoutResult,
    text_mode: TextMode,
) -> Result<String, SvgError> {
    let w = layout.figure_width_pt;
    let h = layout.figure_height_pt;
    let theme = &layout.theme;
    let mut hatches = HatchRegistry::new();
    let mut body = String::with_capacity(8192);

    let font_stack = if theme.font_families.is_empty() {
        "TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif".to_string()
    } else {
        theme.font_families.join(", ")
    };
    let _svg_font_guard = util::ActiveSvgFontGuard::set(&font_stack);
    let _svg_text_mode_guard = util::ActiveSvgTextModeGuard::set(text_mode);
    body.push_str("<g font-family=\"");
    write_escaped_xml(&mut body, &font_stack);
    body.push_str("\">\n");

    // Figure background
    let fig_bg = theme.figure_facecolor;
    if fig_bg.a > 0.0 {
        let _ = write!(
            body,
            "<rect x=\"0.00\" y=\"0.00\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"{}\"",
            fig_bg.to_svg_rgb()
        );
        push_opacity_attr(&mut body, "fill-opacity", fig_bg.a);
        body.push_str("/>\n");
    }

    // Axes
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            render_axes(&mut body, spec, ax, al, theme, &mut hatches)?;
        }
    }

    // Colorbars & Legends
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        render_colorbar(
            &mut body,
            idx,
            cb,
            spec,
            theme,
            layout.figure_width_pt,
            layout.figure_height_pt,
        );
    }
    for leg in &layout.legends {
        render_legend(&mut body, leg, theme, &mut hatches);
    }

    // Spanning labels & Suptitle
    for span_lbl in &layout.span_labels {
        push_positioned_text(&mut body, span_lbl);
    }
    if let Some(suptitle) = &layout.suptitle {
        push_positioned_text(&mut body, suptitle);
    }
    for ann in &spec.annotations {
        axes::render_single_annotation(&mut body, ann, ann.x * w, (1.0 - ann.y) * h, theme);
    }

    body.push_str("</g>\n</svg>\n");

    let mut out = String::with_capacity(body.len() + hatches.defs().len() + 1024);
    let _ = writeln!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.2}pt\" height=\"{h:.2}pt\" viewBox=\"0 0 {w:.2} {h:.2}\">"
    );

    // <defs>: per-axes (and nested panel/inset) clipPaths, colorbar gradients, and hatch patterns
    out.push_str("<defs>\n");
    for al in &layout.axes {
        let clip_id = format!("clip-ax-{}", al.axes_id);
        write_axes_clip_defs(&mut out, al, &clip_id);
    }
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        write_colorbar_gradient_def(&mut out, idx, cb, spec)?;
    }
    out.push_str(hatches.defs());
    out.push_str("</defs>\n");
    out.push_str(&body);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use plotato_core::{
        AbcConfig, AbcLocation, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D,
        GuideTarget, Interpolation, LegendEntry, LegendLocation, LegendSwatchKind, PolarConfig,
        ScaleKind, SeriesSpec, Side, StepMode, ViolinGroupData,
    };
    use plotato_layout::solve_layout;
    use plotato_style::{
        Color, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme,
    };

    fn geo_proj_default(
        projection: plotato_geo::GeoProjection,
        show_coastlines: bool,
        show_graticules: bool,
        ocean_color: Option<Color>,
        land_color: Option<Color>,
        show_borders: bool,
        show_rivers: bool,
    ) -> AxesProjection {
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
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
        }
    }

    #[test]
    fn single_subplot_ultraplot_structure_and_xml_escaping() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("A & B <Test> \"Plot\" '1'");
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0],
            vec![1.0, 3.0, 2.0],
            Some("Signal & <1>"),
        )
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
        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperRight,
            None,
            Some("Legend"),
        );

        let svg = render_svg(&fig).unwrap();
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.contains("clipPath id=\"clip-ax-0\""));
        assert!(
            svg.contains(
                "font-family=\"TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif\""
            )
        );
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
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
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
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        let svg = render_svg(&fig).unwrap();
        // Two separate M subpaths inside the first line because of NaN/Inf split
        let m_count = svg.matches("M ").count();
        assert!(
            m_count >= 2,
            "expected multiple M commands for NaN split, got {m_count}"
        );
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
                source_len: None,
                source_indices: None,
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
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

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
            hatch: HatchPattern::None,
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
            hatch: HatchPattern::None,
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
            hatch: HatchPattern::None,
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
            side: plotato_core::ViolinSide::Both,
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
                hatch: HatchPattern::None,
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
                xerr_low: None,
                yerr_low: None,
                ecolor: None,
                elinewidth: None,
                capthick: None,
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
            edgecolor: None,
            linewidth: None,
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
                extend: plotato_core::ColorbarExtend::Neither,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.0),
                linewidth: 1.0,
                linestyles: None,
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
                extend: plotato_core::ColorbarExtend::Neither,
                colormap: "Greys".to_string(),
                vmin: Some(0.0),
                vmax: Some(4.0),
                linewidth: 0.8,
                linestyles: None,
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
        ax.set_title("3D Scene").set_xlabel("X").set_ylabel("Y");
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
            fig.add_line(
                i,
                vec![1.0, 10.0, 100.0],
                vec![1.0, 10.0, 100.0],
                Some("Growth"),
            )
            .unwrap();
            let ax = fig.axes_mut(i).unwrap();
            ax.set_xlabel("Frequency (Hz)").set_ylabel("Power");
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
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
                LegendEntry {
                    label: "Patch".into(),
                    color: Color::rgb(0.9, 0.4, 0.2),
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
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
            source_len: None,
            source_indices: None,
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
            hatch: HatchPattern::None,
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
            hatch: HatchPattern::None,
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
        use plotato_geo::GeoProjection;
        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: Robinson
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.projection = geo_proj_default(
                GeoProjection::Robinson,
                true,
                true,
                Some(Color::from_rgba8(210, 232, 248, 255)),
                Some(Color::from_rgba8(228, 224, 210, 255)),
                false,
                false,
            );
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
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                bounds_override: None,
                exclude_from_bounds: false,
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
                source_len: None,
                source_indices: None,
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
            ax1.projection = geo_proj_default(
                GeoProjection::Orthographic {
                    center_lon: 15.0,
                    center_lat: 25.0,
                },
                true,
                true,
                None,
                None,
                false,
                false,
            );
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
            show_borders: false,
            show_rivers: false,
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
            source_len: None,
            source_indices: None,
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
            show_borders: false,
            show_rivers: false,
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
            source_len: None,
            source_indices: None,
        });
        let svg2 = render_svg(&fig2).unwrap();
        assert_valid_svg_xml(&svg2);
        assert!(!svg2.contains("<rect ") || !svg2.contains("#ff0000"));
        assert_ne!(svg, svg2);
    }

    #[test]
    fn twin_x_twin_y_and_recursive_panels() {
        use plotato_core::{AxesSpec, GridCell, PanelSpec};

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
            share: true,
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
        use plotato_core::PatchSpec;
        let mut fig = FigureSpec::subplots(2, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: HexBin with Boundary norm
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::HexBin {
            x: vec![0.1, 0.2, 0.15, 0.8, 0.85, 0.9, 0.5, 0.52, 0.51],
            y: vec![0.1, 0.2, 0.12, 0.8, 0.82, 0.85, 0.5, 0.49, 0.51],
            gridsize: 4,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(4.0),
            norm: plotato_core::ColorNorm::Boundary(vec![0.0, 1.0, 2.0, 4.0]),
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
                zorder: None,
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
                zorder: None,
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
                hatch: HatchPattern::None,
                linewidth: None,
                zorder: None,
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
                hatch: HatchPattern::None,
                linewidth: None,
                zorder: None,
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
                hatch: HatchPattern::None,
                zorder: None,
            });
            ax4.add_patch(PatchSpec::Circle {
                cx: 1.5,
                cy: 3.5,
                radius: 0.4,
                facecolor: Color::rgb(0.8, 0.3, 0.5),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.7,
                hatch: HatchPattern::None,
                zorder: None,
            });
            ax4.add_patch(PatchSpec::Polygon {
                points: vec![[3.5, 0.5], [4.5, 0.5], [4.0, 1.5]],
                facecolor: Color::rgb(0.6, 0.4, 0.8),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.7,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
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

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("30.0%"));
        assert!(svg.contains("45.0%"));
        assert!(svg.contains("><tspan font-style=\"italic\">α</tspan></text>"));
        assert!(svg.contains("><tspan font-style=\"italic\">γ</tspan></text>"));
        assert!(svg.contains("Peak Δ <tspan font-style=\"italic\">E</tspan>"));
    }

    #[test]
    fn color_norm_honored_in_series_and_colorbar() {
        use plotato_core::ColorNorm;

        // Log norm on Image + Colorbar tick placement
        let mut fig = FigureSpec::subplots(1, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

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
                source_len: None,
                source_indices: None,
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
                edgecolor: None,
                linewidth: None,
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
        // TwoSlope adds vcenter stop at 16.67% -> > 32 stops on cb 1; Boundary emits 6 equal-size stops (33.33%, 66.67%) on cb 2
        assert!(svg.contains("offset=\"16.67%\""));
        assert!(svg.contains("offset=\"33.33%\""));
        assert!(svg.contains("offset=\"66.67%\""));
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
        assert!(svg.contains(
            "Energy Δ <tspan font-style=\"italic\">E</tspan> = <tspan font-style=\"italic\">hν</tspan> &amp; <tspan font-style=\"italic\">x</tspan> &lt; 2"
        ));
        assert!(svg.contains("><tspan font-style=\"italic\">α</tspan></text>"));
        assert!(svg.contains("Spectrum <tspan font-style=\"italic\">λ</tspan> ≥ 500 nm"));
        assert!(svg.contains("Time <tspan font-style=\"italic\">τ</tspan>₀ (s)"));
        assert!(svg.contains("Flux Φ (W/m²)"));
        assert!(svg.contains("Signal <tspan font-style=\"italic\">σₘₐₓ</tspan>"));
        assert!(svg.contains("><tspan font-style=\"italic\">t</tspan>₀</text>"));
        assert!(svg.contains("><tspan font-style=\"italic\">t</tspan>₁</text>"));
        assert!(svg.contains(
            "><tspan font-style=\"italic\">μ</tspan> ± <tspan font-style=\"italic\">σ</tspan></text>"
        ));
        assert!(svg.contains("<tspan font-style=\"italic\">ρ</tspan> (kg/m³)"));
        assert!(svg.contains("Legend Ω"));
    }

    #[test]
    fn hatch_patterns_all_seven_variants_on_series_and_patches() {
        use plotato_core::PatchSpec;

        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: Bar with Slash + BackSlash
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.add_series(SeriesSpec::Bar {
                positions: vec![0.0, 1.0],
                heights: vec![2.0, 3.0],
                bottoms: None,
                width: 0.4,
                horizontal: false,
                color: Color::rgb(0.2, 0.5, 0.8),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.8,
                label: Some("SlashBar".into()),
                category_labels: None,
                hatch: HatchPattern::Slash,
                zorder: 1,
            });
            ax0.add_series(SeriesSpec::Bar {
                positions: vec![0.45, 1.45],
                heights: vec![2.5, 1.5],
                bottoms: None,
                width: 0.4,
                horizontal: false,
                color: Color::BLACK,
                edgecolor: None,
                edgewidth: 0.6,
                alpha: 1.0,
                label: Some("BackSlashBar".into()),
                category_labels: None,
                hatch: HatchPattern::BackSlash,
                zorder: 1,
            });
        }

        // 1: Histogram with Cross
        fig.axes_mut(1).unwrap().add_series(SeriesSpec::Histogram {
            values: vec![1.0, 1.5, 2.0, 2.1, 2.8, 3.2, 3.8],
            bins: 3,
            range: Some((1.0, 4.0)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::rgb(0.8, 0.4, 0.2),
            edgecolor: Some(Color::BLACK),
            alpha: 0.85,
            label: Some("CrossHist".into()),
            hatch: HatchPattern::Cross,
            zorder: 1,
        });

        // 2: BoxPlot with Plus + FillBetween with Horizontal
        {
            let ax2 = fig.axes_mut(2).unwrap();
            ax2.add_series(SeriesSpec::BoxPlot {
                groups: vec![BoxGroupData {
                    label: Some("G1".into()),
                    values: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                }],
                positions: vec![1.0],
                width: 0.5,
                horizontal: false,
                show_fliers: true,
                show_means: false,
                color: Color::rgb(0.2, 0.7, 0.5),
                edgecolor: Color::BLACK,
                alpha: 0.7,
                label: Some("PlusBox".into()),
                hatch: HatchPattern::Plus,
                zorder: 2,
            });
            ax2.add_series(SeriesSpec::FillBetween {
                x: vec![0.0, 1.0, 2.0],
                y1: vec![1.5, 2.0, 1.8],
                y2: vec![0.5, 0.8, 0.6],
                color: Color::rgb(0.5, 0.5, 0.8),
                alpha: 0.3,
                edgecolor: Some(Color::rgb(0.1, 0.2, 0.6)),
                edgewidth: 0.6,
                label: Some("HorizFill".into()),
                hatch: HatchPattern::Horizontal,
                zorder: 1,
            });
        }

        // 3: Patches Rect (Vertical), Circle (Dots), Polygon (Slash), HSpan (Cross), VSpan (Plus)
        {
            let ax3 = fig.axes_mut(3).unwrap();
            ax3.add_patch(PatchSpec::HSpan {
                ymin: 1.0,
                ymax: 2.0,
                xmin_frac: 0.0,
                xmax_frac: 1.0,
                color: Color::rgb(0.9, 0.7, 0.3),
                alpha: 0.25,
                edgecolor: None,
                label: None,
                hatch: HatchPattern::Cross,
                linewidth: None,
                zorder: None,
            });
            ax3.add_patch(PatchSpec::VSpan {
                xmin: 1.0,
                xmax: 2.0,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: Color::rgb(0.3, 0.7, 0.9),
                alpha: 0.25,
                edgecolor: None,
                label: None,
                hatch: HatchPattern::Plus,
                linewidth: None,
                zorder: None,
            });
            ax3.add_patch(PatchSpec::Rect {
                x: 0.5,
                y: 0.5,
                width: 1.5,
                height: 1.0,
                facecolor: Color::rgb(0.4, 0.8, 0.5),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.7,
                alpha: 0.8,
                hatch: HatchPattern::Vertical,
                zorder: None,
            });
            ax3.add_patch(PatchSpec::Circle {
                cx: 3.0,
                cy: 2.5,
                radius: 0.6,
                facecolor: Color::rgb(0.8, 0.3, 0.5),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.7,
                alpha: 0.8,
                hatch: HatchPattern::Dots,
                zorder: None,
            });
            ax3.add_patch(PatchSpec::Polygon {
                points: vec![[2.5, 0.5], [3.5, 0.5], [3.0, 1.5]],
                facecolor: Color::rgb(0.6, 0.4, 0.8),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.7,
                alpha: 0.8,
                hatch: HatchPattern::Slash,
                zorder: None,
                exclude_from_bounds: false,
            });
        }

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        for slug in [
            "hatch-slash-",
            "hatch-backslash-",
            "hatch-cross-",
            "hatch-plus-",
            "hatch-horiz-",
            "hatch-vert-",
            "hatch-dots-",
        ] {
            assert!(
                svg.contains(&format!("<pattern id=\"{slug}")),
                "missing {slug} pattern"
            );
            assert!(
                svg.contains(&format!("fill=\"url(#{slug}")),
                "missing {slug} usage"
            );
        }
    }

    #[test]
    fn barbs_tricolor_and_tricontour_series() {
        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: Barbs covering calm (0kt), half (5kt), full (10kt), pennant (50kt), combo (65kt)
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            u: vec![0.0, 5.0, 0.0, 50.0, 65.0],
            v: vec![0.0, 0.0, 10.0, 0.0, 0.0],
            color: Color::rgb(0.1, 0.2, 0.4),
            length_pt: 14.0,
            linewidth: 0.9,
            alpha: 0.95,
            label: Some("Wind".into()),
            zorder: 1,
        });

        // 1: TriColor with Delaunay auto-triangulation + edgecolor
        fig.axes_mut(1).unwrap().add_series(SeriesSpec::TriColor {
            x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
            y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
            z: vec![0.0, 1.0, 1.5, 2.0, 3.0],
            triangles: None,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(3.0),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.4,
            alpha: 0.9,
            label: Some("TriDelaunay".into()),
            zorder: 1,
        });

        // 2: TriContour filled = true
        fig.axes_mut(2).unwrap().add_series(SeriesSpec::TriContour {
            x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
            y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
            z: vec![0.0, 1.0, 1.0, 2.0, 1.5],
            triangles: Some(vec![[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]]),
            levels: vec![0.0, 0.5, 1.0, 1.5, 2.0],
            filled: true,
            colormap: "Fire".into(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            linewidth: 1.0,
            alpha: 0.9,
            label: Some("TriFilled".into()),
            zorder: 1,
        });

        // 3: TriContour filled = false (lines)
        fig.axes_mut(3).unwrap().add_series(SeriesSpec::TriContour {
            x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
            y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
            z: vec![0.0, 1.0, 1.0, 2.0, 1.5],
            triangles: None,
            levels: vec![0.5, 1.0, 1.5],
            filled: false,
            colormap: "Plasma".into(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            linewidth: 1.2,
            alpha: 1.0,
            label: Some("TriLines".into()),
            zorder: 1,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Calm circle + pennant polygons + crispEdges bands + contour polylines
        assert!(svg.contains("<circle "));
        assert!(svg.contains("<polygon points="));
        assert!(svg.contains("shape-rendering=\"crispEdges\""));
        assert!(svg.contains("stroke-width=\"1.20\""));
    }

    #[test]
    fn insets_with_zoom_indicators_and_secondary_axes_all_sides() {
        use plotato_core::{AxesSpec, GridCell, InsetSpec, SecondaryAxisSpec};

        let theme = Theme::ultraplot();
        let cell = GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        };
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Inset & Secondary Axes")
            .set_xlabel("Primary X")
            .set_ylabel("Primary Y");
        ax.add_line(
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![0.0, 2.0, 1.0, 3.0, 2.5],
            None,
            &theme,
        );

        // Secondary axes on all 4 sides
        for (side, lbl) in [
            (Side::Top, "Sec Top"),
            (Side::Right, "Sec Right"),
            (Side::Bottom, "Sec Bottom"),
            (Side::Left, "Sec Left"),
        ] {
            ax.config.secondary_axes.push(SecondaryAxisSpec {
                side,
                tick_values: vec![1.0, 2.0, 3.0],
                tick_labels: vec!["A".into(), "B".into(), "C".into()],
                label: Some(lbl.into()),
            });
        }

        // Nested inset inside inset
        let mut inner_inset_ax = AxesSpec::new(102, cell);
        inner_inset_ax.add_line(vec![1.2, 1.8], vec![1.1, 1.9], None, &theme);

        let mut inset_ax = AxesSpec::new(101, cell);
        inset_ax.set_title("Zoom");
        inset_ax.add_line(vec![1.0, 2.0], vec![1.0, 2.0], None, &theme);
        inset_ax.insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            indicate_zoom: true,
            indicator_color: Color::rgb(0.8, 0.2, 0.2),
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: true,
            axes: Box::new(inner_inset_ax),
        });

        ax.insets.push(InsetSpec {
            bounds_frac: [0.52, 0.50, 0.42, 0.42],
            indicate_zoom: true,
            indicator_color: Color::rgb(0.2, 0.4, 0.8),
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("clipPath id=\"clip-ax-0-i0\""));
        assert!(svg.contains("clipPath id=\"clip-ax-0-i0-i0\""));
        assert!(svg.contains("stroke-dasharray=\"2.50,2.00\""));
        assert!(svg.contains(">Zoom</text>"));
        for lbl in ["Sec Top", "Sec Right", "Sec Bottom", "Sec Left"] {
            assert!(svg.contains(&format!(">{lbl}</text>")), "missing {lbl}");
        }
        assert!(svg.contains(">A</text>"));
        assert!(svg.contains(">C</text>"));
    }

    #[test]
    fn geo_and_globe_3d_borders_rivers_and_20deg_graticules() {
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        fig.axes_mut(0).unwrap().projection = geo_proj_default(
            GeoProjection::Orthographic {
                center_lon: 10.0,
                center_lat: 30.0,
            },
            true,
            true,
            None,
            None,
            true,
            true,
        );

        fig.axes_mut(1).unwrap().projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 28.0,
                azim_deg: -55.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_rgba8(40, 88, 145, 255),
            land_color: Color::from_rgba8(118, 158, 102, 255),
            show_borders: true,
            show_rivers: true,
        };

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("stroke=\"#64748b\" stroke-width=\"0.40\""));
        assert!(svg.contains("stroke=\"#4a90d9\" stroke-width=\"0.50\""));
    }

    #[test]
    fn extra_titles_and_colorbar_extend_caps() {
        use plotato_core::{ColorbarExtend, GuideSpec};

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig.add_line(1, vec![0.0, 1.0], vec![1.0, 0.0], None)
            .unwrap();

        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_title("Center Title");
            ax.config.ltitle = Some("L-Out".into());
            ax.config.rtitle = Some("R-Out".into());
            ax.config.ultitle = Some("UL-In".into());
            ax.config.uctitle = Some("UC-In".into());
            ax.config.urtitle = Some("UR-In".into());
            ax.config.lltitle = Some("LL-In".into());
            ax.config.lctitle = Some("LC-In".into());
            ax.config.lrtitle = Some("LR-In".into());
        }

        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Right,
            colormap: "Fire".into(),
            vmin: 0.0,
            vmax: 1.0,
            label: Some("Extend Both".into()),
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
            target: GuideTarget::Axes(1),
            side: Side::Bottom,
            colormap: "Viridis".into(),
            vmin: 0.0,
            vmax: 10.0,
            label: Some("Extend Min".into()),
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

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        for title in [
            "Center Title",
            "L-Out",
            "R-Out",
            "UL-In",
            "UC-In",
            "UR-In",
            "LL-In",
            "LC-In",
            "LR-In",
        ] {
            assert!(svg.contains(&format!(">{title}</text>")), "missing {title}");
        }
        // Colorbar 0 (Both -> 2 cap fills + 1 outer perimeter) + Colorbar 1 (Min -> 1 cap fill + 1 outer perimeter) = 5 polygons
        assert_eq!(svg.matches("<polygon ").count(), 5);
    }

    #[test]
    fn taylor_diagram_q1_and_q2_render_correctly() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.projection = AxesProjection::Taylor {
                quadrant: 1,
                std_max: Some(2.0),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            };
            ax0.set_title("Taylor Q1");
            ax0.add_scatter(
                vec![0.8, 1.1],
                vec![0.6, 0.7],
                Some("Models"),
                &Theme::ultraplot(),
            );
        }

        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.projection = AxesProjection::Taylor {
                quadrant: 2,
                std_max: Some(1.5),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            };
            ax1.set_title("Taylor Q2");
            ax1.add_scatter(
                vec![-0.4, 0.9],
                vec![0.8, 0.4],
                Some("Models Q2"),
                &Theme::ultraplot(),
            );
        }

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("clipPath id=\"clip-ax-0-taylor\""));
        assert!(svg.contains("clipPath id=\"clip-ax-1-taylor\""));
        assert!(svg.contains(">0.99</text>"));
        assert!(svg.contains(">-0.99</text>"));
        assert!(svg.contains(">0.0</text>"));
        // Dashed RMSD circles around ref_std
        assert!(svg.contains("<circle cx="));
    }

    #[test]
    fn wcs_overlays_beam_scalebar_and_new_geo_projections() {
        use plotato_geo::{
            GeoProjection, WcsBeamSpec, WcsOverlaySpec, WcsProjection, WcsScalebarSpec, WcsSpec,
        };

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        let mut wcs = WcsSpec {
            projection: WcsProjection::Tan,
            crpix: [32.5, 32.5],
            crval: [180.0, 30.0],
            cd: [[-0.01, 0.0], [0.0, 0.01]],
            grid_linestyle: ":".into(),
            grid_linewidth: 0.9,
            ..WcsSpec::default()
        };
        wcs.overlays.push(WcsOverlaySpec {
            frame: "GALACTIC".into(),
            show_grid: true,
            grid_color_hex: None, // defaults to #00D4FF
            grid_alpha: 0.7,
            grid_linestyle: "--".into(),
            grid_linewidth: 0.8,
            spacing_lon_deg: None,
            spacing_lat_deg: None,
            formatter_lon: Default::default(),
            formatter_lat: Default::default(),
            show_top_ticks: true,
            show_right_ticks: true,
            label_lon: Some("l".into()),
            label_lat: Some("b".into()),
        });
        wcs.beam = Some(WcsBeamSpec {
            major_deg: 0.08,
            minor_deg: 0.04,
            pa_deg: 35.0,
            corner: "bottom left".into(),
            facecolor_hex: None,
            edgecolor_hex: None,
            frame: true,
            pad_frac: 0.06,
        });
        wcs.scalebar = Some(WcsScalebarSpec {
            length_deg: 0.25,
            label: None,
            corner: "bottom right".into(),
            color_hex: None,
            linewidth: 1.8,
            frame: true,
            pad_frac: 0.06,
        });

        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.projection = AxesProjection::Wcs(wcs);
            let data: Vec<f64> = (0..(64 * 64)).map(|i| (i % 64) as f64).collect();
            ax0.series.push(SeriesSpec::Image {
                data,
                nrows: 64,
                ncols: 64,
                extent: Some([-0.5, 63.5, -0.5, 63.5]),
                colormap: "Fire".into(),
                vmin: None,
                vmax: None,
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }

        fig.axes_mut(1).unwrap().projection = geo_proj_default(
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            true,
            true,
            None,
            None,
            false,
            false,
        );

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Default overlay color #00D4FF -> #00d4ff
        assert!(svg.contains("#00d4ff"));
        // Beam ellipse
        assert!(svg.contains("<ellipse "));
        // Scalebar auto-formatted 0.25 deg -> 15' (XML-escaped as 15&apos;)
        assert!(svg.contains(">15&apos;</text>"));
        // Also ensure remaining 5 new GeoProjections render without error
        for proj in [
            GeoProjection::Hammer,
            GeoProjection::Aitoff,
            GeoProjection::Sinusoidal,
            GeoProjection::EckertIV,
            GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        ] {
            let mut gfig = FigureSpec::subplots(1, 1);
            gfig.axes_mut(0).unwrap().projection =
                geo_proj_default(proj, true, true, None, None, false, false);
            let gsvg = render_svg(&gfig).unwrap();
            assert_valid_svg_xml(&gsvg);
        }
    }

    #[test]
    fn wave_b_new_scales_and_eight_geo_projections_svg() {
        use plotato_core::ScaleKind;
        use plotato_geo::GeoProjection;

        // 1. All 5 new ScaleKind variants
        let mut fig = FigureSpec::subplots(2, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // Logit x & y
        fig.add_line(
            0,
            vec![0.01, 0.25, 0.5, 0.75, 0.99],
            vec![0.05, 0.3, 0.5, 0.7, 0.95],
            Some("Logit"),
        )
        .unwrap();
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.xscale = ScaleKind::Logit;
        ax0.config.yscale = ScaleKind::Logit;

        // Power { gamma: 0.5, inverse: false }
        fig.add_line(
            1,
            vec![-16.0, -4.0, 0.0, 4.0, 16.0],
            vec![0.0, 4.0, 9.0, 16.0, 25.0],
            Some("Power"),
        )
        .unwrap();
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.config.xscale = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };
        ax1.config.yscale = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };

        // Inverse
        fig.add_line(
            2,
            vec![1.0, 2.0, 5.0, 10.0],
            vec![0.5, 1.0, 2.0, 5.0],
            Some("Inverse"),
        )
        .unwrap();
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.config.xscale = ScaleKind::Inverse;
        ax2.config.yscale = ScaleKind::Inverse;

        // SineLat
        fig.add_line(
            3,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![-60.0, -30.0, 30.0, 60.0],
            Some("SineLat"),
        )
        .unwrap();
        fig.axes_mut(3).unwrap().config.yscale = ScaleKind::SineLat;

        // MercatorLat
        fig.add_line(
            4,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![-75.0, -30.0, 30.0, 75.0],
            Some("MercatorLat"),
        )
        .unwrap();
        fig.axes_mut(4).unwrap().config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };

        let svg = render_svg(&fig).expect("SVG with all 5 new ScaleKinds should render");
        assert_valid_svg_xml(&svg);
        assert!(
            svg.contains("°"),
            "latitude scale ticks should include degree symbol"
        );

        // 2. All 8 new GeoProjection variants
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
            gfig.axes_mut(0).unwrap().projection =
                geo_proj_default(proj, true, true, None, None, false, false);
            if let AxesProjection::Geo { show_labels, .. } =
                &mut gfig.axes_mut(0).unwrap().projection
            {
                *show_labels = true;
            }
            let gsvg = render_svg(&gfig).expect("new GeoProjection SVG should render");
            assert_valid_svg_xml(&gsvg);
        }

        // 3. Logicle biexponential scale SVG rendering
        let mut lfig = FigureSpec::subplots(1, 1);
        lfig.add_line(
            0,
            vec![-300.0, 0.0, 100.0, 1_000.0, 10_000.0, 200_000.0],
            vec![-150.0, 0.0, 200.0, 5_000.0, 50_000.0, 180_000.0],
            Some("Logicle"),
        )
        .unwrap();
        lfig.axes_mut(0).unwrap().config.xscale = ScaleKind::logicle_default();
        lfig.axes_mut(0).unwrap().config.yscale = ScaleKind::logicle_default();
        let lsvg = render_svg(&lfig).expect("Logicle SVG should render");
        assert_valid_svg_xml(&lsvg);
        assert!(lsvg.contains(">0<"), "Logicle SVG should render zero tick");
    }

    #[test]
    fn wave_2_discrete_reversed_colorbar_custom_cmap_theme_override_and_axes_formatting() {
        use plotato_core::{ColorNorm, ColorbarExtend, GuideSpec, ThemeOverride};
        use plotato_style::TickDirection;

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;
        fig.custom_colormaps
            .insert("duo".to_string(), vec![[255, 0, 0, 255], [0, 0, 255, 255]]);
        fig.theme_override = Some(ThemeOverride {
            figure_facecolor: Some(Color::from_hex("#1a2b3c").unwrap()),
            axes_grid: Some(true),
            ..Default::default()
        });

        // Axes 0: Discrete reversed colorbar with draw_edges & tick_loc=Left, plus per-axis formatting
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.add_series(SeriesSpec::QuadMesh {
                x_edges: vec![0.0, 1.0, 2.0],
                y_edges: vec![0.0, 1.0, 2.0],
                z: vec![1.0, 3.0, 6.0, 9.0],
                nrows: 2,
                ncols: 2,
                colormap: "duo_r".to_string(),
                vmin: Some(0.0),
                vmax: Some(10.0),
                alpha: 1.0,
                edgecolor: None,
                linewidth: None,
                label: None,
                zorder: 1,
            });
            ax0.config.grid_minor_x = Some(true);
            ax0.config.grid_minor_y = Some(true);
            ax0.config.minor_ticks_x = Some(true);
            ax0.config.minor_ticks_y = Some(true);
            ax0.config.tick_rotation_y = 45.0;
            ax0.config.tick_label_size_x = Some(11.5);
            ax0.config.tick_label_size_y = Some(6.5);
            ax0.config.tick_dir_x = Some(TickDirection::In);
            ax0.config.tick_dir_y = Some(TickDirection::InOut);
            ax0.config.x_tick_loc = Some(Side::Top);
            ax0.config.y_tick_loc = Some(Side::Right);
            ax0.config.x_bounds = Some((0.2, 1.8));
            ax0.config.y_bounds = Some((0.2, 1.8));
            ax0.config.x_spine_loc = Some("zero".to_string());
            ax0.config.y_spine_loc = Some("center".to_string());

            ax0.add_annotation(AnnotationSpec {
                text: "Halo".to_string(),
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
                border_color: Some(Color::WHITE),
                border_width: 2.0,
                bbox_facecolor: Some(Color::from_hex("#eeeeee").unwrap()),
                bbox_edgecolor: Some(Color::BLACK),
                bbox_pad: 3.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
            });
        }

        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Right,
            colormap: "duo".to_string(),
            vmin: 0.0,
            vmax: 10.0,
            label: Some("Discrete".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Both,
            inset: None,
            norm: Some(ColorNorm::Discrete {
                boundaries: vec![0.0, 2.0, 5.0, 10.0],
                inner: Box::new(ColorNorm::Linear),
            }),
            length_frac: None,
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

        // Axes 1: New ScaleKinds + Legend with custom style & hatch/edgecolor/markersize
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.config.xscale = ScaleKind::Exp {
                a: 2.0,
                b: 1.0,
                c: 1.0,
                inverse: false,
            };
            ax1.config.yscale = ScaleKind::Asinh { linear_width: 1.0 };
            ax1.add_series(SeriesSpec::Scatter {
                x: vec![0.0, 1.0, 2.0],
                y: vec![-2.0, 0.0, 2.0],
                sizes: vec![36.0],
                color: Color::rgb(0.1, 0.5, 0.8),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Diamond,
                edgecolor: Some(Color::WHITE),
                edgewidth: 0.8,
                alpha: 1.0,
                label: Some("Pts".to_string()),
                zorder: 1,
                source_len: None,
                source_indices: None,
            });
        }
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(1),
            loc: LegendLocation::UpperRight,
            entries: vec![
                LegendEntry {
                    label: "Pts".to_string(),
                    color: Color::rgb(0.1, 0.5, 0.8),
                    kind: LegendSwatchKind::Marker {
                        marker: MarkerShape::Diamond,
                    },
                    markersize: Some(6.0),
                    edgecolor: Some(Color::WHITE),
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
                LegendEntry {
                    label: "Hatched".to_string(),
                    color: Color::rgb(0.8, 0.3, 0.2),
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: Some(Color::BLACK),
                    hatch: Some(HatchPattern::Slash),
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
            ],
            title: None,
            ncols: None,
            frameon: Some(true),
            fontsize: None,
            order: None,
            center: false,
            alphabetize: false,
            reverse: false,
            facecolor: Some(Color::from_hex("#fafafa").unwrap()),
            edgecolor: Some(Color::from_hex("#333333").unwrap()),
            frame_alpha: Some(0.65),
            align: plotato_core::GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Effective theme override applied
        assert!(svg.contains("fill=\"#1a2b3c\""));
        // Custom colormap colors present
        assert!(svg.contains("#ff0000"));
        assert!(svg.contains("#0000ff"));
        // Discrete stepped bands + draw_edges
        assert!(svg.contains("shape-rendering=\"crispEdges\""));
        // Per-axis tick label sizes & y tick rotation
        assert!(svg.contains("font-size=\"11.50\""));
        assert!(svg.contains("font-size=\"6.50\""));
        assert!(svg.contains("transform=\"rotate(45.00,"));
        // Annotation bbox + rotation + halo border
        assert!(svg.contains("paint-order=\"stroke\""));
        assert!(svg.contains("transform=\"rotate(30.00,"));
        assert!(svg.contains("fill=\"#eeeeee\""));
        // Legend hatch + facecolor + framealpha
        assert!(svg.contains("url(#hatch-slash-"));
        assert!(svg.contains("fill=\"#fafafa\" fill-opacity=\"0.650\""));
    }

    #[test]
    fn wave_2_geo_2d_gridded_overlays_and_new_norms() {
        use plotato_core::{ColorNorm, ScaleKind};
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: Geo QuadMesh including antimeridian-crossing edge
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = geo_proj_default(
            GeoProjection::Robinson,
            true,
            true,
            None,
            None,
            false,
            false,
        );
        ax0.config.color_norm = ColorNorm::Diverging {
            vcenter: 0.0,
            fair: true,
        };
        ax0.add_series(SeriesSpec::QuadMesh {
            x_edges: vec![-180.0, -90.0, 0.0, 90.0, 175.0, 185.0],
            y_edges: vec![-60.0, 0.0, 60.0],
            z: vec![-2.0, -1.0, 0.5, 1.5, 2.0, -1.5, -0.5, 1.0, 2.5, 3.0],
            nrows: 2,
            ncols: 5,
            colormap: "BuRd".to_string(),
            vmin: Some(-3.0),
            vmax: Some(3.0),
            alpha: 0.85,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 2,
        });

        // 1: Geo Image
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = geo_proj_default(
            GeoProjection::PlateCarree,
            true,
            false,
            None,
            None,
            false,
            false,
        );
        ax1.config.color_norm = ColorNorm::Segmented(vec![0.0, 2.0, 10.0]);
        ax1.add_series(SeriesSpec::Image {
            data: vec![0.5, 1.5, 5.0, 9.0],
            nrows: 2,
            ncols: 2,
            extent: Some([-120.0, 120.0, -45.0, 45.0]),
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(10.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 0.8,
            label: None,
            zorder: 2,
        });

        // 2: Geo Contour + Contourf
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.projection = geo_proj_default(
            GeoProjection::Mollweide,
            true,
            true,
            None,
            None,
            false,
            false,
        );
        ax2.config.color_norm = ColorNorm::Power { gamma: 1.5 };
        let lons: Vec<f64> = vec![-120.0, -40.0, 40.0, 120.0];
        let lats: Vec<f64> = vec![-60.0, -20.0, 20.0, 60.0];
        let mut zvals = Vec::new();
        for &la in &lats {
            for &lo in &lons {
                zvals.push((lo / 60.0).cos() + (la / 45.0).sin());
            }
        }
        ax2.add_series(SeriesSpec::Contour {
            x: lons.clone(),
            y: lats.clone(),
            z: zvals.clone(),
            nrows: 4,
            ncols: 4,
            levels: vec![-1.5, -0.5, 0.5, 1.5],
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Plasma".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linestyles: None,
            alpha: 0.75,
            label: None,
            zorder: 2,
        });
        ax2.add_series(SeriesSpec::Contour {
            x: lons,
            y: lats,
            z: zvals,
            nrows: 4,
            ncols: 4,
            levels: vec![-1.0, 0.0, 1.0],
            filled: false,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Inferno".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.2,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });

        // 3: Cutoff scale + SymLog norm + Symlog linscale
        let ax3 = fig.axes_mut(3).unwrap();
        ax3.config.xscale = ScaleKind::Cutoff {
            thresholds: vec![1.0, 10.0],
            scales: vec![1.0, 0.1, 1.0],
        };
        ax3.config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 2.0,
            base: 10.0,
        };
        ax3.config.color_norm = ColorNorm::SymLog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        ax3.add_series(SeriesSpec::Scatter {
            x: vec![0.5, 5.0, 15.0],
            y: vec![-10.0, 0.5, 10.0],
            sizes: vec![25.0],
            color: Color::BLACK,
            c_values: Some(vec![-5.0, 0.0, 5.0]),
            colormap: Some("BuRd".to_string()),
            vmin: Some(-10.0),
            vmax: Some(10.0),
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_len: None,
            source_indices: None,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("<polygon points="));
        assert!(svg.contains("shape-rendering=\"crispEdges\""));
    }

    #[test]
    fn tier2_geo_regional_labels_lakes_polar_compass_sector_and_taylor_custom() {
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: Regional Geo (Great Lakes / North America) + labels + lakes + custom colors
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.projection = AxesProjection::Geo {
                projection: GeoProjection::LambertConformal {
                    center_lon: -85.0,
                    center_lat: 44.0,
                    std_parallels: (35.0, 50.0),
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_hex("#d8eaf8").unwrap()),
                land_color: Some(Color::from_hex("#f0ece1").unwrap()),
                show_borders: true,
                show_rivers: true,
                center_lon: -85.0,
                lonlim: Some((-100.0, -70.0)),
                latlim: Some((35.0, 55.0)),
                boundinglat: None,
                lon_step: Some(10.0),
                lat_step: Some(5.0),
                show_labels: true,
                show_lon_labels: Some(true),
                show_lat_labels: Some(true),
                dms: false,
                show_lakes: true,
                round_boundary: false,
                show_minor_graticules: Some(true),
                coast_color: Some(Color::from_hex("#112233").unwrap()),
                border_color: Some(Color::from_hex("#445566").unwrap()),
                river_color: Some(Color::from_hex("#2266aa").unwrap()),
                lake_color: Some(Color::from_hex("#77bbee").unwrap()),
                show_innerborders: false,
                innerborders_color: None,
            };
            ax0.set_title("Great Lakes Regional");
        }

        // 1: Polar compass + sector (theta0_deg=90, theta_dir=-1, thetalim=(0, 180), r0, labels)
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.projection = AxesProjection::Polar;
            ax1.config.polar = PolarConfig {
                theta0_deg: 90.0,
                theta_dir: -1.0,
                thetalim: Some((0.0, 180.0)),
                r0: Some(1.0),
                r_label_pos_deg: 45.0,
                show_r_border: true,
                r_scale_log: false,
                theta_step_deg: Some(30.0),
                theta_label: Some("Compass Bearing".into()),
                r_label: Some("Range (km)".into()),
            };
            ax1.add_line(
                vec![0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI],
                vec![2.0, 4.0, 3.0],
                Some("Track"),
                &Theme::ultraplot(),
            );
            ax1.set_title("Polar Compass Sector");
        }

        // 2: Taylor Q1 with corr_ticks, theta_unit="deg", and corr_label
        {
            let ax2 = fig.axes_mut(2).unwrap();
            ax2.projection = AxesProjection::Taylor {
                quadrant: 1,
                std_max: Some(1.5),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: vec![0.0, 0.5, 0.8660254, 1.0],
                theta_unit: Some("deg".into()),
                corr_label: Some("Phase Angle".into()),
            };
            ax2.add_scatter(vec![0.8], vec![0.5], Some("M1"), &Theme::ultraplot());
            ax2.set_title("Taylor Deg");
        }

        // 3: Taylor Q4 with theta_unit="rad" and corr_label
        {
            let ax3 = fig.axes_mut(3).unwrap();
            ax3.projection = AxesProjection::Taylor {
                quadrant: 4,
                std_max: Some(1.5),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: vec![-1.0, 0.0, 1.0],
                theta_unit: Some("rad".into()),
                corr_label: Some("Full Correlation".into()),
            };
            ax3.add_scatter(
                vec![0.5, -0.5],
                vec![0.5, -0.5],
                Some("M4"),
                &Theme::ultraplot(),
            );
            ax3.set_title("Taylor Q4");
        }

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Geo regional labels, lakes, and custom feature colors
        assert!(svg.contains("#77bbee"), "lake_color should be emitted");
        assert!(svg.contains("#112233"), "coast_color should be emitted");
        assert!(svg.contains("#445566"), "border_color should be emitted");
        assert!(svg.contains("#2266aa"), "river_color should be emitted");
        assert!(
            svg.contains("90°W") || svg.contains("80°W"),
            "Geo meridian label expected"
        );
        assert!(
            svg.contains("40°N") || svg.contains("45°N"),
            "Geo parallel label expected"
        );
        // Polar compass/sector labels
        assert!(svg.contains(">Compass Bearing</text>"));
        assert!(svg.contains(">Range (km)</text>"));
        assert!(svg.contains(">30°</text>"));
        assert!(svg.contains(">180°</text>"));
        // Taylor corr_label & theta_unit ("deg" & "rad")
        assert!(svg.contains(">Phase Angle</text>"));
        assert!(svg.contains(">Full Correlation</text>"));
        assert!(svg.contains(">60°</text>"));
        assert!(svg.contains(">1.57</text>"));
        assert!(svg.contains(">3.14</text>"));
    }

    #[test]
    fn visual_parity_five_fixes_svg() {
        use plotato_core::{
            AbcConfig, AbcLocation, AxesProjection, AxesSpec, GridCell, InsetSpec, PolarConfig,
            SeriesSpec,
        };
        use plotato_geo::GeoProjection;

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

        // 0: Cartesian 4-spine color= + inner abc white halo + styled inset (solid, facecolor, custom lw)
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

        // 2: Polar annular hole (r0 < r_min) + x_color/y_color + small-radius label thinning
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

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);

        // 1. Inset zoom box fill, custom linewidth 1.60, and solid connectors (no dasharray on #cc4411)
        assert!(svg.contains(&format!("fill=\"{}\"", ind_fc.to_svg_rgb())));
        assert!(svg.contains("stroke=\"#cc4411\" stroke-width=\"1.60\""));
        assert!(!svg.contains("stroke=\"#cc4411\" stroke-width=\"1.60\" stroke-dasharray"));

        // 2. Cartesian 4-spine accent color + inner abc white halo
        let spine_accent_count = svg
            .matches(&format!(
                "stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"square\"",
                accent.to_svg_rgb(),
                theme.axes_linewidth
            ))
            .count();
        assert_eq!(
            spine_accent_count, 4,
            "all 4 Cartesian spines should use accent color"
        );
        assert!(svg.contains("paint-order=\"stroke\" stroke=\"#ffffff\" stroke-width=\"2.5\""));

        // 3. Geo border & tick labels honoring x_color/y_color
        assert!(svg.contains(&format!("stroke=\"{}\"", geo_col.to_svg_rgb())));
        assert!(svg.contains(&format!("fill=\"{}\"", geo_col.to_svg_rgb())));

        // 4. Polar annular hole (evenodd clip/bg) + accent color
        assert!(svg.contains("fill-rule=\"evenodd\""));
        assert!(svg.contains(&format!("stroke=\"{}\"", polar_col.to_svg_rgb())));
        assert!(svg.contains(&format!("fill=\"{}\"", polar_col.to_svg_rgb())));

        // 5. contourf out-of-range clamped fills (cmap.sample(0.0) and cmap.sample(1.0))
        let cmap = fig.resolve_colormap("Viridis").unwrap();
        assert!(
            svg.contains(&format!("fill=\"{}\"", cmap.sample(0.0).to_svg_rgb())),
            "missing under-range contourf clamped fill"
        );
        assert!(
            svg.contains(&format!("fill=\"{}\"", cmap.sample(1.0).to_svg_rgb())),
            "missing over-range contourf clamped fill"
        );
    }

    #[test]
    fn alignment_wave1_renderer_fixes_svg() {
        use plotato_core::{
            AnnotationSpec, ColorNorm, ColorbarExtend, GuideAlign, GuideSpec, GuideTarget, Side,
        };
        use plotato_geo::GeoProjection;

        // 1 & 2. Uneven discrete colorbar with extend='both', draw_edges=false vs true, reversed levels, and right-side label clipping guard
        let mut cb_fig = FigureSpec::subplots(1, 2);
        let uneven = vec![0.0, 1.0, 2.0, 5.0, 10.0, 50.0];
        cb_fig.axes[0].config.color_norm = ColorNorm::Boundary(uneven.clone());
        cb_fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Right,
            colormap: "Viridis".into(),
            vmin: 0.0,
            vmax: 50.0,
            label: Some("Uneven".into()),
            ticks: Some(uneven.clone()),
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Both,
            inset: None,
            norm: Some(ColorNorm::Boundary(uneven.clone())),
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: GuideAlign::Center,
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
        // Reversed descending levels + bottom colorbar with right-side label
        cb_fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Figure,
            side: Side::Bottom,
            colormap: "Plasma".into(),
            vmin: 50.0,
            vmax: 0.0,
            label: Some("My Label".into()),
            ticks: Some(vec![50.0, 10.0, 5.0, 2.0, 1.0, 0.0]),
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Both,
            inset: None,
            norm: Some(ColorNorm::Boundary(vec![50.0, 10.0, 5.0, 2.0, 1.0, 0.0])),
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: Some(Side::Right),
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });
        let cb_layout = solve_layout(&cb_fig).unwrap();
        let cb_svg = render_svg(&cb_fig).unwrap();
        assert_valid_svg_xml(&cb_svg);
        // Equal-width discrete stops for 5 bins: 20%, 40%, 60%, 80%
        assert!(cb_svg.contains("offset=\"20.00%\""));
        assert!(cb_svg.contains("offset=\"40.00%\""));
        assert!(cb_svg.contains("offset=\"60.00%\""));
        assert!(cb_svg.contains("offset=\"80.00%\""));
        // Pointed extend triangles rendered as <polygon ...>
        assert!(cb_svg.matches("<polygon ").count() >= 4);
        // Right-side colorbar label ("My Label") must stay inside canvas width
        let ml_idx = cb_svg.find("My Label").expect("My Label must be rendered");
        let tag_start = cb_svg[..ml_idx].rfind("<text ").unwrap();
        let tag_slice = &cb_svg[tag_start..ml_idx];
        let x_attr = tag_slice
            .split("x=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap();
        let x_val: f64 = x_attr.parse().unwrap();
        assert!(
            x_val < cb_layout.figure_width_pt - 2.0,
            "My Label x={x_val} must fit inside figure width {}",
            cb_layout.figure_width_pt
        );

        // Compare draw_edges=false vs draw_edges=true divider line count
        let mut de_false = FigureSpec::subplots(1, 1);
        let mut de_true = FigureSpec::subplots(1, 1);
        for (f, de) in [(&mut de_false, false), (&mut de_true, true)] {
            f.guides.push(GuideSpec::Colorbar {
                target: GuideTarget::Axes(0),
                side: Side::Right,
                colormap: "Viridis".into(),
                vmin: 0.0,
                vmax: 10.0,
                label: None,
                ticks: None,
                width_pt: None,
                pad_pt: None,
                extend: ColorbarExtend::Neither,
                inset: None,
                norm: Some(ColorNorm::Boundary(vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0])),
                length_frac: None,
                draw_edges: de,
                reverse: false,
                tick_loc: None,
                locator: None,
                formatter: None,
                align: GuideAlign::Center,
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
        }
        let svg_no_edges = render_svg(&de_false).unwrap();
        let svg_with_edges = render_svg(&de_true).unwrap();
        assert_eq!(
            svg_with_edges.matches("<line ").count(),
            svg_no_edges.matches("<line ").count() + 4,
            "draw_edges=true should add exactly 4 internal dividers for 5 bins, draw_edges=false adds 0"
        );

        // 3. Inner title z-order (drawn AFTER annotations, with white halo/bbox)
        let mut title_fig = FigureSpec::subplots(1, 1);
        title_fig.axes[0].config.uctitle = Some("INNER_TOP".into());
        title_fig.axes[0].config.title_bbox = true;
        title_fig.axes[0].annotations.push(AnnotationSpec {
            text: "UNDER_TEXT".into(),
            x: 0.5,
            y: 0.9,
            in_axes_fraction: true,
            color: Some(Color::from_hex("#0000ff").unwrap()),
            font_size: Some(12.0),
            align: plotato_style::TextAlign::Center,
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
        let title_svg = render_svg(&title_fig).unwrap();
        let ann_pos = title_svg.find("UNDER_TEXT").expect("annotation rendered");
        let title_pos = title_svg.find("INNER_TOP").expect("inner title rendered");
        assert!(
            title_pos > ann_pos,
            "inner title must appear after annotations in SVG DOM for top z-order"
        );

        // 4. GeoAxes default black land, white ocean, and land ABOVE Image series
        let mut geo_fig = FigureSpec::subplots(1, 1);
        geo_fig.axes[0].projection = geo_proj_default(
            GeoProjection::PlateCarree,
            true,
            true,
            None,
            None,
            false,
            false,
        );
        geo_fig.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.2, 0.8, 0.5, 0.9],
            nrows: 2,
            ncols: 2,
            extent: Some([-120.0, 120.0, -45.0, 45.0]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        let geo_svg = render_svg(&geo_fig).unwrap();
        assert_valid_svg_xml(&geo_svg);
        // Default ocean = white (#ffffff), default land = black (#000000), and black land path appears AFTER gridded image cells
        let viridis_mid = geo_fig
            .resolve_colormap("Viridis")
            .unwrap()
            .sample(0.5)
            .to_svg_rgb();
        let img_pos = geo_svg
            .find(&format!("fill=\"{viridis_mid}\""))
            .expect("geo image cell should be rendered");
        let land_pos = geo_svg
            .rfind("fill=\"#000000\" stroke=\"none\"")
            .expect("default geo land fill should be solid black (#000000)");
        assert!(
            land_pos > img_pos,
            "geo land polygons must be drawn AFTER/ABOVE gridded Image series"
        );

        // 5. Extreme tickwidth clamped cleanly & zero tickwidth disables ticks
        let mut tw_fig = FigureSpec::subplots(1, 2);
        tw_fig.axes[0].config.xtick_width_pt = Some(0.0);
        tw_fig.axes[0].config.ytick_width_pt = Some(0.0);
        tw_fig.axes[1].config.xtick_width_pt = Some(45.0);
        tw_fig.axes[1].config.ytick_width_pt = Some(45.0);
        let tw_svg = render_svg(&tw_fig).unwrap();
        assert_valid_svg_xml(&tw_svg);
        assert!(
            !tw_svg.contains("stroke-width=\"45.00\""),
            "pathological 45pt tickwidth must be clamped so ticks never form giant black bars"
        );
    }

    #[test]
    fn svg_multiline_text_emits_stacked_tspans_and_preserves_single_line() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Single Line Title");
        ax.add_annotation(plotato_core::AnnotationSpec {
            text: "Line 1\nLine 2 & <3>".to_string(),
            x: 0.5,
            y: 0.5,
            color: Some(Color::BLACK),
            font_size: Some(10.0),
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

        let svg = render_svg(&fig).expect("multiline SVG should render");
        assert_valid_svg_xml(&svg);
        // Single-line title must remain plain text without <tspan>
        assert!(svg.contains(">Single Line Title</text>"));
        // Multi-line annotation must emit stacked <tspan x="..." dy="..."> lines
        assert!(
            svg.contains("dy=\"-0.60em\">Line 1</tspan><tspan x=\""),
            "expected centered first tspan line in SVG"
        );
        assert!(
            svg.contains("dy=\"1.2em\">Line 2 &amp; &lt;3&gt;</tspan></text>"),
            "expected stacked second tspan line with dy=1.2em in SVG"
        );
    }

    #[test]
    fn geo_barbs_renders_calm_barbs_and_pennants() {
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = geo_proj_default(
            GeoProjection::Robinson,
            true,
            true,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        fig.axes[0].add_series(SeriesSpec::Barbs {
            x: vec![-90.0, -30.0, 20.0, 80.0],
            y: vec![20.0, 45.0, -15.0, 35.0],
            u: vec![0.0, 5.0, 15.0, 55.0],
            v: vec![0.0, 0.0, 10.0, 20.0],
            color: Color::from_hex("#d9381e").unwrap(),
            length_pt: 14.0,
            linewidth: 1.0,
            alpha: 0.9,
            label: Some("Wind".into()),
            zorder: 3,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Calm circle for (0, 0) wind
        assert!(svg.contains("<circle ") && svg.contains("stroke=\"#d9381e\""));
        // Shaft + full/half barb lines
        assert!(svg.matches("<line ").count() >= 5);
        // 50-kt pennant polygon for (55, 20) wind
        assert!(svg.contains("<polygon ") && svg.contains("fill=\"#d9381e\""));
    }

    #[test]
    fn geo_streamplot_renders_uniform_and_colormapped_streamlines() {
        use plotato_geo::GeoProjection;

        let lons: Vec<f64> = (-120..=120).step_by(20).map(|v| v as f64).collect();
        let lats: Vec<f64> = (-60..=60).step_by(15).map(|v| v as f64).collect();
        let ncols = lons.len();
        let nrows = lats.len();
        let mut u = Vec::with_capacity(nrows * ncols);
        let mut v = Vec::with_capacity(nrows * ncols);
        for &lat in &lats {
            for &lon in &lons {
                u.push(10.0 + 3.0 * (lat.to_radians()).cos());
                v.push(4.0 * (lon.to_radians()).sin());
            }
        }

        // Uniform color on PlateCarree + colormap-colored on Orthographic
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].projection = geo_proj_default(
            GeoProjection::PlateCarree,
            true,
            false,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        fig.axes[0].add_series(SeriesSpec::StreamPlot {
            x: lons.clone(),
            y: lats.clone(),
            u: u.clone(),
            v: v.clone(),
            nrows,
            ncols,
            density: 0.6,
            color: Some(Color::from_hex("#1e6bd6").unwrap()),
            colormap: None,
            linewidth: 1.1,
            arrow_size: 5.0,
            alpha: 0.9,
            label: None,
            zorder: 3,
        });

        fig.axes[1].projection = geo_proj_default(
            GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 20.0,
            },
            true,
            false,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        fig.axes[1].add_series(SeriesSpec::StreamPlot {
            x: lons,
            y: lats,
            u,
            v,
            nrows,
            ncols,
            density: 0.6,
            color: None,
            colormap: Some("Viridis".into()),
            linewidth: 1.0,
            arrow_size: 4.5,
            alpha: 0.95,
            label: None,
            zorder: 3,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Uniform-colored streamline paths + arrowheads
        assert!(svg.contains("stroke=\"#1e6bd6\""));
        assert!(svg.contains("fill=\"#1e6bd6\""));
        // Colormapped streamline segments & arrowheads
        assert!(svg.matches("<line ").count() >= 10);
        assert!(svg.matches("<polygon ").count() >= 4);
    }

    #[test]
    fn geo_fill_between_renders_closed_band_with_hatch_and_splits_dateline() {
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = geo_proj_default(
            GeoProjection::PlateCarree,
            true,
            false,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        fig.axes[0].add_series(SeriesSpec::FillBetween {
            x: vec![-120.0, -60.0, 0.0, f64::NAN, 170.0, -170.0, -150.0, -130.0],
            y1: vec![10.0, 20.0, 15.0, 0.0, 20.0, 25.0, 22.0, 18.0],
            y2: vec![-10.0, -5.0, -8.0, 0.0, 5.0, 10.0, 8.0, 4.0],
            color: Color::from_hex("#2a9d8f").unwrap(),
            alpha: 0.45,
            edgecolor: Some(Color::from_hex("#1d4e89").unwrap()),
            edgewidth: 0.9,
            label: Some("Zone".into()),
            hatch: HatchPattern::Slash,
            zorder: 3,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains("fill=\"#2a9d8f\""));
        assert!(svg.contains("stroke=\"#1d4e89\""));
        assert!(svg.contains("<pattern id=\"clip-ax-0-gh-slash-"));
        assert!(svg.contains("fill=\"url(#clip-ax-0-gh-slash-"));
        // Split at NaN and at the +170 -> -170 dateline jump produces two closed runs (each with base + hatch)
        assert_eq!(svg.matches("fill=\"#2a9d8f\"").count(), 2);
    }

    #[test]
    fn geo_tricontour_filled_and_unfilled_skip_dateline_wrap_and_stay_under_coastlines() {
        use plotato_geo::GeoProjection;

        let mut lon = Vec::new();
        let mut lat = Vec::new();
        let mut z = Vec::new();
        for j in 0..5 {
            for i in 0..6 {
                let lo = -100.0 + i as f64 * 40.0;
                let la = -40.0 + j as f64 * 20.0;
                lon.push(lo);
                lat.push(la);
                z.push((lo / 60.0).cos() + (la / 40.0).sin());
            }
        }

        let mut fig = FigureSpec::subplots(1, 2);
        // Filled TriContour (under coastlines)
        fig.axes[0].projection = geo_proj_default(
            GeoProjection::Robinson,
            true,
            false,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        fig.axes[0].add_series(SeriesSpec::TriContour {
            x: lon.clone(),
            y: lat.clone(),
            z: z.clone(),
            triangles: None,
            levels: vec![-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
            filled: true,
            colormap: "Viridis".into(),
            vmin: Some(-1.0),
            vmax: Some(1.5),
            linewidth: 1.0,
            alpha: 0.85,
            label: None,
            zorder: 1,
        });

        // Unfilled TriContour (lines on top of coastlines)
        fig.axes[1].projection = geo_proj_default(
            GeoProjection::PlateCarree,
            true,
            false,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        fig.axes[1].add_series(SeriesSpec::TriContour {
            x: lon,
            y: lat,
            z,
            triangles: None,
            levels: vec![-0.5, 0.0, 0.5, 1.0],
            filled: false,
            colormap: "Plasma".into(),
            vmin: Some(-1.0),
            vmax: Some(1.5),
            linewidth: 1.2,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Filled tricontour emits crispEdges band paths
        assert!(svg.contains("shape-rendering=\"crispEdges\""));
        // Unfilled tricontour emits stroked contour lines with linewidth 1.20
        assert!(svg.contains("stroke-width=\"1.20\""));
        // Filled tricontour paths appear BEFORE coastline stroke in axes 0
        let first_band = svg
            .find("shape-rendering=\"crispEdges\"")
            .expect("filled tricontour band path");
        let first_coast = svg
            .find("stroke-width=\"0.55\"")
            .expect("coastline stroke path");
        assert!(
            first_band < first_coast,
            "filled TriContour must render under coastlines"
        );
    }

    #[test]
    fn geo_tricolor_renders_triangles_and_skips_dateline_wrap() {
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = geo_proj_default(
            GeoProjection::PlateCarree,
            true,
            false,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        // Triangle 0 is valid (-60..20); Triangle 1 wraps the dateline (-170 to +170) and must be skipped
        fig.axes[0].add_series(SeriesSpec::TriColor {
            x: vec![-60.0, 20.0, -20.0, -170.0, 170.0, 175.0],
            y: vec![-20.0, -20.0, 30.0, 10.0, 10.0, 35.0],
            z: vec![0.1, 0.5, 0.9, 0.2, 0.8, 0.6],
            triangles: Some(vec![[0, 1, 2], [3, 4, 5]]),
            colormap: "Fire".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.4,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Exactly 1 triangle rendered (dateline-wrapping triangle skipped)
        assert_eq!(svg.matches("<polygon ").count(), 1);
        let tri_pos = svg.find("<polygon ").unwrap();
        let coast_pos = svg.find("stroke-width=\"0.55\"").unwrap();
        assert!(
            tri_pos < coast_pos,
            "TriColor must render underneath coastlines"
        );
    }

    #[test]
    fn geo_hexbin_renders_projected_hexagons_under_coastlines() {
        use plotato_geo::GeoProjection;

        let mut lon = Vec::new();
        let mut lat = Vec::new();
        for i in 0..8 {
            for j in 0..6 {
                lon.push(-110.0 + i as f64 * 30.0);
                lat.push(-50.0 + j as f64 * 20.0);
            }
        }
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = geo_proj_default(
            GeoProjection::Mollweide,
            true,
            false,
            None,
            Some(Color::TRANSPARENT),
            false,
            false,
        );
        fig.axes[0].add_series(SeriesSpec::HexBin {
            x: lon,
            y: lat,
            gridsize: 8,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            norm: plotato_core::ColorNorm::Linear,
            alpha: 0.85,
            label: None,
            zorder: 1,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(
            svg.matches("<polygon ").count() >= 4,
            "expected hexagonal <polygon> cells in Geo HexBin"
        );
        let hex_pos = svg.find("<polygon ").unwrap();
        let coast_pos = svg.find("stroke-width=\"0.55\"").unwrap();
        assert!(
            hex_pos < coast_pos,
            "HexBin must render underneath coastlines"
        );
    }

    #[test]
    fn polar_errorbar_stem_contour_and_quiver_render_valid_geometry() {
        use std::f64::consts::{FRAC_PI_2, PI, TAU};

        // 1. Polar ErrorBar (radial yerr + angular xerr + markers)
        let mut fig_eb = FigureSpec::subplots(1, 1);
        fig_eb.axes[0].projection = AxesProjection::Polar;
        fig_eb.axes[0].add_series(SeriesSpec::ErrorBar {
            x: vec![0.3, 1.5, 3.0, 4.8],
            y: vec![1.0, 2.0, 1.5, 2.5],
            xerr: Some(vec![0.15, 0.2, 0.18, 0.12]),
            yerr: Some(vec![0.3, 0.4, 0.25, 0.35]),
            color: Color::from_hex("#c0392b").unwrap(),
            linewidth: 1.2,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Diamond,
            markersize: 4.5,
            alpha: 0.95,
            label: Some("PolarErr".into()),
            zorder: 2,
        });
        let svg_eb = render_svg(&fig_eb).unwrap();
        assert_valid_svg_xml(&svg_eb);
        // Connecting line + 4 angular error arcs (<path>)
        assert!(svg_eb.matches("stroke=\"#c0392b\"").count() >= 5);
        // 4 diamond markers (<polygon>)
        assert_eq!(svg_eb.matches("<polygon ").count(), 4);

        // 2. Polar Stem (with non-zero baseline circle + radial stems + markers)
        let mut fig_stem = FigureSpec::subplots(1, 1);
        fig_stem.axes[0].projection = AxesProjection::Polar;
        fig_stem.axes[0].add_series(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0, 3.5, 5.0],
            y: vec![1.2, 2.4, 1.8, 3.0, 2.1],
            baseline: 0.6,
            line_color: Color::from_hex("#2e86ab").unwrap(),
            marker_color: Color::from_hex("#f18f01").unwrap(),
            linewidth: 1.3,
            markersize: 5.0,
            alpha: 1.0,
            label: Some("PolarStem".into()),
            zorder: 2,
        });
        let svg_stem = render_svg(&fig_stem).unwrap();
        assert_valid_svg_xml(&svg_stem);
        // Baseline circle + 5 radial stems
        assert!(svg_stem.contains("<circle ") && svg_stem.contains("stroke=\"#2e86ab\""));
        assert!(svg_stem.matches("stroke=\"#2e86ab\"").count() >= 6);
        assert_eq!(svg_stem.matches("fill=\"#f18f01\"").count(), 5);

        // 3. Polar Contour (both filled and unfilled on (theta, r, z) grid)
        let n_th = 16;
        let n_r = 6;
        let thetas: Vec<f64> = (0..n_th)
            .map(|i| TAU * i as f64 / (n_th - 1) as f64)
            .collect();
        let rs: Vec<f64> = (0..n_r).map(|j| 0.2 + j as f64 * 0.6).collect();
        let mut z = Vec::with_capacity(n_r * n_th);
        for &rv in &rs {
            for &th in &thetas {
                z.push(rv * (2.0 * th).cos() + 0.5 * rv);
            }
        }
        let mut fig_cnt = FigureSpec::subplots(1, 2);
        fig_cnt.axes[0].projection = AxesProjection::Polar;
        fig_cnt.axes[0].add_series(SeriesSpec::Contour {
            x: thetas.clone(),
            y: rs.clone(),
            z: z.clone(),
            nrows: n_r,
            ncols: n_th,
            levels: vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Viridis".into(),
            vmin: Some(-2.0),
            vmax: Some(3.0),
            linewidth: 1.0,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
        fig_cnt.axes[1].projection = AxesProjection::Polar;
        fig_cnt.axes[1].add_series(SeriesSpec::Contour {
            x: thetas,
            y: rs,
            z,
            nrows: n_r,
            ncols: n_th,
            levels: vec![-1.0, 0.0, 1.0, 2.0],
            filled: false,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Plasma".into(),
            vmin: Some(-2.0),
            vmax: Some(3.0),
            linewidth: 1.15,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        let svg_cnt = render_svg(&fig_cnt).unwrap();
        assert_valid_svg_xml(&svg_cnt);
        assert!(svg_cnt.contains("shape-rendering=\"crispEdges\""));
        assert!(svg_cnt.contains("stroke-width=\"1.15\""));

        // 4. Polar Quiver (auto-scaled + explicit scale)
        let mut fig_q = FigureSpec::subplots(1, 2);
        fig_q.axes[0].projection = AxesProjection::Polar;
        fig_q.axes[0].add_series(SeriesSpec::Quiver {
            x: vec![0.0, FRAC_PI_2, PI, 1.5 * PI],
            y: vec![1.0, 1.5, 2.0, 1.2],
            u: vec![0.5, -0.4, 0.6, 0.3],
            v: vec![0.8, 0.5, -0.3, 0.7],
            color: Color::from_hex("#6a4c93").unwrap(),
            scale: None,
            linewidth: 1.1,
            head_length: 4.5,
            head_width: 3.0,
            alpha: 0.95,
            label: None,
            zorder: 2,
        });
        fig_q.axes[1].projection = AxesProjection::Polar;
        fig_q.axes[1].add_series(SeriesSpec::Quiver {
            x: vec![0.4, 2.2, 4.1],
            y: vec![1.0, 1.5, 2.0],
            u: vec![0.25, -0.2, 0.3],
            v: vec![0.4, 0.3, -0.25],
            color: Color::from_hex("#1982c4").unwrap(),
            scale: Some(1.0),
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 2.8,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        let svg_q = render_svg(&fig_q).unwrap();
        assert_valid_svg_xml(&svg_q);
        // 4 auto-scaled arrows + 3 explicitly-scaled arrows = 7 triangular heads
        assert_eq!(svg_q.matches("<polygon ").count(), 7);
        assert!(svg_q.contains("stroke=\"#6a4c93\""));
        assert!(svg_q.contains("stroke=\"#1982c4\""));
    }

    #[test]
    fn contourf_extend_modes_cartesian_geo_and_polar_svg() {
        use plotato_core::ColorbarExtend;
        use plotato_geo::GeoProjection;
        use std::f64::consts::TAU;

        let make_z = |nr: usize, nc: usize| -> Vec<f64> {
            let mut z = Vec::with_capacity(nr * nc);
            let denom = (nr * nc - 1) as f64;
            for r in 0..nr {
                for c in 0..nc {
                    z.push(-1.0 + (r * nc + c) as f64 * (3.0 / denom));
                }
            }
            z
        };
        let levels = vec![0.25, 0.5, 0.75];

        let check_extend =
            |svg: &str, cmap: &plotato_style::Colormap, extend: ColorbarExtend, tag: &str| {
                let under_hex = format!("fill=\"{}\"", cmap.sample(0.0).to_svg_rgb());
                let over_hex = format!("fill=\"{}\"", cmap.sample(1.0).to_svg_rgb());
                let inner_lo_hex = format!("fill=\"{}\"", cmap.sample(0.25).to_svg_rgb());
                let inner_hi_hex = format!("fill=\"{}\"", cmap.sample(0.75).to_svg_rgb());
                assert!(
                    svg.contains(&inner_lo_hex) && svg.contains(&inner_hi_hex),
                    "{tag} ({extend:?}): expected inner contour bands"
                );
                let expect_under = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let expect_over = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                assert_eq!(
                    svg.contains(&under_hex),
                    expect_under,
                    "{tag} ({extend:?}): under-range band mismatch"
                );
                assert_eq!(
                    svg.contains(&over_hex),
                    expect_over,
                    "{tag} ({extend:?}): over-range band mismatch"
                );
            };

        for extend in [
            ColorbarExtend::Neither,
            ColorbarExtend::Min,
            ColorbarExtend::Max,
            ColorbarExtend::Both,
        ] {
            // 1. Cartesian
            let mut fig_cart = FigureSpec::subplots(1, 1);
            fig_cart.axes[0].add_series(SeriesSpec::Contour {
                x: vec![0.0, 1.0, 2.0, 3.0],
                y: vec![0.0, 1.0, 2.0, 3.0],
                z: make_z(4, 4),
                nrows: 4,
                ncols: 4,
                levels: levels.clone(),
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
            let cmap = fig_cart.resolve_colormap("Viridis").unwrap();
            let svg_cart = render_svg(&fig_cart).unwrap();
            assert_valid_svg_xml(&svg_cart);
            check_extend(&svg_cart, &cmap, extend, "cartesian");

            // 2. Geo
            let mut fig_geo = FigureSpec::subplots(1, 1);
            fig_geo.axes[0].projection = AxesProjection::Geo {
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
            fig_geo.axes[0].add_series(SeriesSpec::Contour {
                x: vec![-90.0, -30.0, 30.0, 90.0],
                y: vec![-45.0, -15.0, 15.0, 45.0],
                z: make_z(4, 4),
                nrows: 4,
                ncols: 4,
                levels: levels.clone(),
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
            let svg_geo = render_svg(&fig_geo).unwrap();
            assert_valid_svg_xml(&svg_geo);
            check_extend(&svg_geo, &cmap, extend, "geo");

            // 3. Polar
            let n_th = 8usize;
            let n_r = 4usize;
            let thetas: Vec<f64> = (0..n_th)
                .map(|i| TAU * i as f64 / (n_th - 1) as f64)
                .collect();
            let rs: Vec<f64> = (0..n_r).map(|j| 0.5 + j as f64 * 0.5).collect();
            let mut fig_polar = FigureSpec::subplots(1, 1);
            fig_polar.axes[0].projection = AxesProjection::Polar;
            fig_polar.axes[0].add_series(SeriesSpec::Contour {
                x: thetas,
                y: rs,
                z: make_z(n_r, n_th),
                nrows: n_r,
                ncols: n_th,
                levels: levels.clone(),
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
            let svg_polar = render_svg(&fig_polar).unwrap();
            assert_valid_svg_xml(&svg_polar);
            check_extend(&svg_polar, &cmap, extend, "polar");
        }
    }

    #[test]
    fn tufte_spine_bounds_clip_svg_spines_and_ticks_preserving_limits() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 5.0, 10.0], vec![0.0, 50.0, 100.0], None)
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.0, 10.0));
        ax.config.ylim = Some((0.0, 100.0));
        ax.config.xticks = Some(vec![0.0, 2.0, 5.0, 8.0, 10.0]);
        ax.config.yticks = Some(vec![0.0, 20.0, 50.0, 80.0, 100.0]);
        ax.config.x_bounds = Some((2.0, 8.0));
        ax.config.y_bounds = Some((20.0, 80.0));

        let layout = solve_layout(&fig).unwrap();
        let al = &layout.axes[0];
        assert_eq!(al.x_bounds, (0.0, 10.0));
        assert_eq!(al.y_bounds, (0.0, 100.0));

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);

        let pb = al.plot_box;
        let expected_sx0 = pb.x + 0.2 * pb.width;
        let expected_sx1 = pb.x + 0.8 * pb.width;
        let expected_sy0 = pb.y + 0.2 * pb.height;
        let expected_sy1 = pb.y + 0.8 * pb.height;

        let clipped_bottom = format!(
            "<line x1=\"{expected_sx0:.2}\" y1=\"{:.2}\" x2=\"{expected_sx1:.2}\" y2=\"{:.2}\"",
            pb.bottom(),
            pb.bottom()
        );
        let clipped_left = format!(
            "<line x1=\"{:.2}\" y1=\"{expected_sy0:.2}\" x2=\"{:.2}\" y2=\"{expected_sy1:.2}\"",
            pb.x, pb.x
        );
        assert!(
            svg.contains(&clipped_bottom),
            "expected clipped bottom spine `{clipped_bottom}` in SVG"
        );
        assert!(
            svg.contains(&clipped_left),
            "expected clipped left spine `{clipped_left}` in SVG"
        );

        // Full unclipped spines must NOT appear
        let full_bottom = format!(
            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"",
            pb.x,
            pb.bottom(),
            pb.right(),
            pb.bottom()
        );
        assert!(!svg.contains(&full_bottom));

        // Ticks outside spine bounds are omitted while interior ticks remain
        assert!(svg.contains(">2</text>"));
        assert!(svg.contains(">5</text>"));
        assert!(svg.contains(">8</text>"));
        assert!(svg.contains(">20</text>"));
        assert!(svg.contains(">80</text>"));
        assert!(!svg.contains(">0</text>"));
        assert!(!svg.contains(">10</text>"));
        assert!(!svg.contains(">100</text>"));
    }

    #[test]
    fn new_matplotlib_markers_and_filled_x_white_fill_black_edge_render_in_svg() {
        let mut fig = FigureSpec::subplots(1, 1);
        let shapes = [
            MarkerShape::XFilled,
            MarkerShape::PlusFilled,
            MarkerShape::TriangleRight,
            MarkerShape::TriangleLeft,
            MarkerShape::Pentagon,
            MarkerShape::Point,
            MarkerShape::Pixel,
            MarkerShape::TriDown,
            MarkerShape::TriUp,
            MarkerShape::TriLeft,
            MarkerShape::TriRight,
            MarkerShape::Octagon,
        ];
        for (i, shape) in shapes.iter().enumerate() {
            fig.axes[0].add_series(SeriesSpec::Scatter {
                x: vec![i as f64],
                y: vec![1.0],
                sizes: vec![64.0],
                color: Color::WHITE,
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: *shape,
                edgecolor: Some(Color::BLACK),
                edgewidth: 1.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
                source_len: None,
                source_indices: None,
            });
        }
        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // XFilled with white fill + black edge must render a polygon with both white fill and black stroke
        assert!(
            svg.contains("fill=\"#ffffff\" stroke=\"#000000\" stroke-width=\"1.00\""),
            "expected filled marker with white fill and black edge stroke in SVG"
        );
    }

    #[test]
    fn xtick_minor_len_zero_omits_minor_ticks_without_affecting_major_ticks() {
        let mut base = FigureSpec::subplots(1, 1);
        base.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        base.axes[0].config.minor_ticks_x = Some(true);
        base.axes[0].config.minor_ticks_y = Some(false);
        base.axes[0].config.grid_x = Some(false);
        base.axes[0].config.grid_y = Some(false);

        let mut no_minor_len = base.clone();
        no_minor_len.axes[0].config.xtick_minor_len_pt = Some(0.0);

        let svg_with_minor = render_svg(&base).unwrap();
        let svg_no_minor = render_svg(&no_minor_len).unwrap();

        let count_lines = |s: &str| s.matches("<line ").count();
        assert!(
            count_lines(&svg_no_minor) < count_lines(&svg_with_minor),
            "xtick_minor_len_pt=Some(0.0) should omit minor tick <line> elements"
        );
        // Major tick labels remain untouched
        assert!(svg_no_minor.contains(">0</text>"));
        assert!(svg_no_minor.contains(">10</text>"));
    }

    #[test]
    fn arrow_tail_clipping_moves_line_start_out_of_text_bbox() {
        let mut unclipped = FigureSpec::subplots(1, 1);
        unclipped
            .add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        unclipped.axes[0].add_patch(plotato_core::PatchSpec::Arrow {
            x: 8.0,
            y: 5.0,
            xytext: [2.0, 5.0],
            text: None,
            color: Color::from_hex("#cc2222").unwrap(),
            linewidth: 1.5,
            head_length: 6.0,
            head_width: 4.0,
            font_size: Some(10.0),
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

        let mut clipped = unclipped.clone();
        if let plotato_core::PatchSpec::Arrow {
            clip_text,
            clip_ha,
            clip_va,
            clip_pad_pt,
            ..
        } = &mut clipped.axes[0].patches[0]
        {
            *clip_text = Some("Annotation Label".to_string());
            *clip_ha = Some(TextAlign::Center);
            *clip_va = Some(plotato_style::TextVAlign::Center);
            *clip_pad_pt = Some(3.0);
        }

        let extract_red_line_x1 = |svg: &str| -> f64 {
            let line = svg
                .lines()
                .find(|l| l.contains("<line ") && l.contains("stroke=\"#cc2222\""))
                .expect("expected red arrow shaft line");
            let x1_part = line.split("x1=\"").nth(1).unwrap();
            x1_part.split('"').next().unwrap().parse::<f64>().unwrap()
        };

        let x1_raw = extract_red_line_x1(&render_svg(&unclipped).unwrap());
        let x1_clipped = extract_red_line_x1(&render_svg(&clipped).unwrap());
        assert!(
            x1_clipped > x1_raw + 20.0,
            "expected clipped arrow tail x1 ({x1_clipped}) to advance past raw xytext ({x1_raw})"
        );
    }

    #[test]
    fn annotation_with_bbox_and_default_left_align_arrow_starts_strictly_outside_bbox() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((6.0, 4.0));
        fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        fig.axes[0].config.xlim = Some((0.0, 10.0));
        fig.axes[0].config.ylim = Some((0.0, 10.0));
        let label = "Annotated Box Label";
        fig.axes[0].annotations.push(plotato_core::AnnotationSpec {
            text: label.to_string(),
            x: 2.0,
            y: 5.0,
            color: Some(Color::BLACK),
            font_size: Some(10.0),
            align: TextAlign::Left,
            valign: plotato_style::TextVAlign::Center,
            font_weight: plotato_style::FontWeight::Normal,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: Some(Color::from_hex("#ffeecc").unwrap()),
            bbox_edgecolor: Some(Color::BLACK),
            bbox_pad: 3.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
        });
        fig.axes[0].add_patch(plotato_core::PatchSpec::Arrow {
            x: 9.0,
            y: 5.0,
            xytext: [2.0, 5.0],
            text: None,
            color: Color::from_hex("#cc2222").unwrap(),
            linewidth: 1.5,
            head_length: 6.0,
            head_width: 4.0,
            font_size: Some(10.0),
            clip_text: Some(label.to_string()),
            clip_ha: None, // defaults to Left matching AnnotationSpec
            clip_va: None,
            clip_pad_pt: Some(3.0),
            zorder: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
        });

        let svg = render_svg(&fig).unwrap();
        let rect_line = svg
            .lines()
            .find(|l| l.contains("<rect ") && l.contains("fill=\"#ffeecc\""))
            .expect("expected annotation bbox rect");
        let attr = |line: &str, key: &str| -> f64 {
            line.split(&format!("{key}=\""))
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        let bbox_right = attr(rect_line, "x") + attr(rect_line, "width");
        let arrow_line = svg
            .lines()
            .find(|l| l.contains("<line ") && l.contains("stroke=\"#cc2222\""))
            .expect("expected red arrow shaft");
        let arrow_x1 = attr(arrow_line, "x1");
        assert!(
            arrow_x1 > bbox_right,
            "arrow shaft x1 ({arrow_x1:.2}) must start strictly past rendered bbox right edge ({bbox_right:.2})"
        );
    }

    #[test]
    fn tri_markers_with_white_fill_and_black_edge_stroke_in_black_and_tick_loc_neither_hides_all_ticks()
     {
        let mut fig = FigureSpec::subplots(1, 1);
        for (i, shape) in [
            MarkerShape::TriDown,
            MarkerShape::TriUp,
            MarkerShape::TriLeft,
            MarkerShape::TriRight,
        ]
        .iter()
        .enumerate()
        {
            fig.axes[0].add_series(SeriesSpec::Scatter {
                x: vec![i as f64],
                y: vec![1.0],
                sizes: vec![64.0],
                color: Color::WHITE,
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: *shape,
                edgecolor: Some(Color::BLACK),
                edgewidth: 1.2,
                alpha: 1.0,
                label: None,
                zorder: 0,
                source_len: None,
                source_indices: None,
            });
        }
        let svg = render_svg(&fig).unwrap();
        assert_eq!(
            svg.matches("stroke=\"#000000\"").count() >= 4,
            true,
            "expected all 4 Tri markers to stroke in black edgecolor rather than white fill"
        );

        // TickLoc::Neither must suppress ALL major & minor ticks even when xtick_len_pt = Some(5.0)
        // and xtick_label_loc = Neither must hide labels while keeping custom xticklabels intact
        let mut tfig = FigureSpec::subplots(1, 1);
        tfig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], None)
            .unwrap();
        tfig.axes[0].config.grid_x = Some(false);
        tfig.axes[0].config.grid_y = Some(false);
        tfig.axes[0].config.xticks = Some(vec![0.0, 1.0, 2.0]);
        tfig.axes[0].config.xticklabels = Some(vec!["A".into(), "B".into(), "C".into()]);
        tfig.axes[0].config.xtick_len_pt = Some(5.0);
        tfig.axes[0].config.minor_ticks_x = Some(true);
        tfig.axes[0].config.xtick_loc = Some(plotato_core::TickLoc::Neither);
        tfig.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Neither);

        let svg_hidden = render_svg(&tfig).unwrap();
        assert!(!svg_hidden.contains(">A</text>"));
        assert!(!svg_hidden.contains(">B</text>"));

        let mut tfig_shown = tfig.clone();
        tfig_shown.axes[0].config.xtick_loc = Some(plotato_core::TickLoc::Bottom);
        tfig_shown.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Bottom);
        let svg_shown = render_svg(&tfig_shown).unwrap();
        assert!(svg_shown.contains(">A</text>"));
        assert!(svg_shown.contains(">B</text>"));
        assert!(
            svg_hidden.matches("<line ").count() < svg_shown.matches("<line ").count(),
            "TickLoc::Neither must omit major and minor tick <line> elements even when xtick_len_pt=5.0"
        );
    }

    #[test]
    fn tick_label_sides_both_opposite_and_bold_weight_render_correctly_in_svg() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((5.0, 4.0));
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 10.0, 20.0], None)
            .unwrap();
        fig.axes[0].config.xticks = Some(vec![0.0, 1.0, 2.0]);
        fig.axes[0].config.xticklabels = Some(vec!["X0".into(), "X1".into(), "X2".into()]);
        fig.axes[0].config.yticks = Some(vec![0.0, 10.0, 20.0]);
        fig.axes[0].config.yticklabels = Some(vec!["Y0".into(), "Y1".into(), "Y2".into()]);
        fig.axes[0].config.xtick_loc = Some(plotato_core::TickLoc::Bottom);
        fig.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Top);
        fig.axes[0].config.ytick_loc = Some(plotato_core::TickLoc::Left);
        fig.axes[0].config.ytick_label_loc = Some(plotato_core::TickLoc::Right);
        fig.axes[0].config.tick_label_weight_x = Some(plotato_style::FontWeight::Bold);
        fig.axes[0].config.tick_label_weight_y = Some(plotato_style::FontWeight::Bold);

        let layout = plotato_layout::solve_layout(&fig).unwrap();
        let pb = layout.axes[0].plot_box;
        let svg_opp = render_svg_with_layout(&fig, &layout).unwrap();
        assert_valid_svg_xml(&svg_opp);

        let extract_attr = |line: &str, key: &str| -> f64 {
            line.split(&format!("{key}=\""))
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };

        // X1 label must be ABOVE plot_box.y (top side) AND bold, despite xtick_loc=Bottom!
        let x1_lines: Vec<&str> = svg_opp
            .lines()
            .filter(|l| l.contains(">X1</text>"))
            .collect();
        assert_eq!(x1_lines.len(), 1, "expected 1 top X1 label");
        assert!(
            extract_attr(x1_lines[0], "y") < pb.y,
            "expected X1 label above pb.y ({:.2}), got line: {}",
            pb.y,
            x1_lines[0]
        );
        assert!(
            x1_lines[0].contains("font-weight=\"bold\""),
            "expected bold X tick label, got: {}",
            x1_lines[0]
        );

        // Y1 label must be RIGHT of plot_box.right() AND bold, despite ytick_loc=Left!
        let y1_lines: Vec<&str> = svg_opp
            .lines()
            .filter(|l| l.contains(">Y1</text>"))
            .collect();
        assert_eq!(y1_lines.len(), 1, "expected 1 right Y1 label");
        assert!(
            extract_attr(y1_lines[0], "x") > pb.right(),
            "expected Y1 label right of pb.right() ({:.2}), got line: {}",
            pb.right(),
            y1_lines[0]
        );
        assert!(
            y1_lines[0].contains("font-weight=\"bold\""),
            "expected bold Y tick label, got: {}",
            y1_lines[0]
        );

        // Now test Both for both X and Y labels -> 2 copies each (bottom+top, left+right)!
        fig.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Both);
        fig.axes[0].config.ytick_label_loc = Some(plotato_core::TickLoc::Both);
        let layout_both = plotato_layout::solve_layout(&fig).unwrap();
        let pb_both = layout_both.axes[0].plot_box;
        let svg_both = render_svg_with_layout(&fig, &layout_both).unwrap();
        let x1_both: Vec<f64> = svg_both
            .lines()
            .filter(|l| l.contains(">X1</text>"))
            .map(|l| extract_attr(l, "y"))
            .collect();
        assert_eq!(x1_both.len(), 2, "expected X1 on both top and bottom");
        assert!(x1_both.iter().any(|&y| y < pb_both.y));
        assert!(x1_both.iter().any(|&y| y > pb_both.bottom()));

        let y1_both: Vec<f64> = svg_both
            .lines()
            .filter(|l| l.contains(">Y1</text>"))
            .map(|l| extract_attr(l, "x"))
            .collect();
        assert_eq!(y1_both.len(), 2, "expected Y1 on both left and right");
        assert!(y1_both.iter().any(|&x| x < pb_both.x));
        assert!(y1_both.iter().any(|&x| x > pb_both.right()));
    }

    #[test]
    fn custom_line_dash_capstyle_contour_linestyles_rounded_bbox_and_hline_over_quadmesh() {
        use plotato_core::{AnnotationSpec, ColorbarExtend, PatchSpec};
        use plotato_style::{FontWeight, LineCap, LineStyle};

        let mut fig = FigureSpec::subplots(1, 2);
        // Axes 0: Line with custom dash_pattern, dash_offset, capstyle + rounded annotation bbox + grid/spine overrides
        fig.axes[0].series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 0.5],
            label: None,
            color: Color::from_hex("#1d4e89").unwrap(),
            linewidth: 2.0,
            linestyle: LineStyle::Solid,
            dash_pattern: Some(vec![6.0, 2.0, 1.5, 2.0]),
            dash_offset: Some(3.0),
            capstyle: Some(LineCap::Square),
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        fig.axes[0].config.grid_linestyle = Some(LineStyle::Dashed);
        fig.axes[0].config.grid_linewidth = Some(1.1);
        fig.axes[0].config.grid_alpha = Some(0.35);
        fig.axes[0].config.spine_linewidth = Some(1.75);
        fig.axes[0].annotations.push(AnnotationSpec {
            text: "Rounded Note".into(),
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
            bbox_edgecolor: Some(Color::from_hex("#aa5500").unwrap()),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(4.5),
            bbox_linewidth: Some(1.25),
            italic: false,
        });

        // Axes 1: QuadMesh + default-zorder HLine (must draw AFTER QuadMesh!) + Contour with per-level linestyles
        fig.axes[1].series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.1, 0.4, 0.7, 1.0],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 0,
        });
        fig.axes[1].patches.push(PatchSpec::HLine {
            y: 1.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#ff00aa").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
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
            zorder: 2,
        });

        let svg = render_svg(&fig).unwrap();
        assert!(svg.contains("stroke-dasharray=\"6.00,2.00,1.50,2.00\""));
        assert!(svg.contains("stroke-dashoffset=\"3.00\""));
        assert!(svg.contains("stroke-linecap=\"square\""));
        assert!(svg.contains("stroke-width=\"1.75\""));
        assert!(
            svg.contains("fill=\"#fff4d6\"")
                && svg.contains("rx=\"4.50\" ry=\"4.50\"")
                && svg.contains("stroke=\"#aa5500\" stroke-width=\"1.25\"")
        );
        // Contour level 1 (Dashed at lw=1.0 -> 4.00,2.20)
        assert!(svg.contains("stroke-dasharray=\"4.00,2.20\""));

        // Default-zorder HLine (#ff00aa) must appear AFTER QuadMesh (<g shape-rendering="crispEdges">)
        let pos_mesh = svg
            .find("shape-rendering=\"crispEdges\"")
            .expect("expected QuadMesh group");
        let pos_hline = svg
            .find("stroke=\"#ff00aa\"")
            .expect("expected HLine stroke");
        assert!(
            pos_hline > pos_mesh,
            "default HLine must render AFTER QuadMesh (pos_hline={pos_hline}, pos_mesh={pos_mesh})"
        );
    }

    #[test]
    fn audit_fixes_asymmetric_errorbar_odd_dash_zorder_cap_per_spine_grid_and_unshared_span() {
        use plotato_core::{PatchSpec, ShareMode};
        use plotato_style::LineStyle;

        // 1. Asymmetric ErrorBar with distinct elinewidth=0.2, capthick=3.0, ecolor + odd dash [4,2,1]
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![1.0, 2.0],
            y: vec![5.0, 6.0],
            xerr: None,
            yerr: Some(vec![1.0, 1.5]),
            xerr_low: None,
            yerr_low: Some(vec![3.5, 2.5]),
            color: Color::from_hex("#112233").unwrap(),
            ecolor: Some(Color::from_hex("#cc3300").unwrap()),
            linewidth: 1.5,
            elinewidth: Some(0.2),
            capsize: 4.0,
            capthick: Some(3.0),
            marker: MarkerShape::Circle,
            markersize: 5.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        fig.axes[0].series.push(SeriesSpec::Line {
            x: vec![0.0, 3.0],
            y: vec![4.0, 4.0],
            label: None,
            color: Color::from_hex("#0055aa").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            dash_pattern: Some(vec![4.0, 2.0, 1.0]),
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Per-spine lw & per-axis grid styles (must NOT leak to other sides/axis)
        fig.axes[0].config.spine_lw_left = Some(2.75);
        fig.axes[0].config.grid_linestyle_x = Some(LineStyle::Dashed);
        fig.axes[0].config.grid_color_x = Some(Color::from_hex("#aa0000").unwrap());
        fig.axes[0].config.grid_linestyle_y = Some(LineStyle::Solid);
        fig.axes[0].config.grid_color_y = Some(Color::from_hex("#0000aa").unwrap());

        // Axes 1: explicit QuadMesh zorder=3 must draw AFTER default HLine (zorder: None)
        fig.axes[1].series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.1, 0.4, 0.7, 1.0],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 3,
        });
        fig.axes[1].patches.push(PatchSpec::HLine {
            y: 1.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#ff00aa").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
        });

        let svg = render_svg(&fig).unwrap();
        // Distinct errorbar elinewidth=0.20 and capthick=3.00 in ecolor #cc3300
        assert!(svg.contains("stroke=\"#cc3300\" stroke-width=\"0.20\""));
        assert!(svg.contains("stroke=\"#cc3300\" stroke-width=\"3.00\""));
        // Odd dash duplicated [4,2,1] -> [4,2,1,4,2,1]
        assert!(svg.contains("stroke-dasharray=\"4.00,2.00,1.00,4.00,2.00,1.00\""));
        // Per-spine left lw=2.75 does not leak to default 0.60 bottom spine
        let spine_275: Vec<_> = svg
            .lines()
            .filter(|l| {
                l.contains("stroke-width=\"2.75\"") && l.contains("stroke-linecap=\"square\"")
            })
            .collect();
        assert_eq!(spine_275.len(), 1, "only left spine should have lw=2.75");
        // Per-axis grid: X lines (#aa0000) dashed, Y lines (#0000aa) solid (no dasharray)
        let x_grid_lines: Vec<_> = svg
            .lines()
            .filter(|l| l.contains("stroke=\"#aa0000\""))
            .collect();
        let y_grid_lines: Vec<_> = svg
            .lines()
            .filter(|l| l.contains("stroke=\"#0000aa\""))
            .collect();
        assert!(!x_grid_lines.is_empty());
        assert!(!y_grid_lines.is_empty());
        assert!(x_grid_lines.iter().all(|l| l.contains("stroke-dasharray=")));
        assert!(
            y_grid_lines
                .iter()
                .all(|l| !l.contains("stroke-dasharray="))
        );

        // Default HLine (#ff00aa) must appear BEFORE explicit zorder=3 QuadMesh
        let pos_mesh = svg
            .find("shape-rendering=\"crispEdges\"")
            .expect("expected QuadMesh");
        let pos_hline = svg.find("stroke=\"#ff00aa\"").expect("expected HLine");
        assert!(
            pos_hline < pos_mesh,
            "default HLine must render BEFORE explicit zorder=3 QuadMesh"
        );

        // 2. Unshared 2x2 span=True emits "X" and "Y" exactly once each
        let mut fig_span = FigureSpec::subplots(2, 2);
        fig_span.grid.share_x = ShareMode::None;
        fig_span.grid.share_y = ShareMode::None;
        fig_span.grid.span_x = true;
        fig_span.grid.span_y = true;
        for ax in &mut fig_span.axes {
            ax.config.xlabel = Some("SharedX".into());
            ax.config.ylabel = Some("SharedY".into());
            ax.series.push(SeriesSpec::Line {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                label: None,
                color: Color::BLACK,
                linewidth: 1.0,
                linestyle: LineStyle::Solid,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                marker: MarkerShape::None,
                markersize: 0.0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 0,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        }
        let svg_span = render_svg(&fig_span).unwrap();
        assert_eq!(svg_span.matches(">SharedX</text>").count(), 1);
        assert_eq!(svg_span.matches(">SharedY</text>").count(), 1);
    }

    #[test]
    fn errorbar_nan_one_sided_arm_draws_only_finite_arm_and_cap() {
        let make_fig = |yerr: Option<Vec<f64>>, yerr_low: Option<Vec<f64>>| {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.axes[0].config.xlim = Some((0.0, 2.0));
            fig.axes[0].config.ylim = Some((4.0, 6.0));
            fig.axes[0].series.push(SeriesSpec::ErrorBar {
                x: vec![1.0],
                y: vec![5.0],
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
        let count_red_lines = |svg: &str| -> usize {
            svg.lines()
                .filter(|l| l.contains("<line ") && l.contains("stroke=\"#cc3300\""))
                .count()
        };

        // Symmetric (yerr_low=None): 1 stem + 2 caps = 3 lines
        let svg_sym = render_svg(&make_fig(Some(vec![0.4]), None)).unwrap();
        assert_eq!(count_red_lines(&svg_sym), 3);

        // Upper-only (yerr=[0.4], yerr_low=[NaN]): 1 upper stem + 1 upper cap = 2 lines
        let svg_up = render_svg(&make_fig(Some(vec![0.4]), Some(vec![f64::NAN]))).unwrap();
        assert_eq!(
            count_red_lines(&svg_up),
            2,
            "upper-only NaN errorbar must draw only 1 stem + 1 upper cap"
        );

        // Lower-only (yerr=[NaN], yerr_low=[0.2]): 1 lower stem + 1 lower cap = 2 lines
        let svg_dn = render_svg(&make_fig(Some(vec![f64::NAN]), Some(vec![0.2]))).unwrap();
        assert_eq!(
            count_red_lines(&svg_dn),
            2,
            "lower-only NaN errorbar must draw only 1 stem + 1 lower cap"
        );
    }

    #[test]
    fn svg_renders_rich_mathtext_radicals_matrices_alphabets_and_accents() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle(
            r"$\mathbb{E}[\sqrt[3]{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$",
        );
        fig.add_line(
            0,
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            Some(r"$\mathbf{F} = \overline{x+y} + \underline{\mathcal{L}} + \left(\frac{1}{2}\right)$"),
        )
        .unwrap();
        fig.axes[0].config.xlabel =
            Some(r"$\widehat{xy} + \widetilde{ab} + \mathtt{buf} + \mathit{u}$".into());
        fig.add_legend(
            GuideTarget::Axes(0),
            plotato_core::LegendLocation::UpperRight,
            None,
            None,
        );

        let svg = render_svg(&fig).unwrap();
        assert!(svg.starts_with("<svg"));
        assert!(svg.trim_end().ends_with("</svg>"));
        // Unicode Blackboard Bold & Calligraphic present
        assert!(svg.contains('𝔼'), "missing Blackboard Bold E in SVG");
        assert!(svg.contains('ℒ'), "missing Calligraphic L in SVG");
        // No raw LaTeX leaked
        for raw in [
            r"\mathbb",
            r"\mathcal",
            r"\sqrt",
            r"\begin{pmatrix}",
            r"\overline",
            r"\underline",
            r"\frac",
        ] {
            assert!(!svg.contains(raw), "raw LaTeX `{raw}` leaked into SVG");
        }
        // Rich primitives emitted (fraction/radical/overline rules + delimiter/radical paths)
        assert!(
            svg.contains("<line "),
            "expected horizontal math rules in SVG"
        );
        assert!(
            svg.contains("<path d=\"M "),
            "expected radical/delimiter paths in SVG"
        );
        assert!(
            svg.contains("font-weight=\"bold\""),
            "expected \\mathbf bold span"
        );
        assert!(
            svg.contains("font-style=\"italic\""),
            "expected \\mathit italic span"
        );
        assert!(
            svg.contains("DejaVu Sans Mono"),
            "expected \\mathtt monospace span"
        );
    }

    #[test]
    fn tipping_parity_patch_zorder_interleaving_inline_math_italics_and_annotation_italic() {
        use plotato_core::{AnnotationSpec, PatchSpec, SeriesSpec, StepMode};
        use plotato_style::{LineStyle, MarkerShape};

        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlabel("Driving force ($x$)")
            .set_ylabel("System state ($y$)");

        // Patch at zorder=1 must draw BEFORE line at zorder=4
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            facecolor: Color::from_hex("#ffffff").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(1),
            exclude_from_bounds: false,
        });
        ax.add_series(SeriesSpec::Line {
            x: vec![0.2, 0.8],
            y: vec![0.5, 0.5],
            color: Color::from_hex("#ee1111").unwrap(),
            linewidth: 3.0,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            label: None,
            zorder: 4,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Patch at zorder=6 must draw AFTER line at zorder=4
        ax.add_patch(PatchSpec::Rect {
            x: 0.3,
            y: 0.3,
            width: 0.4,
            height: 0.4,
            facecolor: Color::from_hex("#11aa22").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(6),
        });
        // Italic annotation
        ax.add_annotation(AnnotationSpec {
            text: "Italic note".into(),
            x: 0.5,
            y: 0.8,
            color: Some(Color::BLACK),
            font_size: Some(10.0),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            italic: true,
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: -90.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);

        // 1. Patch/series zorder interleaving: white polygon (z=1) < red line (z=4) < green rect (z=6)
        let poly_pos = svg.find("<polygon points=\"").expect("white polygon");
        let line_pos = svg.find("stroke=\"#ee1111\"").expect("red line");
        let rect_pos = svg.find("fill=\"#11aa22\"").expect("green rect");
        assert!(
            poly_pos < line_pos,
            "zorder=1 polygon must precede zorder=4 line"
        );
        assert!(
            line_pos < rect_pos,
            "zorder=4 line must precede zorder=6 rect"
        );

        // 2. Inline math italics in xlabel/ylabel
        assert!(svg.contains("Driving force (<tspan font-style=\"italic\">x</tspan>)"));
        assert!(svg.contains("System state (<tspan font-style=\"italic\">y</tspan>)"));

        // 3. Annotation italic + CCW-90 SVG transform
        assert!(svg.contains("font-style=\"italic\""));
        assert!(svg.contains("transform=\"rotate(-90.00,"));
        assert!(svg.contains(">Italic note</text>"));
    }

    #[test]
    fn text_mode_plain_renders_dollars_literally_without_mathtext() {
        let mut fig = FigureSpec::subplots(1, 1)
            .with_text_mode(plotato_core::TextMode::Plain)
            .with_suptitle("Cost: $5 to $10");
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Price $1 - $2"))
            .unwrap();
        fig.axes_mut(0)
            .unwrap()
            .set_xlabel(r"Literal $\frac{a}{b}$");
        fig.add_legend(
            plotato_core::GuideTarget::Axes(0),
            plotato_core::LegendLocation::UpperLeft,
            None,
            None,
        );

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(svg.contains(">Cost: $5 to $10</text>"));
        assert!(svg.contains(">Price $1 - $2</text>"));
        assert!(svg.contains(r">Literal $\frac{a}{b}$</text>"));
    }

    #[test]
    fn quadmesh_edgecolor_and_horizontal_ylabel_and_explicit_colorbar_ticks_svg() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((4.8, 1.15));
        let ax = fig.axes_mut(0).unwrap();
        ax.set_ylabel("State");
        ax.config.ylabel_rotation = Some(0.0);
        ax.config.color_norm =
            plotato_core::ColorNorm::Boundary(vec![-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]);
        ax.add_series(SeriesSpec::QuadMesh {
            x_edges: vec![-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
            y_edges: vec![-0.5, 0.5],
            z: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            nrows: 1,
            ncols: 5,
            colormap: "Viridis".into(),
            vmin: Some(-0.5),
            vmax: Some(4.5),
            alpha: 1.0,
            edgecolor: Some(plotato_style::Color::WHITE),
            linewidth: Some(1.5),
            label: None,
            zorder: 0,
        });
        fig.guides.push(plotato_core::GuideSpec::Colorbar {
            target: plotato_core::GuideTarget::Figure,
            side: plotato_core::Side::Right,
            colormap: "Viridis".into(),
            vmin: -0.5,
            vmax: 4.5,
            label: None,
            ticks: Some(vec![0.0, 1.0, 2.0, 3.0, 4.0]),
            width_pt: None,
            pad_pt: None,
            extend: plotato_core::ColorbarExtend::Neither,
            inset: None,
            norm: Some(plotato_core::ColorNorm::Boundary(vec![
                -0.5, 0.5, 1.5, 2.5, 3.5, 4.5,
            ])),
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
            id: Some(1),
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Horizontal ylabel has zero rotate()
        let state_line = svg
            .lines()
            .find(|l| l.contains(">State</text>"))
            .expect("expected State ylabel");
        assert!(
            !state_line.contains("rotate("),
            "expected horizontal ylabel without rotate(): {state_line}"
        );
        // QuadMesh white stroke rendered
        assert!(svg.contains("fill=\"none\" stroke=\"#ffffff\" stroke-width=\"1.50\""));
        // Compact colorbar must still retain ALL 5 explicit ticks 0..4
        let cb_start = svg
            .find("fill=\"url(#cb-grad-0)\"")
            .expect("expected colorbar");
        let cb_part = &svg[cb_start..];
        for tick_lbl in ["0", "1", "2", "3", "4"] {
            assert!(
                cb_part.contains(&format!(">{tick_lbl}</text>")),
                "missing explicit colorbar tick {tick_lbl} on compact bar"
            );
        }
    }

    #[test]
    fn independent_spine_tick_ticklabel_xlabel_colors_and_default_patch_scatter_zorder() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        // Panel 0: Independent spine, tick, tick-label, and xlabel colors + new mathtext symbols
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.config.spine_color_bottom = Some(Color::from_hex("#ff0000").unwrap());
            ax0.config.tick_color_x = Some(Color::from_hex("#0000ff").unwrap());
            ax0.config.tick_label_color_x = Some(Color::from_hex("#ff8800").unwrap());
            ax0.config.xlabel = Some(r"$A \longrightarrow B \diamond \Diamond$".into());
            ax0.config.xlabel_color = Some(Color::from_hex("#008800").unwrap());
        }
        // Panel 1: Matplotlib-default zorder=1 white Rectangle behind zorder=5 red Scatter
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.config.xlim = Some((0.0, 1.0));
            ax1.config.ylim = Some((0.0, 1.0));
            ax1.add_patch(plotato_core::PatchSpec::Rect {
                x: 0.1,
                y: 0.1,
                width: 0.8,
                height: 0.8,
                facecolor: Color::from_hex("#fefefe").unwrap(),
                edgecolor: Some(Color::from_hex("#111111").unwrap()),
                edgewidth: 1.0,
                alpha: 1.0,
                hatch: HatchPattern::None,
                zorder: Some(1),
            });
            ax1.add_series(SeriesSpec::Scatter {
                x: vec![0.5],
                y: vec![0.5],
                sizes: vec![400.0],
                color: Color::from_hex("#ee1111").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Diamond,
                edgecolor: None,
                edgewidth: 0.6,
                alpha: 1.0,
                label: None,
                zorder: 5,
                source_len: None,
                source_indices: None,
            });
        }

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        // Bug 1: Unicode arrows & diamond rendered cleanly
        assert!(svg.contains('⟶'));
        assert!(svg.contains('⋄'));
        assert!(svg.contains('◇'));
        assert!(!svg.contains(r"\longrightarrow"));
        assert!(!svg.contains(r"\diamond"));
        // Bug 2: All 4 colors present independently
        assert!(svg.contains("stroke=\"#ff0000\""), "red bottom spine");
        assert!(svg.contains("stroke=\"#0000ff\""), "blue x ticks");
        assert!(svg.contains("fill=\"#ff8800\""), "orange x tick labels");
        assert!(svg.contains("fill=\"#008800\""), "green xlabel");
        // Bug 3: Default-zorder white rect precedes zorder=5 red diamond scatter
        let rect_pos = svg.find("fill=\"#fefefe\"").expect("white rect");
        let scatter_pos = svg.find("fill=\"#ee1111\"").expect("red scatter");
        assert!(
            rect_pos < scatter_pos,
            "default-zorder Rect must draw BEFORE zorder=5 Scatter"
        );
    }
}
