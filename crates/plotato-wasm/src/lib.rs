//! WebAssembly bindings and zero-dependency standalone interactive HTML exporter.

pub mod datashade;
pub mod engine;
pub mod hit_test;
pub mod html;
pub mod patch;
pub mod transition;
#[cfg(target_arch = "wasm32")]
mod wasm_bindings;

pub use datashade::{
    ClientDatashadeOptions, DatashadeBufferMeta, DatashadeBufferOutput, datashade_scatter,
    datashade_scatter_detailed, datashade_scatter_with_options_json,
};
pub use engine::{
    BrushSelection, CameraState3D, DEFAULT_HIT_RADIUS_PT, DataBounds, GeoBounds, GeoCoord,
    HitTestResult, Orbit3DEvent, PatchUpdate, PlotatoEngine, PolarReadout, SelectedPoint,
    TaylorReadout, TransitionFrame, ViewportEvent,
};
pub use hit_test::{MarkHit, data_to_screen, hit_test, screen_to_data, series_kind_name};
pub use patch::{JsonPatchOp, PatchError, apply_json_patch, parse_json_pointer};
pub use transition::{Easing, interpolate_specs, lerp_color_linear_rgb};

use plotato_core::{
    AxesProjection, BackendKind, CoreError, FigureSpec, RenderBackend, RenderOptions, RenderOutput,
};
use plotato_export_svg::{SvgError, render_svg};
use plotato_layout::{LayoutError, LayoutResult, solve_layout};
use plotato_style::StyleError;
use thiserror::Error;

/// Standalone interactive HTML5 rendering backend implementing [`RenderBackend`].
#[derive(Debug, Default, Clone, Copy)]
pub struct HtmlBackend;

impl RenderBackend for HtmlBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Html
    }

    fn name(&self) -> &'static str {
        "Plotato Interactive HTML5"
    }

    fn render(&self, spec: &FigureSpec, _options: &RenderOptions) -> Result<RenderOutput, String> {
        render_interactive_html(spec)
            .map(RenderOutput::Html)
            .map_err(|e| e.to_string())
    }
}

#[derive(Debug, Error)]
pub enum WasmError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("svg error: {0}")]
    Svg(#[from] SvgError),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("style error: {0}")]
    Style(#[from] StyleError),
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("unknown axes id {0}")]
    InvalidAxes(usize),
    #[error("axes {0} is not a 3D axes")]
    NotThreeD(usize),
    #[error("invalid 3D camera angles: elev={elev_deg}, azim={azim_deg}")]
    InvalidCameraAngle { elev_deg: f64, azim_deg: f64 },
    #[error("json patch error: {0}")]
    Patch(#[from] patch::PatchError),
    #[error("invalid viewport: {0}")]
    InvalidViewport(String),
    #[error("axes {axes_id} does not use {expected} projection")]
    InvalidProjection {
        axes_id: usize,
        expected: &'static str,
    },
    #[error("invalid transition: {0}")]
    InvalidTransition(String),
}

/// Render a `FigureSpec` to a single self-contained, zero-dependency interactive HTML5 document.
pub fn render_interactive_html(spec: &FigureSpec) -> Result<String, WasmError> {
    html::render_interactive_html_impl(spec)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` to a standalone interactive HTML5 document.
pub fn render_interactive_html_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, WasmError> {
    html::render_interactive_html_with_layout_impl(spec, layout)
}

pub use html::{EmbedHtmlOptions, embed_runtime_js};

/// Render a `FigureSpec` to a self-contained, collision-free embeddable HTML fragment
/// (`<div class="plotato-embed" ...>...</div>`, with no `<!doctype html>`/`<html>`/`<body>`
/// wrapper) suitable for Jupyter, Marimo, Quarto, Astro, and multi-figure web pages.
pub fn render_embed_html(spec: &FigureSpec) -> Result<String, WasmError> {
    html::render_embed_html_impl(spec)
}

/// Render a `FigureSpec` to an embeddable HTML fragment with explicit [`EmbedHtmlOptions`].
pub fn render_embed_html_with_options(
    spec: &FigureSpec,
    options: &EmbedHtmlOptions,
) -> Result<String, WasmError> {
    html::render_embed_html_with_options_impl(spec, options)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` to a self-contained, collision-free
/// embeddable HTML fragment.
pub fn render_embed_html_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, WasmError> {
    html::render_embed_html_with_layout_impl(spec, layout)
}

/// Render a `FigureSpec` with a pre-solved `LayoutResult` and explicit [`EmbedHtmlOptions`].
pub fn render_embed_html_with_options_and_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &EmbedHtmlOptions,
) -> Result<String, WasmError> {
    html::render_embed_html_with_options_and_layout_impl(spec, layout, options)
}

/// Parse a JSON-serialized `FigureSpec` and render it to crisp publication SVG.
pub fn render_svg_json(spec_json: &str) -> Result<String, WasmError> {
    let spec = FigureSpec::from_json(spec_json)?;
    spec.validate()?;
    Ok(render_svg(&spec)?)
}

/// Parse a JSON-serialized `FigureSpec` and render a self-contained interactive HTML5 document.
pub fn render_interactive_html_json(spec_json: &str) -> Result<String, WasmError> {
    let spec = FigureSpec::from_json(spec_json)?;
    spec.validate()?;
    render_interactive_html(&spec)
}

/// Parse a JSON-serialized `FigureSpec` and render a self-contained embeddable HTML fragment.
pub fn render_embed_html_json(spec_json: &str) -> Result<String, WasmError> {
    let spec = FigureSpec::from_json(spec_json)?;
    spec.validate()?;
    render_embed_html(&spec)
}

/// Parse a JSON-serialized `FigureSpec`, solve its layout, and return the JSON `LayoutResult`.
pub fn solve_layout_from_json(spec_json: &str) -> Result<String, WasmError> {
    let spec = FigureSpec::from_json(spec_json)?;
    spec.validate()?;
    let layout = solve_layout(&spec)?;
    Ok(serde_json::to_string(&layout)?)
}

/// Parse a JSON-serialized `FigureSpec`, update the 3D camera `(elev_deg, azim_deg)` on
/// `axes_id`, and re-render to crisp publication SVG.
pub fn orbit_3d_svg_json(
    spec_json: &str,
    axes_id: usize,
    elev_deg: f64,
    azim_deg: f64,
) -> Result<String, WasmError> {
    if !elev_deg.is_finite() || !azim_deg.is_finite() {
        return Err(WasmError::InvalidCameraAngle { elev_deg, azim_deg });
    }
    let mut spec = FigureSpec::from_json(spec_json)?;
    spec.validate()?;
    let ax = spec
        .axes_mut(axes_id)
        .ok_or(WasmError::InvalidAxes(axes_id))?;
    match &mut ax.projection {
        AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
            cam.elev_deg = elev_deg.clamp(-90.0, 90.0);
            cam.azim_deg = azim_deg;
        }
        AxesProjection::Cartesian2D
        | AxesProjection::Polar
        | AxesProjection::Geo { .. }
        | AxesProjection::Wcs(_)
        | AxesProjection::Taylor { .. } => {
            return Err(WasmError::NotThreeD(axes_id));
        }
    }
    Ok(render_svg(&spec)?)
}

/// Create a default JSON-serialized `FigureSpec` with an `nrows` by `ncols` subplot grid.
pub fn create_subplots_spec_json(nrows: usize, ncols: usize) -> Result<String, WasmError> {
    let spec = FigureSpec::subplots(nrows.max(1), ncols.max(1));
    Ok(spec.to_json()?)
}

/// Parse a JSON-serialized `FigureSpec`, apply an RFC 6902 JSON Patch document,
/// and return the re-rendered SVG.
pub fn apply_patch_svg_json(spec_json: &str, patch_json: &str) -> Result<String, WasmError> {
    let mut engine = PlotatoEngine::from_json(spec_json)?;
    let update = engine.apply_patch(patch_json)?;
    Ok(update.svg)
}

#[cfg(target_arch = "wasm32")]
pub use wasm_bindings::*;

#[cfg(test)]
mod engine_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{
        AxesProjection, Camera3D, FigureSpec, GuideTarget, LegendLocation, ScaleKind, SeriesSpec,
        Side,
    };
    use plotato_layout::LayoutResult;
    use plotato_style::{Color, Theme};

    fn extract_json_payload(html: &str) -> serde_json::Value {
        let marker = "<script type=\"application/json\"";
        let start_tag = html.find(marker).expect("missing application/json script");
        let gt = html[start_tag..].find('>').expect("unclosed script tag") + start_tag + 1;
        let end_tag = html[gt..]
            .find("</script>")
            .expect("missing closing </script>")
            + gt;
        serde_json::from_str(&html[gt..end_tag]).expect("valid embedded interaction JSON")
    }

    #[test]
    fn multi_subplot_2d_html_export_and_xss_safety() {
        let mut fig = FigureSpec::subplots(1, 2)
            .with_suptitle("Evil </script><script>alert(1)</script> Title");

        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 3.0, 2.5, 4.0],
            Some("Signal </script> A"),
        )
        .unwrap();
        fig.add_scatter(
            0,
            vec![0.5, 1.5, 2.5],
            vec![1.8, 2.7, 3.2],
            Some("Points B"),
        )
        .unwrap();
        fig.add_bar(
            1,
            vec![0.0, 1.0, 2.0],
            vec![2.0, 5.0, 3.0],
            0.6,
            Some("Bars"),
        )
        .unwrap();

        let ax0 = fig.axes_mut(0).unwrap();
        ax0.set_title("Sub </script> 1")
            .set_xlabel("Time (s)")
            .set_ylabel("Amplitude");
        ax0.config.grid_x = Some(true);
        ax0.config.xscale = ScaleKind::Linear;

        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            None,
            Some("Legend </script>"),
        );

        let html = render_interactive_html(&fig).unwrap();

        // 1. Valid HTML5 document + embedded vector SVG
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(html.contains("</svg>"));

        // 2. Zero external http:// or https:// scripts, links, or assets
        let lower = html.to_ascii_lowercase();
        assert!(!lower.contains("<script src="));
        assert!(!lower.contains("<link "));
        let without_svg_ns = lower.replace("xmlns=\"http://www.w3.org/2000/svg\"", "");
        assert!(!without_svg_ns.contains("http://"));
        assert!(!without_svg_ns.contains("https://"));

        // 3. Safe escaping of </script> inside JSON payload & HTML title
        // Exactly two </script> closing tags exist: one for JSON data, one for the inline controller.
        assert_eq!(lower.matches("</script>").count(), 2);
        assert!(html.contains("\\u003c/script\\u003e"));
        assert!(!html.contains("<script>alert(1)</script>"));

        // 4. Interaction JSON payload structure
        let payload = extract_json_payload(&html);
        let uid = payload["container_id"].as_str().unwrap();
        assert!(uid.starts_with("mp-fig-"));
        assert!(payload["figure_width_pt"].as_f64().unwrap() > 0.0);
        assert!(payload["figure_height_pt"].as_f64().unwrap() > 0.0);

        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes.len(), 2);
        assert_eq!(axes[0]["is_3d"], false);
        assert_eq!(axes[0]["series_2d"].as_array().unwrap().len(), 2);
        assert_eq!(
            axes[0]["series_2d"][0]["label"].as_str().unwrap(),
            "Signal </script> A"
        );
        assert_eq!(axes[1]["series_2d"].as_array().unwrap().len(), 1);

        // 5. Legend item bindings & SVG zoom/series/legend annotations
        let legends = payload["legends"].as_array().unwrap();
        assert_eq!(legends.len(), 1);
        let items = legends[0]["items"].as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["targets"][0]["axes_id"], 0);
        assert_eq!(items[0]["targets"][0]["series_idx"], 0);
        assert_eq!(items[1]["targets"][0]["series_idx"], 1);

        assert!(html.contains("data-mp-zoom-layer=\"0\""));
        assert!(html.contains("data-mp-zoom-layer=\"1\""));
        assert!(html.contains("data-mp-series-ax=\"0\" data-mp-series-idx=\"0\""));
        assert!(html.contains("data-mp-series-ax=\"0\" data-mp-series-idx=\"1\""));
        assert!(html.contains("data-mp-legend-item=\"0:0\""));
        assert!(html.contains("data-mp-legend-item=\"0:1\""));

        // 6. Toolbar buttons and unique container scoping across multiple figures
        assert!(html.contains("data-mp-action=\"reset\""));
        assert!(html.contains("data-mp-action=\"crosshair\""));
        assert!(html.contains("data-mp-action=\"download-svg\""));
        assert!(html.contains(&format!("id=\"{uid}-clip-ax-0\"")));

        let html2 = render_interactive_html(&fig).unwrap();
        let payload2 = extract_json_payload(&html2);
        assert_ne!(payload["container_id"], payload2["container_id"]);
    }

    #[test]
    fn surface_and_scatter_3d_html_export() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("3D Wave Surface");
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.projection = AxesProjection::ThreeD(Camera3D {
                elev_deg: 32.0,
                azim_deg: -45.0,
                distance: 2.8,
                fov_deg: 40.0,
                orthographic: false,
            });
            ax.set_title("Wave & Particles");

            let xs: Vec<f64> = vec![-1.0, 0.0, 1.0];
            let ys: Vec<f64> = vec![-1.0, 0.0, 1.0];
            let mut zs = Vec::with_capacity(9);
            for &y in &ys {
                for &x in &xs {
                    zs.push((x * x + y * y).sin());
                }
            }
            ax.add_series(SeriesSpec::Surface3D {
                x: xs,
                y: ys,
                z: zs,
                nrows: 3,
                ncols: 3,
                colormap: "Viridis".to_string(),
                vmin: None,
                vmax: None,
                wireframe: true,
                alpha: 0.9,
                label: Some("Wave".to_string()),
                vertex_colors: None,
            });
            ax.add_series(SeriesSpec::Scatter3D {
                x: vec![-0.5, 0.0, 0.5],
                y: vec![0.5, 0.0, -0.5],
                z: vec![0.2, 0.8, 0.2],
                sizes: vec![16.0],
                color: Color::rgb(0.85, 0.25, 0.2),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                alpha: 1.0,
                label: Some("Samples".to_string()),
            });
        }
        fig.add_colorbar(
            GuideTarget::Axes(0),
            Side::Right,
            "Viridis",
            0.0,
            1.0,
            Some("Z"),
        );
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes.len(), 1);
        let ax0 = &axes[0];
        assert_eq!(ax0["is_3d"], true);
        assert_eq!(ax0["camera"]["elev_deg"], 32.0);
        assert_eq!(ax0["camera"]["azim_deg"], -45.0);
        assert_eq!(ax0["camera"]["distance"], 2.8);
        assert!(ax0["z_bounds"].is_array());

        let s3d = ax0["series_3d"].as_array().unwrap();
        assert_eq!(s3d.len(), 2);
        assert_eq!(s3d[0]["kind"], "surface");
        assert_eq!(s3d[0]["wireframe"], true);
        assert_eq!(s3d[0]["quads"].as_array().unwrap().len(), 4);
        assert_eq!(s3d[1]["kind"], "scatter");
        assert_eq!(s3d[1]["points"].as_array().unwrap().len(), 3);

        // Verify 3D canvas initialization & SVG 3D wrapper
        assert!(html.contains("data-mp-3d-svg=\"0\""));
        assert!(html.contains("mp-3d-canvas"));
        assert!(html.contains("data-mp-3d-canvas"));
    }

    #[test]
    fn json_helpers_layout_svg_html_and_3d_orbit() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
        fig.axes[0].add_series(SeriesSpec::Line3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 0.0],
            z: vec![0.0, 0.5, 1.0],
            color: Color::rgb(0.2, 0.4, 0.8),
            linewidth: 1.8,
            alpha: 1.0,
            label: Some("Path".to_string()),
        });
        let spec_json = fig.to_json().unwrap();

        // solve_layout_from_json
        let layout_json = solve_layout_from_json(&spec_json).unwrap();
        let decoded_layout: LayoutResult = serde_json::from_str(&layout_json).unwrap();
        assert_eq!(decoded_layout.axes.len(), 1);
        assert!(decoded_layout.axes[0].z_bounds.is_some());

        // render_svg_json
        let svg_default = render_svg_json(&spec_json).unwrap();
        assert!(svg_default.starts_with("<svg "));

        // orbit_3d_svg_json produces rotated SVG distinct from default camera
        let svg_orbited = orbit_3d_svg_json(&spec_json, 0, 52.0, 120.0).unwrap();
        assert!(svg_orbited.starts_with("<svg "));
        assert_ne!(svg_default, svg_orbited);

        // render_interactive_html_json
        let html = render_interactive_html_json(&spec_json).unwrap();
        assert!(html.starts_with("<!doctype html>"));

        // Error cases
        assert!(matches!(
            orbit_3d_svg_json(&spec_json, 99, 20.0, 30.0),
            Err(WasmError::InvalidAxes(99))
        ));
        assert!(matches!(
            orbit_3d_svg_json(&spec_json, 0, f64::NAN, 30.0),
            Err(WasmError::InvalidCameraAngle { .. })
        ));
        assert!(matches!(
            solve_layout_from_json("{not json"),
            Err(WasmError::Json(_))
        ));

        let fig2d = FigureSpec::subplots(1, 1);
        let json2d = fig2d.to_json().unwrap();
        assert!(matches!(
            orbit_3d_svg_json(&json2d, 0, 20.0, 30.0),
            Err(WasmError::NotThreeD(0))
        ));
    }

    #[test]
    fn hover_points_are_capped_for_compact_html() {
        let mut fig = FigureSpec::subplots(1, 1);
        let n = 5000;
        let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
        let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
        fig.add_line(0, x, y, Some("Dense")).unwrap();

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let pts = payload["axes"][0]["series_2d"][0]["points"]
            .as_array()
            .unwrap();
        assert!(pts.len() <= 2000);
        assert!(pts.len() >= 1900);
    }

    #[test]
    fn statistical_log_and_mesh3d_metadata_extraction() {
        use plotato_core::BoxGroupData;
        let mut fig = FigureSpec::subplots(1, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // Axes 0: Histogram + Log yscale
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.yscale = ScaleKind::Log { base: 10.0 };
        ax0.add_series(SeriesSpec::Histogram {
            values: vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
            bins: 3,
            range: Some((1.0, 4.0)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::rgb(0.2, 0.5, 0.7),
            edgecolor: Some(Color::BLACK),
            alpha: 0.9,
            label: Some("Hist".to_string()),
            hatch: plotato_style::HatchPattern::None,
            zorder: 1,
        });

        // Axes 1: BoxPlot + Categorical xscale
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.config.xscale = ScaleKind::Categorical(vec!["Ctrl".into(), "Treat".into()]);
        ax1.add_series(SeriesSpec::BoxPlot {
            groups: vec![
                BoxGroupData {
                    label: Some("Ctrl".into()),
                    values: vec![1.0, 2.0, 3.0, 4.0],
                },
                BoxGroupData {
                    label: Some("Treat".into()),
                    values: vec![3.0, 4.0, 5.0, 6.0],
                },
            ],
            positions: vec![0.0, 1.0],
            width: 0.5,
            horizontal: false,
            show_fliers: true,
            show_means: true,
            color: Color::rgb(0.8, 0.4, 0.2),
            edgecolor: Color::BLACK,
            alpha: 0.85,
            label: Some("Boxes".to_string()),
            hatch: plotato_style::HatchPattern::None,
            zorder: 1,
        });

        // Axes 2: Mesh3D
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.projection = AxesProjection::ThreeD(Camera3D {
            orthographic: true,
            ..Camera3D::default()
        });
        ax2.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            indices: vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::rgb(0.3, 0.7, 0.5),
            alpha: 1.0,
            label: Some("Tetra".to_string()),
        });

        fig.add_legend(GuideTarget::Figure, LegendLocation::OuterTop, None, None);

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        assert_eq!(payload["axes"][0]["yscale"]["kind"], "log");
        assert_eq!(payload["axes"][1]["xscale"]["kind"], "categorical");
        assert_eq!(payload["axes"][2]["is_3d"], true);
        assert_eq!(payload["axes"][2]["camera"]["orthographic"], true);
        assert_eq!(payload["axes"][2]["series_3d"][0]["kind"], "mesh");
        assert_eq!(payload["legends"][0]["items"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn html_backend_implements_render_backend() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("Line"))
            .unwrap();

        let backend = HtmlBackend;
        assert_eq!(backend.kind(), BackendKind::Html);
        assert!(!backend.name().is_empty());

        let out = backend.render(&fig, &RenderOptions::default()).unwrap();
        match out {
            RenderOutput::Html(html) => {
                assert!(html.starts_with("<!doctype html>"));
                assert!(html.contains("<svg "));
            }
            other => panic!("expected RenderOutput::Html, got {other:?}"),
        }
    }

    #[test]
    fn v02_series_hexbin_stem_pie_streamplot_interactive_html() {
        use plotato_core::ColorNorm;

        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // 0: HexBin
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::HexBin {
            x: vec![0.0, 0.2, 0.8, 1.0, 0.5, 0.6],
            y: vec![0.0, 0.3, 0.7, 1.0, 0.4, 0.5],
            gridsize: 8,
            colormap: "Fire".to_string(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 0.9,
            label: Some("Hex".to_string()),
            zorder: 1,
        });

        // 1: Stem
        fig.axes_mut(1).unwrap().add_series(SeriesSpec::Stem {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![1.0, -0.5, 2.0, 0.75],
            baseline: 0.0,
            line_color: Color::rgb(0.2, 0.4, 0.7),
            marker_color: Color::rgb(0.8, 0.2, 0.2),
            linewidth: 1.2,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Stem".to_string()),
            zorder: 1,
        });

        // 2: Pie
        fig.axes_mut(2).unwrap().add_series(SeriesSpec::Pie {
            values: vec![35.0, 45.0, 20.0],
            labels: vec!["Alpha".into(), "Beta".into(), "Gamma".into()],
            colors: vec![],
            explode: vec![0.0, 0.08, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 1.0,
            zorder: 1,
        });

        // 3: StreamPlot
        fig.axes_mut(3).unwrap().add_series(SeriesSpec::StreamPlot {
            x: vec![-1.0, 0.0, 1.0],
            y: vec![-1.0, 0.0, 1.0],
            u: vec![1.0; 9],
            v: vec![-0.5, 0.0, 0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5],
            nrows: 3,
            ncols: 3,
            density: 1.0,
            color: None,
            colormap: Some("Viridis".to_string()),
            linewidth: 1.1,
            arrow_size: 1.0,
            alpha: 0.95,
            label: Some("Flow".to_string()),
            zorder: 1,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            linewidth_field: None,
        });

        fig.add_legend(GuideTarget::Axes(1), LegendLocation::UpperRight, None, None);

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes.len(), 4);

        // HexBin hover points extracted
        assert_eq!(axes[0]["series_2d"].as_array().unwrap().len(), 1);
        assert!(
            !axes[0]["series_2d"][0]["points"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        // Stem hover points extracted
        assert_eq!(axes[1]["series_2d"].as_array().unwrap().len(), 1);
        assert_eq!(
            axes[1]["series_2d"][0]["points"].as_array().unwrap().len(),
            4
        );

        // Pie omits cartesian hover points
        assert_eq!(axes[2]["series_2d"].as_array().unwrap().len(), 0);

        // StreamPlot streamlines extracted
        assert_eq!(axes[3]["series_2d"].as_array().unwrap().len(), 1);
        assert!(
            !axes[3]["series_2d"][0]["points"]
                .as_array()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn polar_geo_twin_and_panels_interactive_html() {
        use plotato_core::{AxesSpec, PanelSpec};
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // Axes 0: Polar + marginal top panel
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = AxesProjection::Polar;
        ax0.add_line(
            vec![0.0, 1.0, 2.0, std::f64::consts::PI],
            vec![0.5, 1.2, 0.9, 1.5],
            Some("Spiral"),
            &Theme::ultraplot(),
        );
        let mut top_panel = AxesSpec::new(200, ax0.cell);
        top_panel.add_line(
            vec![0.0, 1.0],
            vec![1.0, 2.0],
            Some("TopHist"),
            &Theme::ultraplot(),
        );
        ax0.panels.push(PanelSpec {
            side: Side::Top,
            width_pt: 28.0,
            pad_pt: 4.0,
            axes: Box::new(top_panel),
            share: true,
        });

        // Axes 1: Geo + twin_x
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(210, 230, 245, 255)),
            land_color: Some(Color::from_rgba8(230, 225, 210, 255)),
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
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        ax1.add_scatter(
            vec![-74.0, 2.35, 139.69],
            vec![40.71, 48.85, 35.68],
            Some("Cities"),
            &Theme::ultraplot(),
        );
        let mut twin = AxesSpec::new(201, ax1.cell);
        twin.add_line(
            vec![0.0, 1.0],
            vec![10.0, 20.0],
            Some("Twin"),
            &Theme::ultraplot(),
        );
        ax1.twin_x = Some(Box::new(twin));

        fig.add_legend(GuideTarget::Axes(1), LegendLocation::LowerLeft, None, None);

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes.len(), 2);

        assert_eq!(axes[0]["projection"], "polar");
        assert_eq!(axes[0]["is_3d"], false);
        assert_eq!(axes[0]["panels"].as_array().unwrap().len(), 1);
        assert_eq!(axes[0]["panels"][0]["axes_id"], 200);

        assert_eq!(axes[1]["projection"], "geo");
        assert_eq!(axes[1]["is_3d"], false);
        assert!(axes[1]["twin_x"].is_object());
        assert_eq!(axes[1]["twin_x"]["series_2d"].as_array().unwrap().len(), 1);
        assert_eq!(
            axes[1]["series_2d"][0]["points"].as_array().unwrap().len(),
            3
        );
        assert!(html.contains("data-mp-legend-item=\"0:0\""));
        assert!(html.contains("data-mp-zoom-layer=\"0\""));
        assert!(html.contains("data-mp-zoom-layer=\"1\""));
        assert!(html.contains("data-mp-zoom-layer=\"200\""));
        assert!(html.contains("data-mp-series-ax=\"200\" data-mp-series-idx=\"0\""));
        assert!(html.contains("-clip-ax-0-polar"));
        assert!(html.contains("-clip-ax-1-geo"));
        assert!(html.contains("-clip-ax-0-p0"));
    }

    #[test]
    fn cartesian_twin_xy_patches_and_legend_toggle_preserves_annotations() {
        use plotato_core::{AxesSpec, PatchSpec};

        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.add_line(
            vec![0.0, 1.0, 2.0],
            vec![1.0, 3.0, 2.0],
            Some("Primary A"),
            &Theme::ultraplot(),
        );
        ax.add_line(
            vec![0.0, 1.0, 2.0],
            vec![2.0, 1.0, 4.0],
            Some("Primary B"),
            &Theme::ultraplot(),
        );
        ax.patches.push(PatchSpec::HLine {
            y: 2.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::rgb(0.4, 0.4, 0.4),
            linewidth: 0.8,
            linestyle: plotato_style::LineStyle::Dashed,
            alpha: 0.8,
            label: None,
            zorder: None,
        });

        let mut tx = AxesSpec::new(101, ax.cell);
        tx.add_line(
            vec![0.0, 1.0, 2.0],
            vec![10.0, 30.0, 20.0],
            Some("Right Y"),
            &Theme::ultraplot(),
        );
        ax.twin_x = Some(Box::new(tx));

        let mut ty = AxesSpec::new(102, ax.cell);
        ty.add_line(
            vec![100.0, 200.0, 300.0],
            vec![1.5, 2.5, 3.5],
            Some("Top X"),
            &Theme::ultraplot(),
        );
        ax.twin_y = Some(Box::new(ty));

        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let ax0 = &payload["axes"][0];
        assert!(ax0["twin_x"].is_object());
        assert!(ax0["twin_y"].is_object());
        assert!(html.contains("data-mp-zoom-layer=\"0\""));
        assert!(html.contains("data-mp-series-ax=\"0\" data-mp-series-idx=\"0\""));
        assert!(html.contains("data-mp-series-ax=\"0\" data-mp-series-idx=\"1\""));
        assert!(html.contains("data-mp-series-ax=\"101\" data-mp-series-idx=\"0\""));
        assert!(html.contains("data-mp-series-ax=\"102\" data-mp-series-idx=\"0\""));
        assert!(html.contains("data-mp-legend-item=\"0:0\""));
        assert!(html.contains("data-mp-legend-item=\"0:2\""));
        assert!(html.contains("data-mp-legend-item=\"0:3\""));
    }

    #[test]
    fn globe_3d_interactive_html_and_orbit() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Interactive 3D Earth");
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.projection = AxesProjection::Globe3D {
                camera: Camera3D {
                    elev_deg: 22.0,
                    azim_deg: -35.0,
                    distance: 2.5,
                    fov_deg: 38.0,
                    orthographic: false,
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Color::from_rgba8(35, 85, 145, 255),
                land_color: Color::from_rgba8(95, 145, 85, 255),
                show_borders: false,
                show_rivers: false,
            };
            ax.add_series(SeriesSpec::Scatter {
                x: vec![0.0, -74.0],
                y: vec![51.5, 40.7],
                sizes: vec![16.0],
                color: Color::rgb(0.95, 0.25, 0.2),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: plotato_style::MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.5,
                alpha: 1.0,
                label: Some("Stations".to_string()),
                zorder: 2,
                source_len: None,
                source_indices: None,
            });
        }

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let ax0 = &payload["axes"][0];
        assert_eq!(ax0["projection"], "globe3d");
        assert_eq!(ax0["is_3d"], true);
        assert_eq!(ax0["is_globe"], true);
        assert_eq!(ax0["camera"]["elev_deg"], 22.0);
        assert_eq!(ax0["camera"]["azim_deg"], -35.0);

        let s3d = ax0["series_3d"].as_array().unwrap();
        // 1: UV sphere mesh(20, 40, 0.45), 2: graticules, 3: coastlines, 4: scatter overlay
        assert_eq!(s3d.len(), 4);
        assert_eq!(s3d[0]["kind"], "mesh");
        assert_eq!(s3d[0]["basemap"], true);
        assert_eq!(s3d[0]["cull_backface"], true);
        assert_eq!(s3d[0]["vertices"].as_array().unwrap().len(), 21 * 41);
        assert_eq!(s3d[0]["tris"].as_array().unwrap().len(), 2 * 19 * 40);
        assert_eq!(s3d[1]["kind"], "line");
        assert_eq!(s3d[1]["hemisphere_cull"], true);
        assert_eq!(s3d[2]["kind"], "line");
        assert_eq!(s3d[2]["hemisphere_cull"], true);
        assert!(!s3d[2]["segments"].as_array().unwrap().is_empty());
        assert_eq!(s3d[3]["kind"], "scatter");
        assert_eq!(s3d[3]["hemisphere_cull"], true);

        // Verify orbit_3d_svg_json works on Globe3D
        let spec_json = fig.to_json().unwrap();
        let svg_a = orbit_3d_svg_json(&spec_json, 0, 15.0, -30.0).unwrap();
        let svg_b = orbit_3d_svg_json(&spec_json, 0, 45.0, 110.0).unwrap();
        assert!(svg_a.starts_with("<svg "));
        assert!(svg_b.starts_with("<svg "));
        assert_ne!(svg_a, svg_b);

        // Polar and Geo return NotThreeD on orbit_3d_svg_json
        let mut fig_polar = FigureSpec::subplots(1, 1);
        fig_polar.axes[0].projection = AxesProjection::Polar;
        assert!(matches!(
            orbit_3d_svg_json(&fig_polar.to_json().unwrap(), 0, 20.0, 30.0),
            Err(WasmError::NotThreeD(0))
        ));
    }

    #[test]
    fn v03_barbs_tricolor_tricontour_insets_secondary_axes_and_globe_borders_rivers() {
        use plotato_core::{AxesSpec, GridCell, InsetSpec, SecondaryAxisSpec};
        use plotato_style::HatchPattern;

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // Axes 0: Barbs + TriColor + TriContour + InsetSpec + SecondaryAxisSpec + HatchPattern
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.hatch = HatchPattern::Slash;
        ax0.add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 0.5],
            u: vec![10.0, -5.0, 15.0],
            v: vec![5.0, 15.0, -10.0],
            color: Color::rgb(0.1, 0.3, 0.6),
            length_pt: 12.0,
            linewidth: 0.9,
            alpha: 1.0,
            label: Some("Barbs".to_string()),
            zorder: 1,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        });
        ax0.add_series(SeriesSpec::TriColor {
            x: vec![0.0, 2.0, 2.0, 0.0],
            y: vec![0.0, 0.0, 2.0, 2.0],
            z: vec![0.0, 1.0, 2.0, 1.0],
            triangles: None,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            edgecolor: None,
            edgewidth: 0.4,
            alpha: 0.85,
            label: Some("TriMesh".to_string()),
            zorder: 2,
        });
        ax0.add_series(SeriesSpec::TriContour {
            x: vec![0.0, 2.0, 2.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 2.0, 2.0, 1.0],
            z: vec![0.0, 0.5, 1.5, 0.5, 2.0],
            triangles: None,
            levels: vec![0.5, 1.0, 1.5],
            filled: false,
            colormap: "Fire".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            alpha: 1.0,
            label: Some("TriCont".to_string()),
            zorder: 3,
        });
        ax0.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec!["A".into(), "B".into(), "C".into()],
            label: Some("Secondary Top".to_string()),
        });
        let mut inset_ax = AxesSpec::new(
            300,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        inset_ax.add_line(
            vec![0.2, 0.8, 1.4],
            vec![0.5, 1.2, 0.9],
            Some("InsetLine"),
            &Theme::ultraplot(),
        );
        ax0.insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: true,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });

        // Axes 1: Globe3D with show_borders = true and show_rivers = true
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_rgba8(35, 85, 145, 255),
            land_color: Color::from_rgba8(95, 145, 85, 255),
            show_borders: true,
            show_rivers: true,
        };

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes.len(), 2);

        // Hover metadata for Barbs, TriColor, TriContour
        let s2d = axes[0]["series_2d"].as_array().unwrap();
        assert_eq!(s2d.len(), 3);
        assert_eq!(s2d[0]["label"], "Barbs");
        assert_eq!(s2d[0]["points"].as_array().unwrap().len(), 3);
        assert_eq!(s2d[1]["label"], "TriMesh");
        assert_eq!(s2d[1]["points"].as_array().unwrap().len(), 4);
        assert_eq!(s2d[2]["label"], "TriCont");
        assert_eq!(s2d[2]["points"].as_array().unwrap().len(), 5);

        // Secondary axes & insets extracted
        assert_eq!(axes[0]["secondary_axes"].as_array().unwrap().len(), 1);
        assert_eq!(axes[0]["secondary_axes"][0]["label"], "Secondary Top");
        let insets = axes[0]["insets"].as_array().unwrap();
        assert_eq!(insets.len(), 1);
        assert_eq!(insets[0]["axes_id"], 300);
        assert_eq!(insets[0]["series_2d"][0]["label"], "InsetLine");
        assert_eq!(
            insets[0]["series_2d"][0]["points"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert!(html.contains("data-mp-zoom-layer=\"300\""));
        assert!(html.contains("data-mp-series-ax=\"300\" data-mp-series-idx=\"0\""));
        assert!(html.contains("-clip-ax-0-i0"));

        // Globe3D includes sphere + graticules + coastlines + borders + rivers = 5 basemap layers
        let s3d = axes[1]["series_3d"].as_array().unwrap();
        assert_eq!(s3d.len(), 5);
        assert_eq!(s3d[3]["kind"], "line");
        assert_eq!(s3d[3]["basemap"], true);
        assert_eq!(s3d[3]["hemisphere_cull"], true);
        assert!(!s3d[3]["segments"].as_array().unwrap().is_empty());
        assert_eq!(s3d[4]["kind"], "line");
        assert_eq!(s3d[4]["basemap"], true);
        assert_eq!(s3d[4]["hemisphere_cull"], true);
        assert!(!s3d[4]["segments"].as_array().unwrap().is_empty());
    }

    #[test]
    fn taylor_diagram_interactive_html_and_orbit_guard() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Taylor Evaluation");
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.projection = AxesProjection::Taylor {
                quadrant: 1,
                std_max: Some(1.6),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            };
            ax.add_scatter(
                vec![0.7, 0.9],
                vec![0.5, 0.4],
                Some("Models"),
                &Theme::ultraplot(),
            );
        }

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes.len(), 1);
        assert_eq!(axes[0]["projection"], "taylor");
        assert_eq!(axes[0]["taylor"]["quadrant"], 1);
        assert_eq!(axes[0]["taylor"]["ref_std"], 1.0);
        assert_eq!(axes[0]["series_2d"][0]["label"], "Models");
        assert!(html.contains("data-mp-zoom-layer=\"0\""));

        let json = fig.to_json().unwrap();
        let err = orbit_3d_svg_json(&json, 0, 20.0, 30.0).unwrap_err();
        assert!(matches!(err, WasmError::NotThreeD(0)));
    }

    #[test]
    fn wave_b_new_scales_and_geo_projections_interactive_html() {
        use plotato_core::ScaleKind;
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(2, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        fig.add_line(
            0,
            vec![0.05, 0.25, 0.5, 0.75, 0.95],
            vec![0.1, 0.3, 0.5, 0.7, 0.9],
            Some("Logit"),
        )
        .unwrap();
        fig.axes[0].config.xscale = ScaleKind::Logit;
        fig.axes[0].config.yscale = ScaleKind::Logit;

        fig.add_line(
            1,
            vec![-9.0, -4.0, 0.0, 4.0, 9.0],
            vec![0.0, 1.0, 4.0, 9.0, 16.0],
            Some("Power"),
        )
        .unwrap();
        fig.axes[1].config.xscale = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };

        fig.add_line(
            2,
            vec![1.0, 2.0, 5.0, 10.0],
            vec![1.0, 2.0, 4.0, 8.0],
            Some("Inverse"),
        )
        .unwrap();
        fig.axes[2].config.xscale = ScaleKind::Inverse;

        fig.add_line(
            3,
            vec![0.0, 1.0, 2.0],
            vec![-60.0, 0.0, 60.0],
            Some("SineLat"),
        )
        .unwrap();
        fig.axes[3].config.yscale = ScaleKind::SineLat;

        fig.add_line(
            4,
            vec![0.0, 1.0, 2.0],
            vec![-70.0, 0.0, 70.0],
            Some("MercLat"),
        )
        .unwrap();
        fig.axes[4].config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };

        fig.axes[5].projection = AxesProjection::Geo {
            projection: GeoProjection::KavrayskiyVII { center_lon: 0.0 },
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
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        fig.axes[5].add_scatter(
            vec![0.0, 10.0],
            vec![20.0, 45.0],
            Some("Pts"),
            &Theme::ultraplot(),
        );

        let html = render_interactive_html(&fig).expect("interactive HTML should render");
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes[0]["xscale"]["kind"], "logit");
        assert_eq!(axes[0]["yscale"]["kind"], "logit");
        assert_eq!(axes[1]["xscale"]["kind"], "power");
        assert_eq!(axes[1]["xscale"]["gamma"], 0.5);
        assert_eq!(axes[2]["xscale"]["kind"], "inverse");
        assert_eq!(axes[3]["yscale"]["kind"], "sine_lat");
        assert_eq!(axes[4]["yscale"]["kind"], "mercator_lat");
        assert_eq!(axes[5]["projection"], "geo");
        assert_eq!(
            axes[5]["series_2d"][0]["points"].as_array().unwrap().len(),
            2
        );
        assert!(html.contains("s.kind === \"logit\""));
        assert!(html.contains("s.kind === \"power\""));
        assert!(html.contains("s.kind === \"inverse\""));
        assert!(html.contains("s.kind === \"sine_lat\""));
        assert!(html.contains("s.kind === \"mercator_lat\""));

        for proj in [
            GeoProjection::WinkelTripel { center_lon: 0.0 },
            GeoProjection::NorthPolarLaea { center_lon: 0.0 },
            GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
            GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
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
                land_color: None,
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
                lon_label_sides: None,
                lat_label_sides: None,
                rotate_labels: false,
                lon_lines: None,
                lat_lines: None,
            };
            let ghtml = render_interactive_html(&gfig).unwrap();
            let gpayload = extract_json_payload(&ghtml);
            assert_eq!(gpayload["axes"][0]["projection"], "geo");
        }

        // Logicle biexponential scale interactive HTML + JSON metadata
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
        let lhtml = render_interactive_html(&lfig).unwrap();
        assert!(lhtml.contains("s.kind === \"logicle\""));
        assert!(lhtml.contains("kind === \"logicle\""));
        let lpayload = extract_json_payload(&lhtml);
        assert_eq!(lpayload["axes"][0]["xscale"]["kind"], "logicle");
        assert_eq!(lpayload["axes"][0]["yscale"]["kind"], "logicle");
    }

    #[test]
    fn wave_2_custom_cmap_theme_override_and_new_scales_html() {
        use plotato_core::{ScaleKind, ThemeOverride};

        let mut fig = FigureSpec::subplots(1, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;
        fig.custom_colormaps.insert(
            "custom_cm".to_string(),
            vec![[10, 20, 30, 255], [200, 100, 50, 255]],
        );
        fig.theme_override = Some(ThemeOverride {
            figure_facecolor: Some(Color::from_hex("#121820").unwrap()),
            ..Default::default()
        });

        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 4.0], Some("Exp"))
            .unwrap();
        fig.axes[0].config.xscale = ScaleKind::Exp {
            a: 2.0,
            b: 1.0,
            c: 1.0,
            inverse: false,
        };
        fig.axes[0].config.yscale = ScaleKind::Asinh { linear_width: 0.5 };

        fig.add_line(
            1,
            vec![0.0, 5.0, 15.0],
            vec![-10.0, 0.0, 10.0],
            Some("Cutoff"),
        )
        .unwrap();
        fig.axes[1].config.xscale = ScaleKind::Cutoff {
            thresholds: vec![1.0, 10.0],
            scales: vec![1.0, f64::INFINITY, 1.0],
        };
        fig.axes[1].config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 2.0,
            base: 10.0,
        };

        fig.axes[2].add_series(SeriesSpec::HexBin {
            x: vec![0.1, 0.2, 0.8, 0.9],
            y: vec![0.1, 0.3, 0.7, 0.9],
            gridsize: 3,
            colormap: "custom_cm_r".to_string(),
            vmin: None,
            vmax: None,
            norm: plotato_core::ColorNorm::Linear,
            alpha: 1.0,
            label: Some("Hex".to_string()),
            zorder: 1,
        });
        fig.axes[2].config.grid_minor_x = Some(true);

        let html = render_interactive_html(&fig).expect("Wave 2 interactive HTML should render");
        assert!(html.contains("#121820"));
        assert!(html.contains("s.kind === \"exp\""));
        assert!(html.contains("s.kind === \"cutoff\""));
        assert!(html.contains("s.kind === \"asinh\""));
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes[0]["xscale"]["kind"], "exp");
        assert_eq!(axes[0]["yscale"]["kind"], "asinh");
        assert_eq!(axes[1]["xscale"]["kind"], "cutoff");
        assert_eq!(axes[1]["yscale"]["kind"], "symlog");
        assert_eq!(axes[1]["yscale"]["linscale"], 2.0);
    }

    #[test]
    fn html_scopes_hatch_pattern_ids_per_figure() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0, 2.0],
            heights: vec![2.0, 4.0, 3.0],
            bottoms: None,
            width: 0.6,
            horizontal: false,
            category_labels: None,
            color: Color::from_hex("#3B82F6").unwrap(),
            edgecolor: Some(Color::from_hex("#1E3A8A").unwrap()),
            edgewidth: 0.8,
            alpha: 0.9,
            hatch: plotato_style::HatchPattern::Slash,
            label: Some("Hatched".to_string()),
            zorder: 1,
        });

        let html1 = render_interactive_html(&fig).expect("first hatched html");
        let html2 = render_interactive_html(&fig).expect("second hatched html");

        let uid1 = extract_json_payload(&html1)["container_id"]
            .as_str()
            .unwrap()
            .to_string();
        let uid2 = extract_json_payload(&html2)["container_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_ne!(uid1, uid2);

        for (html, uid) in [(&html1, &uid1), (&html2, &uid2)] {
            assert!(
                !html.contains("id=\"hatch-"),
                "unscoped hatch pattern id leaked into HTML"
            );
            assert!(
                !html.contains("url(#hatch-"),
                "unscoped hatch url(#...) reference leaked into HTML"
            );
            assert!(
                html.contains(&format!("id=\"{uid}-hatch-slash-")),
                "expected figure-scoped hatch pattern id for {uid}"
            );
            assert!(
                html.contains(&format!("url(#{uid}-hatch-slash-")),
                "expected figure-scoped hatch url reference for {uid}"
            );
        }
    }

    fn collect_all_html_ids(html: &str) -> Vec<String> {
        let mut ids = Vec::new();
        let bytes = html.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'<' {
                // Skip `<style>...</style>` and `<script>...</script>` bodies so we only inspect DOM/SVG elements
                if html[i..].starts_with("<style")
                    && let Some(end) = html[i..].find("</style>")
                {
                    i += end + "</style>".len();
                    continue;
                }
                if html[i..].starts_with("<script")
                    && let Some(gt) = html[i..].find('>')
                {
                    // Still inspect attributes on `<script ...>` itself (e.g. id="...-data")
                    let tag = &html[i..i + gt];
                    if let Some(id_pos) = tag.find(" id=\"") {
                        let rest = &tag[id_pos + 5..];
                        if let Some(q) = rest.find('"') {
                            ids.push(rest[..q].to_string());
                        }
                    }
                    if let Some(end) = html[i + gt..].find("</script>") {
                        i += gt + end + "</script>".len();
                        continue;
                    }
                }
                if let Some(gt) = html[i..].find('>') {
                    let tag = &html[i..i + gt];
                    let mut search = tag;
                    while let Some(id_pos) = search.find(" id=\"") {
                        let rest = &search[id_pos + 5..];
                        if let Some(q) = rest.find('"') {
                            ids.push(rest[..q].to_string());
                            search = &rest[q + 1..];
                        } else {
                            break;
                        }
                    }
                    i += gt + 1;
                    continue;
                }
            }
            i += 1;
        }
        ids
    }

    #[test]
    fn render_embed_html_is_portable_scoped_collision_free_and_theme_adaptive() {
        use std::collections::HashSet;

        let build_rich_fig = |dark: bool| {
            let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Portable Embed Test");
            if dark {
                fig.theme = Theme::dark();
            }
            fig.add_line(
                0,
                vec![0.0, 1.0, 2.0, 3.0],
                vec![1.0, 2.5, 1.8, 3.6],
                Some("Trend"),
            )
            .unwrap();
            fig.axes[0].add_series(SeriesSpec::Bar {
                positions: vec![0.0, 1.0, 2.0],
                heights: vec![1.0, 2.0, 1.5],
                bottoms: None,
                width: 0.5,
                horizontal: false,
                category_labels: None,
                color: Color::from_hex("#3B82F6").unwrap(),
                edgecolor: Some(Color::from_hex("#1E3A8A").unwrap()),
                edgewidth: 0.8,
                alpha: 0.85,
                hatch: plotato_style::HatchPattern::Slash,
                label: Some("Hatched Bars".to_string()),
                zorder: 1,
            });
            fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

            fig.axes[1].add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0, 2.0, 3.0],
                nrows: 2,
                ncols: 2,
                extent: None,
                colormap: "Viridis".to_string(),
                vmin: Some(0.0),
                vmax: Some(3.0),
                origin_lower: false,
                interpolation: plotato_core::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
            fig.add_colorbar(
                GuideTarget::Axes(1),
                Side::Right,
                "Viridis",
                0.0,
                3.0,
                Some("Val"),
            );
            fig
        };

        let fig_light = build_rich_fig(false);
        let fig_dark = build_rich_fig(true);

        let embed1 = render_embed_html(&fig_light).expect("light embed html");
        let layout_dark = solve_layout(&fig_dark).expect("dark layout");
        let embed2 = render_embed_html_with_layout(&fig_dark, &layout_dark)
            .expect("dark embed html with layout");

        for (embed, expected_theme) in [(&embed1, "auto"), (&embed2, "dark")] {
            let trimmed = embed.trim();
            let lower = embed.to_ascii_lowercase();

            // 1. Self-contained fragment with NO document wrapper
            assert!(!lower.contains("<!doctype"));
            assert!(!lower.contains("<html"));
            assert!(!lower.contains("<body"));
            assert!(trimmed.starts_with("<div class=\"plotato-embed\" id=\"plotato-embed-"));
            assert!(trimmed.ends_with("</div>"));
            assert!(embed.contains(&format!("data-plotato-theme=\"{expected_theme}\"")));

            // 2. Zero external CDN/network references
            assert!(!lower.contains("<script src="));
            assert!(!lower.contains("<link "));
            let without_svg_ns = lower.replace("xmlns=\"http://www.w3.org/2000/svg\"", "");
            assert!(!without_svg_ns.contains("http://"));
            assert!(!without_svg_ns.contains("https://"));

            // 3. Strictly scoped CSS: every selector inside <style>...</style> starts with #plotato-embed-{uid}
            let payload = extract_json_payload(embed);
            let uid = payload["container_id"].as_str().unwrap();
            let scope_prefix = format!("#plotato-embed-{uid}");
            assert!(embed.contains(&format!("id=\"plotato-embed-{uid}\"")));
            assert!(embed.contains(&format!("data-plotato-uid=\"{uid}\"")));

            let style_start = embed.find("<style>").expect("missing <style>") + "<style>".len();
            let style_end = embed[style_start..]
                .find("</style>")
                .expect("missing </style>")
                + style_start;
            let css = &embed[style_start..style_end];
            let mut rule_count = 0usize;
            for block in css.split('}') {
                let Some((selector_list, _body)) = block.split_once('{') else {
                    continue;
                };
                for selector in selector_list.split(',') {
                    let sel = selector.trim();
                    if sel.is_empty() {
                        continue;
                    }
                    rule_count += 1;
                    assert!(
                        sel.starts_with(&scope_prefix),
                        "CSS selector `{sel}` leaked outside `{scope_prefix}`"
                    );
                }
            }
            assert!(rule_count >= 10, "expected scoped CSS rules");

            // 4. Interactive toolbar & runtime controls
            assert!(embed.contains("data-mp-action=\"box-zoom\""));
            assert!(embed.contains("data-mp-action=\"crosshair\""));
            assert!(embed.contains("data-mp-action=\"reset\""));
            assert!(embed.contains("data-mp-action=\"download-svg\""));
            assert!(embed.contains("data-mp-action=\"download-png\""));
            assert!(embed.contains("data-mp-snap-dot=\"1\""));
            assert!(embed.contains("data-mp-zoom-box=\"1\""));
            assert!(embed.contains("data-mp-tooltip=\"1\""));
            assert!(embed.contains("toBlob"));
            assert!(embed.contains("image/png"));
            assert!(embed.contains("plotato.svg"));
            assert!(embed.contains("plotato.png"));

            // 5. No unscoped SVG IDs or url(#...) references
            assert!(!embed.contains("id=\"clip-ax-"));
            assert!(!embed.contains("url(#clip-ax-"));
            assert!(!embed.contains("id=\"cb-grad-"));
            assert!(!embed.contains("url(#cb-grad-"));
            assert!(!embed.contains("id=\"hatch-"));
            assert!(!embed.contains("url(#hatch-"));
        }

        // 6. Concatenating TWO embed fragments on one page must have ZERO duplicate id="..." collisions!
        let combined = format!("{embed1}\n{embed2}");
        let all_ids = collect_all_html_ids(&combined);
        assert!(
            all_ids.len() >= 10,
            "expected >= 10 IDs across two rich figures, got {}",
            all_ids.len()
        );
        let mut seen = HashSet::new();
        for id in &all_ids {
            assert!(
                seen.insert(id.as_str()),
                "duplicate HTML/SVG id `{id}` collided when embedding two figures on one page!"
            );
        }
    }

    #[test]
    fn bounded_clip_annotation_does_not_bleed_into_panel_or_next_axes() {
        use plotato_core::{AxesSpec, PanelSpec};

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // Axes 0: empty Cartesian axes with grid disabled AND an attached panel that HAS data
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.grid_x = Some(false);
        ax0.config.grid_y = Some(false);
        let mut panel = AxesSpec::new(200, ax0.cell);
        panel.add_line(
            vec![0.0, 1.0, 2.0],
            vec![1.0, 2.0, 1.5],
            Some("PanelSeries"),
            &Theme::ultraplot(),
        );
        ax0.panels.push(PanelSpec {
            side: Side::Top,
            width_pt: 28.0,
            pad_pt: 4.0,
            axes: Box::new(panel),
            share: false,
        });

        // Axes 1: populated Cartesian axes with two series
        fig.add_line(1, vec![0.0, 1.0, 2.0], vec![2.0, 4.0, 3.0], Some("Ax1A"))
            .unwrap();
        fig.add_line(1, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Ax1B"))
            .unwrap();

        let embed = render_embed_html(&fig).expect("embed html should render cleanly");
        // Axes 0 has no series/patches so it must NOT wrap axes 1 or panel 200 as axes 0
        assert!(!embed.contains("data-mp-zoom-layer=\"0\""));
        assert!(!embed.contains("data-mp-series-ax=\"0\""));
        // Panel 200 and Axes 1 must each have their own properly annotated zoom & series layers
        assert!(embed.contains("data-mp-zoom-layer=\"200\""));
        assert!(embed.contains("data-mp-series-ax=\"200\" data-mp-series-idx=\"0\""));
        assert!(embed.contains("data-mp-zoom-layer=\"1\""));
        assert!(embed.contains("data-mp-series-ax=\"1\" data-mp-series-idx=\"0\""));
        assert!(embed.contains("data-mp-series-ax=\"1\" data-mp-series-idx=\"1\""));
    }

    #[test]
    fn embed_html_exposes_streaming_delta_protocol_hook() {
        let mut fig = FigureSpec::subplots(1, 1);
        let mut reg = plotato_core::StreamRegistry::new();
        let sid = reg
            .register_stream(
                &mut fig,
                0,
                plotato_core::StreamConfig::single(64, Some(10.0)).with_label("Stream"),
            )
            .unwrap();
        reg.push_batch(sid, &[0.0, 1.0, 2.0], &[1.0, 2.0, 1.5])
            .unwrap();
        let delta = reg.take_frame_deltas(&mut fig, None).unwrap();
        assert_eq!(delta.protocol_version, 1);
        assert_eq!(delta.streams.len(), 1);

        let embed = render_embed_html(&fig).expect("embed html should render cleanly");
        assert!(embed.contains("__plotatoApplyStreamDelta"));
        assert!(embed.contains("data-mp-series-ax=\"0\" data-mp-series-idx=\"0\""));
    }
}
