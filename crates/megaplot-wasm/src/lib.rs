//! WebAssembly bindings and zero-dependency standalone interactive HTML exporter.

pub mod html;

use megaplot_core::{
    AxesProjection, BackendKind, CoreError, FigureSpec, RenderBackend, RenderOptions, RenderOutput,
};
use megaplot_export_svg::{SvgError, render_svg};
use megaplot_layout::{LayoutError, solve_layout};
use megaplot_style::StyleError;
use thiserror::Error;

/// Standalone interactive HTML5 rendering backend implementing [`RenderBackend`].
#[derive(Debug, Default, Clone, Copy)]
pub struct HtmlBackend;

impl RenderBackend for HtmlBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Html
    }

    fn name(&self) -> &'static str {
        "MegaPlot Interactive HTML5"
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
}

/// Render a `FigureSpec` to a single self-contained, zero-dependency interactive HTML5 document.
pub fn render_interactive_html(spec: &FigureSpec) -> Result<String, WasmError> {
    html::render_interactive_html_impl(spec)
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
        AxesProjection::Cartesian2D | AxesProjection::Polar | AxesProjection::Geo { .. } => {
            return Err(WasmError::NotThreeD(axes_id));
        }
    }
    Ok(render_svg(&spec)?)
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::*;
    use wasm_bindgen::prelude::*;

    #[inline]
    fn to_js_err(err: WasmError) -> JsValue {
        JsValue::from_str(&err.to_string())
    }

    #[wasm_bindgen]
    pub fn render_svg_from_json(spec_json: &str) -> Result<String, JsValue> {
        render_svg_json(spec_json).map_err(to_js_err)
    }

    #[wasm_bindgen]
    pub fn render_interactive_html_from_json(spec_json: &str) -> Result<String, JsValue> {
        render_interactive_html_json(spec_json).map_err(to_js_err)
    }

    #[wasm_bindgen]
    pub fn solve_layout_json(spec_json: &str) -> Result<String, JsValue> {
        solve_layout_from_json(spec_json).map_err(to_js_err)
    }

    #[wasm_bindgen]
    pub fn orbit_3d_svg(
        spec_json: &str,
        axes_id: usize,
        elev_deg: f64,
        azim_deg: f64,
    ) -> Result<String, JsValue> {
        orbit_3d_svg_json(spec_json, axes_id, elev_deg, azim_deg).map_err(to_js_err)
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_api::*;

#[cfg(test)]
mod tests {
    use super::*;
    use megaplot_core::{
        AxesProjection, Camera3D, FigureSpec, GuideTarget, LegendLocation, ScaleKind, SeriesSpec,
        Side,
    };
    use megaplot_layout::LayoutResult;
    use megaplot_style::{Color, Theme};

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
        fig.add_bar(1, vec![0.0, 1.0, 2.0], vec![2.0, 5.0, 3.0], 0.6, Some("Bars"))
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
        use megaplot_core::BoxGroupData;
        let mut fig = FigureSpec::subplots(1, 3);
        fig.grid.share_x = megaplot_core::ShareMode::None;
        fig.grid.share_y = megaplot_core::ShareMode::None;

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
        use megaplot_core::ColorNorm;

        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = megaplot_core::ShareMode::None;
        fig.grid.share_y = megaplot_core::ShareMode::None;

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
        });

        fig.add_legend(GuideTarget::Axes(1), LegendLocation::UpperRight, None, None);

        let html = render_interactive_html(&fig).unwrap();
        let payload = extract_json_payload(&html);
        let axes = payload["axes"].as_array().unwrap();
        assert_eq!(axes.len(), 4);

        // HexBin hover points extracted
        assert_eq!(axes[0]["series_2d"].as_array().unwrap().len(), 1);
        assert!(!axes[0]["series_2d"][0]["points"].as_array().unwrap().is_empty());

        // Stem hover points extracted
        assert_eq!(axes[1]["series_2d"].as_array().unwrap().len(), 1);
        assert_eq!(axes[1]["series_2d"][0]["points"].as_array().unwrap().len(), 4);

        // Pie omits cartesian hover points
        assert_eq!(axes[2]["series_2d"].as_array().unwrap().len(), 0);

        // StreamPlot streamlines extracted
        assert_eq!(axes[3]["series_2d"].as_array().unwrap().len(), 1);
        assert!(!axes[3]["series_2d"][0]["points"].as_array().unwrap().is_empty());
    }

    #[test]
    fn polar_geo_twin_and_panels_interactive_html() {
        use megaplot_core::{AxesSpec, PanelSpec};
        use megaplot_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = megaplot_core::ShareMode::None;
        fig.grid.share_y = megaplot_core::ShareMode::None;

        // Axes 0: Polar + marginal top panel
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = AxesProjection::Polar;
        ax0.add_line(
            vec![0.0, 1.0, 2.0, 3.14],
            vec![0.5, 1.2, 0.9, 1.5],
            Some("Spiral"),
            &Theme::ultraplot(),
        );
        let mut top_panel = AxesSpec::new(200, ax0.cell);
        top_panel.add_line(vec![0.0, 1.0], vec![1.0, 2.0], Some("TopHist"), &Theme::ultraplot());
        ax0.panels.push(PanelSpec {
            side: Side::Top,
            width_pt: 28.0,
            pad_pt: 4.0,
            axes: Box::new(top_panel),
        });

        // Axes 1: Geo + twin_x
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(210, 230, 245, 255)),
            land_color: Some(Color::from_rgba8(230, 225, 210, 255)),
        };
        ax1.add_scatter(
            vec![-74.0, 2.35, 139.69],
            vec![40.71, 48.85, 35.68],
            Some("Cities"),
            &Theme::ultraplot(),
        );
        let mut twin = AxesSpec::new(201, ax1.cell);
        twin.add_line(vec![0.0, 1.0], vec![10.0, 20.0], Some("Twin"), &Theme::ultraplot());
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
        assert_eq!(axes[1]["series_2d"][0]["points"].as_array().unwrap().len(), 3);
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
        use megaplot_core::{AxesSpec, PatchSpec};

        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.add_line(vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Primary A"), &Theme::ultraplot());
        ax.add_line(vec![0.0, 1.0, 2.0], vec![2.0, 1.0, 4.0], Some("Primary B"), &Theme::ultraplot());
        ax.patches.push(PatchSpec::HLine {
            y: 2.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::rgb(0.4, 0.4, 0.4),
            linewidth: 0.8,
            linestyle: megaplot_style::LineStyle::Dashed,
            alpha: 0.8,
            label: None,
        });

        let mut tx = AxesSpec::new(101, ax.cell);
        tx.add_line(vec![0.0, 1.0, 2.0], vec![10.0, 30.0, 20.0], Some("Right Y"), &Theme::ultraplot());
        ax.twin_x = Some(Box::new(tx));

        let mut ty = AxesSpec::new(102, ax.cell);
        ty.add_line(vec![100.0, 200.0, 300.0], vec![1.5, 2.5, 3.5], Some("Top X"), &Theme::ultraplot());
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
                marker: megaplot_style::MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.5,
                alpha: 1.0,
                label: Some("Stations".to_string()),
                zorder: 2,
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
}
