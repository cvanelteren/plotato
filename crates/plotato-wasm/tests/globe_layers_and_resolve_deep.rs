use std::sync::Arc;

use plotato_core::{
    AxesProjection, Camera3D, ColorbarExtend, FigureSpec, GeoProjection, Interpolation,
    IsosurfaceLayer, LayerColor, LayerCommon, LayerSpec, MeshLayer, PatchSpec, PointsLayer,
    ScalarGrid3, ScalarMap, SeriesSpec, Shading, StepMode, WireStyle,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};
use plotato_wasm::{PlotatoEngine, hit_test, render_interactive_html};

#[test]
fn globe3d_and_scene3d_layers_html_and_multi_projection_hit_resolve() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((12.0, 9.0));

    // 0: Globe3D with Line, Scatter, Contour, GeoRaster, Quiver, Barbs, Polygon
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#0284c7").unwrap(),
            land_color: Color::from_hex("#16a34a").unwrap(),
            show_borders: true,
            show_rivers: true,
        };
        ax.series.push(SeriesSpec::Line {
            x: vec![-74.0, -30.0, 2.35, 139.7],
            y: vec![40.7, 45.0, 48.85, 35.7],
            color: Color::from_hex("#facc15").unwrap(),
            linewidth: 1.6,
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
            label: Some("Flight".into()),
            zorder: 3,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![-60.0, 0.0, 60.0],
            y: vec![-30.0, 0.0, 30.0],
            z: vec![0.1, 0.5, 0.9, 0.3, 0.8, 0.4, 0.2, 0.6, 0.7],
            nrows: 3,
            ncols: 3,
            levels: vec![0.3, 0.6],
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: "Plasma".into(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::GeoRaster {
            values: vec![1.0, 2.0, 3.0, 4.0],
            rgba: None,
            nrows: 2,
            ncols: 2,
            x_bounds: (-60.0, 60.0),
            y_bounds: (-30.0, 30.0),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(5.0),
            interpolation: Interpolation::Bilinear,
            alpha: 0.6,
            label: None,
            zorder: 1,
            source_crs: None,
            affine: None,
        });
        ax.series.push(SeriesSpec::Quiver {
            x: vec![-20.0, 20.0],
            y: vec![10.0, -10.0],
            u: vec![8.0, -6.0],
            v: vec![4.0, 7.0],
            color: Color::WHITE,
            scale: None,
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 4,
        });
        ax.patches.push(PatchSpec::Polygon {
            points: vec![[-15.0, -10.0], [15.0, -10.0], [15.0, 10.0], [-15.0, 10.0]],
            facecolor: Color::from_hex("#f97316").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: Some(5),
            exclude_from_bounds: false,
        });
    }

    // 1: 3D axes with Surface3D (vertex_colors + wireframe), LayerSpec::Mesh/Points/Isosurface
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.1, 0.5, 0.4, 0.9],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            wireframe: true,
            alpha: 0.9,
            label: Some("Drape".into()),
            vertex_colors: Some(vec![
                Color::from_hex("#ef4444").unwrap(),
                Color::from_hex("#22c55e").unwrap(),
                Color::from_hex("#3b82f6").unwrap(),
                Color::from_hex("#eab308").unwrap(),
            ]),
        });
        let grid = ScalarGrid3::from_vec(
            vec![
                0.0, 0.2, 0.4, 0.6, 0.3, 0.9, 0.8, 0.2, 0.1, 0.5, 0.7, 0.3, 0.0, 0.2, 0.3, 0.1,
                0.2, 0.6, 0.5, 0.1, 0.4, 1.0, 0.9, 0.3, 0.3, 0.8, 0.6, 0.2, 0.1, 0.3, 0.2, 0.0,
                0.1, 0.3, 0.2, 0.0, 0.2, 0.7, 0.5, 0.1, 0.1, 0.4, 0.3, 0.1, 0.0, 0.1, 0.1, 0.0,
                0.0, 0.1, 0.1, 0.0, 0.1, 0.2, 0.2, 0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            [4, 4, 4],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        );
        ax.series
            .push(SeriesSpec::Layer(Box::new(LayerSpec::Mesh(MeshLayer {
                positions: Arc::from([[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.6]]),
                indices: Arc::from([[0, 1, 2]]),
                normals: None,
                color: LayerColor::Solid {
                    color: Color::from_hex("#a855f7").unwrap(),
                },
                shading: Shading::Flat,
                wireframe: Some(WireStyle {
                    color: Color::BLACK,
                    width_pt: 0.7,
                    alpha: 0.8,
                }),
                common: LayerCommon::default(),
            }))));
        ax.series.push(SeriesSpec::Layer(Box::new(LayerSpec::Points(
            PointsLayer {
                positions: Arc::from([[0.2f32, 0.3, 0.4], [0.7, 0.6, 0.8]]),
                color: LayerColor::Mapped {
                    values: Arc::from([0.2f32, 0.8]),
                    map: ScalarMap::default(),
                },
                radius_pt: 3.0,
                radii_pt: None,
                common: LayerCommon::default(),
            },
        ))));
        ax.series
            .push(SeriesSpec::Layer(Box::new(LayerSpec::Isosurface(
                IsosurfaceLayer {
                    data: grid,
                    levels: vec![0.45],
                    color: LayerColor::Solid {
                        color: Color::from_hex("#14b8a6").unwrap(),
                    },
                    shading: Shading::Smooth,
                    common: LayerCommon::default(),
                },
            ))));
    }

    // 2: Taylor diagram for hit-test resolution
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![],
            theta_unit: None,
            corr_label: None,
        };
        ax.series.push(SeriesSpec::Scatter {
            x: vec![0.9, 0.75],
            y: vec![1.1, 1.3],
            sizes: vec![28.0; 2],
            color: Color::from_hex("#2563eb").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("M".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
    }

    // 3: Geo Robinson for hit-test & unproject
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Robinson);
        ax.series.push(SeriesSpec::Scatter {
            x: vec![0.0, 20.0, -30.0],
            y: vec![0.0, 30.0, -15.0],
            sizes: vec![30.0; 3],
            color: Color::from_hex("#dc2626").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("Loc".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
    }

    let html = render_interactive_html(&fig).unwrap();
    assert!(
        html.contains("<html")
            && html.contains("<svg")
            && (html.contains("<path") || html.contains("<circle") || html.contains("<polygon"))
            && html.contains("__plotatoInitEmbed")
            && html.contains("application/json"),
        "HTML must embed rendered SVG geometry, JS controller, and JSON scene payload"
    );
    let json_start = html
        .find("<script type=\"application/json\"")
        .and_then(|i| html[i..].find('>').map(|j| i + j + 1))
        .expect("missing embedded application/json payload");
    let json_end = html[json_start..]
        .find("</script>")
        .map(|j| json_start + j)
        .expect("unclosed application/json script");
    let payload: serde_json::Value =
        serde_json::from_str(&html[json_start..json_end]).expect("valid embedded payload JSON");
    let axes = payload["axes"].as_array().expect("payload.axes array");
    assert_eq!(axes.len(), 4);
    assert!(
        !axes[0]["series_3d"].as_array().unwrap().is_empty(),
        "Globe3D panel must emit non-empty 3D scene layers"
    );
    assert!(
        axes[1]["series_3d"].as_array().unwrap().len() >= 3,
        "3D panel must serialize Surface3D + Mesh/Points/Isosurface layers"
    );

    let eng = PlotatoEngine::from_spec(fig.clone()).unwrap();
    let lay = eng.layout();
    // Resolve concrete marks at exact projected screen coordinates for Taylor (panel 2) and Geo (panel 3).
    let pb2 = lay.axes[2].plot_box;
    let taylor_hit = eng.hit_test(pb2.center_x(), pb2.center_y(), Some(40.0));
    assert!(
        taylor_hit.as_ref().is_some_and(|h| h.axes_id == 2),
        "expected Taylor panel hit on axes 2, got {taylor_hit:?}"
    );
    let (geo_sx, geo_sy) = eng.data_to_screen(3, 0.0, 0.0).unwrap();
    let geo_mark = hit_test(&fig, lay, geo_sx, geo_sy, 24.0)
        .expect("Geo Robinson scatter point at (0, 0) must resolve a concrete MarkHit");
    assert_eq!(geo_mark.axes_id, 3);
    assert_eq!(geo_mark.series_kind, "scatter");
    assert_eq!(geo_mark.point_index, 0);
    assert_eq!(geo_mark.series_label.as_deref(), Some("Loc"));
}
