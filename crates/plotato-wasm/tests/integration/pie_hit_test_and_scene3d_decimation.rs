use plotato_core::{
    AxesProjection, BoxGroupData, Camera3D, ColorbarExtend, FigureSpec, GeoProjection,
    Interpolation, SeriesSpec, ViolinGroupData, ViolinSide,
};
use plotato_style::{Color, HatchPattern, MarkerShape};
use plotato_wasm::{
    JsonPatchOp, PlotatoEngine, apply_json_patch, hit_test, render_interactive_html,
};
use serde_json::json;

#[test]
fn hit_test_covers_pie_histogram_boxplot_violin_stem_image_quadmesh_contour() {
    let mut fig = FigureSpec::subplots(2, 4);
    fig.size_in = Some((12.0, 6.0));

    // 0: Pie
    fig.axes_mut(0).unwrap().series.push(SeriesSpec::Pie {
        values: vec![40.0, 35.0, 25.0],
        labels: vec!["SliceA".into(), "SliceB".into(), "SliceC".into()],
        colors: vec![
            Color::from_hex("#2563eb").unwrap(),
            Color::from_hex("#dc2626").unwrap(),
            Color::from_hex("#16a34a").unwrap(),
        ],
        explode: vec![0.0, 0.1, 0.0],
        start_angle_deg: 0.0,
        show_pct: true,
        alpha: 1.0,
        zorder: 1,
    });

    // 1: Histogram
    fig.axes_mut(1).unwrap().series.push(SeriesSpec::Histogram {
        values: vec![1.0, 1.2, 1.4, 2.0, 2.2, 2.4, 3.0, 3.5],
        bins: 4,
        range: Some((0.5, 4.0)),
        density: false,
        cumulative: false,
        horizontal: false,
        color: Color::from_hex("#2563eb").unwrap(),
        edgecolor: None,
        alpha: 0.9,
        label: Some("H".into()),
        hatch: HatchPattern::None,
        zorder: 1,
    });

    // 2: BoxPlot
    fig.axes_mut(2).unwrap().series.push(SeriesSpec::BoxPlot {
        positions: vec![1.0, 2.0],
        groups: vec![
            BoxGroupData {
                values: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                label: Some("G1".into()),
            },
            BoxGroupData {
                values: vec![2.0, 3.0, 4.0, 5.0, 6.0],
                label: Some("G2".into()),
            },
        ],
        width: 0.5,
        horizontal: false,
        show_fliers: true,
        show_means: true,
        color: Color::from_hex("#60a5fa").unwrap(),
        edgecolor: Color::BLACK,
        alpha: 0.9,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });

    // 3: ViolinPlot
    fig.axes_mut(3)
        .unwrap()
        .series
        .push(SeriesSpec::ViolinPlot {
            positions: vec![1.0],
            groups: vec![ViolinGroupData {
                values: vec![1.0, 2.0, 2.5, 3.0, 4.0],
                label: Some("V1".into()),
            }],
            width: 0.6,
            horizontal: false,
            side: ViolinSide::Both,
            show_box: true,
            show_median: true,
            color: Color::from_hex("#34d399").unwrap(),
            edgecolor: Color::BLACK,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });

    // 4: Stem + ErrorBar
    fig.axes_mut(4).unwrap().series.push(SeriesSpec::Stem {
        x: vec![0.0, 1.0, 2.0],
        y: vec![1.0, 3.0, 2.0],
        baseline: 0.0,
        line_color: Color::BLACK,
        marker_color: Color::from_hex("#dc2626").unwrap(),
        linewidth: 1.0,
        markersize: 5.0,
        alpha: 1.0,
        label: Some("St".into()),
        zorder: 1,
    });
    fig.axes_mut(4).unwrap().series.push(SeriesSpec::ErrorBar {
        x: vec![0.5, 1.5],
        y: vec![2.0, 2.5],
        xerr: None,
        yerr: Some(vec![0.3, 0.4]),
        xerr_low: None,
        yerr_low: Some(vec![0.3, 0.4]),
        color: Color::BLACK,
        ecolor: None,
        linewidth: 1.0,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: Some("Eb".into()),
        zorder: 2,
    });

    // 5: Image
    fig.axes_mut(5).unwrap().series.push(SeriesSpec::Image {
        data: vec![1.0, 2.0, 3.0, 4.0],
        nrows: 2,
        ncols: 2,
        extent: Some([0.0, 2.0, 0.0, 2.0]),
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(5.0),
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: Some("Im".into()),
        zorder: 0,
    });

    // 6: QuadMesh
    fig.axes_mut(6).unwrap().series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![10.0, 20.0, 30.0, 40.0],
        nrows: 2,
        ncols: 2,
        colormap: "Plasma".into(),
        vmin: None,
        vmax: None,
        edgecolor: None,
        linewidth: None,
        alpha: 1.0,
        label: Some("Qm".into()),
        zorder: 0,
    });

    // 7: Contour
    fig.axes_mut(7).unwrap().series.push(SeriesSpec::Contour {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.5, 1.0, 0.2, 0.8, 0.4, 0.1, 0.6, 0.9],
        nrows: 3,
        ncols: 3,
        levels: vec![0.3, 0.7],
        filled: true,
        extend: ColorbarExtend::Neither,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        linewidth: 1.0,
        linewidths: None,
        linestyles: None,
        alpha: 0.9,
        label: Some("Ct".into()),
        zorder: 0,
    });

    let engine = PlotatoEngine::from_spec(fig.clone()).unwrap();
    let layout = engine.layout();

    // Probe exact data_to_screen coordinates on each panel plus center offsets, and verify concrete MarkHit and engine.hit_test identities.
    let mut hit_kinds = std::collections::BTreeSet::new();
    let mut mark_axes = std::collections::BTreeSet::new();
    let mut engine_axes = std::collections::BTreeSet::new();
    let exact_probes: &[(usize, f64, f64)] = &[
        (1, 2.0, 1.5),
        (2, 1.0, 3.0),
        (3, 1.0, 2.5),
        (4, 1.0, 3.0),
        (4, 0.5, 2.0),
        (5, 1.0, 1.0),
        (6, 0.5, 0.5),
        (7, 1.0, 1.0),
    ];
    for &(ax_idx, dx, dy) in exact_probes {
        if let Some((px, py)) = engine.data_to_screen(ax_idx, dx, dy) {
            if let Some(eh) = engine.hit_test(px, py, Some(30.0)) {
                assert_eq!(eh.axes_id, ax_idx);
                engine_axes.insert(eh.axes_id);
            }
            if let Some(hit) = hit_test(&fig, layout, px, py, 30.0) {
                assert_eq!(hit.axes_id, ax_idx);
                assert!(hit.distance_px <= 30.0 + 1e-6);
                mark_axes.insert(hit.axes_id);
                hit_kinds.insert(hit.series_kind);
            }
        }
    }
    for (ax_idx, ax_l) in layout.axes.iter().enumerate() {
        let pb = ax_l.plot_box;
        for (fx, fy) in [(0.5, 0.5), (0.35, 0.45), (0.65, 0.55), (0.5, 0.75)] {
            let px = pb.x + pb.width * fx;
            let py = pb.y + pb.height * fy;
            if let Some(eh) = engine.hit_test(px, py, Some(20.0)) {
                assert_eq!(eh.axes_id, ax_idx);
                engine_axes.insert(eh.axes_id);
            }
            if let Some(hit) = hit_test(&fig, layout, px, py, 20.0) {
                assert_eq!(hit.axes_id, ax_idx);
                assert!(hit.distance_px <= 20.0 + 1e-6);
                mark_axes.insert(hit.axes_id);
                hit_kinds.insert(hit.series_kind);
            }
        }
    }
    assert_eq!(
        engine_axes.len(),
        8,
        "engine.hit_test must resolve every panel 0..8, got {engine_axes:?}"
    );
    assert_eq!(
        mark_axes,
        [0usize, 1, 4].into_iter().collect(),
        "expected mark hits on pie (0), histogram (1), and stem+errorbar (4) panels"
    );
    for expected_kind in ["pie", "histogram", "stem", "errorbar"] {
        assert!(
            hit_kinds.contains(expected_kind),
            "expected hit_test to resolve series kind {expected_kind:?}, got {hit_kinds:?}"
        );
    }
    // Pie panel specifically should hit a wedge near center + slight offset
    let pb0 = layout.axes[0].plot_box;
    let pie_hit = hit_test(
        &fig,
        layout,
        pb0.center_x() + 10.0,
        pb0.center_y() - 5.0,
        20.0,
    )
    .expect("pie panel should resolve a concrete wedge hit");
    assert_eq!(pie_hit.axes_id, 0);
    assert_eq!(pie_hit.series_index, 0);
    assert_eq!(pie_hit.series_kind, "pie");
    assert!(pie_hit.point_index < 3);
}

#[test]
fn html_scene3d_decimation_globe_and_wasm_patch_edges() {
    // 1. Dense 3D Mesh (> 42,000 triangles) triggers decimate_mesh_vertex_cluster & regular-grid detection
    let mut fig = FigureSpec::subplots(1, 2);
    fig.size_in = Some((10.0, 5.0));

    let side = 150usize; // 149*149*2 = 44,402 triangles
    let mut verts = Vec::with_capacity(side * side);
    for iy in 0..side {
        for ix in 0..side {
            let x = ix as f64 / (side - 1) as f64;
            let y = iy as f64 / (side - 1) as f64;
            let z = (x * 6.0).sin() * (y * 6.0).cos() * 0.3;
            verts.push([x, y, z]);
        }
    }
    let mut tris = Vec::with_capacity((side - 1) * (side - 1) * 2);
    for iy in 0..(side - 1) {
        for ix in 0..(side - 1) {
            let a = (iy * side + ix) as u32;
            let b = a + 1;
            let c = a + side as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Mesh3D {
            vertices: verts,
            indices: tris,
            vertex_colors: None,
            face_color: Color::from_hex("#38bdf8").unwrap(),
            alpha: 0.9,
            label: Some("DenseMesh".into()),
        });
    }

    // 2. Globe3D interactive HTML with scatter overlays
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#0ea5e9").unwrap(),
            land_color: Color::from_hex("#22c55e").unwrap(),
            show_borders: true,
            show_rivers: true,
        };
        ax.series.push(SeriesSpec::Scatter {
            x: vec![-74.0, 2.35, 139.7],
            y: vec![40.7, 48.85, 35.7],
            sizes: vec![24.0; 3],
            color: Color::from_hex("#ef4444").unwrap(),
            c_values: Some(vec![1.0, 2.0, 3.0]),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(4.0),
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("Cities".into()),
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
    }

    let html = render_interactive_html(&fig).unwrap();
    assert!(
        html.contains("<html")
            && html.contains("<svg")
            && html.contains("<path")
            && html.contains("__plotatoInitEmbed")
            && html.contains("application/json"),
        "HTML must contain full SVG geometry, interactive controller, and JSON scene payload"
    );
    // Extract and parse embedded JSON payload to verify Mesh3D decimation & Globe3D scene data.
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
    assert_eq!(axes.len(), 2);
    let mesh_series = axes[0]["series_3d"]
        .as_array()
        .expect("panel 0 series_3d array");
    assert!(!mesh_series.is_empty(), "expected Mesh3D in series_3d");
    let mesh_verts = mesh_series[0]["vertices"]
        .as_array()
        .expect("decimated mesh vertices");
    let prim_count = mesh_series[0]
        .get("tris")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .or_else(|| {
            mesh_series[0]
                .get("quads")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
        })
        .expect("decimated mesh must emit tris or quads");
    assert!(
        !mesh_verts.is_empty() && mesh_verts.len() < side * side,
        "Mesh3D vertices must be decimated below {} input vertices, got {}",
        side * side,
        mesh_verts.len()
    );
    assert!(
        prim_count > 0 && prim_count <= 12_000,
        "Mesh3D primitives must be decimated within 12,000 budget (from 44,402 tris), got {prim_count}"
    );
    assert!(
        !axes[1]["series_3d"].as_array().unwrap().is_empty(),
        "Globe3D panel must serialize non-empty series_3d scene data"
    );

    // 3. plotato-wasm JSON patch edge cases: array append "-", index insert/remove, move, copy, test, errors
    let doc = json!({"arr": [1, 2, 3], "obj": {"a~b": {"c/d": 10}}});
    let ops: Vec<JsonPatchOp> = serde_json::from_value(json!([
        {"op": "add", "path": "/arr/-", "value": 4},
        {"op": "add", "path": "/arr/1", "value": 99},
        {"op": "remove", "path": "/arr/0"},
        {"op": "copy", "from": "/obj/a~0b/c~1d", "path": "/copied"},
        {"op": "move", "from": "/copied", "path": "/moved"},
        {"op": "test", "path": "/moved", "value": 10}
    ]))
    .unwrap();
    let out = apply_json_patch(&doc, &ops).unwrap();
    assert_eq!(out["arr"], json!([99, 2, 3, 4]));
    assert_eq!(out["moved"], json!(10));

    for bad_ops in [
        json!([{"op":"replace","path":"/arr/99","value":1}]),
        json!([{"op":"test","path":"/moved","value":1}]),
        json!([{"op":"move","from":"/missing","path":"/x"}]),
        json!([{"op":"add","path":"no_slash","value":1}]),
    ] {
        let parsed: Vec<JsonPatchOp> = serde_json::from_value(bad_ops).unwrap();
        assert!(apply_json_patch(&doc, &parsed).is_err());
    }
    let _ = GeoProjection::Robinson;
}
