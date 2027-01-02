use std::sync::Arc;

use plotato_core::geo_vectors::{BarbFlip, BarbIncrements};
use plotato_core::marks::{
    ArrowMark, BarbsMark, Ink, MarkSink, PieMark, QuiverMark, Role, ShapeStyle, StemMark,
    StreamPlotMark, StrokeJoin, lower_arrow, lower_barbs, lower_pie, lower_quiver, lower_stem,
    lower_streamplot,
};
use plotato_core::patch::{apply_json_patch_str, parse_json_pointer};
use plotato_core::scene3d::{Frame3D, flatten::flatten, lower::lower_layers};
use plotato_core::{
    AnnotationSpec, AxesProjection, Camera3D, ColorNorm, DisplayRect, FigureSpec, ImageCubeLayer,
    Interpolation, IsosurfaceLayer, LayerColor, LayerCommon, LayerSpec, MeshLayer, PatchSpec,
    PointsLayer, RasterPolicy, ScalarGrid3, ScalarMap, ScaleKind, Scene3DOptions, SeriesSpec,
    Shading, SliceAxis, SliceView, StepMode, VolumeLayer, VolumeMode, WireStyle,
};
use plotato_style::{Color, FontWeight, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme};

#[derive(Default)]
struct RecordingSink {
    segments: usize,
    markers: usize,
    polygons: usize,
    ellipses: usize,
    labels: usize,
    pie_wedges: usize,
    data_lines: usize,
}

impl MarkSink for RecordingSink {
    type S = f64;

    fn map(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        Some((10.0 + (x / 4.0) * 200.0, 10.0 + (1.0 - y / 4.0) * 150.0))
    }
    fn map_x(&self, x: f64) -> Option<f64> {
        x.is_finite().then_some(10.0 + (x / 4.0) * 200.0)
    }
    fn map_y(&self, y: f64) -> Option<f64> {
        y.is_finite().then_some(10.0 + (1.0 - y / 4.0) * 150.0)
    }
    fn axis_x(&self, frac: f64) -> f64 {
        10.0 + frac * 200.0
    }
    fn axis_y(&self, frac: f64) -> f64 {
        10.0 + (1.0 - frac) * 150.0
    }
    fn data_bounds(&self) -> ((f64, f64), (f64, f64)) {
        ((0.0, 4.0), (0.0, 4.0))
    }
    fn len(&self, pt: f64) -> f64 {
        pt
    }
    fn data_line(&mut self, _x: &[f64], _y: &[f64], _ink: Ink) {
        self.data_lines += 1;
    }
    fn segment(&mut self, _role: Role, _a: (f64, f64), _b: (f64, f64), _ink: Ink) {
        self.segments += 1;
    }
    fn marker(
        &mut self,
        _s: MarkerShape,
        _c: (f64, f64),
        _size_pt: f64,
        _fill: Color,
        _edge: Option<(Color, f64)>,
        _alpha: f32,
    ) {
        self.markers += 1;
    }
    fn hatched_rect(&mut self, _r: [f64; 4], _style: ShapeStyle) {
        self.polygons += 1;
    }
    fn band(&mut self, _top: &[(f64, f64)], _bot: &[(f64, f64)], _style: ShapeStyle) {
        self.polygons += 1;
    }
    fn polygon(&mut self, _pts: &[(f64, f64)], _style: ShapeStyle, _join: StrokeJoin) {
        self.polygons += 1;
    }
    fn ellipse(&mut self, _center: (f64, f64), _rx: f64, _ry: f64, _style: ShapeStyle) {
        self.ellipses += 1;
    }
    fn ref_line(&mut self, _a: (f64, f64), _b: (f64, f64), _ink: Ink, _style: LineStyle) {
        self.segments += 1;
    }
    fn label(
        &mut self,
        _text: &str,
        _x_pt: f64,
        _y_pt: f64,
        _font_size: f64,
        _weight: FontWeight,
        _color: Color,
        _align: TextAlign,
    ) {
        self.labels += 1;
    }
    fn pie_wedge(
        &mut self,
        _center: (f64, f64),
        _radius: f64,
        _a0: f64,
        _a1: f64,
        _full: bool,
        _fill: Color,
        _alpha: f32,
        _multi_slice: bool,
    ) {
        self.pie_wedges += 1;
    }
}

#[test]
fn marks_quiver_barbs_streamplot_pie_stem_and_arrow_lowering() {
    let fig = FigureSpec::subplots(1, 1);
    let theme = Theme::default();

    // 1. Quiver (auto scale + explicit scale + zero/NaN)
    let mut sink = RecordingSink::default();
    let q_auto = QuiverMark {
        x: &[0.5, 1.5, 2.5, 3.5],
        y: &[0.5, 1.5, 2.5, 3.5],
        u: &[1.0, 0.0, -0.5, f64::NAN],
        v: &[0.5, 0.0, 1.2, 0.3],
        color: Color::from_hex("#2563eb").unwrap(),
        scale: None,
        linewidth: 1.2,
        head_length: 8.0,
        head_width: 5.0,
        alpha: 0.9,
    };
    lower_quiver(&q_auto, &mut sink);
    let q_scaled = QuiverMark {
        scale: Some(2.0),
        ..q_auto
    };
    lower_quiver(&q_scaled, &mut sink);
    assert!(sink.segments >= 4 && sink.polygons >= 4);

    // 2. Barbs (calm, half, full, pennant, southern flip, colormap)
    let mut sink = RecordingSink::default();
    let b_inc = BarbIncrements {
        half: 5.0,
        full: 10.0,
        flag: 50.0,
    };
    let b_c = [1.0, 5.0, 18.0, 66.0, 27.0];
    let barbs = BarbsMark {
        x: &[0.5, 1.5, 2.5, 3.5, 2.0],
        y: &[1.0, 1.0, 2.0, 2.0, 3.0],
        u: &[0.5, 5.0, 15.0, 65.0, 25.0],
        v: &[0.5, 0.0, 10.0, 10.0, -10.0],
        color: Color::from_hex("#1e40af").unwrap(),
        length_pt: 18.0,
        linewidth: 1.0,
        alpha: 1.0,
        increments: Some(b_inc),
        flip_barb: Some(&BarbFlip::Uniform(true)),
        c_values: Some(&b_c),
        colormap: Some("Viridis"),
        vmin: Some(0.0),
        vmax: Some(70.0),
    };
    lower_barbs(&barbs, &fig, &ColorNorm::Linear, &mut sink).unwrap();
    assert!(sink.ellipses >= 1 && sink.polygons >= 1 && sink.segments >= 5);

    // 3. StreamPlot (colormap + variable linewidth field + vortex)
    let xs = vec![0.5, 1.5, 2.5, 3.5];
    let ys = vec![0.5, 1.5, 2.5, 3.5];
    let mut u = Vec::with_capacity(16);
    let mut v = Vec::with_capacity(16);
    let mut lw = Vec::with_capacity(16);
    for &yv in &ys {
        for &xv in &xs {
            let dx: f64 = xv - 2.0;
            let dy: f64 = yv - 2.0;
            u.push(-dy);
            v.push(dx);
            lw.push((dx * dx + dy * dy).sqrt() + 0.5);
        }
    }
    let mut sink = RecordingSink::default();
    let sp = StreamPlotMark {
        x: &xs,
        y: &ys,
        u: &u,
        v: &v,
        nrows: 4,
        ncols: 4,
        density: 1.2,
        density_y: None,
        color: Some(Color::from_hex("#0f766e").unwrap()),
        colormap: Some("Viridis"),
        vmin: Some(0.0),
        vmax: Some(3.0),
        linewidth: 1.2,
        linewidth_range: Some((0.6, 2.8)),
        linewidth_field: Some(&lw),
        arrow_size: 6.0,
        alpha: 0.9,
    };
    lower_streamplot(&sp, &fig, &ColorNorm::Linear, &theme, &mut sink).unwrap();
    assert!(sink.segments > 0 && sink.polygons > 0);

    // 4. Pie (explode, labels, show_pct, filtered zero) + single-slice full circle
    let mut sink = RecordingSink::default();
    let labels = vec!["A".into(), "B".into(), "C".into(), "Zero".into()];
    let colors = vec![
        Color::from_hex("#2563eb").unwrap(),
        Color::from_hex("#dc2626").unwrap(),
        Color::from_hex("#16a34a").unwrap(),
    ];
    let pie = PieMark {
        values: &[30.0, 20.0, 50.0, 0.0],
        labels: &labels,
        colors: &colors,
        explode: &[0.0, 0.12, 0.0, 0.0],
        start_angle_deg: 90.0,
        show_pct: true,
        alpha: 0.95,
    };
    lower_pie(&pie, &theme, &mut sink);
    assert_eq!(sink.pie_wedges, 3);
    assert!(sink.labels >= 3);

    // 5. Stem (baseline + NaN skipped)
    let mut sink = RecordingSink::default();
    let stem = StemMark {
        x: &[0.5, 1.5, 2.5, f64::NAN],
        y: &[1.0, 3.0, 0.5, 2.0],
        baseline: 0.5,
        line_color: Color::from_hex("#2563eb").unwrap(),
        marker_color: Color::from_hex("#dc2626").unwrap(),
        linewidth: 1.2,
        markersize: 5.0,
        alpha: 1.0,
    };
    lower_stem(&stem, &theme, &mut sink);
    assert_eq!(sink.markers, 3);
    assert!(sink.segments >= 4);

    // 6. Arrow (plain + text label + clip_text with rotation/align/valign/bold/italic)
    let mut sink = RecordingSink::default();
    for (text, clip_text, rot) in [
        (Some("Peak"), None, None),
        (None, Some("Clipped Label\nLine 2"), Some(25.0)),
        (Some("Straight"), Some("Box"), Some(0.0)),
    ] {
        let am = ArrowMark {
            x: 3.0,
            y: 3.2,
            xytext: [0.8, 0.8],
            text,
            color: Color::from_hex("#0f172a").unwrap(),
            linewidth: 1.4,
            head_length: 7.0,
            head_width: 4.5,
            font_size: Some(9.0),
            clip_text,
            clip_ha: Some(TextAlign::Center),
            clip_va: Some(TextVAlign::Center),
            clip_pad_pt: Some(2.0),
            clip_rotation_deg: rot,
            clip_bold: true,
            clip_italic: true,
            clip_linespacing: Some(1.2),
        };
        lower_arrow(&am, &theme, &mut sink);
    }
    assert!(sink.segments >= 3 && sink.polygons >= 3 && sink.labels >= 2);
}

#[test]
fn scene3d_lower_and_flatten_cover_all_five_layer_types_and_policies() {
    let fig = FigureSpec::subplots(1, 1);
    let cam = Camera3D::default();
    let frame = Frame3D::from_axes_bounds(
        cam,
        DisplayRect {
            x: 0.0,
            y: 0.0,
            width: 180.0,
            height: 140.0,
        },
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
        [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
        false,
        false,
    );

    let mesh_mapped = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.5],
            [0.5, 0.2, 1.0],
        ]),
        indices: Arc::from([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]]),
        normals: None,
        color: LayerColor::Mapped {
            values: Arc::from([0.0f32, 0.3, 0.7, 1.0]),
            map: ScalarMap::default(),
        },
        shading: Shading::Smooth,
        wireframe: Some(WireStyle {
            color: Color::BLACK,
            width_pt: 0.6,
            alpha: 0.8,
        }),
        common: LayerCommon {
            label: Some("Tet".into()),
            alpha: 0.9,
            zorder: 1,
        },
    });
    let mesh_pv = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([[0.1f32, 0.1, 0.1], [0.9, 0.1, 0.1], [0.5, 0.9, 0.2]]),
        indices: Arc::from([[0, 1, 2]]),
        normals: Some(Arc::from([[0.0f32, 0.0, 1.0]; 3])),
        color: LayerColor::PerVertex {
            colors: Arc::from([
                Color::from_hex("#ef4444").unwrap(),
                Color::from_hex("#22c55e").unwrap(),
                Color::from_hex("#3b82f6").unwrap(),
            ]),
        },
        shading: Shading::Flat,
        wireframe: None,
        common: LayerCommon::default(),
    });
    let pts = LayerSpec::Points(PointsLayer {
        positions: Arc::from([[0.2f32, 0.2, 0.2], [0.5, 0.5, 0.5], [0.8, 0.8, 0.8]]),
        color: LayerColor::Solid {
            color: Color::from_hex("#f59e0b").unwrap(),
        },
        radius_pt: 3.5,
        radii_pt: Some(Arc::from([2.0f32, 4.0, 6.0])),
        common: LayerCommon::default(),
    });

    let mut grid_vals = Vec::with_capacity(64);
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                let dx = x as f32 / 3.0 - 0.5;
                let dy = y as f32 / 3.0 - 0.5;
                let dz = z as f32 / 3.0 - 0.5;
                grid_vals.push(1.0 - (dx * dx + dy * dy + dz * dz).sqrt() * 2.0);
            }
        }
    }
    let grid = ScalarGrid3::from_vec(grid_vals, [4, 4, 4], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    assert!(grid.finite_range().is_some() && !grid.has_nan());

    let iso = LayerSpec::Isosurface(IsosurfaceLayer {
        data: grid.clone(),
        levels: vec![0.35],
        color: LayerColor::Mapped {
            values: Arc::from([0.35f32]),
            map: ScalarMap::default(),
        },
        shading: Shading::Smooth,
        common: LayerCommon::default(),
    });
    let vol = LayerSpec::Volume(VolumeLayer {
        data: grid,
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [0.5, 0.3], [1.0, 0.9]],
        mode: VolumeMode::Shaded,
        quality: 1.5,
        common: LayerCommon::default(),
    });

    let cube_data: Vec<f32> = (0..16).map(|i| i as f32 / 15.0).collect();
    let cube = LayerSpec::Cube(ImageCubeLayer {
        data: Arc::from(cube_data),
        dims: [1, 2, 2, 4],
        extent: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        view: SliceView {
            axis: SliceAxis::Z,
            index: 1,
            time: 0,
        },
        map: ScalarMap::default(),
        interpolation: Interpolation::Nearest,
        common: LayerCommon::default(),
    });

    let content_vec =
        lower_layers(&fig, &[&mesh_mapped, &mesh_pv, &pts, &iso, &cube], &frame).unwrap();
    assert!(!content_vec.meshes.is_empty());
    assert!(!content_vec.points.is_empty());
    assert!(!content_vec.lines.is_empty());

    let dl_vec = flatten(&content_vec, &frame, &Scene3DOptions::default(), "svg").unwrap();
    assert!(!dl_vec.commands.is_empty());

    let opts_always = Scene3DOptions {
        rasterize: RasterPolicy::Always,
        raster_dpi: 72.0,
        ..Scene3DOptions::default()
    };
    let dl_ras = flatten(&content_vec, &frame, &opts_always, "svg").unwrap();
    assert!(!dl_ras.commands.is_empty());

    let content_vol = lower_layers(&fig, &[&vol], &frame).unwrap();
    assert_eq!(content_vol.volumes.len(), 1);
    let opts_never = Scene3DOptions {
        rasterize: RasterPolicy::Never,
        ..Scene3DOptions::default()
    };
    assert!(flatten(&content_vol, &frame, &opts_never, "pdf").is_err());

    let opts_vol = Scene3DOptions {
        raster_dpi: 72.0,
        ..Scene3DOptions::default()
    };
    let dl_vol = flatten(&content_vol, &frame, &opts_vol, "svg").unwrap();
    assert!(!dl_vol.commands.is_empty());
}

#[test]
fn spec_validation_and_patch_error_paths() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((-1.0, 4.0));
    assert!(fig.validate().is_err());
    fig.size_in = Some((6.0, 4.0));
    fig.dpi = 0.0;
    assert!(fig.validate().is_err());
    fig.dpi = 100.0;

    fig.axes_mut(0).unwrap().config.xlim = Some((f64::INFINITY, 1.0));
    assert!(fig.validate().is_err());
    fig.axes_mut(0).unwrap().config.xlim = Some((f64::NAN, 1.0));
    assert!(fig.validate().is_err());
    fig.axes_mut(0).unwrap().config.xlim = None;

    fig.axes_mut(0).unwrap().series.push(SeriesSpec::Pie {
        values: vec![1.0, 2.0],
        labels: vec!["only_one".into()],
        colors: vec![],
        explode: vec![],
        start_angle_deg: 0.0,
        show_pct: false,
        alpha: 1.0,
        zorder: 0,
    });
    assert!(fig.validate().is_err());
    fig.axes_mut(0).unwrap().series.clear();

    fig.axes_mut(0)
        .unwrap()
        .series
        .push(SeriesSpec::StreamPlot {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0],
            v: vec![1.0, 2.0, 3.0, 4.0],
            nrows: 2,
            ncols: 2,
            density: 1.0,
            color: None,
            colormap: None,
            linewidth: 1.0,
            arrow_size: 5.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            density_y: None,
            linewidth_field: None,
        });
    assert!(fig.validate().is_err());
    fig.axes_mut(0).unwrap().series.clear();

    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Mesh3D {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            indices: vec![[0, 1, 5]],
            vertex_colors: None,
            face_color: Color::BLACK,
            alpha: 1.0,
            label: None,
        });
    }
    assert!(fig.validate().is_err());
    let ax = fig.axes_mut(0).unwrap();
    ax.series.clear();
    ax.projection = AxesProjection::Cartesian2D;

    ax.annotations.push(AnnotationSpec {
        text: "ok".into(),
        x: 0.5,
        y: 0.5,
        color: None,
        font_size: None,
        align: TextAlign::Center,
        valign: TextVAlign::Baseline,
        font_weight: FontWeight::Normal,
        italic: false,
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
    ax.patches.push(PatchSpec::Arrow {
        x: 1.0,
        y: 1.0,
        xytext: [0.0, 0.0],
        text: Some("go".into()),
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
        zorder: Some(2),
    });
    ax.series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0],
        y: vec![0.0, 1.0],
        color: Color::BLACK,
        linewidth: 1.0,
        linestyle: LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 4.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        label: Some("ok".into()),
        zorder: 1,
        step: StepMode::None,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    assert!(fig.validate().is_ok());

    assert_eq!(
        parse_json_pointer("/a~1b/c~0d").unwrap(),
        vec!["a/b", "c~d"]
    );
    assert!(parse_json_pointer("missing_leading_slash").is_err());

    let mut patched = fig.clone();
    apply_json_patch_str(
        &mut patched,
        r#"[
            {"op":"replace","path":"/suptitle","value":"Patched Title"},
            {"op":"test","path":"/suptitle","value":"Patched Title"},
            {"op":"copy","from":"/suptitle","path":"/axes/0/config/title"}
        ]"#,
    )
    .unwrap();
    assert_eq!(patched.suptitle.as_deref(), Some("Patched Title"));
    assert_eq!(
        patched.axes_ref(0).unwrap().config.title.as_deref(),
        Some("Patched Title")
    );

    assert!(
        fig.patched_candidate(r#"[{"op":"test","path":"/suptitle","value":"Wrong"}]"#)
            .is_err()
    );
    assert!(
        fig.patched_candidate(r#"[{"op":"remove","path":"/no_such_field"}]"#)
            .is_err()
    );
    let bad_dpi = fig
        .patched_candidate(r#"[{"op":"replace","path":"/dpi","value":-10.0}]"#)
        .unwrap();
    assert!(bad_dpi.validate().is_err());
    assert!(
        fig.patched_candidate(r#"[{"op":"bogus_op","path":"/dpi","value":100.0}]"#)
            .is_err()
    );
    let _ = ColorNorm::Linear;
}
