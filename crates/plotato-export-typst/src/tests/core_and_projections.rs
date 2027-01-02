use super::*;

#[test]
fn render_typst_strips_svg_text_and_emits_raw_latex_math() {
    let fig = build_scientific_figure();
    let typst_src = render_typst(&fig).expect("render_typst should succeed");

    assert!(typst_src.contains("#set page(width:"));
    assert!(typst_src.contains("image(bytes(\""));
    // Stripped vector SVG should contain zero `<text` elements.
    assert!(!typst_src.contains("<text "));
    assert!(!typst_src.contains("</text>"));

    // Typst native math translated from raw LaTeX
    assert!(typst_src.contains(r"$frac(partial u, partial t) = alpha nabla^2 u$"));
    assert!(typst_src.contains(r"$integral_0^infinity e^(-x^2) thin d x = frac(sqrt(pi), 2)$"));
    assert!(typst_src.contains(r"$10^(-3)$"));
    assert!(typst_src.contains(r"\#1 \[raw\]"));
    assert!(typst_src.contains(r"$x_(max)$"));
    assert!(typst_src.contains(r"$planck omega$"));
}

#[test]
fn compile_typst_pdf_svg_and_png_with_real_typst_cli() {
    if !typst_cli_available() {
        eprintln!("skipping Typst CLI compilation check: `typst` binary not found in PATH");
        return;
    }
    let fig = build_scientific_figure();

    let pdf = compile_typst_pdf(&fig).expect("typst PDF compilation should succeed");
    assert!(pdf.starts_with(b"%PDF-"), "expected valid PDF header");

    let svg = compile_typst_svg(&fig).expect("typst SVG compilation should succeed");
    assert!(svg.contains("<svg"), "expected valid SVG output");

    let png = compile_typst_png(&fig, 150.0).expect("typst PNG compilation should succeed");
    assert!(
        png.starts_with(b"\x89PNG\r\n\x1a\n"),
        "expected valid PNG header"
    );
}

#[test]
fn typst_backend_trait_returns_typst_output() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("y = x"))
        .unwrap();
    let backend = TypstBackend;
    assert_eq!(backend.kind(), BackendKind::Typst);
    assert_eq!(backend.name(), "typst");
    let out = backend
        .render(&fig, &RenderOptions::default())
        .expect("TypstBackend::render should succeed");
    assert!(matches!(out, RenderOutput::Typst(s) if s.contains("#set page(")));
}

#[test]
fn strip_svg_text_handles_normal_and_self_closing_tags() {
    let svg = "<svg><rect x=\"0\"/><text x=\"1\" y=\"2\">a > b</text>\n<text x=\"3\"/><circle r=\"1\"/></svg>";
    let stripped = strip_svg_text_elements(svg);
    assert_eq!(stripped, "<svg><rect x=\"0\"/><circle r=\"1\"/></svg>");
}

#[test]
fn compiles_polar_pie_3d_twin_and_arrow_labels_with_typst() {
    use plotato_core::{AxesSpec, Camera3D, GridCell, StepMode};

    let mut fig = FigureSpec::subplots(2, 2);

    // Panel 0: Twin-X + Arrow patch
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 4.0], None)
        .unwrap();
    let mut twin = AxesSpec::new(
        100,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    twin.series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![10.0, 20.0, 15.0],
        label: None,
        color: Color::from_hex("#c85a32").unwrap(),
        linewidth: 1.4,
        linestyle: LineStyle::Dashed,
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
    twin.set_ylabel(r"Twin $\sigma$");
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.twin_x = Some(Box::new(twin));
    ax0.patches.push(PatchSpec::Arrow {
        x: 1.0,
        y: 2.0,
        xytext: [0.4, 3.2],
        text: Some(r"Inflection $\nabla f = 0$".to_string()),
        color: Color::BLACK,
        linewidth: 1.0,
        head_length: 5.0,
        head_width: 3.0,
        font_size: Some(8.0),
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

    // Panel 1: Polar
    let ax1 = fig.axes_mut(1).unwrap();
    ax1.projection = AxesProjection::Polar;
    ax1.set_title(r"Polar $r(\theta)$");
    ax1.series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0, 3.0],
        y: vec![1.0, 2.0, 1.5, 2.5],
        label: None,
        color: Color::from_hex("#2b5b84").unwrap(),
        linewidth: 1.4,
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

    // Panel 2: Pie
    let ax2 = fig.axes_mut(2).unwrap();
    ax2.series.push(SeriesSpec::Pie {
        values: vec![40.0, 35.0, 25.0],
        labels: vec![r"$\alpha$".into(), r"$\beta$".into(), r"$\gamma$".into()],
        colors: vec![],
        explode: vec![0.0, 0.05, 0.0],
        start_angle_deg: 90.0,
        show_pct: true,
        alpha: 1.0,
        zorder: 1,
    });

    // Panel 3: 3D
    let ax3 = fig.axes_mut(3).unwrap();
    ax3.projection = AxesProjection::ThreeD(Camera3D::default());
    ax3.config.zlabel = Some(r"Height $z$".to_string());
    ax3.series.push(SeriesSpec::Line3D {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 0.5],
        z: vec![0.0, 0.5, 1.0],
        color: Color::from_hex("#2a7b76").unwrap(),
        linewidth: 1.5,
        alpha: 1.0,
        label: None,
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
    });

    let typst_src = render_typst(&fig).expect("render_typst multi-projection should succeed");
    assert!(typst_src.contains(r"$sigma$"));
    assert!(typst_src.contains(r"$nabla f = 0$"));
    assert!(typst_src.contains("40.0%"));
    assert!(typst_src.contains("180°"));
    assert!(typst_src.contains(r"$z$"));

    if typst_cli_available() {
        let pdf =
            compile_typst_pdf(&fig).expect("multi-projection typst PDF compile should succeed");
        assert!(pdf.starts_with(b"%PDF-"));
    }
}

#[test]
fn compiles_inset_secondary_axis_tricontour_and_barbs_with_typst() {
    use plotato_core::{AxesSpec, GridCell, InsetSpec, SecondaryAxisSpec};

    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // Axes 0: TriContour + InsetSpec + SecondaryAxisSpec (Top + Right)
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.set_title(r"Triangulated $\Phi(x,y)$")
        .set_xlabel(r"$x$ (m)")
        .set_ylabel(r"$y$ (m)");
    ax0.add_series(SeriesSpec::TriContour {
        x: vec![0.0, 2.0, 2.0, 0.0, 1.0],
        y: vec![0.0, 0.0, 2.0, 2.0, 1.0],
        z: vec![0.0, 0.5, 1.0, 0.5, 1.5],
        triangles: None,
        levels: vec![0.25, 0.75, 1.25],
        filled: true,
        colormap: "Viridis".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.5),
        linewidth: 0.8,
        alpha: 0.9,
        label: Some(r"$\Phi$".to_string()),
        zorder: 1,
    });
    ax0.config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Top,
        tick_values: vec![0.0, 1.0, 2.0],
        tick_labels: vec![r"$0$".into(), r"$\pi$".into(), r"$2\pi$".into()],
        label: Some(r"Phase $\theta$ (rad)".to_string()),
    });
    ax0.config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Right,
        tick_values: vec![0.0, 1.0, 2.0],
        tick_labels: vec!["273".into(), "300".into(), "327".into()],
        label: Some(r"Temp $T$ (K)".to_string()),
    });

    let mut inset_ax = AxesSpec::new(
        10,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    inset_ax
        .set_title(r"Zoom $\Delta$")
        .set_xlabel(r"$x_{\mathrm{in}}$")
        .set_ylabel(r"$y_{\mathrm{in}}$");
    inset_ax.config.xlim = Some((0.5, 1.5));
    inset_ax.config.ylim = Some((0.5, 1.5));
    inset_ax.series.push(SeriesSpec::Line {
        x: vec![0.5, 1.0, 1.5],
        y: vec![0.6, 1.4, 0.8],
        label: None,
        color: Color::from_hex("#c85a32").unwrap(),
        linewidth: 1.2,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::Circle,
        markersize: 3.0,
        alpha: 1.0,
        step: plotato_core::StepMode::None,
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
    ax0.insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.38, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::from_hex("#22252A").unwrap(),
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });

    // Axes 1: Barbs + SecondaryAxisSpec (Bottom + Left)
    let ax1 = fig.axes_mut(1).unwrap();
    ax1.set_title(r"Wind Barbs $\vec{u}$")
        .set_xlabel(r"Lon ($\degree$)")
        .set_ylabel(r"Lat ($\degree$)");
    ax1.add_series(SeriesSpec::Barbs {
        x: vec![0.0, 1.0, 2.0, 1.0],
        y: vec![0.0, 1.0, 0.5, 2.0],
        u: vec![10.0, -15.0, 25.0, 5.0],
        v: vec![5.0, 10.0, -10.0, 20.0],
        color: Color::from_hex("#2b5b84").unwrap(),
        length_pt: 12.0,
        linewidth: 0.9,
        alpha: 1.0,
        label: Some("Wind".to_string()),
        zorder: 1,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });
    ax1.config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Bottom,
        tick_values: vec![0.0, 1.0, 2.0],
        tick_labels: vec!["0 km".into(), "100 km".into(), "200 km".into()],
        label: Some(r"Distance $d$".to_string()),
    });
    ax1.config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Left,
        tick_values: vec![0.0, 1.0, 2.0],
        tick_labels: vec!["1013".into(), "950".into(), "850".into()],
        label: Some(r"Pressure $p$ (hPa)".to_string()),
    });

    let typst_src = render_typst(&fig).expect("render_typst v0.3.0 should succeed");
    // Secondary axis math labels & tick labels
    assert!(typst_src.contains(r"Phase $theta$ (rad)"));
    assert!(typst_src.contains(r"[$2 pi$]"));
    assert!(typst_src.contains(r"Temp $T$ (K)"));
    assert!(typst_src.contains(r"Distance $d$"));
    assert!(typst_src.contains(r"Pressure $p$ (hPa)"));
    // Inset title, xlabel, ylabel, and ticks emitted recursively
    assert!(typst_src.contains(r"Zoom $Delta$"));
    assert!(typst_src.contains(r#"[$x_("in")$]"#));
    assert!(typst_src.contains(r#"[$y_("in")$]"#));

    if typst_cli_available() {
        let pdf = compile_typst_pdf(&fig).expect("v0.3.0 typst PDF compile should succeed");
        assert!(pdf.starts_with(b"%PDF-"));
    }
}

#[test]
fn extra_titles_and_taylor_projection_render_in_typst() {
    let mut fig = FigureSpec::subplots(1, 2);
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.set_title("Center Title");
        ax0.config.ltitle = Some("LeftT".to_string());
        ax0.config.rtitle = Some("RightT".to_string());
        ax0.config.ultitle = Some("UL".to_string());
        ax0.config.lrtitle = Some("LR".to_string());
        ax0.add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 4.0,
            alpha: 1.0,
            step: plotato_core::StepMode::None,
            zorder: 0,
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
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(1.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        ax1.set_title("Taylor Diagram");
        ax1.add_series(SeriesSpec::Scatter {
            x: vec![0.8],
            y: vec![0.6],
            sizes: vec![20.0],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
        ax1.annotations.push(plotato_core::AnnotationSpec {
            text: "Model A".to_string(),
            x: 0.8,
            y: 0.65,
            in_axes_fraction: false,
            font_size: Some(8.0),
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
            clip_on: None,
            font_family: None,
        });
    }

    let typst_src = render_typst(&fig).expect("render_typst extra_titles + taylor should succeed");
    assert!(typst_src.contains("Center Title"));
    assert!(typst_src.contains("LeftT"));
    assert!(typst_src.contains("RightT"));
    assert!(typst_src.contains("UL"));
    assert!(typst_src.contains("LR"));
    assert!(typst_src.contains("Taylor Diagram"));
    assert!(typst_src.contains("Correlation"));
    assert!(typst_src.contains("Model A"));
}
