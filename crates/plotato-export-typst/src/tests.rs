use super::*;
use plotato_core::{
    AnnotationSpec, AxesProjection, GuideSpec, GuideTarget, LegendEntry, LegendLocation,
    LegendSwatchKind, PatchSpec, SeriesSpec, Side, TextMode,
};
use plotato_style::{Color, LineStyle, MarkerShape, TextAlign};

fn build_scientific_figure() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle(
        r"Diffusion & Gaussian: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$",
    );

    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![1.0, 0.3679, 0.1353, 0.0498],
        Some(r"$e^{-x^2}$ decay"),
    )
    .unwrap();
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.set_title(r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$")
        .set_xlabel(r"Time $t$ ($\mu\text{s}$)")
        .set_ylabel(r"Flux $\frac{\partial u}{\partial t}$");
    ax0.config.tick_rotation_x = -30.0;
    ax0.add_annotation(AnnotationSpec {
        text: r"Peak: $10^{-3}$ & #1 [raw]".to_string(),
        x: 0.5,
        y: 0.75,
        in_axes_fraction: true,
        color: None,
        font_size: Some(8.0),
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
    });

    fig.axes_mut(1).unwrap().series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![0.1, 0.4, 0.7, 1.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 1,
    });
    fig.axes_mut(1)
        .unwrap()
        .set_title(r"Field $\Delta\Omega$ ($\hbar\omega$)")
        .set_xlabel(r"$x_{max}$ (m)")
        .set_ylabel(r"$y$ (m)");

    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(1),
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some(r"Intensity ($\mathrm{W/m^2}$)".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: plotato_core::ColorbarExtend::Neither,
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

    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperRight,
        entries: vec![LegendEntry {
            label: r"$\alpha = 10^{-3}$".to_string(),
            color: Color::from_hex("#2b5b84").unwrap(),
            kind: LegendSwatchKind::Line {
                linewidth: 1.45,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
            },
            markersize: None,
            edgecolor: None,
            hatch: None,
            markerfacecolor: None,
            markeredgewidth: None,
            text_color: None,
            entry_id: None,
            source: None,
        }],
        title: Some(r"Params ($\mathbf{k}$)".to_string()),
        ncols: None,
        frameon: None,
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: plotato_core::GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    fig
}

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

fn typst_cli_available() -> bool {
    Command::new("typst")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
        || Command::new("/usr/bin/typst")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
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

#[test]
fn wave_b_new_scales_and_geo_projections_typst() {
    use plotato_core::ScaleKind;
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(2, 3);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    fig.add_line(
        0,
        vec![0.05, 0.25, 0.5, 0.75, 0.95],
        vec![0.1, 0.3, 0.5, 0.7, 0.9],
        None,
    )
    .unwrap();
    fig.axes[0].config.xscale = ScaleKind::Logit;
    fig.axes[0].config.yscale = ScaleKind::Logit;

    fig.add_line(
        1,
        vec![-9.0, -4.0, 0.0, 4.0, 9.0],
        vec![0.0, 1.0, 4.0, 9.0, 16.0],
        None,
    )
    .unwrap();
    fig.axes[1].config.xscale = ScaleKind::Power {
        gamma: 0.5,
        inverse: false,
    };

    fig.add_line(2, vec![1.0, 2.0, 5.0, 10.0], vec![1.0, 2.0, 4.0, 8.0], None)
        .unwrap();
    fig.axes[2].config.xscale = ScaleKind::Inverse;

    fig.add_line(3, vec![0.0, 1.0, 2.0], vec![-60.0, 0.0, 60.0], None)
        .unwrap();
    fig.axes[3].config.yscale = ScaleKind::SineLat;

    fig.add_line(4, vec![0.0, 1.0, 2.0], vec![-70.0, 0.0, 70.0], None)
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

    let typst_src = render_typst(&fig).expect("Typst with new ScaleKinds should render");
    assert!(typst_src.contains("#set page("));

    for proj in [
        GeoProjection::WinkelTripel { center_lon: 0.0 },
        GeoProjection::NorthPolarLaea { center_lon: 0.0 },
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
        let gtyp = render_typst(&gfig).expect("Typst with new GeoProjection should render");
        assert!(gtyp.contains("#set page("));
    }

    // Logicle biexponential scale Typst rendering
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
    let ltyp = render_typst(&lfig).expect("Typst with Logicle scale should render");
    assert!(ltyp.contains("#set page("));
}

#[test]
fn wave_2_custom_cmap_theme_override_scales_and_per_axis_ticks_typst() {
    use plotato_core::{ColorNorm, ColorbarExtend, GuideSpec, ScaleKind, ThemeOverride};
    use plotato_style::TickDirection;

    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;
    fig.custom_colormaps.insert(
        "custom_duo".to_string(),
        vec![[255, 0, 0, 255], [0, 255, 0, 255]],
    );
    fig.theme_override = Some(ThemeOverride {
        font_size: Some(11.0),
        tick_label_size: Some(9.5),
        ..Default::default()
    });

    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 4.0], None)
        .unwrap();
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.config.xscale = ScaleKind::Exp {
        a: 2.0,
        b: 1.0,
        c: 1.0,
        inverse: false,
    };
    ax0.config.yscale = ScaleKind::Asinh { linear_width: 1.0 };
    ax0.config.x_tick_loc = Some(Side::Top);
    ax0.config.y_tick_loc = Some(Side::Right);
    ax0.config.tick_dir_x = Some(TickDirection::In);
    ax0.config.tick_rotation_y = 30.0;
    ax0.config.tick_label_size_x = Some(10.5);
    ax0.add_annotation(AnnotationSpec {
        text: "Tilted".to_string(),
        x: 0.5,
        y: 0.5,
        color: None,
        font_size: None,
        align: TextAlign::Center,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg: 25.0,
        border_color: Some(Color::WHITE),
        border_width: 1.5,
        bbox_facecolor: Some(Color::from_hex("#f0f0f0").unwrap()),
        bbox_edgecolor: None,
        bbox_pad: 2.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
    });

    fig.axes_mut(1).unwrap().add_series(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![1.0, 2.0, 3.0, 4.0],
        nrows: 2,
        ncols: 2,
        colormap: "custom_duo".to_string(),
        vmin: Some(0.0),
        vmax: Some(5.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 1,
    });
    fig.axes_mut(1).unwrap().config.xscale = ScaleKind::Cutoff {
        thresholds: vec![0.5, 1.5],
        scales: vec![1.0, 2.0, 1.0],
    };
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(1),
        side: Side::Right,
        colormap: "custom_duo".to_string(),
        vmin: 0.0,
        vmax: 5.0,
        label: Some("Custom".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: Some(ColorNorm::Discrete {
            boundaries: vec![0.0, 2.0, 5.0],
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

    let typst_src = render_typst(&fig).expect("Wave 2 Typst should render");
    assert!(typst_src.contains("size: 11.00pt"));
    assert!(typst_src.contains("Tilted"));
    assert!(typst_src.contains("25.00"));
    assert!(typst_src.contains("30.00"));
    assert!(typst_src.contains("10.50pt"));
}

#[test]
fn typst_escapes_math_quotes_and_line_start_block_markup_end_to_end() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.set_title("= Heading with $5\"$")
        .set_xlabel("- item")
        .set_ylabel("+ value");
    ax.add_annotation(plotato_core::AnnotationSpec {
        text: "/ term: desc".to_string(),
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
        clip_on: None,
    });

    let typst_src = render_typst(&fig).expect("Typst source should render");
    assert!(typst_src.contains(r#"[\= Heading with $5\"$]"#));
    assert!(typst_src.contains(r"[\- item]"));
    assert!(typst_src.contains(r"[\+ value]"));
    assert!(typst_src.contains(r"[\/ term: desc]"));

    // If system `typst` binary is installed, verify the generated source actually compiles!
    if std::process::Command::new("typst")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let svg =
            compile_typst_svg(&fig).expect("Typst source with $5\"$ and block markup must compile");
        assert!(svg.contains("<svg"));
    }
}

#[test]
fn text_mode_typst_plain_and_mhchem_compile_with_typst_cli() {
    // 1. TextMode::Typst with raw Typst markup, custom preamble macro, custom font family,
    //    explicit xticklabels with Typst markup, auto numeric y-ticks, italic annotation, and bbox.
    let mut fig = FigureSpec::subplots(1, 1)
        .with_text_mode(TextMode::Typst)
        .with_typst_preamble("#let badge(x) = box(fill: luma(230), inset: 2pt, radius: 2pt)[#x]")
        .with_suptitle("#text(fill: blue)[*Typst Mode* #badge[v1]]");
    fig.theme.font_families = vec!["DejaVu Serif".to_string(), "serif".to_string()];

    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0],
        vec![0.5, 2.0, 1.2],
        Some("#text(fill: red)[*Peak*] #super[2]"),
    )
    .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.set_title("$x_t = frac(a + b, c) + sum_(i=1)^n alpha_i$")
        .set_xlabel("Phase $phi$ (#sub[0])")
        .set_ylabel("Response $y$");
    ax.config.xticks = Some(vec![0.0, 1.0, 2.0]);
    ax.config.xticklabels = Some(vec![
        "#text(fill: blue)[$t_0$]".to_string(),
        "*Mid*".to_string(),
        "$t_1$".to_string(),
    ]);
    ax.add_annotation(AnnotationSpec {
        text: "#text(fill: red)[*Peak*]".to_string(),
        x: 0.5,
        y: 0.7,
        in_axes_fraction: true,
        color: None,
        font_size: Some(9.0),
        align: TextAlign::Center,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(Color::from_hex("#FFF8DC").unwrap()),
        bbox_edgecolor: Some(Color::BLACK),
        bbox_pad: 3.0,
        bbox_radius_pt: Some(2.0),
        bbox_linewidth: Some(0.8),
        italic: true,
        clip_on: None,
    });
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperRight,
        None,
        Some("*Legend*"),
    );

    let typst_src = render_typst(&fig).expect("TextMode::Typst should render");
    assert!(typst_src.contains("#set text(font: (\"DejaVu Serif\""));
    assert!(typst_src.contains("#let badge(x) ="));
    assert!(typst_src.contains("[#text(fill: blue)[*Typst Mode* #badge[v1]]]"));
    assert!(typst_src.contains("[$x_t = frac(a + b, c) + sum_(i=1)^n alpha_i$]"));
    assert!(typst_src.contains("[#text(fill: red)[*Peak*] #super[2]]"));
    assert!(typst_src.contains("[#text(fill: blue)[$t_0$]]"));
    assert!(typst_src.contains("[*Mid*]"));
    // Italic annotation uses `#text(style: "italic")[...]`, NOT `#emph[...]`
    assert!(typst_src.contains("#text(style: \"italic\")[#text(fill: red)[*Peak*]]"));
    assert!(!typst_src.contains("#emph["));
    // Vector bbox rect is preserved inside embedded SVG
    assert!(typst_src.contains("#fff8dc") || typst_src.contains("#FFF8DC"));

    // 2. TextMode::Plain with literal `$5 to $10` and `#tag`
    let mut fig_plain = FigureSpec::subplots(1, 1)
        .with_text_mode(TextMode::Plain)
        .with_suptitle("Cost: $5 to $10 #tag *raw*");
    fig_plain
        .add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("Item $1"))
        .unwrap();
    let plain_src = render_typst(&fig_plain).expect("TextMode::Plain should render");
    assert!(plain_src.contains(r##"[#("Cost: $5 to $10 #tag *raw*")]"##));

    // 3. TextMode::MathText with `\ce{H2O}` and reaction
    let mut fig_chem =
        FigureSpec::subplots(1, 1).with_suptitle(r"Reaction: $\ce{2 H2 + O2 -> 2 H2O}$");
    fig_chem
        .add_line(
            0,
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            Some(r"\ce{H2O} + \ce{Fe^{3+}}"),
        )
        .unwrap();
    fig_chem
        .axes_mut(0)
        .unwrap()
        .set_title(r"Water: $\ce{H2O}$ & $\ce{SO4^{2-}}$");
    let chem_src = render_typst(&fig_chem).expect("MathText with \\ce should render");
    assert!(chem_src.contains(r#""H"_2 "O""#));

    // Live compile ALL three with system `typst` CLI to PDF, SVG, and PNG!
    if std::process::Command::new("typst")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        for (name, spec_ref) in [
            ("typst_mode", &fig),
            ("plain_mode", &fig_plain),
            ("mhchem_mathtext", &fig_chem),
        ] {
            let pdf = compile_typst_pdf(spec_ref)
                .unwrap_or_else(|e| panic!("{name} compile_typst_pdf failed: {e}"));
            assert!(pdf.starts_with(b"%PDF-"), "{name} PDF header");

            let svg = compile_typst_svg(spec_ref)
                .unwrap_or_else(|e| panic!("{name} compile_typst_svg failed: {e}"));
            assert!(svg.contains("<svg"), "{name} SVG root");

            let png = compile_typst_png(spec_ref, 120.0)
                .unwrap_or_else(|e| panic!("{name} compile_typst_png failed: {e}"));
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "{name} PNG header");
        }
    }
}

#[test]
fn legend_text_colors_reach_typst_labels() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Alpha"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Beta"))
        .unwrap();
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    let base = render_typst(&fig).unwrap();
    assert!(!base.contains("#FF00AA") && !base.contains("#00AABB"));
    if let Some(GuideSpec::Legend {
        entries,
        label_color,
        ..
    }) = fig.guides.last_mut()
    {
        *label_color = Some(Color::from_hex("#ff00aa").unwrap());
        entries[1].text_color = Some(Color::from_hex("#00aabb").unwrap());
    }
    let out = render_typst(&fig).unwrap();
    assert!(out.contains("rgb(\"#FF00AA"), "legend label_color missing");
    assert!(out.contains("rgb(\"#00AABB"), "entry text_color missing");
}

#[test]
fn issue_95_tick_rotation_x_90_emits_ccw_angle_in_typst() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_bar(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], 0.8, None)
        .unwrap();
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xticks = Some(vec![0.0, 1.0, 2.0]);
        ax.config.xticklabels = Some(vec!["Alpha".into(), "Beta".into(), "Gamma".into()]);
        ax.config.tick_rotation_x = 90.0;
    }
    let src = render_typst(&fig).unwrap();
    assert!(
        src.contains("\"right\", -90.00,") && src.contains("[Alpha]"),
        "expected CCW -90.00 rotation with right align in Typst source"
    );
}

#[test]
fn typst_svg_passthrough_and_cjk_fallback() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0],
        vec![0.0, 1.0, 0.5],
        Some("信号 ($x_t$)"),
    )
    .unwrap();
    fig.axes_mut(0)
        .unwrap()
        .set_title("温度変化と서울 데이터 ($\\alpha$)")
        .set_xlabel("時間 ($t$)")
        .set_ylabel("強度");

    // 1. Standalone vs non-standalone SVG passthrough
    let passthrough_frag = render_typst_svg_passthrough(&fig, false).unwrap();
    assert!(
        !passthrough_frag.contains("#set page("),
        "non-standalone passthrough fragment must omit #set page"
    );
    assert!(
        passthrough_frag.contains("#box("),
        "non-standalone passthrough fragment must wrap in #box(...)"
    );
    assert!(
        passthrough_frag.contains("format: \"svg\""),
        "passthrough must embed vector SVG via #image(bytes(...), format: \"svg\")"
    );
    assert!(
        passthrough_frag.contains("<text"),
        "SVG passthrough must preserve native SVG <text> elements without stripping"
    );

    let passthrough_doc = render_typst_svg_passthrough(&fig, true).unwrap();
    assert!(passthrough_doc.contains("#set page("));
    assert!(passthrough_doc.contains("<text"));

    // 2. Native Typst mode with CJK labels includes CJK font fallback candidates
    let native_cjk = render_typst(&fig).unwrap();
    assert!(
        native_cjk.contains("Noto Sans CJK") || native_cjk.contains("IBM Plex Sans JP"),
        "native Typst output with CJK labels should append CJK fallback families"
    );

    // 3. Non-standalone native Typst fragment omits #set page
    let native_frag = render_typst_with_options(
        &fig,
        TypstExportOptions {
            standalone: false,
            svg_passthrough: false,
        },
    )
    .unwrap();
    assert!(!native_frag.contains("#set page("));
    assert!(native_frag.contains("#box("));

    // 4. Live compilation check when `typst` CLI is installed
    if Command::new("typst").arg("--version").output().is_ok() {
        let compiled_svg = compile_typst_svg_with_options(
            &fig,
            TypstExportOptions {
                standalone: true,
                svg_passthrough: true,
            },
        )
        .expect("typst compile should succeed on SVG passthrough output");
        assert!(compiled_svg.contains("<svg"));
    }
}
