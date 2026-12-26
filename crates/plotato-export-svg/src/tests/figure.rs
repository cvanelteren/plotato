use super::assert_valid_svg_xml;
use crate::{SvgBackend, render_svg};
use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, BackendKind, FigureSpec, GuideTarget, Interpolation,
    LegendEntry, LegendLocation, LegendSwatchKind, RenderBackend, RenderOptions, RenderOutput,
    ScaleKind, SeriesSpec, Side,
};
use plotato_style::{
    Color, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme,
};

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
        clip_on: None,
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
        svg.contains("font-family=\"TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif\"")
    );
    assert!(!svg.contains("dominant-baseline=\"central\""));
    assert!(svg.contains("transform=\"rotate(-90.00,"));
    assert!(svg.contains("transform=\"rotate(30.00,"));
    assert!(svg.contains("A &amp; B &lt;Test&gt; &quot;Plot&quot; &apos;1&apos;"));
    assert!(svg.contains("Title &lt;Main&gt;"));
    assert!(svg.contains("Signal &amp; &lt;1&gt;"));
    assert!(svg.contains("Note: x &lt; 2 &amp; &apos;ok&apos;"));
    assert!(svg.trim_end().ends_with("</svg>"));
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
                text_color: None,
                entry_id: None,
                source: None,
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
                text_color: None,
                entry_id: None,
                source: None,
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
        clip_on: None,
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
        "Energy Δ<tspan font-style=\"italic\">E</tspan> = <tspan font-style=\"italic\">hν</tspan> &amp; <tspan font-style=\"italic\">x</tspan> &lt; 2"
    ));
    assert!(svg.contains("><tspan font-style=\"italic\">α</tspan></text>"));
    assert!(svg.contains("Spectrum <tspan font-style=\"italic\">λ</tspan> ≥ 500 nm"));
    assert!(svg.contains("Time <tspan font-style=\"italic\">τ</tspan>₀ (s)"));
    assert!(svg.contains("Flux Φ (W/m²)"));
    assert!(svg.contains("Signal <tspan font-style=\"italic\">σ</tspan><tspan font-size=\""));
    assert!(svg.contains(">max</tspan>"));
    assert!(svg.contains("><tspan font-style=\"italic\">t</tspan>₀</text>"));
    assert!(svg.contains("><tspan font-style=\"italic\">t</tspan>₁</text>"));
    assert!(svg.contains(
        "><tspan font-style=\"italic\">μ</tspan> ± <tspan font-style=\"italic\">σ</tspan></text>"
    ));
    assert!(svg.contains("<tspan font-style=\"italic\">ρ</tspan> (kg/m³)"));
    assert!(svg.contains("Legend Ω"));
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
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::rgb(0.8, 0.2, 0.2),
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: true,
        axes: Box::new(inner_inset_ax),
    });

    ax.insets.push(InsetSpec {
        bounds_frac: [0.52, 0.50, 0.42, 0.42],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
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
            clip_on: None,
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
                text_color: None,
                entry_id: None,
                source: None,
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
                text_color: None,
                entry_id: None,
                source: None,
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
        label_color: None,
        title_color: None,
        id: None,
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
    assert!(svg.contains("transform=\"rotate(-45.00,"));
    // Annotation bbox + rotation + halo border
    assert!(svg.contains("paint-order=\"stroke\""));
    assert!(svg.contains("transform=\"rotate(30.00,"));
    assert!(svg.contains("fill=\"#eeeeee\""));
    // Legend hatch + facecolor + framealpha
    assert!(svg.contains("url(#hatch-slash-"));
    assert!(svg.contains("fill=\"#fafafa\" fill-opacity=\"0.650\""));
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
        clip_on: None,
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
    ax.config.color_norm = plotato_core::ColorNorm::Boundary(vec![-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]);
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
fn adaptive_chrome_svg_only_adds_classes_to_outer_default_ink() {
    use crate::{render_svg_with_layout, render_svg_with_layout_adaptive_chrome};
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Adaptive $x^2$ suptitle");
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Signal"))
        .unwrap();
    fig.add_line(1, vec![0.0, 1.0, 2.0], vec![2.0, 1.0, 3.0], Some("Other"))
        .unwrap();
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Outer title")
            .set_xlabel("Time ($t$)")
            .set_ylabel("Value");
        ax.config.y_color = Some(Color::from_hex("#dc143c").unwrap());
        ax.add_annotation(AnnotationSpec {
            text: "inner note".to_string(),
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
    }
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    fig.add_legend(GuideTarget::Axes(1), LegendLocation::OuterRight, None, None);
    let layout = plotato_layout::solve_layout(&fig).unwrap();

    let plain = render_svg_with_layout(&fig, &layout).unwrap();
    let adaptive = render_svg_with_layout_adaptive_chrome(&fig, &layout).unwrap();
    assert_valid_svg_xml(&adaptive);
    // Plain rendering is unaffected by a previous adaptive render (thread-local reset).
    assert_eq!(plain, render_svg_with_layout(&fig, &layout).unwrap());

    // Removing the classes yields exactly the plain SVG: presentation attributes untouched.
    let mut stripped = adaptive.clone();
    for cls in [
        " class=\"plt-chrome-face plt-chrome-stroke\"",
        " class=\"plt-chrome-text\"",
        " class=\"plt-chrome-stroke\"",
        " class=\"plt-chrome-face\"",
    ] {
        stripped = stripped.replace(cls, "");
    }
    assert_eq!(stripped, plain);
    assert!(adaptive.contains("class=\"plt-chrome-text\""));
    assert!(adaptive.contains("class=\"plt-chrome-stroke\""));
    assert!(adaptive.contains("plt-chrome-face"));

    for el in adaptive.split('<') {
        if el.contains("#dc143c") {
            assert!(!el.contains("plt-chrome"), "explicit color tagged: <{el}");
        }
        if el.starts_with("text") && el.contains(">inner note") {
            assert!(!el.contains("plt-chrome"), "inner annotation tagged: <{el}");
        }
        if el.starts_with("text") && el.contains(">Signal") {
            assert!(!el.contains("plt-chrome"), "inner legend tagged: <{el}");
        }
        if el.starts_with("text") && el.contains(">Other") {
            assert!(
                el.contains("plt-chrome-text"),
                "outer legend untagged: <{el}"
            );
        }
        if el.starts_with("text") && el.contains(">Outer title") {
            assert!(
                el.contains("plt-chrome-text"),
                "outer title untagged: <{el}"
            );
        }
    }
}

#[test]
fn multiletter_mathrm_subscripts_avoid_unicode_latin_and_monospace_fallback() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.set_xlabel(r"$V_{\mathrm{tip}}, V_{\mathrm{min}}, V_{\mathrm{eff}}, x_{\mathrm{crit}}$");

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    for sub in ["tip", "min", "eff", "crit"] {
        assert!(
            svg.contains(&format!(">{sub}</tspan>")),
            "expected positioned subscript tspan for {sub}"
        );
    }
    for bad in ['ₜ', 'ᵢ', 'ₚ', 'ₘ', 'ₙ', 'ₑ', 'ₓ'] {
        assert!(
            !svg.contains(bad),
            "unexpected Unicode Latin subscript {bad:?} in SVG"
        );
    }
    assert!(
        !svg.contains("Mono"),
        "subscripts must not fall back to monospace font"
    );
}

#[test]
fn suptitle_color_position_alignment_and_adaptive_chrome_gating() {
    use crate::render_svg_with_layout_adaptive_chrome;
    use plotato_style::TextVAlign;

    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Custom Suptitle");
    fig.suptitle_color = Some(Color::from_hex("#cc2244").unwrap());
    fig.suptitle_x = Some(0.05);
    fig.suptitle_y = Some(0.96);
    fig.suptitle_ha = Some(TextAlign::Left);
    fig.suptitle_va = Some(TextVAlign::Top);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();

    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let sup = layout.suptitle.as_ref().unwrap();
    assert_eq!(sup.align, TextAlign::Left);
    assert_eq!(sup.color, Color::from_hex("#cc2244").unwrap());
    assert!((sup.x - 0.05 * layout.figure_width_pt).abs() < 1e-6);

    let svg = render_svg_with_layout_adaptive_chrome(&fig, &layout).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("#cc2244"));
    assert!(svg.contains("text-anchor=\"start\""));
    for el in svg.split('<') {
        if el.starts_with("text") && el.contains(">Custom Suptitle<") {
            assert!(
                !el.contains("plt-chrome-text"),
                "explicit suptitle_color must disable adaptive chrome tagging: <{el}"
            );
        }
    }

    // Even explicit neutral black suptitle_color must not be adapted
    let mut fig_blk = FigureSpec::subplots(1, 1).with_suptitle("Explicit Black Suptitle");
    fig_blk.suptitle_color = Some(Color::BLACK);
    fig_blk
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    let lay_blk = plotato_layout::solve_layout(&fig_blk).unwrap();
    let svg_blk = render_svg_with_layout_adaptive_chrome(&fig_blk, &lay_blk).unwrap();
    for el in svg_blk.split('<') {
        if el.starts_with("text") && el.contains(">Explicit Black Suptitle<") {
            assert!(
                !el.contains("plt-chrome-text"),
                "explicit black suptitle_color must disable adaptive chrome tagging: <{el}"
            );
        }
    }
}

#[test]
fn svg_uses_explicit_alphabetic_baseline_without_dominant_baseline_central() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Baseline Check");
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Series A"))
        .unwrap();
    fig.axes_mut(0)
        .unwrap()
        .set_title("Panel Title")
        .set_xlabel("X Axis")
        .set_ylabel("Y Axis");
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let svg = crate::render_svg_with_layout(&fig, &layout).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(
        !svg.contains("dominant-baseline=\"central\""),
        "SVG must emit explicit alphabetic baselines instead of dominant-baseline=\"central\""
    );
    let sup = layout.suptitle.as_ref().unwrap();
    let expected_y = format!("y=\"{:.2}\"", sup.y + 0.34 * sup.font_size);
    assert!(
        svg.contains(&expected_y),
        "expected suptitle explicit alphabetic baseline {expected_y} in SVG"
    );
}
