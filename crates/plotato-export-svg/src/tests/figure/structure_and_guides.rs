use super::*;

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
        font_family: None,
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
        font_family: None,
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
fn figure_and_axes_inset_clip_paths_match_defs() {
    use plotato_core::{AxesSpec, InsetSpec};
    use plotato_style::Color;
    use std::collections::HashSet;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 0.5, 2.0], None)
        .unwrap();

    let theme = fig.theme.clone();
    let cell = fig.axes[0].cell;
    let mut axes_inset = AxesSpec::new(10, cell);
    axes_inset.add_line(vec![0.5, 1.5], vec![0.4, 1.2], None, &theme);

    let mut fig_inset = AxesSpec::new(11, cell);
    fig_inset.add_line(vec![1.0, 2.5], vec![0.6, 1.8], None, &theme);

    let ax = fig.axes_mut(0).unwrap();
    ax.insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.35, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::rgb(0.2, 0.4, 0.8),
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(axes_inset),
    });
    ax.insets.push(InsetSpec {
        bounds_frac: [0.15, 0.60, 0.25, 0.25],
        bounds_in_figure: true,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::rgb(0.2, 0.4, 0.8),
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(fig_inset),
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);

    let mut defined_clips = HashSet::new();
    let mut rest = svg.as_str();
    while let Some(idx) = rest.find("<clipPath id=\"") {
        rest = &rest[idx + "<clipPath id=\"".len()..];
        if let Some(end) = rest.find('"') {
            defined_clips.insert(rest[..end].to_string());
            rest = &rest[end + 1..];
        }
    }
    assert!(defined_clips.contains("clip-ax-0-i0"));
    assert!(defined_clips.contains("clip-ax-0-i1"));

    let mut referenced_clips = Vec::new();
    let mut r = svg.as_str();
    while let Some(idx) = r.find("clip-path=\"url(#") {
        r = &r[idx + "clip-path=\"url(#".len()..];
        if let Some(end) = r.find(')') {
            referenced_clips.push(r[..end].to_string());
            r = &r[end + 1..];
        }
    }
    assert!(referenced_clips.iter().any(|id| id == "clip-ax-0-i0"));
    assert!(referenced_clips.iter().any(|id| id == "clip-ax-0-i1"));
    for clip_ref in &referenced_clips {
        assert!(
            defined_clips.contains(clip_ref),
            "clip-path url(#{clip_ref}) does not match any <clipPath id=...> in {defined_clips:?}"
        );
    }
}
