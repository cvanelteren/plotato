use super::*;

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
        font_family: None,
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
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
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
        font_family: None,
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
        font_family: None,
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
