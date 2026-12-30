use plotato_core::{
    AnnotationSpec, AxesProjection, BackendKind, Camera3D, ColorNorm, ColorbarExtend,
    ColorbarInset, ColorbarInsetLoc, FigureSpec, GeoProjection, GuideAlign, GuideSpec, GuideTarget,
    LegendLocation, LocatorSpec, PolarConfig, RenderBackend, RenderOptions, RenderOutput,
    ScaleKind, Side, TextMode,
};
use plotato_export_typst::{
    TypstBackend, TypstExportOptions, escape_typst_plain, latex_to_typst_content, render_typst,
    render_typst_svg_passthrough, render_typst_with_options,
};
use plotato_style::{Color, FontWeight, TextAlign, TextVAlign, TickDirection};

fn make_annotation(text: &str, x: f64, y: f64) -> AnnotationSpec {
    AnnotationSpec {
        text: text.to_string(),
        x,
        y,
        color: Some(Color::BLACK),
        font_size: Some(8.5),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Normal,
        italic: false,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: None,
        font_family: None,
    }
}

#[test]
fn latex_symbols_operators_environments_and_chem_translate_accurately() {
    assert_eq!(escape_typst_plain(""), "");
    let escaped = escape_typst_plain("a\"b\\c\nline2");
    assert_eq!(escaped, r#"#("a\"b\\c") \ #("line2")"#);
    let escaped_markup = latex_to_typst_content(r"a#b*c_d\$e\f<g>@h[i]");
    assert!(escaped_markup.contains(r"\#"));
    assert!(escaped_markup.contains(r"\$"));
    assert!(escaped_markup.contains(r"\\"));
    let display_math = latex_to_typst_content(r"$$\frac{x}{y}$$");
    assert!(
        display_math.contains("frac") || display_math.contains('/'),
        "unexpected display math translation: {display_math:?}"
    );

    let symbol_cases: &[(&str, &str)] = &[
        (
            r"$\int_0^\infty \iint \iiint \oint \sum \prod \lim$",
            "integral",
        ),
        (
            r"$\partial \nabla \pm \mp \times \cdot \div \le \ge \neq$",
            "plus.minus",
        ),
        (r"$\approx \equiv \sim \simeq \cong \propto$", "prop"),
        (
            r"$\rightarrow \leftarrow \leftrightarrow \Rightarrow \Leftarrow \Leftrightarrow$",
            "<=>",
        ),
        (
            r"$\longrightarrow \longleftarrow \longleftrightarrow \Longrightarrow \Longleftarrow \Longleftrightarrow$",
            "arrow.r.long",
        ),
        (
            r"$\longmapsto \mapsto \hookrightarrow \hookleftarrow \uparrow \downarrow \updownarrow$",
            "arrow.r.hook",
        ),
        (
            r"$\Uparrow \Downarrow \Updownarrow \nearrow \searrow \swarrow \nwarrow$",
            "arrow.tr",
        ),
        (
            r"$\diamond \Diamond \lozenge \blacklozenge \blackdiamond \square \blacksquare \triangle \triangledown$",
            "diamond",
        ),
        (
            r"$\in \notin \subset \subseteq \supset \supseteq \cup \cap \forall \exists \neg \emptyset$",
            "in.not",
        ),
        (
            r"$\degree 45^\circ \hbar \ell \angstrom \quad \qquad \ldots \cdots \vdots \ddots$",
            "degree",
        ),
        (
            r"$\langle x \rangle \lfloor x \rfloor \lceil x \rceil \lvert x \rvert \lVert x \rVert$",
            "chevron.l",
        ),
        (
            r"$\star \ast \bullet \odot \oplus \otimes \ominus \oslash \dagger \ddagger \Re \Im \aleph \prime \backslash$",
            "dagger",
        ),
        (
            r"$\alpha \beta \gamma \delta \epsilon \zeta \eta \theta \vartheta \iota \kappa \lambda \mu \nu \xi \pi \varpi$",
            "theta.alt",
        ),
        (
            r"$\rho \varrho \sigma \varsigma \tau \upsilon \phi \chi \psi \omega$",
            "rho.alt",
        ),
        (
            r"$\Gamma \Delta \Theta \Lambda \Xi \Pi \Sigma \Upsilon \Phi \Psi \Omega$",
            "Omega",
        ),
        (
            r"$\sin x + \cos x + \tan x + \cot x + \sec x + \csc x + \exp x + \log x + \ln x$",
            "sin",
        ),
        (
            r"$\frac{a+b}{c+d} + \sqrt[3]{x^2 + y_1} + \hat{x} + \bar{y} + \vec{v} + \tilde{z} + \dot{q} + \ddot{q}$",
            "root",
        ),
        (
            r"$\mathrm{d}x + \mathbf{F} + \mathcal{L} + \mathbb{R} + \text{units} + \left(\frac{1}{2}\right)$",
            "bold",
        ),
        (
            r"$\begin{pmatrix} a & b \\ c & d \end{pmatrix} + \begin{cases} 1 & x > 0 \\ 0 & x \le 0 \end{cases}$",
            "mat(",
        ),
        (r"$x \# y + a // b + c /* d$", r"\#"),
    ];

    for &(input, expected_substr) in symbol_cases {
        let out = latex_to_typst_content(input);
        assert!(
            out.contains(expected_substr),
            "expected {expected_substr:?} in Typst translation of {input:?}, got: {out:?}"
        );
    }

    let chem_cases: &[(&str, &str)] = &[
        (r"\ce{2 H2 + O2 -> 2 H2O}", "->"),
        (r"\ce{A <=> B <-> C <- D}", "harpoons.rtlb"),
        (r"\ce{CuSO4.5H2O}", "dot.op"),
        (r"\ce{CuSO4*5H2O}", "dot.op"),
        (r"\ce{^{235}_{92}U + ^14C}", "235"),
        (r"\ce{Fe^{3+} + SO4^{2-} + NH4+ + OH-}", "3+"),
        (r"Reaction: $\ce{(NH4)2SO4}$ complete", "NH"),
        (r"\ce {H2O}", "H"),
    ];
    for &(input, expected_substr) in chem_cases {
        let out = latex_to_typst_content(input);
        assert!(
            out.contains(expected_substr),
            "expected {expected_substr:?} in chem translation of {input:?}, got: {out:?}"
        );
    }
}

#[test]
fn typst_backend_options_passthrough_and_font_stacks() {
    let backend = TypstBackend;
    assert_eq!(backend.kind(), BackendKind::Typst);
    assert_eq!(backend.name(), "typst");

    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Typst Test $\\alpha + \\beta$");
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0],
        vec![1.0, 3.0, 2.0],
        Some("Signal $\\mu$"),
    )
    .unwrap();
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("中文标题 and \\ce{H2O}")
            .set_xlabel("Time ($t$)")
            .set_ylabel("Amplitude ($\\sigma$)");
        let mut ann = make_annotation("Peak $x_0$", 1.0, 3.0);
        ann.rotation_deg = 25.0;
        ann.font_weight = FontWeight::Bold;
        ann.italic = true;
        ann.linespacing = Some(1.2);
        ann.bbox_facecolor = Some(Color::WHITE);
        ann.bbox_edgecolor = Some(Color::BLACK);
        ann.bbox_linewidth = Some(0.6);
        ann.bbox_pad = 3.0;
        ann.bbox_radius_pt = Some(2.0);
        ax.annotations.push(ann);
    }
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperRight,
        None,
        Some("Legend"),
    );

    let out = backend
        .render(&fig, &RenderOptions::default())
        .expect("TypstBackend::render should succeed");
    let src = match out {
        RenderOutput::Typst(s) => s,
        other => panic!("expected RenderOutput::Typst, got {other:?}"),
    };
    assert!(src.contains("#set page("));
    assert!(
        src.contains("Noto Sans CJK SC"),
        "CJK text should include CJK fallback fonts"
    );

    let frag = render_typst_with_options(
        &fig,
        TypstExportOptions {
            standalone: false,
            svg_passthrough: false,
        },
    )
    .unwrap();
    assert!(frag.contains("#box("));
    assert!(!frag.contains("#set page("));

    fig.text_mode = TextMode::Typst;
    let pt_standalone = render_typst_svg_passthrough(&fig, true).unwrap();
    assert!(pt_standalone.contains("#set page("));
    assert!(pt_standalone.contains("#image(bytes("));

    let pt_frag = render_typst_svg_passthrough(&fig, false).unwrap();
    assert!(pt_frag.contains("#box("));
    assert!(pt_frag.contains("#image(bytes("));
}

#[test]
fn typst_exports_polar_geo_globe_3d_taylor_and_colorbars() {
    let mut fig = FigureSpec::subplots(2, 3);

    // Panel 0: Polar linear sector with negative theta_dir, r0, and polar annotation.
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar Sector");
        ax.config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            r0: Some(0.0),
            thetalim: Some((0.0, 120.0)),
            r_label_pos_deg: 45.0,
            theta_step_deg: None,
            r_scale_log: false,
            ..PolarConfig::default()
        };
        ax.config.x_locator = Some(LocatorSpec::Multiple {
            base: 30.0,
            offset: 0.0,
        });
        ax.annotations.push(make_annotation("Polar Note", 0.8, 0.7));
    }
    fig.add_line(0, vec![0.0, 0.7, 1.4, 2.0], vec![0.2, 0.9, 0.5, 1.0], None)
        .unwrap();

    // Panel 1: Polar log radial scale.
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar Log");
        ax.config.polar = PolarConfig {
            r_scale_log: true,
            ..PolarConfig::default()
        };
        ax.annotations.push(make_annotation("Log Pt", 1.0, 10.0));
    }
    fig.add_line(
        1,
        vec![0.0, 1.5, 3.0, 4.5],
        vec![1.0, 10.0, 100.0, 50.0],
        None,
    )
    .unwrap();

    // Panel 2: Geo projection with annotation.
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Robinson);
        ax.set_title("Geo Robinson");
        ax.annotations.push(make_annotation("London", -0.1, 51.5));
    }

    // Panel 3: Globe3D with annotation.
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#dbeafe").unwrap(),
            land_color: Color::from_hex("#e5e7eb").unwrap(),
            show_borders: true,
            show_rivers: false,
        };
        ax.set_title("Globe");
        ax.annotations.push(make_annotation("Origin", 0.0, 0.0));
    }

    // Panel 4: 3D axes + Taylor diagram coverage.
    {
        let ax = fig.axes_mut(4).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.set_title("3D Axes").set_xlabel("X3").set_ylabel("Y3");
        ax.config.zlabel = Some("Z3".to_string());
    }
    fig.add_line(4, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.5], None)
        .unwrap();

    // Panel 5: Taylor projection with annotation + Cartesian colorbars.
    {
        let ax = fig.axes_mut(5).unwrap();
        ax.projection = AxesProjection::Taylor {
            quadrant: 2,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![],
            theta_unit: None,
            corr_label: Some("Correlation".to_string()),
        };
        ax.set_title("Taylor");
        ax.annotations.push(make_annotation("Model A", 0.85, 1.1));
    }
    fig.add_scatter(5, vec![0.9, 0.7], vec![1.0, 1.2], Some("Models"))
        .unwrap();

    for (idx, side, norm) in [
        (5, Side::Right, ColorNorm::Linear),
        (5, Side::Bottom, ColorNorm::Log),
        (0, Side::Left, ColorNorm::TwoSlope { vcenter: 5.0 }),
        (1, Side::Top, ColorNorm::Boundary(vec![1.0, 3.0, 6.0, 10.0])),
    ] {
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(idx),
            side,
            colormap: "Viridis".to_string(),
            vmin: 1.0,
            vmax: 10.0,
            label: Some(format!("CB {idx}")),
            ticks: None,
            width_pt: Some(10.0),
            pad_pt: Some(5.0),
            extend: ColorbarExtend::Both,
            inset: if idx == 1 {
                Some(ColorbarInset {
                    loc: ColorbarInsetLoc::LowerRight,
                    length_frac: Some(0.4),
                    frameon: true,
                    framealpha: 0.85,
                })
            } else {
                None
            },
            norm: Some(norm),
            length_frac: Some(0.85),
            draw_edges: true,
            reverse: false,
            tick_loc: Some(side),
            locator: None,
            formatter: None,
            align: GuideAlign::Center,
            tick_len_pt: Some(3.5),
            tick_dir: Some(TickDirection::InOut),
            minor_ticks: true,
            label_loc: Some(side),
            label_weight: Some(FontWeight::Bold),
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: Some(8.5),
            tick_label_size: Some(7.0),
            id: None,
        });
    }

    let typst_src = render_typst(&fig).expect("render_typst multi-projection should succeed");
    assert!(typst_src.contains("Polar Sector"));
    assert!(typst_src.contains("Geo Robinson"));
    assert!(typst_src.contains("Globe"));
    assert!(typst_src.contains("3D Axes"));
    assert!(typst_src.contains("Taylor"));
    assert!(typst_src.contains("CB 5"));

    // Also cover Cartesian log + serif/monospace font stacks.
    let mut cart = FigureSpec::subplots(1, 1);
    cart.add_line(0, vec![1.0, 2.0, 4.0], vec![1.0, 10.0, 100.0], Some("Log"))
        .unwrap();
    cart.axes_mut(0).unwrap().config.yscale = ScaleKind::Log { base: 10.0 };
    let out = render_typst(&cart).unwrap();
    assert!(out.contains("10"));
}
