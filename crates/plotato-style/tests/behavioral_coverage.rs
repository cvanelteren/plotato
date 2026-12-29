use plotato_style::{
    CvdType, FontWeight, HatchPattern, JournalPreset, LineStyle, MarkerShape, check_palette_cvd,
    ciede2000, curated_palette_names, estimate_text_size_for_family,
    estimate_text_size_heuristic_for_family, expand_mhchem_in_text, format_chem_formula,
    format_mathtext, has_rich_mathtext, has_typst_inline_bold, has_typst_tall_math,
    is_hypsometric_colormap, layout_mathtext, layout_mathtext_with_linespacing_styled,
    lookup_palette, measure_plain_text_size_for_family_styled,
    measure_typst_text_size_for_family_styled, parse_mathtext_lines, parse_mathtext_runs,
    rgb_to_lab, simulate_cvd_hex, simulate_cvd_rgba_buffer, strip_typst_markup_for_metrics,
    try_simulate_cvd_hex, wcag_contrast_ratio_f64,
};

#[test]
fn typst_metrics_strips_markup_and_math_constructs_accurately() {
    let cases: &[(&str, &str)] = &[
        (r#"*bold* and _italic_ and `code`"#, "bold"),
        (
            r#"#strong[Bold] #emph[Em] #text(fill: red, size: 8pt)[Red]"#,
            "Red",
        ),
        (
            r#"#sub[2] #super[3+] #smallcaps[Sc] #underline[U] #strike[S]"#,
            "Sc",
        ),
        (r#"#raw("x + y") and "quoted""#, "x + y"),
        (
            r#"$alpha + beta + gamma + delta + epsilon + theta.alt + pi.alt + rho.alt$"#,
            "α",
        ),
        (
            r#"$Gamma + Delta + Theta + Lambda + Xi + Pi + Sigma + Phi + Psi + Omega$"#,
            "Ω",
        ),
        (
            r#"$a <-> b <=> c |-> d -> e <- f => g <= h >= i != j$"#,
            "↔",
        ),
        (
            r#"$frac(a + b, c + d) + sqrt(x^2 + y_1) + root(3, z)$"#,
            "√",
        ),
        (
            r#"$sum_(i=0)^infinity product_(k=1)^n integral_0^1 dif x$"#,
            "∑",
        ),
        (
            r#"$hat(x) + bar(y) + tilde(z) + dot(q) + bold(F) + upright(d) + bb(R) + cal(L)$"#,
            "F",
        ),
        (
            r#"$mat(a, b; c, d) + cases(1, 0) + vec(u, v) + norm(x) + abs(y)$"#,
            "a",
        ),
        (
            r#"$plus.minus times dot.op approx equiv prop infinity partial nabla$"#,
            "±",
        ),
        (
            r#"$in in.not subset subset.eq union inter forall exists emptyset degree planck$"#,
            "∀",
        ),
        (r#"$"m/s" + x_(i+1)^(2n) + \ a + #text[hi]$"#, "m/s"),
        ("line1 // comment\nline2 /* block */ end", "line1"),
    ];

    for &(input, expected) in cases {
        let stripped = strip_typst_markup_for_metrics(input);
        assert!(
            stripped.contains(expected),
            "expected {expected:?} in stripped Typst metrics of {input:?}, got: {stripped:?}"
        );
        let (w, h) = measure_typst_text_size_for_family_styled(
            input,
            10.0,
            false,
            false,
            1.2,
            "DejaVu Sans, sans-serif",
        );
        assert!(w > 0.0 && h > 0.0 && w.is_finite() && h.is_finite());
    }

    assert!(has_typst_inline_bold("*strong* text"));
    assert!(has_typst_inline_bold("#strong[bold]"));
    assert!(!has_typst_inline_bold("plain text"));
    assert!(has_typst_tall_math(r"$frac(a, b)$"));
    assert!(has_typst_tall_math(r"$mat(1, 2; 3, 4)$"));
    assert!(!has_typst_tall_math(r"$x + y$"));
}

#[test]
fn mathtext_parser_layout_and_mhchem_cover_commands_accents_symbols_and_formulas() {
    let exprs = [
        r"$\frac{a+b}{c+d} + \sqrt[3]{x_i^2 + y_j^2}$",
        r"$\sum_{i=1}^{\infty} \int_0^1 \prod_{k=1}^n \oint \iint \iiint$",
        r"$\alpha \beta \gamma \delta \epsilon \varepsilon \zeta \eta \theta \vartheta \iota \kappa \lambda \mu \nu \xi \pi \varpi \rho \varrho \sigma \varsigma \tau \upsilon \phi \varphi \chi \psi \omega$",
        r"$\Gamma \Delta \Theta \Lambda \Xi \Pi \Sigma \Upsilon \Phi \Psi \Omega$",
        r"$\pm \mp \times \div \cdot \ast \star \circ \bullet \oplus \otimes \odot \le \ge \neq \approx \equiv \sim \simeq \cong \propto$",
        r"$\leftarrow \rightarrow \leftrightarrow \Leftarrow \Rightarrow \Leftrightarrow \uparrow \downarrow \mapsto \to \gets \iff \implies$",
        r"$\in \notin \subset \subseteq \supset \supseteq \cup \cap \forall \exists \neg \emptyset \infty \partial \nabla \hbar \ell \Re \Im \aleph \degree$",
        r"$\hat{x} \bar{y} \tilde{z} \vec{v} \dot{q} \ddot{q} \overline{AB} \underline{CD}$",
        r"$\mathrm{d}x + \mathbf{F} + \mathit{v} + \mathsf{S} + \mathtt{T} + \mathcal{L} + \mathbb{R} + \mathfrak{g} + \text{units}$",
        r"$\left(\frac{1}{2}\right) + \left[\frac{a}{b}\right] + \langle x | y \rangle + \lfloor z \rfloor + \lceil w \rceil$",
        r"$\sin\theta + \cos\phi + \tan\psi + \log_{10} x + \ln y + \exp(-t/\tau) + \lim_{x\to 0} \max \min$",
        r"Multi\nLine $\frac{1}{2}$ and $\sqrt{x}$",
    ];

    for expr in exprs {
        let formatted = format_mathtext(expr);
        assert!(!formatted.is_empty());
        let runs = parse_mathtext_runs(expr);
        assert!(!runs.is_empty());
        let lines = parse_mathtext_lines(expr);
        assert!(!lines.is_empty());
        let layout = layout_mathtext(expr, 10.0, false, "DejaVu Sans");
        assert!(layout.width_pt > 0.0 && layout.height_pt > 0.0);
        let styled =
            layout_mathtext_with_linespacing_styled(expr, 10.0, true, true, 1.25, "DejaVu Sans");
        assert!(styled.width_pt > 0.0 && styled.height_pt > 0.0);
    }
    assert!(has_rich_mathtext(r"$\frac{a}{b}$"));
    assert!(!has_rich_mathtext("plain label"));

    // mhchem formulas & reactions: assert exact Unicode formatted outputs
    let chem_cases = [
        ("H2SO4", "H\u{2082}SO\u{2084}"),
        (
            "Fe^3+ + 3OH- -> Fe(OH)3",
            "Fe\u{00b3}\u{207a} + 3OH\u{207b} \u{2192} Fe(OH)\u{2083}",
        ),
        (
            "2H2 + O2 <=> 2H2O",
            "2H\u{2082} + O\u{2082} \u{21cc} 2H\u{2082}O",
        ),
        ("CuSO4.5H2O", "CuSO\u{2084}\u{22c5}5H\u{2082}O"),
        (
            "^{235}_{92}U -> ^{231}_{90}Th + ^{4}_{2}He",
            "\u{00b2}\u{00b3}\u{2075}\u{2089}\u{2082}U \u{2192} \u{00b2}\u{00b3}\u{00b9}\u{2089}\u{2080}Th + \u{2074}\u{2082}He",
        ),
        (
            "CO2(g) + H2O(l) <-> H2CO3(aq)",
            "CO\u{2082}(g) + H\u{2082}O(l) \u{2194} H\u{2082}CO\u{2083}(aq)",
        ),
        ("A ->[heat][catalyst] B", "A \u{2192}[heat / catalyst] B"),
        ("CH3-CH=CH-CH#CH", "CH\u{2083}-CH=CH-CH\u{2261}CH"),
    ];
    for (input, expected) in chem_cases {
        assert_eq!(
            format_chem_formula(input),
            expected,
            "unexpected chem output for {input}"
        );
    }
    let expanded = expand_mhchem_in_text(r"Acid \ce{H2SO4} in \ce{H2O} gives \ce{H3O+ + HSO4-}");
    assert_eq!(
        expanded,
        "Acid H\u{2082}SO\u{2084} in H\u{2082}O gives H\u{2083}O\u{207a} + HSO\u{2084}\u{207b}"
    );
}

#[test]
fn font_metrics_families_cvd_palettes_journals_and_enum_parsers() {
    let families = [
        "DejaVu Sans, sans-serif",
        "DejaVu Serif, Georgia, serif",
        "DejaVu Sans Mono, monospace",
        "TeX Gyre Heros, Helvetica, Arial, sans-serif",
        "NonExistentCustomFont12345",
    ];
    for fam in families {
        let (w1, h1) = estimate_text_size_for_family("Sample 123 $\\alpha_1$", 10.0, false, fam);
        let (w2, h2) = estimate_text_size_for_family("Sample 123 $\\alpha_1$", 10.0, true, fam);
        let (w3, h3) = estimate_text_size_heuristic_for_family("Sample 123", 10.0, false, fam);
        let (w4, h4) = measure_plain_text_size_for_family_styled(
            "Line 1\nLine 2",
            10.0,
            false,
            true,
            1.2,
            fam,
        );
        assert!(w1 > 0.0 && h1 > 0.0 && w2 > 0.0 && h2 > 0.0);
        assert!(w3 > 0.0 && h3 > 0.0 && w4 > 0.0 && h4 > 0.0);
    }

    // CVD simulation & WCAG contrast & palettes.
    for cvd in [
        CvdType::Protanopia,
        CvdType::Deuteranopia,
        CvdType::Tritanopia,
        CvdType::Achromatopsia,
    ] {
        let hex = simulate_cvd_hex("#e11d48", cvd, 1.0).unwrap();
        assert!(hex.starts_with('#'));
        assert!(try_simulate_cvd_hex("#2563eb", cvd, 0.8).is_ok());
        assert!(try_simulate_cvd_hex("not_a_color", cvd, 0.8).is_err());
        let mut rgba = vec![220, 40, 60, 255, 30, 120, 210, 255];
        simulate_cvd_rgba_buffer(&mut rgba, cvd, 1.0);
        assert_eq!(rgba[3], 255);
    }
    let conflicts = check_palette_cvd(
        &[[255, 0, 0], [0, 170, 0]],
        CvdType::Deuteranopia,
        1.0,
        15.0,
    );
    assert!(!conflicts.is_empty());
    let lab_blk = rgb_to_lab([0, 0, 0]);
    let lab_wht = rgb_to_lab([255, 255, 255]);
    assert!(ciede2000(lab_blk, lab_wht) > 50.0);
    assert!(wcag_contrast_ratio_f64([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]) > 20.0);

    let first_pal = curated_palette_names()[0];
    assert!(lookup_palette(first_pal).is_some());
    assert!(is_hypsometric_colormap("etopo1") || !is_hypsometric_colormap("Viridis"));
    assert!(JournalPreset::from_name("nature").is_some());
    assert!(MarkerShape::from_str_spec("o").is_some());
    assert!(HatchPattern::from_str_spec("/").is_some());
    assert_eq!(LineStyle::Dashed.dash_array(1.0).len(), 2);
    assert_ne!(FontWeight::Bold, FontWeight::Normal);
}
