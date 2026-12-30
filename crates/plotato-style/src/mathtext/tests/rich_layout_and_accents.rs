use super::*;

#[test]
fn bracket_delimiters_langle_rangle_floor_ceil_vert() {
    assert_eq!(format_mathtext(r"$\langle{x}\rangle$"), "⟨x⟩");
    assert_eq!(format_mathtext(r"$\langle x \rangle$"), "⟨ x ⟩");
    assert_eq!(format_mathtext(r"$\left\langle\psi\right\rangle$"), "⟨ψ⟩");
    assert_eq!(format_mathtext(r"$\lfloor{x}\rfloor$"), "⌊x⌋");
    assert_eq!(format_mathtext(r"$\lceil{x}\rceil$"), "⌈x⌉");
    assert_eq!(format_mathtext(r"$\lvert{z}\rvert$"), "|z|");
    assert_eq!(format_mathtext(r"$\vert{z}\vert$"), "|z|");
    assert_eq!(format_mathtext(r"$\vert z \vert$"), "| z |");
    assert_eq!(format_mathtext(r"$\Vert{x}\Vert$"), "‖x‖");
    assert_eq!(format_mathtext(r"$\Vert x \Vert$"), "‖ x ‖");
    assert_eq!(format_mathtext(r"$\lVert{x}\rVert_2$"), "‖x‖₂");
    assert_eq!(format_mathtext(r"$\|x\|_2$"), "‖x‖₂");
    let norm_runs: String = parse_mathtext_runs(r"$\Vert{x}\Vert + \|y\|$")
        .into_iter()
        .map(|r| r.text)
        .collect();
    assert_eq!(norm_runs, "‖x‖ + ‖y‖");
    let norm_rich = crate::layout_mathtext(r"$\frac{\Vert x \Vert}{\|y\|}$", 12.0, false, "");
    let norm_rich_txt: String = norm_rich.lines[0]
        .spans
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert!(
        norm_rich_txt.contains('‖'),
        "missing double bar in {norm_rich_txt:?}"
    );
    assert!(
        !norm_rich_txt.contains("Vert"),
        "literal Vert leaked in {norm_rich_txt:?}"
    );
}

#[test]
fn math_alphabets_blackboard_bold_and_calligraphic() {
    assert_eq!(
        format_mathtext(r"$\mathbb{ABCDEFGHIJKLMNOPQRSTUVWXYZ}$"),
        "𝔸𝔹ℂ𝔻𝔼𝔽𝔾ℍ𝕀𝕁𝕂𝕃𝕄ℕ𝕆ℙℚℝ𝕊𝕋𝕌𝕍𝕎𝕏𝕐ℤ"
    );
    assert_eq!(format_mathtext(r"$\mathbb{0123456789}$"), "𝟘𝟙𝟚𝟛𝟜𝟝𝟞𝟟𝟠𝟡");
    assert_eq!(
        format_mathtext(r"$\mathbb{abcdefghijklmnopqrstuvwxyz}$"),
        "𝕒𝕓𝕔𝕕𝕖𝕗𝕘𝕙𝕚𝕛𝕜𝕝𝕞𝕟𝕠𝕡𝕢𝕣𝕤𝕥𝕦𝕧𝕨𝕩𝕪𝕫"
    );
    assert_eq!(
        format_mathtext(r"$\mathcal{ABCDEFGHIJKLMNOPQRSTUVWXYZ}$"),
        "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵"
    );
    assert_eq!(
        format_mathtext(r"$\mathbb{E}[X] \in \mathbb{R}, \mathcal{L}(\theta)$"),
        "𝔼[X] ∈ ℝ, ℒ(θ)"
    );
}

#[test]
fn rich_mathtext_layout_radicals_fractions_accents_matrices_delims_spacing() {
    use crate::{MathFontStyle, MathPrimitive, has_rich_mathtext, layout_mathtext};

    // Fast-path negatives
    assert!(!has_rich_mathtext("Plain Label (s)"));
    assert!(!has_rich_mathtext(r"$\alpha + \beta = x^2$"));
    assert!(!has_rich_mathtext(r"$x_{\mathrm{crit}}$"));

    // Rich-path positives (including TeX math accents)
    assert!(has_rich_mathtext(r"$\hat{D}$"));
    assert!(has_rich_mathtext(
        r"$\tilde{x} + \bar{y} + \dot{z} + \ddot{w} + \vec{v}$"
    ));
    assert!(has_rich_mathtext(
        r"$\check{a} + \breve{b} + \acute{c} + \grave{d}$"
    ));
    assert!(has_rich_mathtext(r"$\frac{a}{b}$"));
    assert!(has_rich_mathtext(r"$\sqrt[3]{x^2+y^2}$"));
    assert!(has_rich_mathtext(r"$\overline{x+y} + \underline{z}$"));
    assert!(has_rich_mathtext(r"$\widehat{xy} + \widetilde{ab}$"));
    assert!(has_rich_mathtext(
        r"$\begin{pmatrix} a & b \\ c & d \end{pmatrix}$"
    ));
    assert!(has_rich_mathtext(r"$\left(\frac{a}{b}\right)$"));
    assert!(has_rich_mathtext(
        r"$\mathbf{F} + \mathit{x} + \mathsf{S} + \mathtt{code}$"
    ));
    assert!(has_rich_mathtext(r"$a\,b\:c\;d\!e\quad f\qquad g$"));

    // Radical with root index emits hook polyline + horizontal vinculum rule + index span
    let rad = layout_mathtext(r"$\sqrt[3]{x^2 + y^2}$", 12.0, false, "");
    assert_eq!(rad.lines.len(), 1);
    assert!(rad.width_pt > 20.0);
    assert!(
        rad.lines[0]
            .primitives
            .iter()
            .any(|p| matches!(p, MathPrimitive::Rule { .. }))
    );
    assert!(
        rad.lines[0]
            .primitives
            .iter()
            .any(|p| matches!(p, MathPrimitive::Polyline { .. }))
    );
    assert!(rad.lines[0].spans.iter().any(|s| s.text == "3"));

    // Overline & underline emit horizontal rules above and below baseline
    let bars = layout_mathtext(r"$\overline{AB} + \underline{CD}$", 12.0, false, "");
    let rules: Vec<f64> = bars.lines[0]
        .primitives
        .iter()
        .filter_map(|p| match p {
            MathPrimitive::Rule { y, .. } => Some(*y),
            _ => None,
        })
        .collect();
    assert_eq!(rules.len(), 2);
    assert!(rules[0] < 0.0, "overline rule must sit above baseline");
    assert!(rules[1] > 0.0, "underline rule must sit below baseline");

    // Matrices align columns & draw scaled delimiters taller than single line
    for env in ["pmatrix", "bmatrix", "vmatrix", "Bmatrix"] {
        let expr = format!(r"$\begin{{{env}}} a & b \\ c & d \end{{{env}}}$");
        let mat = layout_mathtext(&expr, 12.0, false, "");
        assert!(
            mat.height_pt > 18.0,
            "{env} height ({}) should exceed single-line height",
            mat.height_pt
        );
        assert!(
            mat.lines[0].primitives.len() >= 2,
            "{env} must emit left and right delimiters"
        );
        assert!(mat.lines[0].spans.len() >= 4);
    }

    // Font styles preserved on spans
    let styled = layout_mathtext(
        r"$\mathbf{B} \mathit{I} \mathsf{S} \mathtt{M}$",
        12.0,
        false,
        "",
    );
    let styles: Vec<MathFontStyle> = styled.lines[0].spans.iter().map(|s| s.font_style).collect();
    assert!(styles.contains(&MathFontStyle::Bold));
    assert!(styles.contains(&MathFontStyle::Italic));
    assert!(styles.contains(&MathFontStyle::Sans));
    assert!(styles.contains(&MathFontStyle::Mono));

    // Spacing ordering: \! < base < \, < \: < \; < \quad < \qquad
    let w_neg = layout_mathtext(r"$a\!b$", 10.0, false, "").width_pt;
    let w_base = layout_mathtext(r"$ab$", 10.0, false, "").width_pt;
    let w_thin = layout_mathtext(r"$a\,b$", 10.0, false, "").width_pt;
    let w_med = layout_mathtext(r"$a\:b$", 10.0, false, "").width_pt;
    let w_thick = layout_mathtext(r"$a\;b$", 10.0, false, "").width_pt;
    let w_quad = layout_mathtext(r"$a\quad b$", 10.0, false, "").width_pt;
    let w_qquad = layout_mathtext(r"$a\qquad b$", 10.0, false, "").width_pt;
    assert!(w_neg < w_base);
    assert!(w_base < w_thin);
    assert!(w_thin < w_med);
    assert!(w_med < w_thick);
    assert!(w_thick < w_quad);
    assert!(w_quad < w_qquad);
    assert!((w_quad - w_base - 10.0).abs() < 1e-6);
    assert!((w_qquad - w_base - 20.0).abs() < 1e-6);

    // Extensible delimiters scale around fractions, and \left. / \right. emit invisible delimiters
    let delim = layout_mathtext(r"$\left(\frac{a}{b}\right)$", 12.0, false, "");
    assert!(delim.lines[0].primitives.len() >= 3); // left paren + frac rule + right paren
    let half = layout_mathtext(r"$\left.\frac{a}{b}\right|$", 12.0, false, "");
    assert_eq!(half.lines[0].primitives.len(), 2); // frac rule + right bar only

    // Floor / ceiling delimiters and scaled \middle delimiters
    let floor_lay = layout_mathtext(r"$\left\lfloor \frac{a}{b} \right\rfloor$", 12.0, false, "");
    assert_eq!(
        floor_lay.lines[0].primitives.len(),
        3,
        "expected lfloor + frac rule + rfloor"
    );
    let ceil_lay = layout_mathtext(r"$\left\lceil x \right\rceil$", 12.0, false, "");
    assert_eq!(
        ceil_lay.lines[0].primitives.len(),
        2,
        "expected lceil + rceil"
    );
    let mid_lay = layout_mathtext(
        r"$\left( \frac{a}{b} \middle| \frac{c}{d} \right)$",
        12.0,
        false,
        "",
    );
    // left paren + frac1 rule + scaled middle bar + frac2 rule + right paren = 5 primitives
    assert_eq!(mid_lay.lines[0].primitives.len(), 5);
    // Verify middle bar spans the full height of the enclosing left/right parentheses
    let y_spans: Vec<f64> = mid_lay.lines[0]
        .primitives
        .iter()
        .filter_map(|p| match p {
            MathPrimitive::Polyline { points, .. } => {
                let min_y = points.iter().map(|(_, y)| *y).fold(f64::INFINITY, f64::min);
                let max_y = points
                    .iter()
                    .map(|(_, y)| *y)
                    .fold(f64::NEG_INFINITY, f64::max);
                Some(max_y - min_y)
            }
            _ => None,
        })
        .collect();
    assert_eq!(y_spans.len(), 3, "left paren + middle bar + right paren");
    assert!(
        (y_spans[1] - y_spans[0]).abs() < 1e-6 && (y_spans[2] - y_spans[0]).abs() < 1e-6,
        "middle bar height ({}) must match enclosing paren height ({})",
        y_spans[1],
        y_spans[0]
    );
    assert!(
        y_spans[1] > 18.0,
        "scaled delimiters must exceed single-line height"
    );
}

#[test]
fn formats_long_arrows_and_geometric_symbols_flat_and_rich() {
    assert_eq!(format_mathtext(r"$A \longrightarrow B$"), "A ⟶ B");
    assert_eq!(
        format_mathtext(
            r"$\longleftarrow \longleftrightarrow \Longrightarrow \Longleftarrow \Longleftrightarrow \longmapsto \mapsto \hookrightarrow \hookleftarrow$"
        ),
        "⟵ ⟷ ⟹ ⟸ ⟺ ⟼ ↦ ↪ ↩"
    );
    assert_eq!(
        format_mathtext(
            r"$\uparrow \downarrow \updownarrow \Uparrow \Downarrow \Updownarrow \nearrow \searrow \swarrow \nwarrow$"
        ),
        "↑ ↓ ↕ ⇑ ⇓ ⇕ ↗ ↘ ↙ ↖"
    );
    assert_eq!(
        format_mathtext(
            r"$\diamond \Diamond \lozenge \blacklozenge \blackdiamond \square \Box \blacksquare \triangle \bigtriangleup \triangledown \bigtriangledown$"
        ),
        "⋄ ◇ ◊ ⧫ ◆ □ □ ■ △ △ ▽ ▽"
    );
    assert_eq!(
        format_mathtext(
            r"$\star \ast \circ \bullet \odot \oplus \otimes \ominus \oslash \dagger \ddagger$"
        ),
        "⋆ ∗ ∘ • ⊙ ⊕ ⊗ ⊖ ⊘ † ‡"
    );

    // Rich 2D layout uses the same symbol table and never leaves literal backslashes.
    let rich = crate::layout_mathtext(
        r"$\frac{A \longrightarrow B}{\diamond + \Diamond + \odot}$",
        12.0,
        false,
        "",
    );
    let joined: String = rich.lines[0]
        .spans
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert!(joined.contains('⟶'), "missing longrightarrow in {joined:?}");
    assert!(joined.contains('⋄'), "missing diamond in {joined:?}");
    assert!(joined.contains('◇'), "missing Diamond in {joined:?}");
    assert!(joined.contains('⊙'), "missing odot in {joined:?}");
    assert!(!joined.contains('\\'), "unexpected backslash in {joined:?}");

    // Canonical metrics must have exact non-zero widths for long arrows and geometric symbols.
    let _guard = crate::heros_metrics::CanonicalFontMetricsGuard::enter();
    assert!(crate::heros_metrics::dejavu_fallback_char_advance_em('⟶').unwrap() > 1.2);
    assert!(crate::heros_metrics::dejavu_fallback_char_advance_em('⋄').unwrap() > 0.5);
}

#[test]
fn tex_command_terminating_space_semantics_flat_runs_and_rich() {
    // Control-word terminating whitespace after Greek/prefix/letterlike symbols is swallowed
    assert_eq!(format_mathtext(r"$\Delta x$"), "Δx");
    assert_eq!(format_mathtext(r"$\alpha y$"), "αy");
    assert_eq!(format_mathtext(r"$\partial t$"), "∂t");
    assert_eq!(format_mathtext(r"$\nabla f$"), "∇f");
    assert_eq!(format_mathtext(r"$\hbar \omega$"), "ℏω");
    assert_eq!(format_mathtext(r"$\Delta x_i$"), "Δxᵢ");
    assert_eq!(format_mathtext(r"$\ell_1$"), "ℓ₁");
    assert_eq!(format_mathtext(r"$\frac{\Delta x}{\Delta t}$"), "Δx/Δt");
    assert_eq!(format_mathtext(r"$\Delta x + \Delta y$"), "Δx + Δy");
    assert_eq!(format_mathtext(r"$-\gamma \Phi$"), "-γΦ");
    assert_eq!(format_mathtext(r"$\Delta \hat{x}$"), "Δx\u{0302}");
    assert_eq!(format_mathtext(r"$\Delta \{x\}$"), "Δ{x}");
    assert_eq!(format_mathtext(r"$\Delta\{x\}$"), "Δ{x}");
    assert_eq!(format_mathtext(r"$\Delta \|x\|$"), "Δ‖x‖");
    let brace_runs: String = parse_mathtext_runs(r"$\Delta \{x\}$")
        .into_iter()
        .map(|r| r.text)
        .collect();
    assert_eq!(brace_runs, "Δ{x}");
    let brace_rich = crate::layout_mathtext(r"$\Delta \{x\}$", 12.0, false, "");
    let brace_rich_txt: String = brace_rich.lines[0]
        .spans
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert_eq!(brace_rich_txt, "Δ{x}");

    // Positioned runs have zero stray space between symbol and following variable
    assert_eq!(
        parse_mathtext_runs(r"$\Delta x$"),
        vec![
            MathRun {
                text: "Δ".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "x".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        parse_mathtext_runs(r"$\alpha y$"),
        vec![MathRun {
            text: "αy".into(),
            style: MathRunStyle::Normal,
            italic: true,
            in_math: true,
        }]
    );
    assert_eq!(
        parse_mathtext_runs(r"$\partial t$"),
        vec![
            MathRun {
                text: "∂".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "t".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
        ]
    );

    // Explicit spacing commands MUST still emit spacing
    assert_eq!(format_mathtext(r"$\Delta\ x$"), "Δ x");
    assert_eq!(
        parse_mathtext_runs(r"$\Delta\ x$"),
        vec![
            MathRun {
                text: "Δ ".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "x".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
        ]
    );

    // Binary operators, relations, named functions, and \text{...} preserve spacing
    assert_eq!(format_mathtext(r"$\theta + 1$"), "θ + 1");
    assert_eq!(format_mathtext(r"$\sin x$"), "sin x");
    assert_eq!(format_mathtext(r"$\cos \theta$"), "cos θ");
    assert_eq!(format_mathtext(r"$\log x$"), "log x");
    assert_eq!(
        format_mathtext(r"$\mathbb{E}[X] \in \mathbb{R}$"),
        "𝔼[X] ∈ ℝ"
    );
    assert_eq!(format_mathtext(r"$a \times b$"), "a × b");
    assert_eq!(format_mathtext(r"$x \to y$"), "x → y");
    assert_eq!(format_mathtext(r"$\text{hello world}$"), "hello world");
    assert_eq!(format_mathtext(r"$\alpha \text{ vs } \beta$"), "α vs β");

    // Rich 2D layout also swallows command-terminating space inside fractions & expressions
    let frac = crate::layout_mathtext(r"$\frac{\Delta x}{\Delta t}$", 12.0, false, "");
    let frac_spans: Vec<&str> = frac.lines[0]
        .spans
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert!(
        !frac_spans.iter().any(|t| t.contains(' ')),
        "rich fraction \\frac{{\\Delta x}}{{\\Delta t}} must not contain stray spaces: {frac_spans:?}"
    );
    assert_eq!(frac_spans, vec!["Δ", "x", "Δ", "t"]);

    // Rich 2D layout preserves explicit `\ ` spacing
    let spaced = crate::layout_mathtext(r"$\Delta\ x$", 12.0, false, "");
    let tight = crate::layout_mathtext(r"$\Delta x$", 12.0, false, "");
    assert!(
        spaced.width_pt > tight.width_pt + 2.0,
        "explicit \\  space ({}) must be wider than tight \\Delta x ({})",
        spaced.width_pt,
        tight.width_pt
    );
}

#[test]
fn alphabetic_subscripts_and_superscripts_emit_styled_runs_not_unicode_latin() {
    for (expr, expected_sub) in [
        (r"$V_{\mathrm{tip}}$", "tip"),
        (r"$V_{\mathrm{min}}$", "min"),
        (r"$V_{\mathrm{eff}}$", "eff"),
        (r"$x_{\mathrm{crit}}$", "crit"),
    ] {
        let runs = parse_mathtext_runs(expr);
        assert_eq!(
            runs.len(),
            2,
            "expected base + subscript runs for {expr}: {runs:?}"
        );
        assert_eq!(runs[0].style, MathRunStyle::Normal);
        assert!(runs[0].italic);
        assert_eq!(runs[1].style, MathRunStyle::Subscript);
        assert!(!runs[1].italic);
        assert_eq!(runs[1].text, expected_sub);
        assert!(
            runs[1].text.chars().all(|c| c.is_ascii_alphabetic()),
            "must not emit Unicode Latin subscript codepoints for {expr}: {:?}",
            runs[1].text
        );
    }

    // Alphabetic superscripts also stay styled runs rather than Unicode Latin superscripts
    let sup_runs = parse_mathtext_runs(r"$x^{\mathrm{max}}$");
    assert_eq!(sup_runs.len(), 2);
    assert_eq!(sup_runs[1].style, MathRunStyle::Superscript);
    assert_eq!(sup_runs[1].text, "max");

    // Numeric / sign scripts still use compact Unicode characters
    let num_runs = parse_mathtext_runs(r"$10^{-3}$");
    assert!(num_runs.iter().all(|r| r.style == MathRunStyle::Normal));
    assert_eq!(
        num_runs.iter().map(|r| r.text.as_str()).collect::<String>(),
        "10⁻³"
    );
}

#[test]
fn tex_accents_route_through_rich_mathtext_above_uppercase_cap_height() {
    use crate::{MathPrimitive, has_rich_mathtext, layout_mathtext};

    for cmd in [
        "hat", "tilde", "bar", "dot", "ddot", "vec", "check", "breve", "acute", "grave",
    ] {
        let expr = format!(r"$\{cmd}{{D}}$");
        assert!(
            has_rich_mathtext(&expr),
            "expected has_rich_mathtext({expr}) == true"
        );
        let lay = layout_mathtext(&expr, 12.0, false, "");
        assert_eq!(lay.lines.len(), 1);
        assert!(
            lay.lines[0].spans.iter().any(|s| s.text == "D"),
            "base uppercase D missing for {expr}: {:?}",
            lay.lines[0].spans
        );
        assert!(
            !lay.lines[0].primitives.is_empty(),
            "expected vector accent primitive for {expr}"
        );
        // Every accent primitive point/y must sit cleanly above cap height (~0.73 * 12pt = 8.76pt)
        let cap_y = -0.76 * 12.0;
        for prim in &lay.lines[0].primitives {
            match prim {
                MathPrimitive::Rule { y, .. } => {
                    assert!(
                        *y < cap_y,
                        "{expr} rule y={y:.2} sank into uppercase D (cap_y={cap_y:.2})"
                    );
                }
                MathPrimitive::Polyline { points, .. } => {
                    for &(_, py) in points {
                        assert!(
                            py < cap_y,
                            "{expr} polyline py={py:.2} sank into uppercase D (cap_y={cap_y:.2})"
                        );
                    }
                }
                MathPrimitive::Dot { cy, .. } => {
                    assert!(
                        *cy < cap_y,
                        "{expr} dot cy={cy:.2} sank into uppercase D (cap_y={cap_y:.2})"
                    );
                }
            }
        }
    }
}
