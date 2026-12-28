use super::*;

#[test]
fn plain_strings_take_fast_path_unchanged() {
    assert_eq!(format_mathtext(""), "");
    assert_eq!(format_mathtext("Time (s)"), "Time (s)");
    assert_eq!(
        format_mathtext("Mean Firing Rate (Hz)"),
        "Mean Firing Rate (Hz)"
    );
}

#[test]
fn escaped_dollar_and_unmatched_dollar() {
    assert_eq!(format_mathtext(r"Price is \$5"), "Price is $5");
    assert_eq!(format_mathtext(r"\$10 + $x^2$"), "$10 + x²");
    assert_eq!(format_mathtext(r"$\$$"), "$");
    assert_eq!(format_mathtext(r"$\text{Cost: }\$5$"), "Cost: $5");
    assert_eq!(format_mathtext("Only $5 left"), "Only $5 left");
    assert_eq!(format_mathtext(r"C:\Users\plotato"), r"C:\Users\plotato");
}

#[test]
fn lowercase_and_uppercase_greek_letters() {
    assert_eq!(
        format_mathtext(r"$\alpha\beta\gamma\delta\epsilon\zeta\eta\theta\iota\kappa\lambda\mu$"),
        "αβγδεζηθικλμ"
    );
    assert_eq!(
        format_mathtext(r"$\nu\xi\omicron\pi\rho\sigma\tau\upsilon\phi\chi\psi\omega$"),
        "νξοπρστυφχψω"
    );
    assert_eq!(
        format_mathtext(r"$\varepsilon\varphi\vartheta\varrho$"),
        "εφϑϱ"
    );
    assert_eq!(
        format_mathtext(r"$\Gamma\Delta\Theta\Lambda\Xi\Pi\Sigma\Upsilon\Phi\Psi\Omega$"),
        "ΓΔΘΛΞΠΣΥΦΨΩ"
    );
}

#[test]
fn operators_relations_and_special_symbols() {
    assert_eq!(format_mathtext(r"$\pm \mp \times \cdot \div$"), "± ∓ × · ÷");
    assert_eq!(
        format_mathtext(r"$\le \leq \ge \geq \neq \ne \approx \equiv \sim \propto$"),
        "≤ ≤ ≥ ≥ ≠ ≠ ≈ ≡ ∼ ∝"
    );
    assert_eq!(
        format_mathtext(r"$\infty \partial \nabla \sum \prod \int \sqrt{x}$"),
        "∞ ∂ ∇ ∑ ∏ ∫ √x"
    );
    assert_eq!(
        format_mathtext(r"$\forall \exists \in \notin \subset \cup \cap$"),
        "∀ ∃ ∈ ∉ ⊂ ∪ ∩"
    );
    assert_eq!(
        format_mathtext(r"$\rightarrow \to \leftarrow \leftrightarrow \Rightarrow$"),
        "→ → ← ↔ ⇒"
    );
    assert_eq!(
        format_mathtext(r"$\degree \circ \ell \hbar \angstrom$"),
        "° ∘ ℓ ℏ Å"
    );
    assert_eq!(format_mathtext(r"$90^\circ$"), "90°");
    assert_eq!(format_mathtext(r"$30^{\circ}\text{C}$"), "30°C");
}

#[test]
fn superscripts_and_subscripts() {
    assert_eq!(format_mathtext(r"$10^{-3}$"), "10⁻³");
    assert_eq!(format_mathtext(r"$x^2$"), "x²");
    assert_eq!(format_mathtext(r"$x^{n+1}$"), "xⁿ⁺¹");
    assert_eq!(format_mathtext(r"$a^{(0)=i}$"), "a⁽⁰⁾⁼ⁱ");
    assert_eq!(format_mathtext(r"$e^{x+y}$"), "eˣ⁺ʸ");

    assert_eq!(format_mathtext(r"$CO_2$"), "CO₂");
    assert_eq!(format_mathtext(r"$T_{max}$"), "Tₘₐₓ");
    assert_eq!(format_mathtext(r"$x_{0}$"), "x₀");
    assert_eq!(format_mathtext(r"$a_{i+1=j}$"), "aᵢ₊₁₌ⱼ");

    // Readable fallbacks when characters lack Unicode super/subscripts
    assert_eq!(format_mathtext(r"$A^T$"), "A^T");
    assert_eq!(format_mathtext(r"$x^{a/b}$"), "x^(a/b)");
    assert_eq!(format_mathtext(r"$x_y$"), "x_y");
    assert_eq!(format_mathtext(r"$T_{avg}$"), "T_(avg)");
}

#[test]
fn text_wrappers_braces_and_whitespace() {
    assert_eq!(
        format_mathtext(r"$10^{-3}\text{ m}\cdot\mathrm{s}^{-1}$"),
        "10⁻³ m·s⁻¹"
    );
    assert_eq!(format_mathtext(r"$\mathbf{F} = m\mathbf{a}$"), "F = ma");
    assert_eq!(format_mathtext(r"$  {x}^{2}   +   {y}^{2}  $"), "x² + y²");
    assert_eq!(format_mathtext(r"$\mathrm{H_2O}$"), "H₂O");
}

#[test]
fn mixed_prose_and_math() {
    assert_eq!(
        format_mathtext(r"Signal ($\mu$V) vs Time ($10^{-3}$ s)"),
        "Signal (μV) vs Time (10⁻³ s)"
    );
    assert_eq!(
        format_mathtext(r"Concentration ($\Delta[\text{CO}_2]$, $\mu$mol/mol)"),
        "Concentration (Δ[CO₂], μmol/mol)"
    );
    assert_eq!(format_mathtext(r"$$E = mc^2$$"), "E = mc²");
}

#[test]
fn formats_latex_accents_and_positioned_script_runs() {
    assert_eq!(format_mathtext(r"$\hat{D}$"), "D\u{0302}");
    assert_eq!(format_mathtext(r"$\hat{\lambda}$"), "λ\u{0302}");
    assert_eq!(format_mathtext(r"$\hat{\alpha}$"), "α\u{0302}");
    assert_eq!(
        format_mathtext(r"$\tilde{x} + \bar{y} + \dot{z}$"),
        "x\u{0303} + y\u{0304} + z\u{0307}"
    );
    assert_eq!(format_mathtext(r"$\vec{v}$"), "v\u{20D7}");

    assert_eq!(
        parse_mathtext_runs(r"$x_{\mathrm{crit}}$"),
        vec![
            MathRun {
                text: "x".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: "crit".into(),
                style: MathRunStyle::Subscript,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        parse_mathtext_runs(r"$r_{\mathrm{switch}}$"),
        vec![
            MathRun {
                text: "r".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: "switch".into(),
                style: MathRunStyle::Subscript,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        parse_mathtext_runs(r"$x^*$"),
        vec![
            MathRun {
                text: "x".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: "*".into(),
                style: MathRunStyle::Superscript,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        parse_mathtext_runs(r"$h_\pm$"),
        vec![
            MathRun {
                text: "h".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: "±".into(),
                style: MathRunStyle::Subscript,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        parse_mathtext_runs(r"$t_{2.4}$"),
        vec![
            MathRun {
                text: "t".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: "2.4".into(),
                style: MathRunStyle::Subscript,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        parse_mathtext_runs(r"$x^2 + t_0$"),
        vec![
            MathRun {
                text: "x".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: "² + ".into(),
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
            MathRun {
                text: "₀".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
        ]
    );
}

#[test]
fn inline_mathtext_variable_italics_rules() {
    // Inline variables inside prose: only math variables are italic
    assert_eq!(
        parse_mathtext_runs("Driving force ($x$)"),
        vec![
            MathRun {
                text: "Driving force (".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: false,
            },
            MathRun {
                text: "x".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: ")".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: false,
            },
        ]
    );

    // Lowercase Greek is italic; uppercase Greek, digits, operators stay upright
    assert_eq!(
        parse_mathtext_runs(r"$\alpha + \Gamma = 2\beta$"),
        vec![
            MathRun {
                text: "α".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: " + Γ = 2".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "β".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
        ]
    );

    // Upright overrides: \mathrm, \text, \sin, digits
    assert_eq!(
        parse_mathtext_runs(r"$\mathrm{x}$"),
        vec![MathRun {
            text: "x".into(),
            style: MathRunStyle::Normal,
            italic: false,
            in_math: true,
        }]
    );
    assert_eq!(
        parse_mathtext_runs(r"$\sin(x) + 2$"),
        vec![
            MathRun {
                text: "sin(".into(),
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
            MathRun {
                text: ") + 2".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        parse_mathtext_runs(r"$2 + 3$"),
        vec![MathRun {
            text: "2 + 3".into(),
            style: MathRunStyle::Normal,
            italic: false,
            in_math: true,
        }]
    );

    // Accents preserve italicness of base variable
    assert_eq!(
        parse_mathtext_runs(r"$\hat{x} + \hat{\mathrm{x}}$"),
        vec![
            MathRun {
                text: "x\u{0302}".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            },
            MathRun {
                text: " + x\u{0302}".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
        ]
    );

    // Rich layout also italicizes variables in fractions while keeping \mathrm & \sin upright
    let frac = crate::layout_mathtext(
        r"$\frac{\mathrm{d}x}{\mathrm{d}t} + \sin(x)$",
        12.0,
        false,
        "",
    );
    let spans = &frac.lines[0].spans;
    assert!(
        spans
            .iter()
            .any(|s| s.text == "x" && s.font_style.is_italic())
    );
    assert!(
        spans
            .iter()
            .any(|s| s.text == "t" && s.font_style.is_italic())
    );
    assert!(
        spans
            .iter()
            .any(|s| s.text == "d" && !s.font_style.is_italic())
    );
    assert!(
        spans
            .iter()
            .any(|s| s.text.contains("sin") && !s.font_style.is_italic())
    );

    // Outer italic prose keeps explicit upright math (\mathrm, \sin, digits, uppercase Greek) upright
    let mixed = parse_mathtext_runs(r"Note: $\mathrm{III} + \sin(x) + 2\Omega$");
    let eff: Vec<(&str, bool)> = mixed
        .iter()
        .map(|r| (r.text.as_str(), r.effective_italic(true)))
        .collect();
    assert_eq!(
        eff,
        vec![
            ("Note: ", true),
            ("III + sin(", false),
            ("x", true),
            (") + 2Ω", false),
        ]
    );
    // Same rule in rich layout when outer style is italic
    let rich_mixed = crate::layout_mathtext_with_linespacing_styled(
        r"Note: $\frac{\mathrm{III}}{2} + \sin(x) + \Omega$",
        12.0,
        false,
        true,
        1.25,
        "",
    );
    let rspans = &rich_mixed.lines[0].spans;
    assert!(
        rspans
            .iter()
            .any(|s| s.text.contains("Note:") && s.font_style.is_italic())
    );
    assert!(
        rspans
            .iter()
            .any(|s| s.text == "III" && !s.font_style.is_italic())
    );
    assert!(
        rspans
            .iter()
            .any(|s| s.text == "2" && !s.font_style.is_italic())
    );
    assert!(
        rspans
            .iter()
            .any(|s| s.text.contains("sin") && !s.font_style.is_italic())
    );
    assert!(
        rspans
            .iter()
            .any(|s| s.text == "x" && s.font_style.is_italic())
    );
    assert!(
        rspans
            .iter()
            .any(|s| s.text.contains('Ω') && !s.font_style.is_italic())
    );
}

#[test]
fn mhchem_ce_integration_in_format_and_runs() {
    // Standalone `\ce{...}` outside math
    assert_eq!(format_mathtext(r"\ce{H2O}"), "H₂O");
    assert_eq!(
        format_mathtext(r"\ce{2 H2 + O2 -> 2 H2O}"),
        "2 H₂ + O₂ → 2 H₂O"
    );
    assert_eq!(
        format_mathtext(r"Rate of \ce{CaCO3(s) ->[\Delta] CaO(s) + CO2(g)}"),
        "Rate of CaCO₃(s) →[Δ] CaO(s) + CO₂(g)"
    );

    // `\ce{...}` inside `$...$` combined with TeX math
    assert_eq!(format_mathtext(r"pH = $-\log[\ce{H+}]$"), "pH = -log[H⁺]");
    assert_eq!(
        format_mathtext(r"Concentration ($[\ce{Fe^3+}]$, mmol L$^{-1}$)"),
        "Concentration ([Fe³⁺], mmol L⁻¹)"
    );
    assert_eq!(
        format_mathtext(r"$K_a = \frac{[\ce{H+}][\ce{CH3COO-}]}{[\ce{CH3COOH}]}$"),
        "Kₐ = [H⁺][CH₃COO⁻]/[CH₃COOH]"
    );

    // Positioned runs for `\ce{...}` (both normal Unicode and fallback superscripts inside math)
    assert_eq!(
        parse_mathtext_runs(r"\ce{SO4^2-}"),
        vec![MathRun {
            text: "SO₄²⁻".into(),
            style: MathRunStyle::Normal,
            italic: false,
            in_math: true,
        }]
    );
    assert_eq!(
        parse_mathtext_runs(r"$\ce{Fe^{III}}$"),
        vec![
            MathRun {
                text: "Fe".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "III".into(),
                style: MathRunStyle::Superscript,
                italic: false,
                in_math: true,
            },
        ]
    );

    // Empty and escaped cases never panic
    assert_eq!(format_mathtext(r"\ce{}"), "");
    assert_eq!(parse_mathtext_runs(r"\ce{}"), Vec::<MathRun>::new());
    assert_eq!(
        format_mathtext(r"Cost \$5 for \ce{CuSO4 * 5 H2O}"),
        "Cost $5 for CuSO₄ ⋅ 5 H₂O"
    );
}

#[test]
fn mhchem_audit_metacharacters_nested_scripts_and_boundary_integration() {
    // HIGH 1: literal TeX metacharacters emitted from `\ce{...}` inside `$...$`
    // must not corrupt surrounding mathtext parsing (both direct and via expand_mhchem_in_text).
    let cases = [
        (r"$a + \ce{\$5} + x^2$", "a + $5 + x²"),
        (r"$\frac{\ce{A\}B}}{2}$", "A}B/2"),
        (r"$\ce{A\{B\}}$", "A{B}"),
        (r"$\ce{A\_2}$", "A_2"),
        (r"$\ce{A\^2}$", "A^2"),
        (r"$\ce{A ->[\text{k_1}] B}$", "A →[k_1] B"),
        (r"$\ce{A ->[\text{a^b}] B}$", "A →[a^b] B"),
        (r"$\ce{A ->[\text{a {b} c}] B}$", "A →[a {b} c] B"),
        (r"$\ce{A ->[\text{cost \$5}] B}$", "A →[cost $5] B"),
        (r"\ce{\$5} + \ce{\$10}", "$5 + $10"),
        (r"\ce{\$5} + $x^2$", "$5 + x²"),
    ];
    for (input, expected) in cases {
        assert_eq!(
            format_mathtext(input),
            expected,
            "format_mathtext failed for {input:?}"
        );
        let runs = parse_mathtext_runs(input);
        let joined: String = runs.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(
            joined, expected,
            "parse_mathtext_runs text failed for {input:?}"
        );
        assert!(
            runs.iter().all(|r| r.style == MathRunStyle::Normal),
            "parse_mathtext_runs style failed for {input:?}: {runs:?}"
        );
        // Also verify expand_mhchem_in_text -> format_mathtext round-trip for `$...$` inputs
        if input.starts_with('$') {
            let expanded = crate::mhchem::expand_mhchem_in_text(input);
            assert_eq!(
                format_mathtext(&expanded),
                expected,
                "expanded round-trip failed for {input:?} -> {expanded:?}"
            );
        }
    }

    // HIGH 2: nested braced scripts inside `$...$` preserve full inner scripts
    assert_eq!(
        format_mathtext(r"$\ce{E_{Fe^{3+}/Fe^{2+}}}$"),
        "E_(Fe³⁺/Fe²⁺)"
    );
    assert_eq!(
        parse_mathtext_runs(r"$\ce{E_{Fe^{3+}/Fe^{2+}}}$"),
        vec![
            MathRun {
                text: "E".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "Fe³⁺/Fe²⁺".into(),
                style: MathRunStyle::Subscript,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        format_mathtext(r"$\ce{A_{C_{12}H_{22}O_{11}}}$"),
        "A_(C₁₂H₂₂O₁₁)"
    );
    assert_eq!(
        parse_mathtext_runs(r"$\ce{A_{C_{12}H_{22}O_{11}}}$"),
        vec![
            MathRun {
                text: "A".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "C₁₂H₂₂O₁₁".into(),
                style: MathRunStyle::Subscript,
                italic: false,
                in_math: true,
            },
        ]
    );

    // MEDIUM 5(1): `\ce{...}` inside `\text{...}` within `$...$` does not leak `^{...}`
    assert_eq!(
        format_mathtext(r"$\text{Ion: \ce{Fe^{III}}}$"),
        "Ion: Fe^(III)"
    );
    assert_eq!(
        parse_mathtext_runs(r"$\text{Ion: \ce{Fe^{III}}}$"),
        vec![MathRun {
            text: "Ion: Fe^(III)".into(),
            style: MathRunStyle::Normal,
            italic: false,
            in_math: true,
        }]
    );
    assert_eq!(
        format_mathtext(&crate::mhchem::expand_mhchem_in_text(
            r"$\text{Ion: \ce{Fe^{III}}}$"
        )),
        "Ion: Fe^(III)"
    );
    assert_eq!(
        format_mathtext(r"$\text{Cost \ce{\$5} and \ce{A\}B}}$"),
        "Cost $5 and A}B"
    );

    // MEDIUM 5(2): `\\$` outside math enters math mode consistently with `mhchem.rs`
    assert_eq!(format_mathtext(r"\\$\ce{Fe^{III}}$"), r"\\Fe^(III)");
    assert_eq!(
        parse_mathtext_runs(r"\\$\ce{Fe^{III}}$"),
        vec![
            MathRun {
                text: r"\\".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: false,
            },
            MathRun {
                text: "Fe".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            },
            MathRun {
                text: "III".into(),
                style: MathRunStyle::Superscript,
                italic: false,
                in_math: true,
            },
        ]
    );
    assert_eq!(
        format_mathtext(&crate::mhchem::expand_mhchem_in_text(r"\\$\ce{Fe^{III}}$")),
        r"\\Fe^(III)"
    );
    assert_eq!(format_mathtext(r"\\\$5"), r"\\$5");
    assert_eq!(format_mathtext(r"\\\ce{H2O}"), r"\\H₂O");
    assert_eq!(format_mathtext(r"\\ce{H2O}"), r"\\ce{H2O}");

    // MEDIUM 5(5): whitespace after `^`/`_` inside `\ce{...}` does not emit Superscript(" ")
    assert_eq!(format_mathtext(r"$\ce{H^ 2}$"), "H²");
    assert_eq!(
        parse_mathtext_runs(r"$\ce{H^ 2}$"),
        vec![MathRun {
            text: "H²".into(),
            style: MathRunStyle::Normal,
            italic: false,
            in_math: true,
        }]
    );
}
