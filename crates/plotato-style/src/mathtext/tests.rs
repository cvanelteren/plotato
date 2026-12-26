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

#[test]
fn bracket_delimiters_langle_rangle_floor_ceil_vert() {
    assert_eq!(format_mathtext(r"$\langle{x}\rangle$"), "⟨x⟩");
    assert_eq!(format_mathtext(r"$\langle x \rangle$"), "⟨ x ⟩");
    assert_eq!(format_mathtext(r"$\left\langle\psi\right\rangle$"), "⟨ψ⟩");
    assert_eq!(format_mathtext(r"$\lfloor{x}\rfloor$"), "⌊x⌋");
    assert_eq!(format_mathtext(r"$\lceil{x}\rceil$"), "⌈x⌉");
    assert_eq!(format_mathtext(r"$\lvert{z}\rvert$"), "|z|");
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
    assert_eq!(format_mathtext(r"$\Delta \|x\|$"), "Δ|x|");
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
