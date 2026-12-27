//! Unit tests for the LaTeX-to-Typst markup and scientific math translator.

use super::latex_to_typst_content;

#[test]
fn escapes_typst_markup_outside_math() {
    let input = r#"Cost is \$100; tags #foo @bar <tag> [1] *bold* _em_ `code` \path a//b ~"#;
    let out = latex_to_typst_content(input);
    assert_eq!(
        out,
        r#"Cost is \$100; tags \#foo \@bar \<tag\> \[1\] \*bold\* \_em\_ \`code\` \\path a\//b \~"#,
    );
}

#[test]
fn translates_fractions_pde_and_nested_braces() {
    let out = latex_to_typst_content(r"Heat: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$");
    assert_eq!(out, r"Heat: $frac(partial u, partial t) = alpha nabla^2 u$");

    let nested = latex_to_typst_content(r"$\frac{1}{1 + \frac{x}{y}}$");
    assert_eq!(nested, r"$frac(1, 1 + frac(x, y))$");
}

#[test]
fn translates_integrals_roots_sums_and_limits() {
    let out = latex_to_typst_content(r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$");
    assert_eq!(
        out,
        r"$integral_0^infinity e^(-x^2) thin d x = frac(sqrt(pi), 2)$"
    );

    let root_sum = latex_to_typst_content(
        r"$\sum_{i=1}^{N} \sqrt[3]{x_i} + \prod_{k=0}^\infty \lim_{n\to\infty}$",
    );
    assert_eq!(
        root_sum,
        r"$sum_(i = 1)^(N) root(3, x_i) + product_(k = 0)^infinity lim_(n->infinity)$"
    );
}

#[test]
fn translates_greek_operators_wrappers_and_units() {
    let out = latex_to_typst_content(
        r"$\alpha\beta\vartheta\varepsilon\varphi\Delta\Omega + \mathbf{F} + \text{m/s} + 10^{-3} + x_{max} + 90^\circ + \hbar\ell\angstrom$",
    );
    assert_eq!(
        out,
        r#"$alpha beta theta.alt epsilon phi Delta Omega + bold(F) + "m/s" + 10^(-3) + x_(max) + 90 degree + planck ell "Å"$"#
    );
}

#[test]
fn translates_accents_delimiters_and_display_math() {
    let out = latex_to_typst_content(
        r"$$\left(\hat{x} + \bar{y} + \vec{v} + \dot{q} + \tilde{z}\right) \in \mathbb{R}$$",
    );
    assert_eq!(
        out,
        r"$display((hat(x) + macron(y) + arrow(v) + dot(q) + tilde(z)) in bb(R))$"
    );
}

#[test]
fn escapes_line_start_block_markup_and_math_double_quotes() {
    assert_eq!(latex_to_typst_content("= Heading"), r"\= Heading");
    assert_eq!(latex_to_typst_content("  - bullet"), r"  \- bullet");
    assert_eq!(latex_to_typst_content("+ item"), r"\+ item");
    assert_eq!(latex_to_typst_content("/ term: desc"), r"\/ term: desc");
    assert_eq!(
        latex_to_typst_content("first\n= second\n- third\n+ fourth\n/ fifth"),
        r"first \ \= second \ \- third \ \+ fourth \ \/ fifth"
    );
    // Inline occurrences not at line start are preserved
    assert_eq!(
        latex_to_typst_content("a = b - c + d / e"),
        "a = b - c + d / e"
    );
    // Double quotes inside math spans must be escaped so Typst does not open an unclosed string
    assert_eq!(latex_to_typst_content(r#"$5"$"#), r#"$5\"$"#);
    assert_eq!(latex_to_typst_content(r#"$x^" + 5"$"#), r#"$x^\" + 5\"$"#);
}

#[test]
fn translates_matrices_alphabets_overline_underline_spacing_and_operatorname() {
    assert_eq!(
        latex_to_typst_content(r"$\begin{pmatrix} a & b \\ c & d \end{pmatrix}$"),
        r"$mat(a, b; c, d)$"
    );
    assert_eq!(
        latex_to_typst_content(r"$\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$"),
        r#"$mat(delim: "[", 1, 0; 0, 1)$"#
    );
    assert_eq!(
        latex_to_typst_content(r"$\begin{vmatrix} a & b \\ c & d \end{vmatrix}$"),
        r#"$mat(delim: "|", a, b; c, d)$"#
    );
    assert_eq!(
        latex_to_typst_content(r"$\begin{Bmatrix} x \\ y \end{Bmatrix}$"),
        r#"$mat(delim: "{", x; y)$"#
    );
    assert_eq!(
        latex_to_typst_content(
            r"$\mathbb{E}[\sqrt[3]{x}] + \mathcal{L} + \overline{a} + \underline{b} + \operatorname{Var}(X)$"
        ),
        r#"$bb(E)[root(3, x)] + cal(L) + overline(a) + underline(b) + op("Var")(X)$"#
    );
    assert_eq!(
        latex_to_typst_content(r"$a\,b\:c\;d\quad e\qquad f$"),
        r"$a thin b med c thick d quad e wide f$"
    );
    // Token separation before Typst function calls (`m\mathbf{a}` -> `m bold(a)`, NOT `mbold(a)`)
    assert_eq!(
        latex_to_typst_content(r"$\mathbf{F} = m\mathbf{a}$"),
        r"$bold(F) = m bold(a)$"
    );
    assert_eq!(
        latex_to_typst_content(r"$2\sqrt{x} + c\frac{a}{b}$"),
        r"$2 sqrt(x) + c frac(a, b)$"
    );
    // Vmatrix uses Unicode double-bar delimiter `‖` (valid in Typst 0.15.1)
    assert_eq!(
        latex_to_typst_content(r"$\begin{Vmatrix} a & b \\ c & d \end{Vmatrix}$"),
        "$mat(delim: \"‖\", a, b; c, d)$"
    );
    // Depth-aware nested matrix translation
    assert_eq!(
        latex_to_typst_content(
            r"$\begin{pmatrix} a & \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \\ c & d \end{pmatrix}$"
        ),
        r#"$mat(a, mat(delim: "[", 1, 2; 3, 4); c, d)$"#
    );
}

#[test]
fn escapes_plain_text_with_zero_math_parsing() {
    use super::escape_typst_plain;

    assert_eq!(
        escape_typst_plain("Price: $5 to $10 #tag *bold* _em_ [x]"),
        r#"#("Price: $5 to $10 #tag *bold* _em_ [x]")"#
    );
    assert_eq!(
        escape_typst_plain("= Heading\n- item"),
        r#"#("= Heading") \ #("- item")"#
    );
    assert_eq!(
        escape_typst_plain(r#"Quotes "hi" 'ok' -- --- ... \path"#),
        r#"#("Quotes \"hi\" 'ok' -- --- ... \\path")"#
    );
}

#[test]
fn translates_mhchem_ce_to_valid_typst_math() {
    assert_eq!(latex_to_typst_content(r"\ce{H2O}"), r#"$"H"_2 "O"$"#);
    assert_eq!(latex_to_typst_content(r"$\ce{H2O}$"), r#"$"H"_2 "O"$"#);
    assert_eq!(
        latex_to_typst_content(r"Water (\ce{H2O})"),
        r#"Water ($"H"_2 "O"$)"#
    );
    assert_eq!(
        latex_to_typst_content(r"$\ce{2 H2 + O2 -> 2 H2O}$"),
        r#"$2 "H"_2 + "O"_2 -> 2 "H"_2 "O"$"#
    );
    assert_eq!(latex_to_typst_content(r"$\ce{Fe^{3+}}$"), r#"$"Fe"^(3+)$"#);
    assert_eq!(
        latex_to_typst_content(r"$\ce{SO4^{2-}}$"),
        r#"$"SO"_4^(2-)$"#
    );
    assert_eq!(
        latex_to_typst_content(r"$\ce{Ca(OH)2}$"),
        r#"$"Ca"("OH")_2$"#
    );
}

#[test]
fn translates_long_arrows_and_geometric_symbols_to_typst() {
    assert_eq!(
        latex_to_typst_content(r"$A \longrightarrow B$"),
        "$A arrow.r.long B$"
    );
    assert_eq!(
        latex_to_typst_content(
            r"$\diamond + \Diamond + \longleftarrow + \Longrightarrow + \odot + \ominus + \oslash$"
        ),
        "$diamond.stroked.small + diamond.stroked + arrow.l.long + arrow.r.double.long + dot.o + minus.o + slash.o$"
    );
    let all_syms = latex_to_typst_content(
        r"$\longrightarrow \longleftarrow \longleftrightarrow \Longrightarrow \Longleftarrow \Longleftrightarrow \longmapsto \mapsto \hookrightarrow \hookleftarrow \uparrow \downarrow \updownarrow \Uparrow \Downarrow \Updownarrow \nearrow \searrow \swarrow \nwarrow \diamond \Diamond \lozenge \blacklozenge \square \Box \blacksquare \triangle \bigtriangleup \triangledown \bigtriangledown \star \ast \circ \bullet \odot \oplus \otimes \ominus \oslash \dagger \ddagger$",
    );
    assert!(
        !all_syms.contains('"'),
        "all arrows/geometric commands must map to Typst math symbols, not fallback quoted text: {all_syms}"
    );
}

#[test]
fn swallows_command_space_before_mathrm_and_escaped_braces_in_typst() {
    assert_eq!(
        latex_to_typst_content(r"$\Delta \mathrm{x}$"),
        latex_to_typst_content(r"$\Delta\mathrm{x}$")
    );
    assert_eq!(
        latex_to_typst_content(r"$\Delta \mathrm{x}$"),
        r#"$Delta"x"$"#
    );
    assert_eq!(
        latex_to_typst_content(r"$\Delta \{x\}$"),
        latex_to_typst_content(r"$\Delta\{x\}$")
    );
    assert_eq!(latex_to_typst_content(r"$\Delta \{x\}$"), r"$Delta\{x\}$");
    // Must NOT merge digits into an invalid Typst identifier (`Delta2`)
    assert_eq!(latex_to_typst_content(r"$\Delta 2$"), "$Delta 2$");
    // Explicit space remains intact
    assert_eq!(latex_to_typst_content(r"$\Delta\ x$"), "$Delta space x$");
}

#[test]
fn preserves_utf8_trailing_backslash_and_malformed_escape_scanning() {
    // Multi-byte UTF-8 inside math spans and escaped delimiters stay intact without panicking.
    assert_eq!(latex_to_typst_content("$α + β$"), "$α + β$");
    assert_eq!(latex_to_typst_content("$$γ + δ$$"), "$display(γ + δ)$");
    // Unclosed math with trailing backslash does not panic or lose content.
    assert_eq!(latex_to_typst_content(r"$x + \"), r"\$x + \\");
    // Unclosed `$$` falls back to empty inline `$...$` span followed by escaped remainder.
    assert_eq!(latex_to_typst_content(r"$$x + \"), r"x + \\");
    // Escaped multi-byte UTF-8 after backslash inside math does not panic on char boundaries.
    assert_eq!(latex_to_typst_content(r"$x + \α$"), "$x + α$");
    // Escaped dollar inside math does not close the span prematurely.
    assert_eq!(latex_to_typst_content(r"$a + \$ + b$"), r"$a + \$ + b$");
    // Trailing backslash outside math is safely escaped.
    assert_eq!(latex_to_typst_content(r"trail \"), r"trail \\");
}
