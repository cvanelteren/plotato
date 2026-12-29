use plotato_style::{
    Color, font_metrics, format_mathtext, layout_mathtext, parse_mathtext_lines,
    parse_mathtext_runs,
};

#[test]
fn mathtext_parser_and_layout_cover_commands_accents_matrices_and_mhchem() {
    let expressions = [
        r"$\frac{a + b}{c^2 - d_0}$",
        r"$\dfrac{\partial^2 u}{\partial t^2} = c^2 \nabla^2 u$",
        r"$\tfrac{1}{2} \sqrt{x^2 + y^2} + \sqrt[3]{27}$",
        r"$\binom{n}{k} = \frac{n!}{k!(n-k)!}$",
        r"$\sum_{i=1}^{n} \prod_{j=1}^{m} \int_{0}^{\infty} \oint_C f(x)\,dx$",
        r"$\hat{x} + \bar{y} + \vec{v} + \tilde{z} + \dot{q} + \ddot{r} + \overline{AB} + \underline{CD}$",
        r"$\left( \frac{1}{1+x} \right) \left[ a, b \right] \left\{ x \mid x > 0 \right\}$",
        r"$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{bmatrix} a & b \\ c & d \end{bmatrix}$",
        r"$\begin{cases} x^2 & x \ge 0 \\ -x & x < 0 \end{cases}$",
        r"$\overset{*}{=} \underset{n\to\infty}{\lim} \stackrel{?}{=}$",
        r"$\mathbf{F} = m\mathit{a} + \mathrm{d}p/\mathrm{d}t + \mathcal{L} + \mathbb{R}^3 + \mathsf{X} + \mathtt{0xFF}$",
        r"$\text{Rate } k = A \exp\!\left(-\frac{E_a}{RT}\right)$",
        r"$\alpha \beta \gamma \delta \epsilon \varepsilon \zeta \eta \theta \vartheta \iota \kappa \lambda \mu \nu \xi \pi \varpi \rho \varrho \sigma \varsigma \tau \upsilon \phi \varphi \chi \psi \omega$",
        r"$\Gamma \Delta \Theta \Lambda \Xi \Pi \Sigma \Upsilon \Phi \Psi \Omega$",
        r"$\pm \mp \times \div \cdot \ast \star \circ \bullet \oplus \otimes \leq \geq \neq \approx \equiv \sim \simeq \cong \propto \ll \gg \in \notin \subset \subseteq \cup \cap \emptyset \forall \exists \neg \land \lor \to \leftarrow \leftrightarrow \Rightarrow \Leftarrow \Leftrightarrow \infty \hbar \ell \Re \Im \wp \aleph$",
        r"$\sin(x) + \cos(x) + \tan(x) + \log_{10}(x) + \ln(x) + \det(A) + \arg\max_x$",
        r"$\ce{H2SO4 + 2 NaOH -> Na2SO4 + 2 H2O}$",
        r"$\ce{Fe^2+ + Ce^4+ <=> Fe^3+ + Ce^3+}$",
        r"$\ce{^{238}_{92}U -> ^{234}_{90}Th + ^{4}_{2}He}$",
        r"Mixed plain text and $E = mc^2$ with \$5 literal dollar",
    ];

    for expr in expressions {
        let runs = parse_mathtext_runs(expr);
        assert!(!runs.is_empty(), "parsed empty for {expr}");
        let lines = parse_mathtext_lines(expr);
        assert!(!lines.is_empty());
        let formatted = format_mathtext(expr);
        assert!(!formatted.is_empty());
        let laid = layout_mathtext(expr, 11.0, false, "sans-serif");
        assert!(
            laid.width_pt > 0.0 && laid.height_pt > 0.0,
            "zero box for {expr}"
        );
        let laid_bold = layout_mathtext(expr, 11.0, true, "serif");
        assert!(laid_bold.width_pt > 0.0);
        assert!(
            !laid.lines.is_empty() && !laid.line_baselines_pt.is_empty(),
            "expected positioned math layout lines for {expr}"
        );
    }

    // Exact chemistry formula verification (catches stubbed/broken mhchem conversion):
    let acid_base = format_mathtext(r"$\ce{H2SO4 + 2 NaOH -> Na2SO4 + 2 H2O}$");
    assert!(
        acid_base.contains("SO")
            && acid_base.contains("NaOH")
            && (acid_base.contains('→') || acid_base.contains("->"))
            && (acid_base.contains('₂') || acid_base.contains('2'))
            && (acid_base.contains('₄') || acid_base.contains('4')),
        "unexpected acid-base mhchem output: {acid_base:?}"
    );
    let redox = format_mathtext(r"$\ce{Fe^2+ + Ce^4+ <=> Fe^3+ + Ce^3+}$");
    assert!(
        redox.contains("Fe")
            && redox.contains("Ce")
            && (redox.contains('⇌') || redox.contains("->") || redox.contains('⇄'))
            && (redox.contains('⁺') || redox.contains('+')),
        "unexpected redox mhchem output: {redox:?}"
    );
    let isotope = format_mathtext(r"$\ce{^{238}_{92}U -> ^{234}_{90}Th + ^{4}_{2}He}$");
    assert!(
        isotope.contains('U') && isotope.contains("Th") && isotope.contains("He"),
        "unexpected nuclear isotope mhchem output: {isotope:?}"
    );
    // Relative layout verification: fraction must be taller than simple single-line text.
    let plain_box = layout_mathtext("$x + y$", 11.0, false, "sans-serif");
    let frac_box = layout_mathtext(r"$\frac{a + b}{c^2 - d_0}$", 11.0, false, "sans-serif");
    assert!(
        frac_box.height_pt > plain_box.height_pt * 1.2,
        "fraction height ({}) should exceed plain line height ({})",
        frac_box.height_pt,
        plain_box.height_pt
    );
}

#[test]
fn font_metrics_db_lookup_measurement_and_fallbacks() {
    let families = [
        "sans-serif",
        "serif",
        "monospace",
        "DejaVu Sans",
        "Liberation Sans",
        "NonExistentFamilyXYZ, sans-serif",
        "Noto Sans CJK SC, sans-serif",
    ];
    for fam in families {
        let w_reg = font_metrics::measure_plain_run_width_real(
            "Hello World 0123456789",
            10.0,
            false,
            false,
            fam,
        );
        let w_bold = font_metrics::measure_plain_run_width_real(
            "Hello World 0123456789",
            10.0,
            true,
            false,
            fam,
        );
        let w_ital = font_metrics::measure_plain_run_width_real(
            "Hello World 0123456789",
            10.0,
            false,
            true,
            fam,
        );
        assert!(w_reg.unwrap() > 20.0 && w_bold.unwrap() > 20.0 && w_ital.unwrap() > 20.0);
        let m_reg = font_metrics::resolve_font_metrics(fam, false, false);
        let m_bi = font_metrics::resolve_font_metrics(fam, true, true);
        assert!(
            m_reg.is_some(),
            "expected font metrics resolution for {fam}"
        );
        assert!(
            m_bi.is_some(),
            "expected bold-italic font metrics resolution for {fam}"
        );
    }
    let w_uni = font_metrics::measure_plain_run_width_real(
        "αβγ ± 10°C 日本語 ∑∫",
        10.0,
        false,
        false,
        "sans-serif",
    );
    assert!(w_uni.unwrap() > 10.0);
    let w_heros = font_metrics::measure_embedded_heros_width("Hello World", 10.0, false, false);
    let w_heros_long =
        font_metrics::measure_embedded_heros_width("Hello World Hello World", 10.0, false, false);
    assert!(w_heros > 20.0 && w_heros_long > w_heros * 1.8);

    assert!(font_metrics::is_cjk_family_name("Noto Sans CJK JP"));
    assert!(!font_metrics::is_cjk_family_name("DejaVu Sans"));
    assert!(font_metrics::is_default_sans_stack("sans-serif"));

    let fdb = font_metrics::fast_system_font_db();
    assert!(
        fdb.faces().next().is_some(),
        "fast_system_font_db should load at least one face"
    );
    assert!(font_metrics::load_mono_face_with(|_db, id| Some(id)).is_some());
    let _math_fb = font_metrics::load_fallback_math_with(|_db, id| Some(id));
    let _cjk_fb = font_metrics::load_fallback_cjk_with(None, |_db, id| Some(id));
    let _ = Color::BLACK;
}
