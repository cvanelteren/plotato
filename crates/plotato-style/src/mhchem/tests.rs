use super::*;

fn assert_no_circular_dots(s: &str) {
    assert!(
        !s.contains('·') && !s.contains('•') && !s.contains('●'),
        "output must never contain circular/middle dots (·, •, ●): {s:?}"
    );
}

#[test]
fn inorganic_element_stoichiometry() {
    assert_eq!(format_chem_formula("H2O"), "H₂O");
    assert_eq!(format_chem_formula("CO2"), "CO₂");
    assert_eq!(format_chem_formula("H2SO4"), "H₂SO₄");
    assert_eq!(format_chem_formula("Ca(OH)2"), "Ca(OH)₂");
    assert_eq!(format_chem_formula("Fe2(SO4)3"), "Fe₂(SO₄)₃");
    assert_eq!(format_chem_formula("(NH4)2Cr2O7"), "(NH₄)₂Cr₂O₇");
    assert_eq!(format_chem_formula("Al2(SO4)3"), "Al₂(SO₄)₃");
    assert_eq!(format_chem_formula("K4[Fe(CN)6]"), "K₄[Fe(CN)₆]");
    assert_eq!(format_chem_formula("[Cu(NH3)4]SO4"), "[Cu(NH₃)₄]SO₄");
    assert_eq!(format_chem_formula("[Pt(NH3)2Cl2]"), "[Pt(NH₃)₂Cl₂]");
}

#[test]
fn stoichiometric_coefficients_and_balanced_reactions() {
    assert_eq!(
        format_chem_formula("2 H2 + O2 -> 2 H2O"),
        "2 H₂ + O₂ → 2 H₂O"
    );
    assert_eq!(
        format_chem_formula("4 Fe + 3 O2 -> 2 Fe2O3"),
        "4 Fe + 3 O₂ → 2 Fe₂O₃"
    );
    assert_eq!(
        format_chem_formula("H2 + 1/2 O2 -> H2O"),
        "H₂ + 1/2 O₂ → H₂O"
    );
    assert_eq!(
        format_chem_formula("0.5 O2 + H2 -> H2O"),
        "0.5 O₂ + H₂ → H₂O"
    );
    assert_eq!(
        format_chem_formula("2 KMnO4 + 16 HCl -> 2 KCl + 2 MnCl2 + 5 Cl2 + 8 H2O"),
        "2 KMnO₄ + 16 HCl → 2 KCl + 2 MnCl₂ + 5 Cl₂ + 8 H₂O"
    );
    assert_eq!(format_chem_formula("2H2O"), "2H₂O");
    assert_eq!(format_chem_formula("2 (NH4)2SO4"), "2 (NH₄)₂SO₄");
}

#[test]
fn ions_and_explicit_or_implicit_charges() {
    assert_eq!(format_chem_formula("Fe^3+"), "Fe³⁺");
    assert_eq!(format_chem_formula("Fe^{3+}"), "Fe³⁺");
    assert_eq!(format_chem_formula("SO4^2-"), "SO₄²⁻");
    assert_eq!(format_chem_formula("SO4^{2-}"), "SO₄²⁻");
    assert_eq!(format_chem_formula("NH4+"), "NH₄⁺");
    assert_eq!(format_chem_formula("OH-"), "OH⁻");
    assert_eq!(format_chem_formula("H+"), "H⁺");
    assert_eq!(format_chem_formula("e-"), "e⁻");
    assert_eq!(format_chem_formula("H3O+"), "H₃O⁺");
    assert_eq!(format_chem_formula("PO4^3-"), "PO₄³⁻");
    assert_eq!(format_chem_formula("Cr2O7^2-"), "Cr₂O₇²⁻");
    assert_eq!(format_chem_formula("MnO4-"), "MnO₄⁻");
    assert_eq!(format_chem_formula("[Fe(CN)6]^4-"), "[Fe(CN)₆]⁴⁻");
    assert_eq!(format_chem_formula("[Ag(NH3)2]+"), "[Ag(NH₃)₂]⁺");
    assert_eq!(format_chem_formula("M^{n+}"), "Mⁿ⁺");
    assert_eq!(format_chem_formula("O2^2-"), "O₂²⁻");
    assert_eq!(format_chem_formula("O2-"), "O₂⁻");
    assert_eq!(format_chem_formula("SO4^2-->SO2"), "SO₄²⁻ → SO₂");
}

#[test]
fn electrochemical_half_reactions_and_redox() {
    assert_eq!(
        format_chem_formula("2 H+(aq) + 2 e- -> H2(g)"),
        "2 H⁺(aq) + 2 e⁻ → H₂(g)"
    );
    assert_eq!(
        format_chem_formula("Zn(s) + Cu^2+(aq) -> Zn^2+(aq) + Cu(s)"),
        "Zn(s) + Cu²⁺(aq) → Zn²⁺(aq) + Cu(s)"
    );
    assert_eq!(
        format_chem_formula("MnO4-(aq) + 8 H+(aq) + 5 e- -> Mn^2+(aq) + 4 H2O(l)"),
        "MnO₄⁻(aq) + 8 H⁺(aq) + 5 e⁻ → Mn²⁺(aq) + 4 H₂O(l)"
    );
    assert_eq!(
        format_chem_formula("Cr2O7^2-(aq) + 14 H+(aq) + 6 e- -> 2 Cr^3+(aq) + 7 H2O(l)"),
        "Cr₂O₇²⁻(aq) + 14 H⁺(aq) + 6 e⁻ → 2 Cr³⁺(aq) + 7 H₂O(l)"
    );
    assert_eq!(
        format_chem_formula("O2(g) + 4 H+(aq) + 4 e- -> 2 H2O(l)"),
        "O₂(g) + 4 H⁺(aq) + 4 e⁻ → 2 H₂O(l)"
    );
    assert_eq!(
        format_chem_formula("LiCoO2 <=> Li_{1-x}CoO2 + x Li+ + x e-"),
        "LiCoO₂ ⇌ Li₁₋ₓCoO₂ + x Li⁺ + x e⁻"
    );
}

#[test]
fn nuclear_chemistry_isotopes_and_decay() {
    assert_eq!(format_chem_formula("^14C"), "¹⁴C");
    assert_eq!(format_chem_formula("^{235}_{92}U"), "²³⁵₉₂U");
    assert_eq!(format_chem_formula("^2H"), "²H");
    assert_eq!(format_chem_formula("^235_92U"), "²³⁵₉₂U");
    assert_eq!(format_chem_formula("{}^{238}_{92}U"), "²³⁸₉₂U");
    assert_eq!(
        format_chem_formula(
            "^{235}_{92}U + ^{1}_{0}n -> ^{141}_{56}Ba + ^{92}_{36}Kr + 3 ^{1}_{0}n"
        ),
        "²³⁵₉₂U + ¹₀n → ¹⁴¹₅₆Ba + ⁹²₃₆Kr + 3 ¹₀n"
    );
    assert_eq!(
        format_chem_formula(r"^{14}_{6}C -> ^{14}_{7}N + ^{0}_{-1}e + \bar{\nu}_e"),
        "¹⁴₆C → ¹⁴₇N + ⁰₋₁e + ν\u{0304}ₑ"
    );
    assert_eq!(
        format_chem_formula("^{2}_{1}H + ^{3}_{1}H -> ^{4}_{2}He + ^{1}_{0}n"),
        "²₁H + ³₁H → ⁴₂He + ¹₀n"
    );
    assert_eq!(
        format_chem_formula(r"^{99m}_{43}Tc -> ^{99}_{43}Tc + \gamma"),
        "⁹⁹ᵐ₄₃Tc → ⁹⁹₄₃Tc + γ"
    );
}

#[test]
fn organic_chemistry_bonds_and_functional_groups() {
    assert_eq!(format_chem_formula("C6H12O6"), "C₆H₁₂O₆");
    assert_eq!(format_chem_formula("CH3CH2OH"), "CH₃CH₂OH");
    assert_eq!(format_chem_formula("CH3-CH2-OH"), "CH₃-CH₂-OH");
    assert_eq!(format_chem_formula("CH2=CH2"), "CH₂=CH₂");
    assert_eq!(format_chem_formula("HC#CH"), "HC≡CH");
    assert_eq!(format_chem_formula("N#N"), "N≡N");
    assert_eq!(format_chem_formula("H-C#N"), "H-C≡N");
    assert_eq!(format_chem_formula("CH3(CH2)4CH3"), "CH₃(CH₂)₄CH₃");
    assert_eq!(format_chem_formula("CH3-C(=O)-OH"), "CH₃-C(=O)-OH");
    assert_eq!(format_chem_formula("C_nH_{2n+2}"), "CₙH₂ₙ₊₂");
    assert_eq!(format_chem_formula("C_$n$H_{2$n$+2}"), "CₙH₂ₙ₊₂");
    assert_eq!(format_chem_formula("CH3COO-"), "CH₃COO⁻");
    assert_eq!(format_chem_formula("H3N+-CH2-COO-"), "H₃N⁺-CH₂-COO⁻");
    assert_eq!(format_chem_formula("2-propanol"), "2-propanol");
    assert_eq!(format_chem_formula("1,3-butadiene"), "1,3-butadiene");
    assert_eq!(
        format_chem_formula(r"H3C\bond{-}CH\bond{=}CH\bond{#}CH"),
        "H₃C-CH=CH≡CH"
    );
    assert_eq!(
        format_chem_formula("C6H12O6(aq) + 6 O2(g) -> 6 CO2(g) + 6 H2O(l)"),
        "C₆H₁₂O₆(aq) + 6 O₂(g) → 6 CO₂(g) + 6 H₂O(l)"
    );
}

#[test]
fn reaction_arrows_and_annotations() {
    assert_eq!(format_chem_formula("A -> B"), "A → B");
    assert_eq!(format_chem_formula("A->B"), "A → B");
    assert_eq!(format_chem_formula("A <- B"), "A ← B");
    assert_eq!(format_chem_formula("A <=> B"), "A ⇌ B");
    assert_eq!(format_chem_formula("A <-> B"), "A ↔ B");
    assert_eq!(
        format_chem_formula(r"A ->[cat][\Delta] B"),
        "A →[cat / Δ] B"
    );
    assert_eq!(
        format_chem_formula(r"2 H2O2(aq) ->[MnO2] 2 H2O(l) + O2(g)"),
        "2 H₂O₂(aq) →[MnO₂] 2 H₂O(l) + O₂(g)"
    );
    assert_eq!(
        format_chem_formula(r"CaCO3(s) ->[\Delta] CaO(s) + CO2(g)"),
        "CaCO₃(s) →[Δ] CaO(s) + CO₂(g)"
    );
    assert_eq!(
        format_chem_formula(r"CH3COOH + CH3OH <=>[H2SO4][\Delta] CH3COOCH3 + H2O"),
        "CH₃COOH + CH₃OH ⇌[H₂SO₄ / Δ] CH₃COOCH₃ + H₂O"
    );
    assert_eq!(format_chem_formula(r"A ->[][h\nu] B"), "A →[hν] B");
    assert_eq!(format_chem_formula("O=N-O- <-> ^-O-N=O"), "O=N-O⁻ ↔ ⁻O-N=O");
    assert_eq!(format_chem_formula("OH-->H2O"), "OH⁻ → H₂O");
}

#[test]
fn hydrates_adducts_and_radicals_use_dot_operator_never_circular_dot() {
    let hydrate_spaced = format_chem_formula("CuSO4 * 5 H2O");
    assert_eq!(hydrate_spaced, "CuSO₄ ⋅ 5 H₂O");
    assert_no_circular_dots(&hydrate_spaced);

    let hydrate_compact = format_chem_formula("CuSO4.5H2O");
    assert_eq!(hydrate_compact, "CuSO₄⋅5H₂O");
    assert_no_circular_dots(&hydrate_compact);

    let borax = format_chem_formula("Na2[B4O5(OH)4] * 8 H2O");
    assert_eq!(borax, "Na₂[B₄O₅(OH)₄] ⋅ 8 H₂O");
    assert_no_circular_dots(&borax);

    let alum = format_chem_formula("KAl(SO4)2 * 12 H2O");
    assert_eq!(alum, "KAl(SO₄)₂ ⋅ 12 H₂O");
    assert_no_circular_dots(&alum);

    let radical = format_chem_formula("Cl2 ->[h\\nu] 2 Cl.");
    assert_eq!(radical, "Cl₂ →[hν] 2 Cl⋅");
    assert_no_circular_dots(&radical);

    let hydroxyl = format_chem_formula(".OH");
    assert_eq!(hydroxyl, "⋅OH");
    assert_no_circular_dots(&hydroxyl);

    // Even explicit `\cdot` inside `\ce{...}` maps to U+22C5 `⋅`, never U+00B7 `·`
    let explicit_cdot = format_chem_formula(r"FeSO4 \cdot 7 H2O");
    assert_eq!(explicit_cdot, "FeSO₄ ⋅ 7 H₂O");
    assert_no_circular_dots(&explicit_cdot);
}

#[test]
fn phase_states_stay_upright_normal_text() {
    assert_eq!(
        format_chem_formula("NaCl(s) ->[H2O] Na+(aq) + Cl-(aq)"),
        "NaCl(s) →[H₂O] Na⁺(aq) + Cl⁻(aq)"
    );
    assert_eq!(
        format_chem_formula("Ag+(aq) + Cl-(aq) -> AgCl(s)"),
        "Ag⁺(aq) + Cl⁻(aq) → AgCl(s)"
    );
    assert_eq!(
        format_chem_formula("N2(g) + 3 H2(g) <=> 2 NH3(g)"),
        "N₂(g) + 3 H₂(g) ⇌ 2 NH₃(g)"
    );
    assert_eq!(
        format_chem_formula("H2O(s) <=> H2O(l) <=> H2O(g)"),
        "H₂O(s) ⇌ H₂O(l) ⇌ H₂O(g)"
    );
}

#[test]
fn expand_mhchem_in_text_outside_and_inside_math() {
    // Fast path without `\ce`
    assert_eq!(expand_mhchem_in_text("Plain title"), "Plain title");
    assert_eq!(expand_mhchem_in_text(r"\center{H2O}"), r"\center{H2O}");

    // Outside `$...$`
    assert_eq!(
        expand_mhchem_in_text(r"Haber process: \ce{N2(g) + 3 H2(g) <=> 2 NH3(g)}"),
        "Haber process: N₂(g) + 3 H₂(g) ⇌ 2 NH₃(g)"
    );

    // Inside `$...$` and `$$...$$`
    assert_eq!(expand_mhchem_in_text(r"$\ce{H2O}$"), "$H₂O$");
    assert_eq!(
        expand_mhchem_in_text(r"pH = $-\log[\ce{H+}]$"),
        r"pH = $-\log[H⁺]$"
    );
    assert_eq!(
        expand_mhchem_in_text(r"$K_a = \frac{[\ce{H+}][\ce{CH3COO-}]}{[\ce{CH3COOH}]}$"),
        r"$K_a = \frac{[H⁺][CH₃COO⁻]}{[CH₃COOH]}$"
    );
    assert_eq!(
        expand_mhchem_in_text(r"$$\ce{2 H2 + O2 -> 2 H2O}$$"),
        "$$2 H₂ + O₂ → 2 H₂O$$"
    );

    // Mixed math and `\ce{...}` in scientific axis labels
    assert_eq!(
        expand_mhchem_in_text(r"Concentration ($[\ce{Fe^3+}]$, mmol L$^{-1}$)"),
        r"Concentration ($[Fe³⁺]$, mmol L$^{-1}$)"
    );

    // Non-Unicode script fallback preserves `^{...}` inside `$...$` for positioned runs
    // and uses readable `^(...)` outside `$...$`
    assert_eq!(expand_mhchem_in_text(r"\ce{Fe^{III}}"), "Fe^(III)");
    assert_eq!(expand_mhchem_in_text(r"$\ce{Fe^{III}}$"), "$Fe^{III}$");
}

#[test]
fn edge_cases_and_malformed_inputs_never_panic() {
    assert_eq!(format_chem_formula(""), "");
    assert_eq!(format_chem_formula("   "), "");
    assert_eq!(expand_mhchem_in_text(""), "");
    assert_eq!(expand_mhchem_in_text(r"\ce{}"), "");
    assert_eq!(expand_mhchem_in_text(r"\ce{H2O"), r"\ce{H2O");
    assert_eq!(expand_mhchem_in_text(r"\ce{Fe^{3+"), r"\ce{Fe^{3+");
    assert_eq!(expand_mhchem_in_text(r"\ce H2O"), r"\ce H2O");
    assert_eq!(expand_mhchem_in_text(r"\\ce{H2O}"), r"\\ce{H2O}");
    assert_eq!(
        expand_mhchem_in_text(r"Cost \$5 for \ce{H2O}"),
        r"Cost \$5 for H₂O"
    );
    assert_eq!(format_chem_formula("H^"), "H^");
    assert_eq!(format_chem_formula("H_"), "H_");
    assert_eq!(format_chem_formula("{{H2O}}"), "H₂O");
    assert_eq!(format_chem_formula("A ->[unclosed B"), "A → [unclosed B");
    assert_eq!(
        format_chem_formula(r"A ->[$\Delta$][h$\nu$] B"),
        "A →[Δ / hν] B"
    );
    assert_eq!(
        format_chem_formula(r"2 H2O2 ->[\text{cat.}] 2 H2O + O2 \uparrow"),
        "2 H₂O₂ →[cat.] 2 H₂O + O₂ ↑"
    );
}

#[test]
fn audit_nested_braced_scripts_and_explicit_subscript_charges() {
    // HIGH 2: nested braced scripts parsed recursively
    assert_eq!(format_chem_formula(r"E_{Fe^{3+}}"), "E_(Fe³⁺)");
    assert_eq!(format_chem_formula(r"E_{Fe^{3+}/Fe^{2+}}"), "E_(Fe³⁺/Fe²⁺)");
    assert_eq!(
        format_chem_formula(r"A_{C_{12}H_{22}O_{11}}"),
        "A_(C₁₂H₂₂O₁₁)"
    );
    assert_eq!(
        expand_mhchem_in_text(r"$\ce{E_{Fe^{3+}/Fe^{2+}}}$"),
        "$E_{Fe³⁺/Fe²⁺}$"
    );
    assert_eq!(
        expand_mhchem_in_text(r"$\ce{A_{C_{12}H_{22}O_{11}}}$"),
        "$A_{C₁₂H₂₂O₁₁}$"
    );

    // HIGH 3: trailing implicit charges and `-->` after explicit subscript `_`
    assert_eq!(format_chem_formula("NH_4+"), "NH₄⁺");
    assert_eq!(format_chem_formula("O_2-"), "O₂⁻");
    assert_eq!(format_chem_formula("H_2+"), "H₂⁺");
    assert_eq!(format_chem_formula("C_nH_{2n+1}+"), "CₙH₂ₙ₊₁⁺");
    assert_eq!(format_chem_formula("NH_4+(aq)"), "NH₄⁺(aq)");
    assert_eq!(format_chem_formula("O_2-->H2O"), "O₂⁻ → H₂O");
    assert_eq!(format_chem_formula("H_2-O"), "H₂-O");

    // HIGH 4: sign-first unbraced superscripts (`^+3`, `^-2`, `^-1`)
    assert_eq!(format_chem_formula("Fe^+3"), "Fe⁺³");
    assert_eq!(format_chem_formula("SO4^-2"), "SO₄⁻²");
    assert_eq!(format_chem_formula("A^-1"), "A⁻¹");
    assert_eq!(format_chem_formula("A ->[10^-3 M] B"), "A →[10⁻³ M] B");
    // Preserve repeated signs and leading bond/charge syntax
    assert_eq!(format_chem_formula("Ca^++"), "Ca⁺⁺");
    assert_eq!(format_chem_formula("O^--"), "O⁻⁻");
    assert_eq!(format_chem_formula("^-O-N=O"), "⁻O-N=O");
}

#[test]
fn audit_braced_groups_nested_ce_multicharges_inline_math_and_boundaries() {
    // MEDIUM 1: braced sub-groups reset `prev` so isolated operators stay literal
    assert_eq!(format_chem_formula("O{-}H"), "O-H");
    assert_eq!(format_chem_formula("CH3{-}CH3"), "CH₃-CH₃");
    assert_eq!(format_chem_formula("A{+}B"), "A+B");
    assert_eq!(format_chem_formula("CH3{-}2"), "CH₃-2");
    assert_eq!(format_chem_formula("{NH4}+"), "NH₄⁺");
    assert_eq!(format_chem_formula("{NH_4}+"), "NH₄⁺");

    // MEDIUM 2: nested `\ce{...}` inside `\ce{...}` and `\text{...}`
    assert_eq!(format_chem_formula(r"A ->[\ce{H2O}] B"), "A →[H₂O] B");
    assert_eq!(
        format_chem_formula(r"A ->[\text{in \ce{H2O}}] B"),
        "A →[in H₂O] B"
    );
    assert_eq!(format_chem_formula(r"\ce{NH4}+"), "NH₄⁺");

    // MEDIUM 3: unbraced lowercase variable multi-charges preserve all signs
    assert_eq!(format_chem_formula("M^n+"), "Mⁿ⁺");
    assert_eq!(format_chem_formula("M^n++"), "Mⁿ⁺⁺");
    assert_eq!(format_chem_formula("X^x--"), "Xˣ⁻⁻");
    assert_eq!(format_chem_formula("M^n-->X"), "Mⁿ⁻ → X");

    // MEDIUM 4: inline `$...$` delegates to `mathtext` and math font wrappers parse scripts
    assert_eq!(format_chem_formula(r"$\frac{1}{2}$ O2"), "1/2 O₂");
    assert_eq!(format_chem_formula(r"A ->[${x^2}$] B"), "A →[x²] B");
    assert_eq!(
        format_chem_formula(r"A ->[$\sqrt{x+1}$][$\log K$] B"),
        "A →[√(x+1) / log K] B"
    );
    assert_eq!(
        format_chem_formula(r"A ->[$\left(a+b\right)$] B"),
        "A →[(a+b)] B"
    );
    assert_eq!(
        format_chem_formula(r"A ->[$\sum_{i=1}^n x_i$] B"),
        "A →[∑ᵢ₌₁ⁿ xᵢ] B"
    );
    assert_eq!(
        format_chem_formula(r"A ->[$\int_0^1 f(x)$] B"),
        "A →[∫₀¹ f(x)] B"
    );
    let inline_cdot = format_chem_formula(r"CuSO4 $\cdot$ 5 H2O");
    assert_eq!(inline_cdot, "CuSO₄ ⋅ 5 H₂O");
    assert_no_circular_dots(&inline_cdot);

    assert_eq!(format_chem_formula(r"\mathrm{H_2O}"), "H₂O");
    assert_eq!(format_chem_formula(r"\mathbf{Fe^{3+}}"), "Fe³⁺");
    assert_eq!(format_chem_formula(r"\mathsf{SO_4^{2-}}"), "SO₄²⁻");
    assert_eq!(format_chem_formula(r"\mathtt{x_0 + y_1}"), "x₀ + y₁");
    assert_eq!(format_chem_formula(r"\mathrm{NH_4}+"), "NH₄⁺");

    // MEDIUM 5(3): TeX spacing/operator escapes as charge boundaries
    assert_eq!(format_chem_formula(r"Fe^3+\,"), "Fe³⁺");
    assert_eq!(format_chem_formula(r"Fe^3+\,Cl-"), "Fe³⁺ Cl⁻");
    assert_eq!(format_chem_formula(r"H+\quad"), "H⁺");
    assert_eq!(format_chem_formula(r"H+\quad + OH-"), "H⁺ + OH⁻");
    assert_eq!(format_chem_formula(r"Cu^2+\cdot 5 H2O"), "Cu²⁺⋅ 5 H₂O");
    assert_eq!(format_chem_formula(r"H+\rightarrow H2"), "H⁺→ H₂");

    // MEDIUM 5(4): zwitterion `+` before parenthesized/bracketed chain
    assert_eq!(format_chem_formula("H3N+-(CH2)2-COO-"), "H₃N⁺-(CH₂)₂-COO⁻");
    assert_eq!(format_chem_formula("H3N+-[CH2]2-COO-"), "H₃N⁺-[CH₂]₂-COO⁻");

    // MEDIUM 5(5): whitespace after `^`/`_` is skipped rather than captured as script arg
    assert_eq!(format_chem_formula("H^ 2"), "H²");
    assert_eq!(format_chem_formula("H_ 2"), "H₂");
    assert_eq!(format_chem_formula("H^ {3+}"), "H³⁺");
    assert_eq!(format_chem_formula("{H^ }"), "H");
}

#[test]
fn expand_mhchem_in_text_escapes_math_metacharacters_and_text_wrappers() {
    // HIGH 1: literal metacharacters escaped inside `$...$`
    assert_eq!(
        expand_mhchem_in_text(r"$a + \ce{\$5} + x^2$"),
        r"$a + \$5 + x^2$"
    );
    assert_eq!(
        expand_mhchem_in_text(r"$\frac{\ce{A\}B}}{2}$"),
        r"$\frac{A\}B}{2}$"
    );
    assert_eq!(expand_mhchem_in_text(r"$\ce{A\{B\}}$"), r"$A\{B\}$");
    assert_eq!(expand_mhchem_in_text(r"$\ce{A\_2}$"), r"$A\_2$");
    assert_eq!(expand_mhchem_in_text(r"$\ce{A\^2}$"), r"$A\^2$");
    assert_eq!(
        expand_mhchem_in_text(r"$\ce{A ->[\text{k_1}] B}$"),
        r"$A →[k\_1] B$"
    );

    // MEDIUM 5(1): `\ce{...}` inside `\text{...}` within `$...$` uses readable fallbacks
    assert_eq!(
        expand_mhchem_in_text(r"$\text{Ion: \ce{Fe^{III}}}$"),
        r"$\text{Ion: Fe^(III)}$"
    );
    assert_eq!(
        expand_mhchem_in_text(r"$\text{Cost \ce{\$5} and \ce{A\}B}}$"),
        r"$\text{Cost \$5 and A\}B}$"
    );
}
