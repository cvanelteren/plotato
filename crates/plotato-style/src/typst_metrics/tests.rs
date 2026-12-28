use super::{has_typst_tall_math, strip_typst_markup_for_metrics};

#[test]
fn unwraps_styled_typst_functions_and_inline_markup() {
    assert_eq!(strip_typst_markup_for_metrics("#text(fill: red)[$x$]"), "x");
    assert_eq!(
        strip_typst_markup_for_metrics("#text(fill: red)[*Peak*]"),
        "Peak"
    );
    assert_eq!(
        strip_typst_markup_for_metrics("Signal _alpha_ `v1` #super[2]"),
        "Signal alpha v1 2"
    );
    assert_eq!(
        strip_typst_markup_for_metrics("A#h(4pt)B #sym.alpha"),
        "A B α"
    );
    assert_eq!(
        strip_typst_markup_for_metrics("#highlight(fill: yellow)[#text(weight: \"bold\")[Hi]]"),
        "Hi"
    );
}

#[test]
fn reduces_typst_math_constructs_to_realistic_visible_length() {
    assert_eq!(strip_typst_markup_for_metrics("$frac(a + b, c)$"), "a + b");
    assert_eq!(strip_typst_markup_for_metrics("$sqrt(x)$"), "√x");
    assert_eq!(
        strip_typst_markup_for_metrics("$bold(F) + cal(L) + bb(R) + upright(d) x$"),
        "F + L + R + d x"
    );
    let complex = strip_typst_markup_for_metrics("$x_t = frac(a + b, c) + sum_(i=1)^n alpha_i$");
    assert!(complex.contains('∑'), "got: {complex}");
    assert!(complex.contains('α'), "got: {complex}");
    assert!(
        complex.chars().count() < 26,
        "expected compact visible length, got {}: {complex}",
        complex.chars().count()
    );
    assert!(has_typst_tall_math("$x_t = frac(a + b, c)$"));
    assert!(!has_typst_tall_math("$x_t = alpha + beta$"));
}

#[test]
fn preserves_word_internal_underscores_and_escapes() {
    assert_eq!(strip_typst_markup_for_metrics("foo_bar"), "foo_bar");
    assert_eq!(strip_typst_markup_for_metrics(r"Cost: \$5"), "Cost: $5");
}

#[test]
fn handles_multibyte_utf8_escapes_and_unterminated_comments_without_panicking() {
    assert_eq!(strip_typst_markup_for_metrics(r"\é"), "é");
    assert!(!has_typst_tall_math(r"\é"));
    assert_eq!(strip_typst_markup_for_metrics("/*é"), "");
    assert_eq!(strip_typst_markup_for_metrics("//é"), "");
    assert_eq!(strip_typst_markup_for_metrics(r"#text[\é]"), "é");
    assert_eq!(strip_typst_markup_for_metrics(r"$\é$"), "é");
    assert_eq!(strip_typst_markup_for_metrics(r"*caf\é*"), "café");
    assert_eq!(strip_typst_markup_for_metrics(r"_caf\é_"), "café");
    assert_eq!(
        strip_typst_markup_for_metrics(r#"#text("caf\é")[hello]"#),
        "hello"
    );
    assert_eq!(strip_typst_markup_for_metrics(r#"$"caf\é"$"#), "café");
}
