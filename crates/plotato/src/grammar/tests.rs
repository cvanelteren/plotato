use super::*;

#[test]
fn fluent_rust_grammar_facade_builds_and_exports() {
    let table = Table::new()
        .with_f64("x", vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .with_f64("y", vec![1.2, 2.3, 3.1, 4.5, 2.0, 3.4, 4.2, 5.6])
        .unwrap()
        .with_str("hue", vec!["A", "A", "B", "B", "A", "A", "B", "B"])
        .unwrap()
        .with_str(
            "panel",
            vec!["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P2"],
        )
        .unwrap();

    let fig = Grammar::new(table)
        .aes(Aes::new().x("x").y("y").hue("hue"))
        .geom_point()
        .geom_smooth(SmoothMethod::Ols, true)
        .facet_wrap("panel", Some(2), FacetScales::Fixed)
        .title("Rust Facade Grammar")
        .xlabel("X")
        .ylabel("Y")
        .render()
        .expect("render Grammar");

    assert_eq!(fig.spec().axes.len(), 2);
    let svg = fig.to_svg().expect("svg");
    assert!(svg.contains("Rust Facade Grammar"));
    assert!(svg.contains("panel = P1"));
    assert!(svg.contains("panel = P2"));
}
