//! Internal Rust visual consistency & deterministic baseline checks for Plotato.
//!
//! Runs headlessly in pure Rust (no GPU required) across SVG, PDF, Typst, and HTML
//! backends to verify:
//!   1. Byte-for-byte determinism across repeated renders (catches HashMap ordering bugs).
//!   2. Exact visual equivalence across `FigureSpec` JSON round-trips (Python/Julia/C parity).
//!   3. Valid structural output across SVG, krilla PDF, Typst, and HTML backends.
//!   4. Stable SHA-256 visual baselines (`visual_baselines.json`); regenerate intentionally
//!      with `PLOTATO_UPDATE_BASELINES=1 cargo test -p plotato --test visual_consistency`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use plotato::{LegendLocation, ScaleKind, Side, Theme, subplots};

fn fnv1a_hex(bytes: &[u8]) -> String {
    // Stable, dependency-free 128-bit FNV-1a digest (two independent 64-bit lanes)
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for (i, &b) in bytes.iter().enumerate() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x00000100000001b3);
        h2 ^= u64::from(b).wrapping_add((i as u64).wrapping_mul(31));
        h2 = h2.wrapping_mul(0x00000100000001b3);
    }
    format!("{h1:016x}{h2:016x}")
}

fn baseline_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("visual_baselines.json")
}

fn build_cases() -> Vec<(&'static str, plotato::Figure)> {
    // 1. Line + scatter + legend + formatting
    let x: Vec<f64> = (0..60).map(|i| i as f64 * 0.1).collect();
    let y1: Vec<f64> = x.iter().map(|&v| v.sin()).collect();
    let y2: Vec<f64> = x.iter().step_by(6).map(|&v| v.cos()).collect();
    let x2: Vec<f64> = x.iter().step_by(6).copied().collect();

    let mut f_line = subplots(1, 1);
    f_line.size_in(5.0, 3.2).dpi(150.0);
    f_line
        .axes(0)
        .plot(&x, &y1, Some("sin(x)"))
        .scatter(&x2, &y2, Some("cos(x)"))
        .title("Deterministic Line + Scatter")
        .xlabel("x (rad)")
        .ylabel("amplitude")
        .grid(true)
        .legend(LegendLocation::UpperRight);

    // 2. Multi-subplot 1x2 with heatmap + outer colorbar + a-b-c labels
    let field: Vec<f64> = (0..64)
        .map(|k| {
            let r = (k / 8) as f64 / 7.0;
            let c = (k % 8) as f64 / 7.0;
            (r * std::f64::consts::PI).sin() * (c * std::f64::consts::PI).cos()
        })
        .collect();
    let mut f_multi = subplots(1, 2);
    f_multi
        .size_in(7.2, 3.1)
        .suptitle("Multi-Panel Visual Baseline")
        .abc("A.");
    f_multi
        .axes(0)
        .bar(&[1.0, 2.0, 3.0, 4.0], &[2.5, 4.1, 3.3, 5.2], Some("Series"))
        .title("Bars")
        .xlabel("Category")
        .ylabel("Value");
    f_multi
        .axes(1)
        .heatmap(&field, 8, 8, "IceFire")
        .title("Heatmap")
        .colorbar(Side::Right, "IceFire", -1.0, 1.0, Some("Signal"));

    // 3. Log scale + fill_between + dark theme
    let lx: Vec<f64> = (1..=30).map(|i| i as f64).collect();
    let ly_hi: Vec<f64> = lx.iter().map(|&v| v * v + 4.0).collect();
    let ly_lo: Vec<f64> = lx.iter().map(|&v| (v * v * 0.5).max(1.0)).collect();
    let mut f_log = subplots(1, 1);
    f_log.theme(Theme::dark()).size_in(4.8, 3.2);
    f_log
        .axes(0)
        .fill_between(&lx, &ly_lo, &ly_hi, Some("Band"))
        .plot(&lx, &ly_hi, Some("Upper"))
        .yscale(ScaleKind::Log { base: 10.0 })
        .title("Dark Log Scale")
        .xlabel("Step")
        .ylabel("Magnitude")
        .legend(LegendLocation::UpperLeft);

    // 4. Histogram
    let samples: Vec<f64> = (0..120)
        .map(|i| ((i as f64 * 0.37).sin() + (i as f64 * 0.13).cos()) * 2.0)
        .collect();
    let mut f_hist = subplots(1, 1);
    f_hist.size_in(4.5, 3.0);
    f_hist
        .axes(0)
        .histogram(&samples, 16, Some("Samples"))
        .title("Histogram Baseline")
        .xlabel("Value")
        .ylabel("Count");

    vec![
        ("line_scatter_legend", f_line),
        ("multi_subplot_heatmap_colorbar", f_multi),
        ("dark_log_fill_between", f_log),
        ("histogram_baseline", f_hist),
    ]
}

#[test]
fn rust_visual_consistency_and_baselines() {
    let cases = build_cases();
    let update = std::env::var("PLOTATO_UPDATE_BASELINES")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let mut actual: BTreeMap<String, String> = BTreeMap::new();

    for (name, fig) in &cases {
        // 1. Deterministic SVG across repeated renders
        let svg_a = fig.to_svg().expect("first svg render failed");
        let svg_b = fig.to_svg().expect("second svg render failed");
        assert!(svg_a.starts_with("<svg"), "{name}: invalid svg header");
        assert!(
            svg_a.trim_end().ends_with("</svg>"),
            "{name}: truncated svg"
        );
        assert_eq!(svg_a, svg_b, "{name}: non-deterministic SVG output");

        // 2. Exact visual identity across JSON FigureSpec round-trip
        let json = fig.to_json().expect("to_json failed");
        let rt_fig = plotato::Figure::from_json(&json).expect("from_json failed");
        let svg_rt = rt_fig.to_svg().expect("round-trip svg failed");
        assert_eq!(
            svg_a, svg_rt,
            "{name}: JSON FigureSpec round-trip changed rendered SVG"
        );

        // 3. Cross-backend structural checks (PDF, Typst, HTML)
        let pdf = fig.to_pdf().expect("krilla pdf render failed");
        assert!(pdf.starts_with(b"%PDF"), "{name}: invalid PDF header");
        assert!(pdf.len() > 800, "{name}: suspiciously small PDF");

        let typst = fig.to_typst().expect("typst render failed");
        assert!(typst.len() > 100, "{name}: suspiciously small Typst output");

        let html = fig.to_html().expect("html render failed");
        assert!(
            html.contains("<html") || html.contains("<svg"),
            "{name}: invalid HTML output"
        );

        actual.insert((*name).to_string(), fnv1a_hex(svg_a.as_bytes()));
    }

    let path = baseline_path();
    if update || !path.exists() {
        let mut out = String::from("{\n");
        for (idx, (k, v)) in actual.iter().enumerate() {
            let comma = if idx + 1 < actual.len() { "," } else { "" };
            out.push_str(&format!("  \"{k}\": \"{v}\"{comma}\n"));
        }
        out.push_str("}\n");
        std::fs::write(&path, out).expect("failed to write visual_baselines.json");
        return;
    }

    let raw = std::fs::read_to_string(&path).expect("failed to read visual_baselines.json");
    for (name, digest) in &actual {
        let needle = format!("\"{name}\": \"{digest}\"");
        assert!(
            raw.contains(&needle),
            "Visual baseline mismatch for `{name}` (got `{digest}`). \
             If this rendering change is intentional, run:\n  \
             PLOTATO_UPDATE_BASELINES=1 cargo test -p plotato --test visual_consistency"
        );
    }
}
