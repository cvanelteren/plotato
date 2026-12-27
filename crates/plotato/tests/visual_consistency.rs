//! Internal Rust visual consistency & deterministic baseline checks for Plotato.
//!
//! Runs headlessly in pure Rust (no GPU required) across SVG, PDF, Typst, and HTML
//! backends to verify:
//!   1. Byte-for-byte determinism across repeated renders (catches HashMap ordering bugs).
//!   2. Exact visual equivalence across `FigureSpec` JSON round-trips (Python/Julia/C parity).
//!   3. Valid structural output across SVG, krilla PDF, Typst, and HTML backends.
//!   4. Stable 128-bit FNV-1a visual baselines (`visual_baselines.json`); regenerate intentionally
//!      with `PLOTATO_UPDATE_BASELINES=1 cargo test -p plotato --test visual_consistency`.

mod common;

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use plotato::{BasemapPreset, GreatCircleConfig, subplots};

fn baseline_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("visual_baselines.json")
}

fn assert_spilhaus_has_no_wrap_chords(svg: &str, map_width_pt: f64) {
    // Coastlines and great-circle routes emit <polyline ... points="x,y x,y ..."/>.
    // A wrap chord across the Spilhaus square would produce a single polyline jump
    // exceeding 55% of the Spilhaus map box width.
    let max_step = map_width_pt * 0.55;
    let mut rest = svg;
    while let Some(idx) = rest.find("<polyline ") {
        let tag = &rest[idx..];
        let Some(end) = tag.find("/>") else {
            break;
        };
        let snippet = &tag[..end];
        if let Some(p_idx) = snippet.find("points=\"") {
            let pts_start = &snippet[p_idx + 8..];
            if let Some(q_end) = pts_start.find('"') {
                let pts_str = &pts_start[..q_end];
                let coords: Vec<(f64, f64)> = pts_str
                    .split_whitespace()
                    .filter_map(|pair| {
                        let (xs, ys) = pair.split_once(',')?;
                        Some((xs.parse::<f64>().ok()?, ys.parse::<f64>().ok()?))
                    })
                    .collect();
                for win in coords.windows(2) {
                    let dx = win[1].0 - win[0].0;
                    let dy = win[1].1 - win[0].1;
                    let dist = dx.hypot(dy);
                    assert!(
                        dist <= max_step,
                        "detected Spilhaus wrap chord of length {dist:.2}pt (limit {max_step:.2}pt): {:?} -> {:?}",
                        win[0],
                        win[1]
                    );
                }
            }
        }
        rest = &tag[end + 2..];
    }
}

#[test]
fn rust_visual_consistency_and_baselines() {
    let _canonical_guard = plotato_style::CanonicalFontMetricsGuard::enter();
    let cases = common::build_cases();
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
        let json_b = fig.to_json().expect("second to_json failed");
        assert_eq!(json, json_b, "{name}: non-deterministic JSON output");
        let rt_fig = plotato::Figure::from_json(&json)
            .unwrap_or_else(|e| panic!("{name}: from_json failed: {e}"));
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

        if *name == "geo_extended_projections" {
            // Standalone Spilhaus check (coastlines + land fill + routes): zero wrap chords
            let mut f_spil = subplots(1, 1);
            f_spil.size_in(5.0, 5.0).dpi(100.0);
            f_spil
                .axes(0)
                .geo_named("spilhaus", None, None)
                .expect("spilhaus")
                .basemap(BasemapPreset::Ocean)
                .title("Spilhaus Clipping Check");
            f_spil
                .axes(0)
                .great_circle(-122.4, 37.8, 139.7, 35.7, &GreatCircleConfig::default())
                .expect("Pacific route");
            f_spil
                .axes(0)
                .great_circle(18.4, -33.9, 151.2, -33.9, &GreatCircleConfig::default())
                .expect("Indian Ocean route");
            let spil_layout = plotato::solve_layout(f_spil.spec()).expect("spilhaus layout");
            let spil_svg = f_spil.to_svg().expect("spilhaus svg");
            assert_spilhaus_has_no_wrap_chords(&spil_svg, spil_layout.axes[0].plot_box.width);
        }

        actual.insert((*name).to_string(), common::fnv1a_hex(svg_a.as_bytes()));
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

#[test]
fn rust_sci_suites_render_cpu_png_non_empty() {
    let dpi = 72.0;
    for (name, fig) in common::build_sci_cases() {
        let png = fig
            .to_png_cpu(dpi)
            .unwrap_or_else(|e| panic!("{name}: render_png_cpu failed: {e}"));

        // Valid PNG signature + IHDR chunk
        assert!(
            png.len() > 2_000,
            "{name}: suspiciously small PNG ({} bytes)",
            png.len()
        );
        assert_eq!(
            &png[..8],
            b"\x89PNG\r\n\x1a\n",
            "{name}: invalid PNG header"
        );
        assert_eq!(&png[12..16], b"IHDR", "{name}: missing PNG IHDR chunk");

        let png_w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
        let png_h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);

        let (size_w_in, size_h_in) = fig.spec().size_in.expect("sci suite sets size_in");
        let expected_w = (size_w_in * dpi).round() as u32;
        let expected_h = (size_h_in * dpi).round() as u32;
        assert!(
            png_w.abs_diff(expected_w) <= 2 && png_h.abs_diff(expected_h) <= 2,
            "{name}: unexpected PNG dimensions ({png_w}x{png_h}), expected ~{expected_w}x{expected_h}"
        );

        // Verify non-trivial pixel variance via pure-Rust CPU rasterizer (catches blank/all-white regressions)
        let rgba = fig
            .to_rgba_cpu(dpi)
            .unwrap_or_else(|e| panic!("{name}: render_rgba_cpu failed: {e}"));
        assert_eq!(rgba.width, png_w, "{name}: RGBA width != PNG width");
        assert_eq!(rgba.height, png_h, "{name}: RGBA height != PNG height");
        assert_eq!(
            rgba.pixels.len(),
            (rgba.width as usize) * (rgba.height as usize) * 4,
            "{name}: invalid RGBA buffer length"
        );

        let n_pixels = (rgba.width as usize) * (rgba.height as usize);
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut distinct_rgb: HashSet<[u8; 3]> = HashSet::new();
        for px in rgba.pixels.as_chunks::<4>().0 {
            let luma =
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            sum += luma;
            sum_sq += luma * luma;
            if distinct_rgb.len() < 512 {
                distinct_rgb.insert([px[0], px[1], px[2]]);
            }
        }
        let mean = sum / (n_pixels as f64);
        let variance = (sum_sq / (n_pixels as f64) - mean * mean).max(0.0);
        let std_dev = variance.sqrt();

        assert!(
            distinct_rgb.len() >= 64,
            "{name}: too few distinct RGB colors ({}) — possible blank/corrupt render",
            distinct_rgb.len()
        );
        assert!(
            std_dev >= 8.0,
            "{name}: luminance std-dev too low ({std_dev:.2}, mean={mean:.2}) — possible blank/all-white render"
        );
    }
}
