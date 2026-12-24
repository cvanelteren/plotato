//! Legend label / title text color overrides (`label_color`, `title_color`, per-entry
//! `text_color`, and `ThemeOverride::label_color`) across the SVG emission branches and
//! adaptive chrome tagging.

use super::assert_valid_svg_xml;
use crate::{render_svg, render_svg_with_layout, render_svg_with_layout_adaptive_chrome};
use plotato_core::{FigureSpec, GuideSpec, GuideTarget, LegendLocation, ThemeOverride};
use plotato_style::Color;

const PINK: &str = "#ff00aa";
const TEAL: &str = "#00aabb";
const GOLD: &str = "#ddaa00";

fn col(hex: &str) -> Color {
    Color::from_hex(hex).unwrap()
}

fn fig_with_legend(labels: &[&str], loc: LegendLocation) -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    for (i, lbl) in labels.iter().enumerate() {
        let y = i as f64;
        fig.add_line(0, vec![0.0, 1.0], vec![y, y + 1.0], Some(lbl))
            .unwrap();
    }
    fig.add_legend(GuideTarget::Axes(0), loc, None, Some("Legend title"));
    fig
}

fn legend_mut(fig: &mut FigureSpec) -> &mut GuideSpec {
    fig.guides
        .iter_mut()
        .rev()
        .find(|g| matches!(g, GuideSpec::Legend { .. }))
        .unwrap()
}

fn set_label_color(fig: &mut FigureSpec, c: Option<Color>) {
    if let GuideSpec::Legend { label_color, .. } = legend_mut(fig) {
        *label_color = c;
    }
}

fn set_title_color(fig: &mut FigureSpec, c: Option<Color>) {
    if let GuideSpec::Legend { title_color, .. } = legend_mut(fig) {
        *title_color = c;
    }
}

fn set_entry_color(fig: &mut FigureSpec, idx: usize, c: Option<Color>) {
    if let GuideSpec::Legend { entries, .. } = legend_mut(fig) {
        entries[idx].text_color = c;
    }
}

/// Every `<text ...>` element (open tag) whose body contains `needle`.
fn text_tags_with<'a>(svg: &'a str, needle: &str) -> Vec<&'a str> {
    svg.split("<text")
        .skip(1)
        .filter(|seg| {
            seg.split("</text>")
                .next()
                .is_some_and(|body| body.contains(needle))
        })
        .map(|seg| seg.split('>').next().unwrap_or(""))
        .collect()
}

#[test]
fn plain_legend_text_uses_label_color_and_entry_override() {
    let mut fig = fig_with_legend(&["Alpha", "Beta"], LegendLocation::UpperRight);
    let baseline = render_svg(&fig).unwrap();
    assert!(!baseline.contains(PINK));
    let base_alpha = text_tags_with(&baseline, ">Alpha");
    assert!(!base_alpha.is_empty());
    assert!(base_alpha.iter().all(|t| t.contains("fill=\"#000000\"")));

    set_label_color(&mut fig, Some(col(PINK)));
    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    for lbl in ["Alpha", "Beta"] {
        let tags = text_tags_with(&svg, lbl);
        assert!(!tags.is_empty(), "missing legend text {lbl}");
        assert!(
            tags.iter().all(|t| t.contains(&format!("fill=\"{PINK}\""))),
            "{lbl}: {tags:?}"
        );
    }
    // Title falls back to the legend-wide label color.
    let title = text_tags_with(&svg, "Legend title");
    assert!(title.iter().all(|t| t.contains(PINK)), "{title:?}");

    // Per-entry override wins over the legend-wide color.
    set_entry_color(&mut fig, 1, Some(col(TEAL)));
    let svg = render_svg(&fig).unwrap();
    assert!(
        text_tags_with(&svg, "Alpha")
            .iter()
            .all(|t| t.contains(PINK))
    );
    assert!(
        text_tags_with(&svg, "Beta")
            .iter()
            .all(|t| t.contains(TEAL))
    );

    // Explicit title color wins over the label color.
    set_title_color(&mut fig, Some(col(GOLD)));
    let svg = render_svg(&fig).unwrap();
    assert!(
        text_tags_with(&svg, "Legend title")
            .iter()
            .all(|t| t.contains(GOLD))
    );
}

#[test]
fn rich_mathtext_and_chunk_isolated_legend_labels_use_text_color() {
    let rich = r"$\frac{a}{b}$ rich";
    let chunk = "Reals ℝ chunk";
    let mut fig = fig_with_legend(&[rich, chunk], LegendLocation::UpperRight);
    let baseline = render_svg(&fig).unwrap();
    assert!(!baseline.contains(PINK) && !baseline.contains(TEAL));

    set_entry_color(&mut fig, 0, Some(col(PINK)));
    set_entry_color(&mut fig, 1, Some(col(TEAL)));
    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(
        svg.contains(PINK),
        "rich mathtext legend label ignored text_color"
    );
    assert!(
        svg.contains(TEAL),
        "chunk-isolated legend label ignored text_color"
    );
    // Exercise the expected emission branches.
    {
        let _mode = crate::util::ActiveSvgTextModeGuard::set(plotato_core::TextMode::MathText);
        assert!(crate::util::svg_has_rich_mathtext(rich));
        assert!(!crate::util::svg_has_rich_mathtext(chunk));
        assert!(crate::util::svg_text_needs_chunk_isolation(chunk));
    }
}

#[test]
fn theme_override_label_color_recolors_legend_text() {
    let mut fig = fig_with_legend(&["Alpha"], LegendLocation::UpperRight);
    fig.theme_override = Some(ThemeOverride {
        label_color: Some(col(PINK)),
        ..ThemeOverride::default()
    });
    let svg = render_svg(&fig).unwrap();
    assert!(
        text_tags_with(&svg, "Alpha")
            .iter()
            .all(|t| t.contains(PINK))
    );
    assert!(
        text_tags_with(&svg, "Legend title")
            .iter()
            .all(|t| t.contains(PINK))
    );
}

fn strip_chrome_classes(s: &str) -> String {
    let mut out = s.to_string();
    for cls in [
        " class=\"plt-chrome-face plt-chrome-stroke\"",
        " class=\"plt-chrome-text\"",
        " class=\"plt-chrome-stroke\"",
        " class=\"plt-chrome-face\"",
    ] {
        out = out.replace(cls, "");
    }
    out
}

#[test]
fn adaptive_chrome_never_tags_overridden_legend_text() {
    let mut fig = fig_with_legend(&["Alpha", "Beta"], LegendLocation::OuterRight);
    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let adaptive = render_svg_with_layout_adaptive_chrome(&fig, &layout).unwrap();
    for lbl in ["Alpha", "Beta", "Legend title"] {
        assert!(
            text_tags_with(&adaptive, lbl)
                .iter()
                .all(|t| t.contains("plt-chrome-text")),
            "default outer legend text {lbl} should adapt"
        );
    }

    // Per-entry override: only that entry stays fixed.
    set_entry_color(&mut fig, 1, Some(col(TEAL)));
    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let plain = render_svg_with_layout(&fig, &layout).unwrap();
    let adaptive = render_svg_with_layout_adaptive_chrome(&fig, &layout).unwrap();
    assert_eq!(strip_chrome_classes(&adaptive), plain);
    assert!(
        text_tags_with(&adaptive, "Alpha")
            .iter()
            .all(|t| t.contains("plt-chrome-text"))
    );
    assert!(
        text_tags_with(&adaptive, "Beta")
            .iter()
            .all(|t| !t.contains("plt-chrome") && t.contains(TEAL))
    );
    assert!(
        text_tags_with(&adaptive, "Legend title")
            .iter()
            .all(|t| t.contains("plt-chrome-text"))
    );

    // Title override: title fixed, entries unaffected.
    set_entry_color(&mut fig, 1, None);
    set_title_color(&mut fig, Some(col(GOLD)));
    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let adaptive = render_svg_with_layout_adaptive_chrome(&fig, &layout).unwrap();
    assert!(
        text_tags_with(&adaptive, "Legend title")
            .iter()
            .all(|t| !t.contains("plt-chrome"))
    );
    assert!(
        text_tags_with(&adaptive, "Alpha")
            .iter()
            .all(|t| t.contains("plt-chrome-text"))
    );

    // Legend-wide label color: nothing in the legend adapts.
    set_title_color(&mut fig, None);
    set_label_color(&mut fig, Some(col(PINK)));
    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let adaptive = render_svg_with_layout_adaptive_chrome(&fig, &layout).unwrap();
    for lbl in ["Alpha", "Beta", "Legend title"] {
        assert!(
            text_tags_with(&adaptive, lbl)
                .iter()
                .all(|t| !t.contains("plt-chrome")),
            "{lbl} tagged despite label_color"
        );
    }

    // rc-style ThemeOverride label color: legend text and axis labels stay fixed.
    set_label_color(&mut fig, None);
    fig.axes_mut(0).unwrap().set_xlabel("Xlabel text");
    fig.theme_override = Some(ThemeOverride {
        label_color: Some(col("#eeeeee")),
        ..ThemeOverride::default()
    });
    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let adaptive = render_svg_with_layout_adaptive_chrome(&fig, &layout).unwrap();
    for lbl in ["Alpha", "Beta", "Legend title", "Xlabel text"] {
        let tags = text_tags_with(&adaptive, lbl);
        assert!(!tags.is_empty(), "missing {lbl}");
        assert!(
            tags.iter().all(|t| !t.contains("plt-chrome")),
            "{lbl} tagged despite ThemeOverride.label_color"
        );
    }
}

#[test]
fn legend_without_overrides_renders_identically_after_clearing_overrides() {
    let fig = fig_with_legend(&["Alpha", "Beta"], LegendLocation::UpperRight);
    let base = render_svg(&fig).unwrap();
    let mut toggled = fig.clone();
    set_label_color(&mut toggled, Some(col(PINK)));
    set_title_color(&mut toggled, Some(col(GOLD)));
    set_entry_color(&mut toggled, 0, Some(col(TEAL)));
    assert_ne!(render_svg(&toggled).unwrap(), base);
    set_label_color(&mut toggled, None);
    set_title_color(&mut toggled, None);
    set_entry_color(&mut toggled, 0, None);
    assert_eq!(render_svg(&toggled).unwrap(), base);
}
