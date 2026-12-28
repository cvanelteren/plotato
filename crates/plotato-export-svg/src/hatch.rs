use plotato_style::{Color, HatchPattern, Theme};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Deduplicated SVG `<pattern>` registry for `HatchPattern` fills.
#[derive(Debug, Default)]
pub(crate) struct HatchRegistry {
    seen: HashSet<String>,
    defs: String,
}

impl HatchRegistry {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn defs(&self) -> &str {
        &self.defs
    }

    /// Registers a `<pattern>` definition for `(hatch, color, alpha)` if `hatch` is non-None
    /// and visible, returning the pattern ID to reference via `fill="url(#{id})"`.
    pub(crate) fn register(
        &mut self,
        hatch: HatchPattern,
        color: Color,
        alpha: f32,
    ) -> Option<String> {
        if hatch.is_none() {
            return None;
        }
        let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            return None;
        }

        let slug = match hatch {
            HatchPattern::None => return None,
            HatchPattern::Slash => "slash",
            HatchPattern::BackSlash => "backslash",
            HatchPattern::Cross => "cross",
            HatchPattern::Plus => "plus",
            HatchPattern::Horizontal => "horiz",
            HatchPattern::Vertical => "vert",
            HatchPattern::Dots => "dots",
        };
        let [r8, g8, b8, _] = color.to_rgba8();
        let a8 = (eff_alpha * 255.0).round() as u8;
        let id = format!("hatch-{slug}-{r8:02x}{g8:02x}{b8:02x}-{a8:02x}");

        if self.seen.insert(id.clone()) {
            let rgb = color.to_svg_rgb();
            let opacity_attr = if eff_alpha < 0.999 {
                format!(" stroke-opacity=\"{eff_alpha:.3}\"")
            } else {
                String::new()
            };
            let fill_opacity_attr = if eff_alpha < 0.999 {
                format!(" fill-opacity=\"{eff_alpha:.3}\"")
            } else {
                String::new()
            };

            let _ = writeln!(
                self.defs,
                "<pattern id=\"{id}\" width=\"6.00\" height=\"6.00\" patternUnits=\"userSpaceOnUse\">"
            );
            match hatch {
                HatchPattern::None => {}
                HatchPattern::Slash => {
                    let _ = writeln!(
                        self.defs,
                        "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                    );
                }
                HatchPattern::BackSlash => {
                    let _ = writeln!(
                        self.defs,
                        "  <path d=\"M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                    );
                }
                HatchPattern::Cross => {
                    let _ = writeln!(
                        self.defs,
                        "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50 M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                    );
                }
                HatchPattern::Horizontal => {
                    let _ = writeln!(
                        self.defs,
                        "  <path d=\"M 0.00,3.00 L 6.00,3.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                    );
                }
                HatchPattern::Vertical => {
                    let _ = writeln!(
                        self.defs,
                        "  <path d=\"M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                    );
                }
                HatchPattern::Plus => {
                    let _ = writeln!(
                        self.defs,
                        "  <path d=\"M 0.00,3.00 L 6.00,3.00 M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                    );
                }
                HatchPattern::Dots => {
                    let _ = writeln!(
                        self.defs,
                        "  <circle cx=\"1.50\" cy=\"1.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/><circle cx=\"4.50\" cy=\"4.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/>"
                    );
                }
            }
            self.defs.push_str("</pattern>\n");
        }

        Some(id)
    }
}

#[inline]
pub(crate) fn resolve_hatch(primary: HatchPattern, fallback: HatchPattern) -> HatchPattern {
    if primary.is_none() { fallback } else { primary }
}

#[inline]
pub(crate) fn resolve_hatch_color(
    fill: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    theme: &Theme,
) -> Color {
    match edgecolor {
        Some(ec) if ec.a > 0.0 => ec,
        _ if fill_alpha > 0.25 => fill.contrasting_text_color(),
        _ => theme.axes_edgecolor,
    }
}
