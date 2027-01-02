use plotato_style::{Color, HatchPattern, Theme};
use std::collections::HashSet;
use std::fmt::Write as _;

/// Deduplicated SVG `<pattern>` registry for `HatchPattern` fills.
#[derive(Debug, Default)]
pub(crate) struct HatchRegistry {
    seen: HashSet<String>,
    defs: String,
}

/// Return a deterministic pattern-ID slug for `hatch` (or `None` when inactive).
pub(crate) fn hatch_pattern_slug(hatch: HatchPattern) -> Option<String> {
    if hatch.is_none() {
        return None;
    }
    Some(match hatch {
        HatchPattern::None => return None,
        HatchPattern::Slash => "slash".to_string(),
        HatchPattern::BackSlash => "backslash".to_string(),
        HatchPattern::Cross => "cross".to_string(),
        HatchPattern::Plus => "plus".to_string(),
        HatchPattern::Horizontal => "horiz".to_string(),
        HatchPattern::Vertical => "vert".to_string(),
        HatchPattern::Dots => "dots".to_string(),
        HatchPattern::Custom {
            slash,
            backslash,
            horizontal,
            vertical,
            dots,
        } => format!("c{slash}-{backslash}-{horizontal}-{vertical}-{dots}"),
    })
}

/// Write the inner SVG `<path>` / `<circle>` primitives of a `6.00 × 6.00` hatch `<pattern>`.
pub(crate) fn write_svg_hatch_pattern_body(
    out: &mut String,
    hatch: HatchPattern,
    rgb: &str,
    opacity_attr: &str,
    fill_opacity_attr: &str,
) {
    match hatch {
        HatchPattern::None => {}
        HatchPattern::Slash => {
            let _ = writeln!(
                out,
                "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
            );
        }
        HatchPattern::BackSlash => {
            let _ = writeln!(
                out,
                "  <path d=\"M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
            );
        }
        HatchPattern::Cross => {
            let _ = writeln!(
                out,
                "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50 M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
            );
        }
        HatchPattern::Horizontal => {
            let _ = writeln!(
                out,
                "  <path d=\"M 0.00,3.00 L 6.00,3.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
            );
        }
        HatchPattern::Vertical => {
            let _ = writeln!(
                out,
                "  <path d=\"M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
            );
        }
        HatchPattern::Plus => {
            let _ = writeln!(
                out,
                "  <path d=\"M 0.00,3.00 L 6.00,3.00 M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
            );
        }
        HatchPattern::Dots => {
            let _ = writeln!(
                out,
                "  <circle cx=\"1.50\" cy=\"1.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/><circle cx=\"4.50\" cy=\"4.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/>"
            );
        }
        HatchPattern::Custom { .. } => {
            let c = hatch.counts();
            let max_d = c.max_density().max(1) as f64;
            let lw = (0.75 / max_d.powf(0.35)).clamp(0.40, 0.75);
            let mut d_attr = String::new();
            if c.slash > 0 {
                let k = c.slash.min(6) as i32;
                let step = 6.0 / k as f64;
                for m in 0..=(2 * k) {
                    let s_sum = m as f64 * step;
                    let x0 = (-1.5_f64).max(s_sum - 7.5);
                    let x1 = (7.5_f64).min(s_sum + 1.5);
                    if x1 > x0 + 1e-6 {
                        if !d_attr.is_empty() {
                            d_attr.push(' ');
                        }
                        let _ = write!(
                            d_attr,
                            "M {:.2},{:.2} L {:.2},{:.2}",
                            x0,
                            s_sum - x0,
                            x1,
                            s_sum - x1
                        );
                    }
                }
            }
            if c.backslash > 0 {
                let k = c.backslash.min(6) as i32;
                let step = 6.0 / k as f64;
                for m in -k..=k {
                    let diff = m as f64 * step;
                    let x0 = (-1.5_f64).max(-1.5 - diff);
                    let x1 = (7.5_f64).min(7.5 - diff);
                    if x1 > x0 + 1e-6 {
                        if !d_attr.is_empty() {
                            d_attr.push(' ');
                        }
                        let _ = write!(
                            d_attr,
                            "M {:.2},{:.2} L {:.2},{:.2}",
                            x0,
                            x0 + diff,
                            x1,
                            x1 + diff
                        );
                    }
                }
            }
            if c.horizontal > 0 {
                let k = c.horizontal.min(6) as usize;
                let step = 6.0 / k as f64;
                for m in 0..k {
                    let y = (m as f64 + 0.5) * step;
                    if !d_attr.is_empty() {
                        d_attr.push(' ');
                    }
                    let _ = write!(d_attr, "M 0.00,{y:.2} L 6.00,{y:.2}");
                }
            }
            if c.vertical > 0 {
                let k = c.vertical.min(6) as usize;
                let step = 6.0 / k as f64;
                for m in 0..k {
                    let x = (m as f64 + 0.5) * step;
                    if !d_attr.is_empty() {
                        d_attr.push(' ');
                    }
                    let _ = write!(d_attr, "M {x:.2},0.00 L {x:.2},6.00");
                }
            }
            if !d_attr.is_empty() {
                let _ = writeln!(
                    out,
                    "  <path d=\"{d_attr}\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            if c.dots > 0 {
                let k = c.dots.min(4) as usize;
                let step = 6.0 / k as f64;
                let r = (0.85 / (k as f64).sqrt()).max(0.42);
                out.push_str("  ");
                for ry in 0..k {
                    for rx in 0..k {
                        let bx = rx as f64 * step;
                        let by = ry as f64 * step;
                        for (ox, oy) in [(0.25, 0.25), (0.75, 0.75)] {
                            let _ = write!(
                                out,
                                "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{r:.2}\" fill=\"{rgb}\"{fill_opacity_attr}/>",
                                bx + ox * step,
                                by + oy * step
                            );
                        }
                    }
                }
                out.push('\n');
            }
        }
    }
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
        let slug = hatch_pattern_slug(hatch)?;
        let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            return None;
        }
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
            write_svg_hatch_pattern_body(
                &mut self.defs,
                hatch,
                &rgb,
                &opacity_attr,
                &fill_opacity_attr,
            );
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
