//! SVG color parsing (hex, `rgb()`/`rgba()`, named CSS colors, `currentColor`, `none`).

use plotato_style::Color;

/// Parsed SVG paint value (`none`, `currentColor`, or explicit RGBA color).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum PaintVal {
    None,
    CurrentColor,
    Color(Color),
}

fn parse_named_color(lower: &str) -> Option<Color> {
    let hex = match lower {
        "black" => "#000000",
        "white" => "#ffffff",
        "red" => "#ff0000",
        "green" => "#008000",
        "blue" => "#0000ff",
        "yellow" => "#ffff00",
        "cyan" | "aqua" => "#00ffff",
        "magenta" | "fuchsia" => "#ff00ff",
        "gray" | "grey" => "#808080",
        "darkgray" | "darkgrey" => "#a9a9a9",
        "lightgray" | "lightgrey" => "#d3d3d3",
        "silver" => "#c0c0c0",
        "orange" => "#ffa500",
        "purple" => "#800080",
        "navy" => "#000080",
        "teal" => "#008080",
        "maroon" => "#800000",
        "olive" => "#808000",
        "lime" => "#00ff00",
        "coral" => "#ff7f50",
        "crimson" => "#dc143c",
        "gold" => "#ffd700",
        "indigo" => "#4b0082",
        "violet" => "#ee82ee",
        "pink" => "#ffc0cb",
        "brown" => "#a52a2a",
        "steelblue" => "#4682b4",
        "slategray" | "slategrey" => "#708090",
        "royalblue" => "#4169e1",
        "forestgreen" => "#228b22",
        "tomato" => "#ff6347",
        "rebeccapurple" => "#663399",
        _ => return None,
    };
    Color::from_hex(hex).ok()
}

fn parse_rgb_func(raw: &str) -> Option<Color> {
    let open = raw.find('(')?;
    let close = raw.rfind(')')?;
    let inner = &raw[open + 1..close];
    let parts: Vec<&str> = inner
        .split([',', '/'])
        .flat_map(|s| s.split_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() < 3 {
        return None;
    }
    let parse_chan = |s: &str| -> Option<f32> {
        if let Some(pct) = s.strip_suffix('%') {
            let v: f32 = pct.trim().parse().ok()?;
            Some((v / 100.0).clamp(0.0, 1.0))
        } else {
            let v: f32 = s.trim().parse().ok()?;
            Some((v / 255.0).clamp(0.0, 1.0))
        }
    };
    let r = parse_chan(parts[0])?;
    let g = parse_chan(parts[1])?;
    let b = parse_chan(parts[2])?;
    let a = if let Some(a_str) = parts.get(3) {
        if let Some(pct) = a_str.strip_suffix('%') {
            (pct.trim().parse::<f32>().ok()? / 100.0).clamp(0.0, 1.0)
        } else {
            a_str.trim().parse::<f32>().ok()?.clamp(0.0, 1.0)
        }
    } else {
        1.0
    };
    Some(Color::rgba(r, g, b, a))
}

pub(super) fn parse_svg_color(raw: &str) -> Option<PaintVal> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if lower == "none" || lower == "transparent" {
        return Some(PaintVal::None);
    }
    if lower == "currentcolor" {
        return Some(PaintVal::CurrentColor);
    }
    if lower.starts_with("url(") {
        return Some(PaintVal::None);
    }
    if let Some(hex) = s.strip_prefix('#') {
        let expanded = match hex.len() {
            3 => {
                let b = hex.as_bytes();
                format!(
                    "#{}{}{}{}{}{}",
                    b[0] as char,
                    b[0] as char,
                    b[1] as char,
                    b[1] as char,
                    b[2] as char,
                    b[2] as char
                )
            }
            4 => {
                let b = hex.as_bytes();
                format!(
                    "#{}{}{}{}{}{}{}{}",
                    b[0] as char,
                    b[0] as char,
                    b[1] as char,
                    b[1] as char,
                    b[2] as char,
                    b[2] as char,
                    b[3] as char,
                    b[3] as char
                )
            }
            _ => s.to_string(),
        };
        return Color::from_hex(&expanded).ok().map(PaintVal::Color);
    }
    if lower.starts_with("rgb(") || lower.starts_with("rgba(") {
        return parse_rgb_func(&lower).map(PaintVal::Color);
    }
    parse_named_color(&lower).map(PaintVal::Color)
}

pub(super) fn resolve_paint_color(
    paint: PaintVal,
    current_color: Color,
    tint: Option<Color>,
) -> Option<Color> {
    match paint {
        PaintVal::None => None,
        PaintVal::CurrentColor => Some(tint.unwrap_or(current_color)),
        PaintVal::Color(c) => Some(match tint {
            Some(t) => t.with_alpha((t.a * c.a).clamp(0.0, 1.0)),
            None => c,
        }),
    }
}
