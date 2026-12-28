use super::ast::DelimKind;
use super::*;

/// Emit geometric primitives for an extensible left/right delimiter spanning `[top_y, bot_y]`,
/// returning its horizontal width in points.
pub(super) fn emit_delimiter(
    kind: DelimKind,
    is_right: bool,
    x_left: f64,
    top_y: f64,
    bot_y: f64,
    fs: f64,
    primitives: &mut Vec<MathPrimitive>,
) -> f64 {
    let h = (bot_y - top_y).max(fs);
    let sw = (0.060 * fs).max(0.60);
    let mid_y = 0.5 * (top_y + bot_y);

    match kind {
        DelimKind::None => 0.0,
        DelimKind::Paren => {
            let w = (0.26 * fs + 0.045 * h).min(0.56 * fs);
            let n = 15usize;
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                let t = (i as f64 / (n - 1) as f64) * 2.0 - 1.0; // -1..1
                let y = mid_y + 0.5 * h * t;
                // Parabolic bow: 0 at center, 1 at tips
                let bow = t * t;
                let x = if is_right {
                    x_left + w * (1.0 - bow)
                } else {
                    x_left + w * bow
                };
                pts.push((x, y));
            }
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Bracket => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            let pts = if is_right {
                vec![
                    (x_left, top_y),
                    (x_left + w, top_y),
                    (x_left + w, bot_y),
                    (x_left, bot_y),
                ]
            } else {
                vec![
                    (x_left + w, top_y),
                    (x_left, top_y),
                    (x_left, bot_y),
                    (x_left + w, bot_y),
                ]
            };
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Brace => {
            let w = (0.34 * fs + 0.04 * h).min(0.60 * fs);
            let x_mid = x_left + 0.5 * w;
            let x_out = if is_right { x_left + w } else { x_left };
            let x_in = if is_right { x_left } else { x_left + w };
            let tip_h = (0.14 * h).min(0.28 * fs);
            let pts = vec![
                (x_in, top_y),
                (x_mid, top_y + 0.35 * tip_h),
                (x_mid, mid_y - tip_h),
                (x_out, mid_y),
                (x_mid, mid_y + tip_h),
                (x_mid, bot_y - 0.35 * tip_h),
                (x_in, bot_y),
            ];
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Angle => {
            let w = (0.30 * fs + 0.04 * h).min(0.54 * fs);
            let pts = if is_right {
                vec![(x_left, top_y), (x_left + w, mid_y), (x_left, bot_y)]
            } else {
                vec![(x_left + w, top_y), (x_left, mid_y), (x_left + w, bot_y)]
            };
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Bar => {
            let w = 0.22 * fs;
            let cx = x_left + 0.5 * w;
            primitives.push(MathPrimitive::Polyline {
                points: vec![(cx, top_y), (cx, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::DoubleBar => {
            let w = 0.36 * fs;
            let x1 = x_left + 0.28 * w;
            let x2 = x_left + 0.72 * w;
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x1, top_y), (x1, bot_y)],
                stroke_width: sw,
            });
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x2, top_y), (x2, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::LFloor => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left, top_y), (x_left, bot_y), (x_left + w, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::RFloor => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left, bot_y), (x_left + w, bot_y), (x_left + w, top_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::LCeil => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left + w, top_y), (x_left, top_y), (x_left, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::RCeil => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left, top_y), (x_left + w, top_y), (x_left + w, bot_y)],
                stroke_width: sw,
            });
            w
        }
    }
}
