use super::ast::{AccentKind, DelimKind, MathNode};
use super::delimiters::emit_delimiter;
use super::*;

pub(super) struct BoxLayout {
    pub(super) spans: Vec<MathSpan>,
    pub(super) primitives: Vec<MathPrimitive>,
    pub(super) width: f64,
    pub(super) ascent: f64,
    pub(super) descent: f64,
}

impl BoxLayout {
    fn empty() -> Self {
        Self {
            spans: Vec::new(),
            primitives: Vec::new(),
            width: 0.0,
            ascent: 0.0,
            descent: 0.0,
        }
    }

    fn merge_shifted(&mut self, child: BoxLayout, dx: f64, dy: f64) {
        for mut s in child.spans {
            s.x_pt += dx;
            s.baseline_y_pt += dy;
            self.spans.push(s);
        }
        for p in child.primitives {
            self.primitives.push(shift_primitive(p, dx, dy));
        }
        if child.ascent > 0.0 || child.descent > 0.0 {
            self.ascent = self.ascent.max(child.ascent - dy);
            self.descent = self.descent.max(child.descent + dy);
        }
    }
}

fn shift_primitive(p: MathPrimitive, dx: f64, dy: f64) -> MathPrimitive {
    match p {
        MathPrimitive::Rule {
            x0,
            y,
            x1,
            thickness,
        } => MathPrimitive::Rule {
            x0: x0 + dx,
            y: y + dy,
            x1: x1 + dx,
            thickness,
        },
        MathPrimitive::Polyline {
            mut points,
            stroke_width,
        } => {
            for (px, py) in &mut points {
                *px += dx;
                *py += dy;
            }
            MathPrimitive::Polyline {
                points,
                stroke_width,
            }
        }
        MathPrimitive::Dot { cx, cy, radius } => MathPrimitive::Dot {
            cx: cx + dx,
            cy: cy + dy,
            radius,
        },
    }
}

pub(super) struct LayoutCtx<'a> {
    pub(super) base_fs: f64,
    pub(super) base_bold: bool,
    pub(super) font_family: &'a str,
}

impl<'a> LayoutCtx<'a> {
    fn measure_text(&self, text: &str, fs: f64, style: MathFontStyle) -> f64 {
        let bold = self.base_bold || style.is_bold();
        let italic = style.is_italic();
        let family = match style {
            MathFontStyle::Mono => "DejaVu Sans Mono, monospace",
            MathFontStyle::Sans => "sans-serif",
            _ => self.font_family,
        };
        crate::measure_plain_run_width(text, fs, bold, italic, family)
    }

    fn layout_node(&self, node: &MathNode, fs: f64) -> BoxLayout {
        match node {
            MathNode::Text { text, style } => {
                if text.is_empty() {
                    return BoxLayout::empty();
                }
                let eff_style = if self.base_bold {
                    style.with_bold()
                } else {
                    *style
                };
                let w = self.measure_text(text, fs, eff_style);
                BoxLayout {
                    spans: vec![MathSpan {
                        text: text.clone(),
                        x_pt: 0.0,
                        baseline_y_pt: 0.0,
                        font_size_pt: fs,
                        font_style: eff_style,
                    }],
                    primitives: Vec::new(),
                    width: w,
                    ascent: 0.76 * fs,
                    descent: 0.24 * fs,
                }
            }
            MathNode::Space(em) => BoxLayout {
                spans: Vec::new(),
                primitives: Vec::new(),
                width: em * fs,
                ascent: 0.0,
                descent: 0.0,
            },
            MathNode::Row(items) => self.layout_row(items, fs),
            MathNode::Script { base, sup, sub } => {
                let mut out = self.layout_node(base, fs);
                let base_w = out.width;
                let base_asc = out.ascent.max(0.72 * fs);
                let base_desc = out.descent.max(0.20 * fs);
                let script_fs = (fs * 0.70).max(0.45 * self.base_fs).max(1.0);
                let mut extra_w = 0.0_f64;

                if let Some(sup_node) = sup {
                    let sup_box = self.layout_node(sup_node, script_fs);
                    extra_w = extra_w.max(sup_box.width);
                    let sup_dy = -(base_asc - 0.34 * fs).max(0.32 * fs);
                    out.merge_shifted(sup_box, base_w, sup_dy);
                }
                if let Some(sub_node) = sub {
                    let sub_box = self.layout_node(sub_node, script_fs);
                    extra_w = extra_w.max(sub_box.width);
                    let sub_dy = (base_desc + 0.06 * fs).max(0.24 * fs);
                    out.merge_shifted(sub_box, base_w, sub_dy);
                }
                out.width = base_w + extra_w;
                out
            }
            MathNode::Frac { num, den, scale } => {
                let child_fs = (fs * *scale).max(0.50 * self.base_fs).max(1.0);
                let num_box = self.layout_node(num, child_fs);
                let den_box = self.layout_node(den, child_fs);
                let axis_y = -0.28 * fs;
                let thick = (0.058 * fs).max(0.55);
                let gap = (0.14 * fs).max(1.0);
                let side_pad = 0.10 * fs;
                let bar_w = num_box.width.max(den_box.width) + 0.16 * fs;

                let mut out = BoxLayout::empty();
                let num_dx = side_pad + 0.5 * (bar_w - num_box.width);
                let num_dy = axis_y - 0.5 * thick - gap - num_box.descent;
                let den_dx = side_pad + 0.5 * (bar_w - den_box.width);
                let den_dy = axis_y + 0.5 * thick + gap + den_box.ascent;

                out.merge_shifted(num_box, num_dx, num_dy);
                out.merge_shifted(den_box, den_dx, den_dy);
                out.primitives.push(MathPrimitive::Rule {
                    x0: side_pad,
                    y: axis_y,
                    x1: side_pad + bar_w,
                    thickness: thick,
                });
                out.width = bar_w + 2.0 * side_pad;
                out
            }
            MathNode::Sqrt { index, radicand } => {
                let rad_box = self.layout_node(radicand, fs);
                let thick = (0.058 * fs).max(0.55);
                let rad_asc = rad_box.ascent.max(0.76 * fs);
                let rad_desc = rad_box.descent.max(0.20 * fs);
                let top_y = -(rad_asc + 0.16 * fs);
                let bot_y = (rad_desc + 0.04 * fs).max(0.20 * fs);
                let h = (bot_y - top_y).max(fs);
                let hook_w = (0.56 * fs).max((0.26 * h).min(0.95 * fs));
                let pad_left_rad = 0.06 * fs;
                let pad_right = 0.10 * fs;

                let mut out = BoxLayout::empty();
                let mut hook_x0 = 0.04 * fs;

                if let Some(idx_node) = index {
                    let idx_fs = (fs * 0.56).max(0.45 * self.base_fs).max(1.0);
                    let idx_box = self.layout_node(idx_node, idx_fs);
                    let notch_y = bot_y - 0.44 * h;
                    let idx_dy = notch_y - 0.14 * fs - idx_box.descent;
                    let ideal_idx_x = hook_x0 + 0.30 * hook_w - idx_box.width;
                    if ideal_idx_x < 0.0 {
                        hook_x0 -= ideal_idx_x;
                    }
                    let idx_x = (hook_x0 + 0.30 * hook_w - idx_box.width).max(0.0);
                    out.merge_shifted(idx_box, idx_x, idx_dy);
                }

                let mid_y = bot_y - 0.40 * h;
                let hook_right_x = hook_x0 + hook_w;
                let bar_end_x = hook_right_x + pad_left_rad + rad_box.width + pad_right;

                // Radical check hook polyline
                out.primitives.push(MathPrimitive::Polyline {
                    points: vec![
                        (hook_x0, mid_y),
                        (hook_x0 + 0.16 * hook_w, mid_y - 0.07 * fs),
                        (hook_x0 + 0.44 * hook_w, bot_y),
                        (hook_right_x, top_y),
                    ],
                    stroke_width: thick,
                });
                // Exact horizontal vinculum overbar spanning the measured radicand
                out.primitives.push(MathPrimitive::Rule {
                    x0: hook_right_x - 0.25 * thick,
                    y: top_y,
                    x1: bar_end_x,
                    thickness: thick,
                });

                out.merge_shifted(rad_box, hook_right_x + pad_left_rad, 0.0);
                out.ascent = out.ascent.max((-top_y) + 0.5 * thick + 0.04 * fs);
                out.descent = out.descent.max(bot_y + 0.5 * thick);
                out.width = bar_end_x + 0.04 * fs;
                out
            }
            MathNode::Overline(inner) => {
                let mut out = self.layout_node(inner, fs);
                let thick = (0.058 * fs).max(0.55);
                let y = -(out.ascent.max(0.76 * fs) + 0.13 * fs);
                out.primitives.push(MathPrimitive::Rule {
                    x0: 0.0,
                    y,
                    x1: out.width.max(0.35 * fs),
                    thickness: thick,
                });
                out.ascent = out.ascent.max((-y) + 0.5 * thick + 0.04 * fs);
                out
            }
            MathNode::Underline(inner) => {
                let mut out = self.layout_node(inner, fs);
                let thick = (0.058 * fs).max(0.55);
                let y = out.descent.max(0.20 * fs) + 0.13 * fs;
                out.primitives.push(MathPrimitive::Rule {
                    x0: 0.0,
                    y,
                    x1: out.width.max(0.35 * fs),
                    thickness: thick,
                });
                out.descent = out.descent.max(y + 0.5 * thick + 0.04 * fs);
                out
            }
            MathNode::Accent { kind, base } => {
                let mut out = self.layout_node(base, fs);
                let thick = (0.055 * fs).max(0.55);
                let base_w = out.width.max(0.36 * fs);
                let base_italic =
                    !out.spans.is_empty() && out.spans.iter().all(|s| s.font_style.is_italic());
                let italic_shift = if base_italic { 0.07 * fs } else { 0.0 };
                let cx = 0.5 * base_w + italic_shift;
                let short_x_height = !out.spans.is_empty()
                    && out.primitives.is_empty()
                    && out.spans.iter().all(|s| {
                        !s.text.is_empty()
                            && s.text.chars().all(|c| {
                                matches!(
                                    c,
                                    'a' | 'c'
                                        | 'e'
                                        | 'g'
                                        | 'm'
                                        | 'n'
                                        | 'o'
                                        | 'p'
                                        | 'q'
                                        | 'r'
                                        | 's'
                                        | 'u'
                                        | 'v'
                                        | 'w'
                                        | 'x'
                                        | 'y'
                                        | 'z'
                                        | 'α'
                                        | 'ε'
                                        | 'η'
                                        | 'ι'
                                        | 'κ'
                                        | 'μ'
                                        | 'ν'
                                        | 'ο'
                                        | 'π'
                                        | 'ρ'
                                        | 'σ'
                                        | 'τ'
                                        | 'υ'
                                        | 'ω'
                                )
                            })
                    });
                let base_top = if short_x_height {
                    0.56 * fs
                } else {
                    out.ascent.max(0.76 * fs)
                };
                let ay = -(base_top + 0.07 * fs);
                let is_wide = matches!(kind, AccentKind::WideHat | AccentKind::WideTilde);
                let acc_w = if is_wide {
                    base_w.max(0.52 * fs)
                } else {
                    (0.50 * fs).min(base_w * 0.92).max(0.32 * fs)
                };

                match kind {
                    AccentKind::Hat | AccentKind::WideHat => {
                        let h = if is_wide {
                            (0.18 * fs).max((0.12 * acc_w).min(0.28 * fs))
                        } else {
                            0.16 * fs
                        };
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![
                                (cx - 0.5 * acc_w, ay),
                                (cx, ay - h),
                                (cx + 0.5 * acc_w, ay),
                            ],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Check => {
                        let h = 0.16 * fs;
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![
                                (cx - 0.5 * acc_w, ay - h),
                                (cx, ay),
                                (cx + 0.5 * acc_w, ay - h),
                            ],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Breve => {
                        let h = 0.14 * fs;
                        let n = 7usize;
                        let mut pts = Vec::with_capacity(n);
                        for k in 0..n {
                            let t = k as f64 / (n - 1) as f64;
                            let u = 2.0 * t - 1.0;
                            let px = cx + 0.5 * acc_w * u;
                            let py = ay - h * u * u;
                            pts.push((px, py));
                        }
                        out.primitives.push(MathPrimitive::Polyline {
                            points: pts,
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Acute => {
                        let h = 0.16 * fs;
                        let w = (0.28 * fs).min(0.6 * acc_w);
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![(cx - 0.35 * w, ay), (cx + 0.65 * w, ay - h)],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Grave => {
                        let h = 0.16 * fs;
                        let w = (0.28 * fs).min(0.6 * acc_w);
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![(cx - 0.65 * w, ay - h), (cx + 0.35 * w, ay)],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Tilde | AccentKind::WideTilde => {
                        let amp = (0.055 * fs).max(0.5);
                        let mid_y = ay - amp;
                        let n = 9usize;
                        let mut pts = Vec::with_capacity(n);
                        for k in 0..n {
                            let t = k as f64 / (n - 1) as f64;
                            let px = cx - 0.5 * acc_w + t * acc_w;
                            let py = mid_y - amp * (std::f64::consts::TAU * t).sin();
                            pts.push((px, py));
                        }
                        out.primitives.push(MathPrimitive::Polyline {
                            points: pts,
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(mid_y - amp) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Bar => {
                        let by = ay - 0.04 * fs;
                        out.primitives.push(MathPrimitive::Rule {
                            x0: cx - 0.5 * acc_w,
                            y: by,
                            x1: cx + 0.5 * acc_w,
                            thickness: thick,
                        });
                        out.ascent = out.ascent.max((-by) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Vec => {
                        let vy = ay - 0.09 * fs;
                        let x0 = cx - 0.5 * acc_w;
                        let x1 = cx + 0.5 * acc_w;
                        let head = (0.14 * fs).min(0.35 * acc_w);
                        let head_h = 0.08 * fs;
                        out.primitives.push(MathPrimitive::Rule {
                            x0,
                            y: vy,
                            x1,
                            thickness: thick,
                        });
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![
                                (x1 - head, vy - head_h),
                                (x1, vy),
                                (x1 - head, vy + head_h),
                            ],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(vy - head_h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Dot => {
                        let r = (0.068 * fs).max(0.65);
                        let cy = ay - r;
                        out.primitives
                            .push(MathPrimitive::Dot { cx, cy, radius: r });
                        out.ascent = out.ascent.max(-(cy - r) + 0.04 * fs);
                    }
                    AccentKind::Ddot => {
                        let r = (0.065 * fs).max(0.60);
                        let cy = ay - r;
                        let sep = (0.14 * fs).min(0.35 * base_w);
                        out.primitives.push(MathPrimitive::Dot {
                            cx: cx - sep,
                            cy,
                            radius: r,
                        });
                        out.primitives.push(MathPrimitive::Dot {
                            cx: cx + sep,
                            cy,
                            radius: r,
                        });
                        out.ascent = out.ascent.max(-(cy - r) + 0.04 * fs);
                    }
                }
                out
            }
            MathNode::Delimited {
                left,
                right,
                segments,
                middles,
            } => {
                let seg_boxes: Vec<BoxLayout> = segments
                    .iter()
                    .map(|seg| self.layout_node(seg, fs))
                    .collect();
                let axis_y = -0.28 * fs;
                let max_asc = seg_boxes.iter().map(|b| b.ascent).fold(0.0_f64, f64::max);
                let max_desc = seg_boxes.iter().map(|b| b.descent).fold(0.0_f64, f64::max);
                let half_above = (max_asc + axis_y).max(0.55 * fs);
                let half_below = (max_desc - axis_y).max(0.55 * fs);
                let half_h = half_above.max(half_below) + 0.06 * fs;
                let top_y = axis_y - half_h;
                let bot_y = axis_y + half_h;

                let mut out = BoxLayout::empty();
                let mut pen_x = 0.0_f64;
                if *left != DelimKind::None {
                    pen_x +=
                        emit_delimiter(*left, false, pen_x, top_y, bot_y, fs, &mut out.primitives);
                    pen_x += 0.06 * fs;
                }
                for (idx, seg_box) in seg_boxes.into_iter().enumerate() {
                    let sw = seg_box.width;
                    out.merge_shifted(seg_box, pen_x, 0.0);
                    pen_x += sw;
                    if let Some(&mid_delim) = middles.get(idx)
                        && mid_delim != DelimKind::None
                    {
                        pen_x += 0.10 * fs;
                        pen_x += emit_delimiter(
                            mid_delim,
                            false,
                            pen_x,
                            top_y,
                            bot_y,
                            fs,
                            &mut out.primitives,
                        );
                        pen_x += 0.10 * fs;
                    }
                }
                if *right != DelimKind::None {
                    pen_x += 0.06 * fs;
                    pen_x +=
                        emit_delimiter(*right, true, pen_x, top_y, bot_y, fs, &mut out.primitives);
                }
                out.ascent = out.ascent.max(-top_y + 0.04 * fs);
                out.descent = out.descent.max(bot_y + 0.04 * fs);
                out.width = pen_x;
                out
            }
            MathNode::Matrix { left, right, rows } => {
                let cell_fs = (fs * 0.80).max(0.50 * self.base_fs).max(1.0);
                let n_rows = rows.len();
                let n_cols = rows.iter().map(Vec::len).max().unwrap_or(0);
                if n_rows == 0 || n_cols == 0 {
                    return BoxLayout::empty();
                }

                let mut laid_rows: Vec<Vec<BoxLayout>> = Vec::with_capacity(n_rows);
                let mut col_w = vec![0.0_f64; n_cols];
                let mut row_asc = vec![0.74 * cell_fs; n_rows];
                let mut row_desc = vec![0.24 * cell_fs; n_rows];

                for (r, row) in rows.iter().enumerate() {
                    let mut laid_row = Vec::with_capacity(row.len());
                    for (c, cell) in row.iter().enumerate() {
                        let b = self.layout_node(cell, cell_fs);
                        col_w[c] = col_w[c].max(b.width);
                        row_asc[r] = row_asc[r].max(b.ascent);
                        row_desc[r] = row_desc[r].max(b.descent);
                        laid_row.push(b);
                    }
                    laid_rows.push(laid_row);
                }

                let col_gap = 0.55 * fs;
                let row_gap = 0.24 * fs;
                let total_inner_w: f64 =
                    col_w.iter().sum::<f64>() + (n_cols.saturating_sub(1) as f64) * col_gap;
                let total_inner_h: f64 = (0..n_rows).map(|r| row_asc[r] + row_desc[r]).sum::<f64>()
                    + (n_rows.saturating_sub(1) as f64) * row_gap;

                let axis_y = -0.28 * fs;
                let top_content_y = axis_y - 0.5 * total_inner_h;
                let delim_pad_y = 0.12 * fs;
                let top_y = top_content_y - delim_pad_y;
                let bot_y = axis_y + 0.5 * total_inner_h + delim_pad_y;

                let mut out = BoxLayout::empty();
                let mut pen_x = 0.06 * fs;
                if *left != DelimKind::None {
                    pen_x +=
                        emit_delimiter(*left, false, pen_x, top_y, bot_y, fs, &mut out.primitives);
                    pen_x += 0.14 * fs;
                }

                let mut cur_y = top_content_y;
                for (r, laid_row) in laid_rows.into_iter().enumerate() {
                    let baseline_y = cur_y + row_asc[r];
                    let mut cx = pen_x;
                    for (c, cell_box) in laid_row.into_iter().enumerate() {
                        let dx = cx + 0.5 * (col_w[c] - cell_box.width);
                        out.merge_shifted(cell_box, dx, baseline_y);
                        cx += col_w[c] + col_gap;
                    }
                    cur_y += row_asc[r] + row_desc[r] + row_gap;
                }

                pen_x += total_inner_w;
                if *right != DelimKind::None {
                    pen_x += 0.14 * fs;
                    pen_x +=
                        emit_delimiter(*right, true, pen_x, top_y, bot_y, fs, &mut out.primitives);
                }
                pen_x += 0.06 * fs;

                out.ascent = out.ascent.max(-top_y + 0.04 * fs);
                out.descent = out.descent.max(bot_y + 0.04 * fs);
                out.width = pen_x;
                out
            }
        }
    }

    pub(super) fn layout_row(&self, items: &[MathNode], fs: f64) -> BoxLayout {
        let mut out = BoxLayout::empty();
        let mut pen_x = 0.0_f64;
        for item in items {
            let child = self.layout_node(item, fs);
            let cw = child.width;
            out.merge_shifted(child, pen_x, 0.0);
            pen_x += cw;
        }
        out.width = pen_x.max(0.0);
        out
    }
}
