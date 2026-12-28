use super::model::EnergyState;
use plotato_style::{Color, TextAlign, TextVAlign};

/// Resolved finite state coordinates and metadata for rendering and collision avoidance.
pub(super) struct ResolvedState<'a> {
    pub(super) pathway_idx: usize,
    pub(super) state_idx: usize,
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) color: Color,
    pub(super) state: &'a EnergyState,
}

/// Axis-aligned data-space bounding box of a placed text annotation.
#[derive(Debug, Clone, Copy)]
pub(super) struct PlacedBox {
    pub(super) x_lo: f64,
    pub(super) x_hi: f64,
    pub(super) y_lo: f64,
    pub(super) y_hi: f64,
}

impl PlacedBox {
    pub(super) fn overlaps(&self, other: &Self, pad_x: f64, pad_y: f64) -> bool {
        self.x_lo - pad_x < other.x_hi
            && self.x_hi + pad_x > other.x_lo
            && self.y_lo - pad_y < other.y_hi
            && self.y_hi + pad_y > other.y_lo
    }

    fn overlap_area(&self, other: &Self, pad_x: f64, pad_y: f64) -> f64 {
        let ox =
            ((self.x_hi + pad_x).min(other.x_hi) - (self.x_lo - pad_x).max(other.x_lo)).max(0.0);
        let oy =
            ((self.y_hi + pad_y).min(other.y_hi) - (self.y_lo - pad_y).max(other.y_lo)).max(0.0);
        ox * oy
    }
}

/// Horizontal level bar footprint in data coordinates for collision avoidance.
#[derive(Debug, Clone, Copy)]
pub(super) struct LevelBarBox {
    pub(super) pathway_idx: usize,
    pub(super) state_idx: usize,
    pub(super) x_lo: f64,
    pub(super) x_hi: f64,
    pub(super) y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VerticalSide {
    Above,
    Below,
}

/// Estimate the approximate data-coordinate width and height of an annotation string.
pub(super) fn estimate_box_size(
    text: &str,
    font_size: f64,
    x_span: f64,
    y_span: f64,
    level_width: f64,
) -> (f64, f64) {
    let lines: Vec<&str> = text.lines().collect();
    let n_lines = lines.len().max(1);
    let max_chars = lines
        .iter()
        .map(|line| {
            // Count rough visible glyphs rather than raw LaTeX command characters.
            let stripped = line
                .replace(r"\ddagger", "‡")
                .replace(r"\Delta", "Δ")
                .replace(['$', '{', '}', '^', '_'], "");
            stripped.chars().count()
        })
        .max()
        .unwrap_or(1)
        .max(1);

    let est_w = ((max_chars as f64) * 0.015 * x_span * (font_size / 8.5))
        .max(0.55 * level_width)
        .min(0.45 * x_span.max(level_width * 2.5));
    let est_h = (n_lines as f64) * 0.052 * y_span * (font_size / 8.5);
    (est_w, est_h)
}

pub(super) fn make_aligned_box(
    x: f64,
    anchor_y: f64,
    align: TextAlign,
    valign: TextVAlign,
    w: f64,
    h: f64,
) -> PlacedBox {
    let (x_lo, x_hi) = match align {
        TextAlign::Left => (x, x + w),
        TextAlign::Right => (x - w, x),
        TextAlign::Center => (x - 0.5 * w, x + 0.5 * w),
    };
    let (y_lo, y_hi) = match valign {
        TextVAlign::Bottom => (anchor_y, anchor_y + h),
        TextVAlign::Top => (anchor_y - h, anchor_y),
        TextVAlign::Center | TextVAlign::Baseline => (anchor_y - 0.5 * h, anchor_y + 0.5 * h),
    };
    PlacedBox {
        x_lo,
        x_hi,
        y_lo,
        y_hi,
    }
}

/// Evaluate whether `cand_box` collides with any placed text box or horizontal level bar,
/// returning `(collides, overlap_penalty)`.
fn evaluate_box_collision(
    cand_box: PlacedBox,
    skip_bar: Option<(usize, usize)>,
    pad_x: f64,
    pad_y: f64,
    bar_clearance: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> (bool, f64) {
    let mut text_overlap = 0.0;
    let mut collides = false;
    for prev in placed {
        if cand_box.overlaps(prev, pad_x, pad_y) {
            collides = true;
            text_overlap += cand_box.overlap_area(prev, pad_x, pad_y);
        }
    }

    let mut bar_penalty = 0.0;
    for bar in bars {
        if skip_bar == Some((bar.pathway_idx, bar.state_idx)) {
            continue;
        }
        if cand_box.x_lo - pad_x < bar.x_hi
            && cand_box.x_hi + pad_x > bar.x_lo
            && cand_box.y_lo - bar_clearance < bar.y
            && cand_box.y_hi + bar_clearance > bar.y
        {
            collides = true;
            bar_penalty += (cand_box.x_hi.min(bar.x_hi) - cand_box.x_lo.max(bar.x_lo)).max(0.0)
                * bar_clearance;
        }
    }

    (collides, text_overlap + bar_penalty)
}

/// Shared candidate evaluator for 2D collision-avoidant text placement.
/// Returns the first non-colliding candidate, or the minimum-overlap fallback.
#[allow(clippy::too_many_arguments)]
fn select_best_candidate<A: Copy>(
    candidates: &[(f64, f64, A)],
    to_box: impl Fn(f64, f64, A) -> PlacedBox,
    skip_bar: Option<(usize, usize)>,
    pad_x: f64,
    pad_y: f64,
    bar_clearance: f64,
    x_span: f64,
    y_span: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> Option<(f64, f64, A, PlacedBox)> {
    let mut best: Option<(f64, f64, f64, A, PlacedBox)> = None;
    for (idx, &(cand_x, cand_y, attr)) in candidates.iter().enumerate() {
        let cand_box = to_box(cand_x, cand_y, attr);
        let (collides, penalty) = evaluate_box_collision(
            cand_box,
            skip_bar,
            pad_x,
            pad_y,
            bar_clearance,
            placed,
            bars,
        );
        if !collides {
            return Some((cand_x, cand_y, attr, cand_box));
        }
        let score = penalty + (idx as f64) * 1e-6 * x_span * y_span;
        if best.is_none_or(|(best_score, _, _, _, _)| score < best_score) {
            best = Some((score, cand_x, cand_y, attr, cand_box));
        }
    }
    best.map(|(_, x, y, a, b)| (x, y, a, b))
}

/// Choose a collision-free `(x, y, valign, box)` near `(anchor_x, level_y)` preferring
/// `preferred_side` with side-specific base offsets.
#[allow(clippy::too_many_arguments)]
pub(super) fn place_with_collision_avoidance(
    anchor_x: f64,
    level_y: f64,
    pathway_idx: usize,
    state_idx: usize,
    preferred_side: VerticalSide,
    preferred_offset_y: f64,
    alt_offset_y: f64,
    box_w: f64,
    box_h: f64,
    x_span: f64,
    y_span: f64,
    level_width: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> (f64, f64, TextVAlign, PlacedBox) {
    let pad_x = (0.01 * box_w).max(0.005 * level_width);
    let pad_y = 0.014 * y_span;
    let bar_clearance = 0.022 * y_span;
    let step_y = (box_h + pad_y * 1.2).max(0.055 * y_span);
    let step_x = (0.55 * box_w + pad_x).max(0.35 * level_width);

    let sides = [
        preferred_side,
        match preferred_side {
            VerticalSide::Above => VerticalSide::Below,
            VerticalSide::Below => VerticalSide::Above,
        },
    ];
    let side_y_va = |side: VerticalSide, k: usize| -> (f64, TextVAlign) {
        let base = if side == preferred_side {
            preferred_offset_y
        } else {
            alt_offset_y
        };
        let shift = base + (k as f64) * step_y;
        match side {
            VerticalSide::Above => (level_y + shift, TextVAlign::Bottom),
            VerticalSide::Below => (level_y - shift, TextVAlign::Top),
        }
    };

    let max_k = (placed.len() + bars.len()).clamp(8, 24);
    let mut candidates = Vec::with_capacity(64);
    let push_col =
        |cands: &mut Vec<(f64, f64, TextVAlign)>, cx: f64, ks: std::ops::RangeInclusive<usize>| {
            for k in ks {
                for side in sides {
                    let (y, va) = side_y_va(side, k);
                    cands.push((cx, y, va));
                }
            }
        };

    // Phase 1: Centered vertical slots near the bar.
    push_col(&mut candidates, anchor_x, 0..=4);
    // Phase 2: 2D horizontal nudges around anchor_x.
    for hx in 1..=3 {
        let dx = (hx as f64) * step_x;
        push_col(&mut candidates, anchor_x + dx, 0..=3);
        push_col(&mut candidates, anchor_x - dx, 0..=3);
    }
    // Phase 3: Extended vertical slots and wider horizontal nudges.
    push_col(&mut candidates, anchor_x, 5..=max_k);
    for hx in 4..=6 {
        let dx = (hx as f64) * step_x;
        push_col(&mut candidates, anchor_x + dx, 0..=4);
        push_col(&mut candidates, anchor_x - dx, 0..=4);
    }

    select_best_candidate(
        &candidates,
        |cx, cy, va| make_aligned_box(cx, cy, TextAlign::Center, va, box_w, box_h),
        Some((pathway_idx, state_idx)),
        pad_x,
        pad_y,
        bar_clearance,
        x_span,
        y_span,
        placed,
        bars,
    )
    .unwrap_or_else(|| {
        let (y, va) = side_y_va(preferred_side, 0);
        (
            anchor_x,
            y,
            va,
            make_aligned_box(anchor_x, y, TextAlign::Center, va, box_w, box_h),
        )
    })
}

/// Choose a collision-free `(x, y, align, box)` for a vertical [`EnergyBracket`] annotation
/// near `(x_bracket, y_mid)`, checking against all placed text boxes and level bars.
#[allow(clippy::too_many_arguments)]
pub(super) fn place_bracket_label_with_collision_avoidance(
    x_bracket: f64,
    y_mid: f64,
    prefer_left: bool,
    box_w: f64,
    box_h: f64,
    x_span: f64,
    y_span: f64,
    level_width: f64,
    placed: &[PlacedBox],
    bars: &[LevelBarBox],
) -> (f64, f64, TextAlign, PlacedBox) {
    let dx_label = 0.032 * x_span;
    let pad_x = (0.01 * box_w).max(0.005 * level_width);
    let pad_y = 0.014 * y_span;
    let bar_clearance = 0.022 * y_span;
    let step_y = (box_h + pad_y * 1.2).max(0.055 * y_span);
    let step_x = (0.35 * box_w + pad_x).max(0.25 * level_width);

    let side_anchor = |on_left: bool, extra_dx: f64| -> (f64, TextAlign) {
        if on_left {
            (x_bracket - dx_label - extra_dx, TextAlign::Right)
        } else {
            (x_bracket + dx_label + extra_dx, TextAlign::Left)
        }
    };

    let sides = [prefer_left, !prefer_left];
    let max_k = (placed.len() + bars.len()).clamp(8, 20);
    let mut candidates = Vec::with_capacity(64);
    let push_band =
        |cands: &mut Vec<(f64, f64, TextAlign)>, cx: f64, align: TextAlign, max_step: usize| {
            cands.push((cx, y_mid, align));
            for k in 1..=max_step {
                let dy = (k as f64) * step_y;
                cands.push((cx, y_mid + dy, align));
                cands.push((cx, y_mid - dy, align));
            }
        };

    // Phase 1 & 2: Preferred side then opposite side at y_mid + vertical shifts.
    let (pref_x, pref_align) = side_anchor(prefer_left, 0.0);
    push_band(&mut candidates, pref_x, pref_align, 4);
    let (alt_x, alt_align) = side_anchor(!prefer_left, 0.0);
    push_band(&mut candidates, alt_x, alt_align, 4);

    // Phase 3: Horizontal outward nudges on preferred then opposite side.
    for hx in 1..=4 {
        let extra_dx = (hx as f64) * step_x;
        for on_left in sides {
            let (cx, align) = side_anchor(on_left, extra_dx);
            push_band(&mut candidates, cx, align, 3);
        }
    }

    // Phase 4: Extended vertical shifts on both sides.
    for k in 5..=max_k {
        let dy = (k as f64) * step_y;
        for on_left in sides {
            let (cx, align) = side_anchor(on_left, 0.0);
            candidates.push((cx, y_mid + dy, align));
            candidates.push((cx, y_mid - dy, align));
        }
    }

    select_best_candidate(
        &candidates,
        |cx, cy, align| make_aligned_box(cx, cy, align, TextVAlign::Center, box_w, box_h),
        None,
        pad_x,
        pad_y,
        bar_clearance,
        x_span,
        y_span,
        placed,
        bars,
    )
    .unwrap_or_else(|| {
        let b = make_aligned_box(pref_x, y_mid, pref_align, TextVAlign::Center, box_w, box_h);
        (pref_x, y_mid, pref_align, b)
    })
}
