//! Colorbar gradient/discrete body, extend caps, and frame rendering for PDF output.

use super::super::prelude::*;
use super::super::primitives::{
    fill_rect, fill_stroke_polygon, fill_stroke_rect, resolve_colormap, stroke_line,
    stroke_polyline, with_rect_clip,
};
use super::colorbar_ticks::render_colorbar_ticks;

pub(super) struct ColorbarScale<'a> {
    pub(super) cb: &'a ColorbarLayout,
    pub(super) rect: Rect,
    pub(super) tick_scale: ScaleKind,
    pub(super) fwd_min: f64,
    pub(super) fwd_max: f64,
}

impl<'a> ColorbarScale<'a> {
    pub(super) fn pos_of_value(&self, v: f64) -> Option<f64> {
        let f = scale_normalize(v, self.cb.vmin, self.cb.vmax, &self.tick_scale);
        f.is_finite().then_some(f)
    }

    fn sample_at_pos(&self, cmap: &Colormap, pos_frac: f64) -> Color {
        let val = if !matches!(self.tick_scale, ScaleKind::Linear)
            && self.fwd_min.is_finite()
            && self.fwd_max.is_finite()
            && (self.fwd_max - self.fwd_min).abs() >= 1e-30
        {
            scale_inverse(
                self.fwd_min + pos_frac * (self.fwd_max - self.fwd_min),
                &self.tick_scale,
            )
        } else {
            self.cb.vmin + pos_frac * (self.cb.vmax - self.cb.vmin)
        };
        let t = self.cb.norm.normalize(val, self.cb.vmin, self.cb.vmax);
        let t = if self.cb.reverse { 1.0 - t } else { t };
        cmap.sample(t)
    }
}

pub(in super::super) fn render_colorbar(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    cb: &ColorbarLayout,
    theme: &Theme,
    fonts: &FontPack,
) {
    if let Some(fr) = cb.frame_rect {
        let mut bg = theme.axes_facecolor;
        bg.a = cb.frame_alpha;
        fill_stroke_rect(
            surface,
            fr,
            Some(bg),
            Some((theme.axes_edgecolor, theme.axes_linewidth)),
        );
    }
    let full = cb.bar_rect;
    if full.width <= 0.0 || full.height <= 0.0 {
        return;
    }
    let has_min = matches!(cb.extend, ColorbarExtend::Min | ColorbarExtend::Both);
    let has_max = matches!(cb.extend, ColorbarExtend::Max | ColorbarExtend::Both);
    let thickness = if cb.horizontal {
        full.height
    } else {
        full.width
    };
    let full_len = if cb.horizontal {
        full.width
    } else {
        full.height
    };
    let cap_len = if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0)
    {
        custom_cap.min(0.35 * full_len)
    } else {
        (0.65 * thickness).min(0.18 * full_len)
    };
    let min_in = if has_min { cap_len } else { 0.0 };
    let max_in = if has_max { cap_len } else { 0.0 };
    let rect = if cb.horizontal {
        Rect::new(
            full.x + min_in,
            full.y,
            (full.width - min_in - max_in).max(1.0),
            full.height,
        )
    } else {
        Rect::new(
            full.x,
            full.y + max_in,
            full.width,
            (full.height - min_in - max_in).max(1.0),
        )
    };
    let cmap = resolve_colormap(spec, &cb.colormap, &theme.cmap_sequential);
    let tick_scale = match &cb.norm {
        ColorNorm::Log if cb.vmin > 0.0 && cb.vmax > 0.0 => ScaleKind::Log { base: 10.0 },
        ColorNorm::SymLog {
            linthresh,
            linscale,
            base,
        } => ScaleKind::Symlog {
            linthresh: *linthresh,
            linscale: *linscale,
            base: *base,
        },
        _ => ScaleKind::Linear,
    };
    let scale = ColorbarScale {
        cb,
        rect,
        fwd_min: scale_forward(cb.vmin, &tick_scale),
        fwd_max: scale_forward(cb.vmax, &tick_scale),
        tick_scale,
    };

    render_colorbar_body(surface, &scale, &cmap, has_min, has_max, theme);
    render_colorbar_caps_and_frame(surface, &scale, &cmap, full, has_min, has_max, theme);
    render_colorbar_ticks(surface, &scale, theme, fonts);

    if let Some(ref lbl) = cb.label {
        draw_positioned_text(surface, fonts, lbl);
    }
}

fn render_colorbar_body(
    surface: &mut Surface<'_>,
    scale: &ColorbarScale<'_>,
    cmap: &Colormap,
    has_min: bool,
    has_max: bool,
    theme: &Theme,
) {
    const SLICES: usize = 128;
    let cb = scale.cb;
    let rect = scale.rect;

    let _ = with_rect_clip(surface, rect, |surface| {
        let discrete_spec = match &cb.norm {
            ColorNorm::Boundary(edges) => Some((edges.as_slice(), None, None, None, false)),
            ColorNorm::Discrete {
                boundaries,
                inner,
                inner_vmin,
                inner_vmax,
                descending,
            } => Some((
                boundaries.as_slice(),
                Some(inner.as_ref()),
                *inner_vmin,
                *inner_vmax,
                *descending,
            )),
            _ => None,
        };
        if let Some((edges, inner_opt, inner_vmin, inner_vmax, descending)) = discrete_spec
            && let Some(clean) = plotato_core::clean_sorted_boundaries(edges)
        {
            let span = cb.vmax - cb.vmin;
            let valid_span = span.is_finite() && span.abs() >= 1e-30;
            {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                for b in 0..n_bins {
                    let col = if let Some(inner) = inner_opt {
                        let center = 0.5 * (clean[b] + clean[b + 1]);
                        let base_t = ColorNorm::discrete_bin_t(
                            inner,
                            center,
                            (lo, hi),
                            (cb.vmin, cb.vmax),
                            (inner_vmin, inner_vmax),
                        );
                        let raw_t = if descending { 1.0 - base_t } else { base_t };
                        let t = if cb.reverse { 1.0 - raw_t } else { raw_t };
                        cmap.sample(t)
                    } else {
                        cmap.sample_discrete_bin(b, n_bins, cb.reverse)
                    };
                    let (f0, f1) = if valid_span
                        && let (Some(a), Some(c)) = (
                            scale.pos_of_value(clean[b]),
                            scale.pos_of_value(clean[b + 1]),
                        ) {
                        let a = a.clamp(0.0, 1.0);
                        let c = c.clamp(0.0, 1.0);
                        if a <= c { (a, c) } else { (c, a) }
                    } else {
                        (b as f64 / n_bins as f64, (b + 1) as f64 / n_bins as f64)
                    };
                    if (f1 - f0) <= 1e-9 {
                        continue;
                    }
                    if cb.horizontal {
                        let x0 = rect.x + f0 * rect.width;
                        fill_rect(
                            surface,
                            Rect::new(x0, rect.y, (f1 - f0) * rect.width + 0.2, rect.height),
                            col,
                        );
                    } else {
                        let y1 = rect.bottom() - f0 * rect.height;
                        let y0 = rect.bottom() - f1 * rect.height;
                        fill_rect(
                            surface,
                            Rect::new(rect.x, y0, rect.width, (y1 - y0).abs() + 0.2),
                            col,
                        );
                    }
                }
                if cb.draw_edges {
                    let edge_lw = theme.axes_linewidth.max(0.5);
                    for (idx, &edge_v) in clean.iter().enumerate() {
                        let is_outer_lo = idx == 0;
                        let is_outer_hi = idx == n_bins;
                        if (is_outer_lo && !has_min) || (is_outer_hi && !has_max) {
                            continue;
                        }
                        let f = if valid_span && let Some(p) = scale.pos_of_value(edge_v) {
                            p.clamp(0.0, 1.0)
                        } else {
                            idx as f64 / n_bins as f64
                        };
                        if cb.horizontal {
                            let ex = rect.x + f * rect.width;
                            stroke_line(
                                surface,
                                [ex, rect.y],
                                [ex, rect.bottom()],
                                theme.axes_edgecolor,
                                edge_lw,
                                &[],
                                LineCap::Butt,
                            );
                        } else {
                            let ey = rect.bottom() - f * rect.height;
                            stroke_line(
                                surface,
                                [rect.x, ey],
                                [rect.right(), ey],
                                theme.axes_edgecolor,
                                edge_lw,
                                &[],
                                LineCap::Butt,
                            );
                        }
                    }
                }
                return Ok(());
            }
        }
        if cb.horizontal {
            let sw = rect.width / SLICES as f64;
            for i in 0..SLICES {
                let p = (i as f64 + 0.5) / SLICES as f64;
                let x = rect.x + i as f64 * sw;
                fill_rect(
                    surface,
                    Rect::new(x, rect.y, sw + 0.35, rect.height),
                    scale.sample_at_pos(cmap, p),
                );
            }
        } else {
            let sh = rect.height / SLICES as f64;
            for i in 0..SLICES {
                // Top of vertical bar is vmax (p -> 1), bottom is vmin (p -> 0)
                let p = 1.0 - (i as f64 + 0.5) / SLICES as f64;
                let y = rect.y + i as f64 * sh;
                fill_rect(
                    surface,
                    Rect::new(rect.x, y, rect.width, sh + 0.35),
                    scale.sample_at_pos(cmap, p),
                );
            }
        }
        Ok(())
    });
}

fn render_colorbar_caps_and_frame(
    surface: &mut Surface<'_>,
    scale: &ColorbarScale<'_>,
    cmap: &Colormap,
    full: Rect,
    has_min: bool,
    has_max: bool,
    theme: &Theme,
) {
    let cb = scale.cb;
    let rect = scale.rect;
    if cb.extend_rect {
        if has_min {
            let min_rect = if cb.horizontal {
                Rect::new(full.x, rect.y, (rect.x - full.x).max(0.0), rect.height)
            } else {
                Rect::new(
                    rect.x,
                    rect.bottom(),
                    rect.width,
                    (full.bottom() - rect.bottom()).max(0.0),
                )
            };
            fill_rect(surface, min_rect, scale.sample_at_pos(cmap, 0.0));
        }
        if has_max {
            let max_rect = if cb.horizontal {
                Rect::new(
                    rect.right(),
                    rect.y,
                    (full.right() - rect.right()).max(0.0),
                    rect.height,
                )
            } else {
                Rect::new(rect.x, full.y, rect.width, (rect.y - full.y).max(0.0))
            };
            fill_rect(surface, max_rect, scale.sample_at_pos(cmap, 1.0));
        }
        if theme.colorbar_frameon {
            fill_stroke_rect(
                surface,
                full,
                None,
                Some((theme.axes_edgecolor, theme.axes_linewidth)),
            );
        }
    } else {
        if has_min {
            let min_pts: [[f64; 2]; 3] = if cb.horizontal {
                [
                    [rect.x, rect.y],
                    [rect.x, rect.bottom()],
                    [full.x, rect.center_y()],
                ]
            } else {
                [
                    [rect.x, rect.bottom()],
                    [rect.right(), rect.bottom()],
                    [rect.center_x(), full.bottom()],
                ]
            };
            fill_stroke_polygon(
                surface,
                &min_pts,
                Some(scale.sample_at_pos(cmap, 0.0)),
                None,
            );
        }
        if has_max {
            let max_pts: [[f64; 2]; 3] = if cb.horizontal {
                [
                    [rect.right(), rect.y],
                    [rect.right(), rect.bottom()],
                    [full.right(), rect.center_y()],
                ]
            } else {
                [
                    [rect.x, rect.y],
                    [rect.right(), rect.y],
                    [rect.center_x(), full.y],
                ]
            };
            fill_stroke_polygon(
                surface,
                &max_pts,
                Some(scale.sample_at_pos(cmap, 1.0)),
                None,
            );
        }

        if theme.colorbar_frameon {
            if cb.extend == ColorbarExtend::Neither {
                fill_stroke_rect(
                    surface,
                    rect,
                    None,
                    Some((theme.axes_edgecolor, theme.axes_linewidth)),
                );
            } else {
                let mut outline: Vec<[f64; 2]> = Vec::with_capacity(6);
                if cb.horizontal {
                    outline.push([rect.x, rect.y]);
                    outline.push([rect.right(), rect.y]);
                    if has_max {
                        outline.push([full.right(), rect.center_y()]);
                    }
                    outline.push([rect.right(), rect.bottom()]);
                    outline.push([rect.x, rect.bottom()]);
                    if has_min {
                        outline.push([full.x, rect.center_y()]);
                    }
                } else {
                    outline.push([rect.x, rect.y]);
                    if has_max {
                        outline.push([rect.center_x(), full.y]);
                    }
                    outline.push([rect.right(), rect.y]);
                    outline.push([rect.right(), rect.bottom()]);
                    if has_min {
                        outline.push([rect.center_x(), full.bottom()]);
                    }
                    outline.push([rect.x, rect.bottom()]);
                }
                stroke_polyline(
                    surface,
                    &outline,
                    theme.axes_edgecolor,
                    theme.axes_linewidth,
                    &[],
                    true,
                );
            }
        }
    }
}
