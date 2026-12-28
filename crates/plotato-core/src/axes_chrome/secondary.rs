//! Shared secondary axes stacking offsets, spine segments, tick marks, and tick label placement.

use crate::display_list::DisplayRect;
use crate::render_math::{map_axis_x, map_axis_y};
use crate::{AxesProjection, AxesSpec, Side, Tick};
use plotato_style::{TextAlign, Theme, TickDirection, estimate_text_size};

/// Host-axis ticks and labels needed to compute initial stacking offsets for secondary axes.
pub struct SecondaryHostMetrics<'a> {
    /// Host axes specification.
    pub ax: &'a AxesSpec,
    /// Plot box in points.
    pub plot_box: DisplayRect,
    /// Host x-bounds `(xmin, xmax)`.
    pub x_bounds: (f64, f64),
    /// Host y-bounds `(ymin, ymax)`.
    pub y_bounds: (f64, f64),
    /// Whether host X tick labels are shown.
    pub show_x_ticklabels: bool,
    /// Whether host Y tick labels are shown.
    pub show_y_ticklabels: bool,
    /// Host X major ticks.
    pub x_major: &'a [Tick],
    /// Host Y major ticks.
    pub y_major: &'a [Tick],
    /// Host X axis label text, if any.
    pub xlabel_text: Option<&'a str>,
    /// Host Y axis label text, if any.
    pub ylabel_text: Option<&'a str>,
    /// Optional twin-X major ticks and label text.
    pub twin_x: Option<(&'a [Tick], Option<&'a str>)>,
    /// Optional twin-Y major ticks and label text.
    pub twin_y: Option<(&'a [Tick], Option<&'a str>)>,
}

/// Borrowed view of one secondary axis layout item.
pub struct SecondaryAxisView<'a> {
    /// Side on which the secondary axis is stacked.
    pub side: Side,
    /// `(host_value, formatted_tick_label)` pairs.
    pub ticks: &'a [(f64, String)],
    /// Optional axis label text.
    pub label_text: Option<&'a str>,
}

/// Planned tick label placement for a secondary axis.
#[derive(Debug, Clone, Copy)]
pub struct SecondaryTickLabel<'a> {
    /// Label text slice.
    pub text: &'a str,
    /// X anchor in points.
    pub x_pt: f64,
    /// Y anchor in points.
    pub y_pt: f64,
    /// Horizontal text alignment.
    pub align: TextAlign,
}

/// Planned spine baseline, tick mark segments, and tick labels for one secondary axis.
#[derive(Debug, Clone)]
pub struct PlannedSecondaryAxis<'a> {
    /// Spine segment `(x0, y0, x1, y1)` in points (without half-linewidth extension).
    pub spine: (f64, f64, f64, f64),
    /// Whether the spine is horizontal (`Top` / `Bottom`).
    pub horizontal: bool,
    /// Outward tick segments `(x0, y0, x1, y1)` in points.
    pub ticks: Vec<(f64, f64, f64, f64)>,
    /// Tick labels in points.
    pub labels: Vec<SecondaryTickLabel<'a>>,
}

/// Compute stacked secondary axis geometry and label placements for WGPU and Typst backends.
pub fn plan_secondary_axes<'a>(
    host: &SecondaryHostMetrics<'_>,
    items: &[SecondaryAxisView<'a>],
    theme: &Theme,
) -> Vec<PlannedSecondaryAxis<'a>> {
    if items.is_empty() {
        return Vec::new();
    }

    let ax = host.ax;
    let pb = host.plot_box;
    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let hides_cartesian = matches!(
        ax.projection,
        AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. }
    ) || ax.is_pie_only();

    let xtick_space = if host.show_x_ticklabels && !host.x_major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = host
            .x_major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else if !hides_cartesian && !host.x_major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let xlabel_space = host
        .xlabel_text
        .map(|txt| {
            let (_, h) = estimate_text_size(txt, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let ytick_space = if host.show_y_ticklabels && !host.y_major.is_empty() {
        let max_w = host
            .y_major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else if !hides_cartesian && !host.y_major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let ylabel_space = host
        .ylabel_text
        .map(|txt| {
            let (_, h) = estimate_text_size(txt, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let twin_x_space = host
        .twin_x
        .map(|(ticks, lbl)| {
            let ts = if !ticks.is_empty() {
                let max_w = ticks
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_w
            } else {
                0.0
            };
            let ls = lbl
                .map(|txt| {
                    let (_, h) = estimate_text_size(txt, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let twin_y_space = host
        .twin_y
        .map(|(ticks, lbl)| {
            let ts = if !ticks.is_empty() {
                let max_h = ticks
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_h
            } else {
                0.0
            };
            let ls = lbl
                .map(|txt| {
                    let (_, h) = estimate_text_size(txt, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let mut top_off = twin_y_space;
    let mut right_off = twin_x_space;
    let mut bottom_off = xtick_space + xlabel_space;
    let mut left_off = ytick_space + ylabel_space;
    let tick_len = theme.tick_major_size;

    let mut out = Vec::with_capacity(items.len());
    for sec in items {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let sec_tick_space = if sec.ticks.is_empty() {
            0.0
        } else if horizontal {
            let max_h = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let max_w = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };

        let spine = match sec.side {
            Side::Top => {
                let y = pb.y - top_off;
                (pb.x, y, pb.right(), y)
            }
            Side::Bottom => {
                let y = pb.bottom() + bottom_off;
                (pb.x, y, pb.right(), y)
            }
            Side::Right => {
                let x = pb.right() + right_off;
                (x, pb.y, x, pb.bottom())
            }
            Side::Left => {
                let x = pb.x - left_off;
                (x, pb.y, x, pb.bottom())
            }
        };

        let mut ticks = Vec::with_capacity(sec.ticks.len());
        let mut labels = Vec::with_capacity(sec.ticks.len());

        for (val, tick_lbl) in sec.ticks {
            if !val.is_finite() {
                continue;
            }
            let (_, th) = estimate_text_size(tick_lbl, theme.tick_label_size, false);
            match sec.side {
                Side::Top => {
                    let px = map_axis_x(
                        *val,
                        pb.x,
                        pb.width,
                        host.x_bounds,
                        &ax.config.xscale,
                        ax.config.invert_x,
                    );
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let base_y = pb.y - top_off;
                    ticks.push((px, base_y, px, base_y - tick_len));
                    if !tick_lbl.is_empty() {
                        labels.push(SecondaryTickLabel {
                            text: tick_lbl.as_str(),
                            x_pt: px,
                            y_pt: base_y - tick_mark - theme.tick_major_pad - 0.5 * th,
                            align: TextAlign::Center,
                        });
                    }
                }
                Side::Bottom => {
                    let px = map_axis_x(
                        *val,
                        pb.x,
                        pb.width,
                        host.x_bounds,
                        &ax.config.xscale,
                        ax.config.invert_x,
                    );
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let base_y = pb.bottom() + bottom_off;
                    ticks.push((px, base_y, px, base_y + tick_len));
                    if !tick_lbl.is_empty() {
                        labels.push(SecondaryTickLabel {
                            text: tick_lbl.as_str(),
                            x_pt: px,
                            y_pt: base_y + tick_mark + theme.tick_major_pad + 0.5 * th,
                            align: TextAlign::Center,
                        });
                    }
                }
                Side::Right => {
                    let py = map_axis_y(
                        *val,
                        pb.y,
                        pb.height,
                        host.y_bounds,
                        &ax.config.yscale,
                        ax.config.invert_y,
                    );
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let base_x = pb.right() + right_off;
                    ticks.push((base_x, py, base_x + tick_len, py));
                    if !tick_lbl.is_empty() {
                        labels.push(SecondaryTickLabel {
                            text: tick_lbl.as_str(),
                            x_pt: base_x + tick_mark + theme.tick_major_pad,
                            y_pt: py,
                            align: TextAlign::Left,
                        });
                    }
                }
                Side::Left => {
                    let py = map_axis_y(
                        *val,
                        pb.y,
                        pb.height,
                        host.y_bounds,
                        &ax.config.yscale,
                        ax.config.invert_y,
                    );
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let base_x = pb.x - left_off;
                    ticks.push((base_x, py, base_x - tick_len, py));
                    if !tick_lbl.is_empty() {
                        labels.push(SecondaryTickLabel {
                            text: tick_lbl.as_str(),
                            x_pt: base_x - tick_mark - theme.tick_major_pad,
                            y_pt: py,
                            align: TextAlign::Right,
                        });
                    }
                }
            }
        }

        let sec_label_space = sec
            .label_text
            .map(|txt| {
                let (_, h) = estimate_text_size(txt, theme.label_size, false);
                theme.label_pad + h
            })
            .unwrap_or(0.0);

        let total = sec_tick_space + sec_label_space;
        match sec.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }

        out.push(PlannedSecondaryAxis {
            spine,
            horizontal,
            ticks,
            labels,
        });
    }

    out
}
