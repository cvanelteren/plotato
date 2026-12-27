use super::easing::{
    lerp_alpha, lerp_color_linear_rgb, lerp_f64_preserve_nan, lerp_limits, lerp_opt_color,
    lerp_pos_f64, lerp_vec_f64, lerp_vec_f64_len,
};
use plotato_core::{BoxGroupData, ScaleKind, SeriesSpec, ViolinGroupData};
use plotato_style::Color;

pub(super) fn interpolate_histogram(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Histogram {
                values: v0,
                bins: b0,
                range: r0,
                density: d0,
                cumulative: c0,
                horizontal: hor0,
                color: col0,
                edgecolor: ec0,
                alpha: a0,
                label: lbl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::Histogram {
                values: v1,
                bins: b1,
                range: r1,
                density: d1,
                cumulative: c1,
                horizontal: hor1,
                color: col1,
                edgecolor: ec1,
                alpha: a1,
                label: lbl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => Some(SeriesSpec::Histogram {
            values: lerp_vec_f64(v0, v1, raw_t, eased),
            bins: if raw_t < 0.5 { *b0 } else { *b1 },
            range: lerp_limits(*r0, *r1, &ScaleKind::Linear, raw_t, eased, unit_t),
            density: if raw_t < 0.5 { *d0 } else { *d1 },
            cumulative: if raw_t < 0.5 { *c0 } else { *c1 },
            horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
            color: lerp_color_linear_rgb(*col0, *col1, unit_t),
            edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            hatch: if raw_t < 0.5 { *ha0 } else { *ha1 },
            zorder: if raw_t < 0.5 { *z0 } else { *z1 },
        }),
        _ => None,
    }
}

pub(super) fn interpolate_pie(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Pie {
                values: v0,
                labels: l0,
                colors: c0,
                explode: e0,
                start_angle_deg: sa0,
                show_pct: sp0,
                alpha: a0,
                zorder: z0,
            },
            SeriesSpec::Pie {
                values: v1,
                labels: l1,
                colors: c1,
                explode: e1,
                start_angle_deg: sa1,
                show_pct: sp1,
                alpha: a1,
                zorder: z1,
            },
        ) => Some({
            let n = v0.len().max(v1.len());
            let mut values = Vec::with_capacity(n);
            for i in 0..n {
                let va = v0.get(i).copied().unwrap_or(0.0);
                let vb = v1.get(i).copied().unwrap_or(0.0);
                values.push(lerp_pos_f64(va, vb, unit_t, 0.0));
            }
            let explode_len = e0.len().max(e1.len());
            let explode = if explode_len == 0 {
                Vec::new()
            } else {
                (0..explode_len)
                    .map(|i| {
                        let ea = e0.get(i).copied().unwrap_or(0.0);
                        let eb = e1.get(i).copied().unwrap_or(0.0);
                        lerp_pos_f64(ea, eb, unit_t, 0.0)
                    })
                    .collect()
            };
            let colors = if !c0.is_empty() && !c1.is_empty() {
                let cn = c0.len().max(c1.len());
                (0..cn)
                    .map(|i| {
                        let ca = c0
                            .get(i)
                            .or_else(|| c0.last())
                            .copied()
                            .unwrap_or(Color::BLACK);
                        let cb = c1
                            .get(i)
                            .or_else(|| c1.last())
                            .copied()
                            .unwrap_or(Color::BLACK);
                        lerp_color_linear_rgb(ca, cb, unit_t)
                    })
                    .collect()
            } else if raw_t < 0.5 {
                c0.clone()
            } else {
                c1.clone()
            };
            SeriesSpec::Pie {
                values,
                labels: if raw_t < 0.5 { l0.clone() } else { l1.clone() },
                colors,
                explode,
                start_angle_deg: lerp_f64_preserve_nan(*sa0, *sa1, raw_t, eased),
                show_pct: if raw_t < 0.5 { *sp0 } else { *sp1 },
                alpha: lerp_alpha(*a0, *a1, unit_t),
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }),
        _ => None,
    }
}

pub(super) fn interpolate_box_plot(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::BoxPlot {
                groups: g0,
                positions: p0,
                width: w0,
                horizontal: hor0,
                show_fliers: sf0,
                show_means: sm0,
                color: col0,
                edgecolor: ec0,
                alpha: a0,
                label: lbl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::BoxPlot {
                groups: g1,
                positions: p1,
                width: w1,
                horizontal: hor1,
                show_fliers: sf1,
                show_means: sm1,
                color: col1,
                edgecolor: ec1,
                alpha: a1,
                label: lbl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => Some({
            let gn = g0.len().max(g1.len());
            let mut groups = Vec::with_capacity(gn);
            for i in 0..gn {
                match (g0.get(i), g1.get(i)) {
                    (Some(a), Some(b)) => groups.push(BoxGroupData {
                        label: if raw_t < 0.5 {
                            a.label.clone()
                        } else {
                            b.label.clone()
                        },
                        values: lerp_vec_f64(&a.values, &b.values, raw_t, eased),
                    }),
                    (Some(a), None) => groups.push(a.clone()),
                    (None, Some(b)) => groups.push(b.clone()),
                    (None, None) => {}
                }
            }
            SeriesSpec::BoxPlot {
                groups,
                positions: lerp_vec_f64_len(p0, p1, gn, raw_t, eased),
                width: lerp_pos_f64(*w0, *w1, unit_t, 1e-6),
                horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
                show_fliers: if raw_t < 0.5 { *sf0 } else { *sf1 },
                show_means: if raw_t < 0.5 { *sm0 } else { *sm1 },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                edgecolor: lerp_color_linear_rgb(*ec0, *ec1, unit_t),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                hatch: if raw_t < 0.5 { *ha0 } else { *ha1 },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }),
        _ => None,
    }
}

pub(super) fn interpolate_violin_plot(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::ViolinPlot {
                groups: g0,
                positions: p0,
                width: w0,
                horizontal: hor0,
                side: sd0,
                show_box: sb0,
                show_median: sm0,
                color: col0,
                edgecolor: ec0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::ViolinPlot {
                groups: g1,
                positions: p1,
                width: w1,
                horizontal: hor1,
                side: sd1,
                show_box: sb1,
                show_median: sm1,
                color: col1,
                edgecolor: ec1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => Some({
            let gn = g0.len().max(g1.len());
            let mut groups = Vec::with_capacity(gn);
            for i in 0..gn {
                match (g0.get(i), g1.get(i)) {
                    (Some(a), Some(b)) => groups.push(ViolinGroupData {
                        label: if raw_t < 0.5 {
                            a.label.clone()
                        } else {
                            b.label.clone()
                        },
                        values: lerp_vec_f64(&a.values, &b.values, raw_t, eased),
                    }),
                    (Some(a), None) => groups.push(a.clone()),
                    (None, Some(b)) => groups.push(b.clone()),
                    (None, None) => {}
                }
            }
            SeriesSpec::ViolinPlot {
                groups,
                positions: lerp_vec_f64_len(p0, p1, gn, raw_t, eased),
                width: lerp_pos_f64(*w0, *w1, unit_t, 1e-6),
                horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
                side: if raw_t < 0.5 { *sd0 } else { *sd1 },
                show_box: if raw_t < 0.5 { *sb0 } else { *sb1 },
                show_median: if raw_t < 0.5 { *sm0 } else { *sm1 },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                edgecolor: lerp_color_linear_rgb(*ec0, *ec1, unit_t),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }),
        _ => None,
    }
}
