use super::easing::{
    lerp_alpha, lerp_color_linear_rgb, lerp_f64_preserve_nan, lerp_opt_color, lerp_opt_f64,
    lerp_opt_pos_f64, lerp_opt_vec_f64_len, lerp_opt_vec_nonneg_len, lerp_pos_f64,
    lerp_vec_f64_len, pad_sample,
};
use plotato_core::SeriesSpec;

pub(super) fn interpolate_line(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Line {
                x: x0,
                y: y0,
                label: lbl0,
                color: col0,
                linewidth: lw0,
                linestyle: ls0,
                dash_pattern: dp0,
                dash_offset: do0,
                capstyle: cap0,
                marker: mk0,
                markersize: ms0,
                markerfacecolor: mfc0,
                markeredgecolor: mec0,
                markeredgewidth: mew0,
                alpha: a0,
                step: st0,
                zorder: z0,
                bounds_override: bo0,
                exclude_from_bounds: ex0,
            },
            SeriesSpec::Line {
                x: x1,
                y: y1,
                label: lbl1,
                color: col1,
                linewidth: lw1,
                linestyle: ls1,
                dash_pattern: dp1,
                dash_offset: do1,
                capstyle: cap1,
                marker: mk1,
                markersize: ms1,
                markerfacecolor: mfc1,
                markeredgecolor: mec1,
                markeredgewidth: mew1,
                alpha: a1,
                step: st1,
                zorder: z1,
                bounds_override: bo1,
                exclude_from_bounds: ex1,
            },
        ) => Some({
            let n = x0.len().min(y0.len()).max(x1.len().min(y1.len()));
            let bounds_override = match (bo0, bo1) {
                (Some((bx0, by0)), Some((bx1, by1))) => Some((
                    [
                        lerp_f64_preserve_nan(bx0[0], bx1[0], raw_t, eased),
                        lerp_f64_preserve_nan(bx0[1], bx1[1], raw_t, eased),
                    ],
                    [
                        lerp_f64_preserve_nan(by0[0], by1[0], raw_t, eased),
                        lerp_f64_preserve_nan(by0[1], by1[1], raw_t, eased),
                    ],
                )),
                _ => {
                    if raw_t < 0.5 {
                        *bo0
                    } else {
                        *bo1
                    }
                }
            };
            SeriesSpec::Line {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                linestyle: if raw_t < 0.5 { *ls0 } else { *ls1 },
                dash_pattern: if raw_t < 0.5 {
                    dp0.clone()
                } else {
                    dp1.clone()
                },
                dash_offset: lerp_opt_f64(*do0, *do1, raw_t, eased),
                capstyle: if raw_t < 0.5 { *cap0 } else { *cap1 },
                marker: if raw_t < 0.5 { *mk0 } else { *mk1 },
                markersize: lerp_pos_f64(*ms0, *ms1, unit_t, 0.0),
                markerfacecolor: lerp_opt_color(*mfc0, *mfc1, unit_t),
                markeredgecolor: lerp_opt_color(*mec0, *mec1, unit_t),
                markeredgewidth: lerp_opt_pos_f64(*mew0, *mew1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                step: if raw_t < 0.5 { *st0 } else { *st1 },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
                bounds_override,
                exclude_from_bounds: if raw_t < 0.5 { *ex0 } else { *ex1 },
            }
        }),
        _ => None,
    }
}

pub(super) fn interpolate_scatter(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Scatter {
                x: x0,
                y: y0,
                sizes: s0,
                color: col0,
                c_values: cv0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                marker: mk0,
                edgecolor: ec0,
                edgewidth: ew0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
                source_len: sl0,
                source_indices: si0,
            },
            SeriesSpec::Scatter {
                x: x1,
                y: y1,
                sizes: s1,
                color: col1,
                c_values: cv1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                marker: mk1,
                edgecolor: ec1,
                edgewidth: ew1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
                source_len: sl1,
                source_indices: si1,
            },
        ) => Some({
            let n0 = x0.len().min(y0.len());
            let n1 = x1.len().min(y1.len());
            let n = n0.max(n1);
            let sizes = if s0.is_empty() && s1.is_empty() {
                Vec::new()
            } else if s0.len() <= 1 && s1.len() <= 1 && n0 == n1 {
                let v0 = s0.first().copied().unwrap_or(16.0);
                let v1 = s1.first().copied().unwrap_or(16.0);
                vec![lerp_pos_f64(v0, v1, unit_t, 0.0)]
            } else {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let v0 = if i < n0 {
                        if s0.len() == 1 {
                            s0[0]
                        } else {
                            pad_sample(s0, i)
                        }
                    } else {
                        0.0
                    };
                    let v1 = if i < n1 {
                        if s1.len() == 1 {
                            s1[0]
                        } else {
                            pad_sample(s1, i)
                        }
                    } else {
                        0.0
                    };
                    out.push(lerp_pos_f64(v0, v1, unit_t, 0.0));
                }
                out
            };
            let c_values = match (cv0.as_deref(), cv1.as_deref()) {
                (Some(a), Some(b)) => Some(lerp_vec_f64_len(a, b, n, raw_t, eased)),
                _ => {
                    if raw_t < 0.5 {
                        cv0.as_deref()
                            .map(|a| lerp_vec_f64_len(a, a, n, raw_t, eased))
                    } else {
                        cv1.as_deref()
                            .map(|b| lerp_vec_f64_len(b, b, n, raw_t, eased))
                    }
                }
            };
            let same_len = n0 == n1;
            SeriesSpec::Scatter {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                sizes,
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                c_values,
                colormap: if raw_t < 0.5 {
                    cm0.clone()
                } else {
                    cm1.clone()
                },
                vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
                vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
                marker: if raw_t < 0.5 { *mk0 } else { *mk1 },
                edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                edgewidth: lerp_pos_f64(*ew0, *ew1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
                source_len: if same_len {
                    if raw_t < 0.5 { *sl0 } else { *sl1 }
                } else {
                    None
                },
                source_indices: if same_len {
                    if raw_t < 0.5 {
                        si0.clone()
                    } else {
                        si1.clone()
                    }
                } else {
                    None
                },
            }
        }),
        _ => None,
    }
}

pub(super) fn interpolate_bar(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Bar {
                positions: p0,
                heights: h0,
                bottoms: b0,
                width: w0,
                horizontal: hor0,
                color: col0,
                edgecolor: ec0,
                edgewidth: ew0,
                alpha: a0,
                label: lbl0,
                category_labels: cl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::Bar {
                positions: p1,
                heights: h1,
                bottoms: b1,
                width: w1,
                horizontal: hor1,
                color: col1,
                edgecolor: ec1,
                edgewidth: ew1,
                alpha: a1,
                label: lbl1,
                category_labels: cl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => Some({
            let n0 = p0.len().min(h0.len());
            let n1 = p1.len().min(h1.len());
            let n = n0.max(n1);
            let mut positions = Vec::with_capacity(n);
            let mut heights = Vec::with_capacity(n);
            for i in 0..n {
                let pa = pad_sample(p0, i);
                let pb = pad_sample(p1, i);
                let ha = if i < n0 { h0[i] } else { 0.0 };
                let hb = if i < n1 { h1[i] } else { 0.0 };
                positions.push(lerp_f64_preserve_nan(pa, pb, raw_t, eased));
                heights.push(lerp_f64_preserve_nan(ha, hb, raw_t, eased));
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms: lerp_opt_vec_f64_len(b0.as_deref(), b1.as_deref(), n, raw_t, eased, 0.0),
                width: lerp_pos_f64(*w0, *w1, unit_t, 1e-6),
                horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                edgewidth: lerp_pos_f64(*ew0, *ew1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                category_labels: if raw_t < 0.5 {
                    cl0.clone()
                } else {
                    cl1.clone()
                },
                hatch: if raw_t < 0.5 { *ha0 } else { *ha1 },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }),
        _ => None,
    }
}

pub(super) fn interpolate_fill_between(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::FillBetween {
                x: x0,
                y1: y10,
                y2: y20,
                color: col0,
                alpha: a0,
                edgecolor: ec0,
                edgewidth: ew0,
                label: lbl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::FillBetween {
                x: x1,
                y1: y11,
                y2: y21,
                color: col1,
                alpha: a1,
                edgecolor: ec1,
                edgewidth: ew1,
                label: lbl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => Some({
            let n0 = x0.len().min(y10.len()).min(y20.len());
            let n1 = x1.len().min(y11.len()).min(y21.len());
            let n = n0.max(n1);
            SeriesSpec::FillBetween {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y1: lerp_vec_f64_len(y10, y11, n, raw_t, eased),
                y2: lerp_vec_f64_len(y20, y21, n, raw_t, eased),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                edgewidth: lerp_pos_f64(*ew0, *ew1, unit_t, 0.0),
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

pub(super) fn interpolate_error_bar(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::ErrorBar {
                x: x0,
                y: y0,
                xerr: xe0,
                yerr: ye0,
                xerr_low: xel0,
                yerr_low: yel0,
                color: col0,
                ecolor: ec0,
                linewidth: lw0,
                elinewidth: elw0,
                capsize: cs0,
                capthick: ct0,
                marker: mk0,
                markersize: ms0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::ErrorBar {
                x: x1,
                y: y1,
                xerr: xe1,
                yerr: ye1,
                xerr_low: xel1,
                yerr_low: yel1,
                color: col1,
                ecolor: ec1,
                linewidth: lw1,
                elinewidth: elw1,
                capsize: cs1,
                capthick: ct1,
                marker: mk1,
                markersize: ms1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => Some({
            let n = x0.len().min(y0.len()).max(x1.len().min(y1.len()));
            SeriesSpec::ErrorBar {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                xerr: lerp_opt_vec_nonneg_len(xe0.as_deref(), xe1.as_deref(), n, unit_t),
                yerr: lerp_opt_vec_nonneg_len(ye0.as_deref(), ye1.as_deref(), n, unit_t),
                xerr_low: lerp_opt_vec_nonneg_len(xel0.as_deref(), xel1.as_deref(), n, unit_t),
                yerr_low: lerp_opt_vec_nonneg_len(yel0.as_deref(), yel1.as_deref(), n, unit_t),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                ecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                elinewidth: lerp_opt_pos_f64(*elw0, *elw1, unit_t, 0.0),
                capsize: lerp_pos_f64(*cs0, *cs1, unit_t, 0.0),
                capthick: lerp_opt_pos_f64(*ct0, *ct1, unit_t, 0.0),
                marker: if raw_t < 0.5 { *mk0 } else { *mk1 },
                markersize: lerp_pos_f64(*ms0, *ms1, unit_t, 0.0),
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

pub(super) fn interpolate_stem(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Stem {
                x: x0,
                y: y0,
                baseline: bl0,
                line_color: lc0,
                marker_color: mc0,
                linewidth: lw0,
                markersize: ms0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::Stem {
                x: x1,
                y: y1,
                baseline: bl1,
                line_color: lc1,
                marker_color: mc1,
                linewidth: lw1,
                markersize: ms1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => Some({
            let n = x0.len().min(y0.len()).max(x1.len().min(y1.len()));
            SeriesSpec::Stem {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                baseline: lerp_f64_preserve_nan(*bl0, *bl1, raw_t, eased),
                line_color: lerp_color_linear_rgb(*lc0, *lc1, unit_t),
                marker_color: lerp_color_linear_rgb(*mc0, *mc1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                markersize: lerp_pos_f64(*ms0, *ms1, unit_t, 0.0),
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
