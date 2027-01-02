use super::easing::{
    lerp_alpha, lerp_color_linear_rgb, lerp_f64_preserve_nan, lerp_opt_f64, lerp_opt_pos_f64,
    lerp_pos_f64, lerp_vec_f64, lerp_vec_f64_len, lerp_vec_pos_f64_len,
};
use plotato_core::SeriesSpec;

pub(super) fn interpolate_scatter3d(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Scatter3D {
                x: x0,
                y: y0,
                z: z0,
                sizes: s0,
                color: col0,
                c_values: cv0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                alpha: a0,
                label: lbl0,
            },
            SeriesSpec::Scatter3D {
                x: x1,
                y: y1,
                z: z1,
                sizes: s1,
                color: col1,
                c_values: cv1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                alpha: a1,
                label: lbl1,
            },
        ) => Some({
            let n0 = x0.len().min(y0.len()).min(z0.len());
            let n1 = x1.len().min(y1.len()).min(z1.len());
            let n = n0.max(n1);
            let sizes = if s0.len() <= 1 && s1.len() <= 1 {
                let v0 = s0.first().copied().unwrap_or(16.0);
                let v1 = s1.first().copied().unwrap_or(16.0);
                vec![lerp_pos_f64(v0, v1, unit_t, 0.0)]
            } else {
                lerp_vec_pos_f64_len(s0, s1, n, unit_t, 0.0)
            };
            SeriesSpec::Scatter3D {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                z: lerp_vec_f64_len(z0, z1, n, raw_t, eased),
                sizes,
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                c_values: match (cv0.as_deref(), cv1.as_deref()) {
                    (Some(a), Some(b)) => Some(lerp_vec_f64_len(a, b, n, raw_t, eased)),
                    _ => None,
                },
                colormap: if raw_t < 0.5 {
                    cm0.clone()
                } else {
                    cm1.clone()
                },
                vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
                vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
            }
        }),
        _ => None,
    }
}

pub(super) fn interpolate_line3d(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Line3D {
                x: x0,
                y: y0,
                z: z0,
                color: col0,
                linewidth: lw0,
                alpha: a0,
                label: lbl0,
                linestyle: ls0,
                dash_pattern: dp0,
                dash_offset: do0,
            },
            SeriesSpec::Line3D {
                x: x1,
                y: y1,
                z: z1,
                color: col1,
                linewidth: lw1,
                alpha: a1,
                label: lbl1,
                linestyle: ls1,
                dash_pattern: dp1,
                dash_offset: do1,
            },
        ) => Some({
            let n = x0
                .len()
                .min(y0.len())
                .min(z0.len())
                .max(x1.len().min(y1.len()).min(z1.len()));
            SeriesSpec::Line3D {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                z: lerp_vec_f64_len(z0, z1, n, raw_t, eased),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                linestyle: if raw_t < 0.5 { *ls0 } else { *ls1 },
                dash_pattern: if raw_t < 0.5 {
                    dp0.clone()
                } else {
                    dp1.clone()
                },
                dash_offset: if raw_t < 0.5 { *do0 } else { *do1 },
            }
        }),
        _ => None,
    }
}

pub(super) fn interpolate_surface3d(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Surface3D {
                x: x0,
                y: y0,
                z: z0,
                nrows: nr0,
                ncols: nc0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                wireframe: wf0,
                alpha: a0,
                label: lbl0,
                vertex_colors: vc0,
            },
            SeriesSpec::Surface3D {
                x: x1,
                y: y1,
                z: z1,
                nrows: nr1,
                ncols: nc1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                wireframe: wf1,
                alpha: a1,
                label: lbl1,
                vertex_colors: vc1,
            },
        ) if nr0 == nr1 && nc0 == nc1 => Some(SeriesSpec::Surface3D {
            x: lerp_vec_f64_len(x0, x1, x0.len(), raw_t, eased),
            y: lerp_vec_f64_len(y0, y1, y0.len(), raw_t, eased),
            z: lerp_vec_f64_len(z0, z1, z0.len(), raw_t, eased),
            nrows: *nr0,
            ncols: *nc0,
            colormap: if raw_t < 0.5 {
                cm0.clone()
            } else {
                cm1.clone()
            },
            vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
            vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
            wireframe: if raw_t < 0.5 { *wf0 } else { *wf1 },
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            vertex_colors: match (vc0, vc1) {
                (Some(a), Some(b)) if a.len() == b.len() => Some(
                    a.iter()
                        .zip(b.iter())
                        .map(|(&ca, &cb)| lerp_color_linear_rgb(ca, cb, unit_t))
                        .collect(),
                ),
                _ => {
                    if raw_t < 0.5 {
                        vc0.clone()
                    } else {
                        vc1.clone()
                    }
                }
            },
        }),
        _ => None,
    }
}

pub(super) fn interpolate_quiver(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Quiver {
                x: x0,
                y: y0,
                u: u0,
                v: v0,
                color: col0,
                scale: sc0,
                linewidth: lw0,
                head_length: hl0,
                head_width: hw0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::Quiver {
                x: x1,
                y: y1,
                u: u1,
                v: v1,
                color: col1,
                scale: sc1,
                linewidth: lw1,
                head_length: hl1,
                head_width: hw1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => Some({
            let n = x0
                .len()
                .min(y0.len())
                .min(u0.len())
                .min(v0.len())
                .max(x1.len().min(y1.len()).min(u1.len()).min(v1.len()));
            SeriesSpec::Quiver {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                u: lerp_vec_f64_len(u0, u1, n, raw_t, eased),
                v: lerp_vec_f64_len(v0, v1, n, raw_t, eased),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                scale: lerp_opt_pos_f64(*sc0, *sc1, unit_t, 1e-9),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                head_length: lerp_pos_f64(*hl0, *hl1, unit_t, 0.0),
                head_width: lerp_pos_f64(*hw0, *hw1, unit_t, 0.0),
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

pub(super) fn interpolate_image(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Image {
                data: d0,
                nrows: nr0,
                ncols: nc0,
                extent: ex0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                origin_lower: ol0,
                interpolation: int0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::Image {
                data: d1,
                nrows: nr1,
                ncols: nc1,
                extent: ex1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                origin_lower: ol1,
                interpolation: int1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) if nr0 == nr1 && nc0 == nc1 => Some(SeriesSpec::Image {
            data: lerp_vec_f64_len(d0, d1, d0.len(), raw_t, eased),
            nrows: *nr0,
            ncols: *nc0,
            extent: match (ex0, ex1) {
                (Some(a), Some(b)) => Some([
                    lerp_f64_preserve_nan(a[0], b[0], raw_t, eased),
                    lerp_f64_preserve_nan(a[1], b[1], raw_t, eased),
                    lerp_f64_preserve_nan(a[2], b[2], raw_t, eased),
                    lerp_f64_preserve_nan(a[3], b[3], raw_t, eased),
                ]),
                _ => {
                    if raw_t < 0.5 {
                        *ex0
                    } else {
                        *ex1
                    }
                }
            },
            colormap: if raw_t < 0.5 {
                cm0.clone()
            } else {
                cm1.clone()
            },
            vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
            vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
            origin_lower: if raw_t < 0.5 { *ol0 } else { *ol1 },
            interpolation: if raw_t < 0.5 { *int0 } else { *int1 },
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            zorder: if raw_t < 0.5 { *z0 } else { *z1 },
        }),
        _ => None,
    }
}

pub(super) fn interpolate_contour(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Contour {
                x: x0,
                y: y0,
                z: z0,
                nrows: nr0,
                ncols: nc0,
                levels: lv0,
                filled: fl0,
                extend: ex0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                linewidth: lw0,
                linewidths: lws0,
                linestyles: ls0,
                alpha: a0,
                label: lbl0,
                zorder: zo0,
            },
            SeriesSpec::Contour {
                x: x1,
                y: y1,
                z: z1,
                nrows: nr1,
                ncols: nc1,
                levels: lv1,
                filled: fl1,
                extend: ex1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                linewidth: lw1,
                linewidths: lws1,
                linestyles: ls1,
                alpha: a1,
                label: lbl1,
                zorder: zo1,
            },
        ) if nr0 == nr1 && nc0 == nc1 => Some(SeriesSpec::Contour {
            x: lerp_vec_f64_len(x0, x1, x0.len(), raw_t, eased),
            y: lerp_vec_f64_len(y0, y1, y0.len(), raw_t, eased),
            z: lerp_vec_f64_len(z0, z1, z0.len(), raw_t, eased),
            nrows: *nr0,
            ncols: *nc0,
            levels: if lv0.len() == lv1.len() {
                lerp_vec_f64(lv0, lv1, raw_t, eased)
            } else if raw_t < 0.5 {
                lv0.clone()
            } else {
                lv1.clone()
            },
            filled: if raw_t < 0.5 { *fl0 } else { *fl1 },
            extend: if raw_t < 0.5 { *ex0 } else { *ex1 },
            colormap: if raw_t < 0.5 {
                cm0.clone()
            } else {
                cm1.clone()
            },
            vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
            vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
            linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
            linewidths: if raw_t < 0.5 {
                lws0.clone()
            } else {
                lws1.clone()
            },
            linestyles: if raw_t < 0.5 {
                ls0.clone()
            } else {
                ls1.clone()
            },
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            zorder: if raw_t < 0.5 { *zo0 } else { *zo1 },
        }),
        _ => None,
    }
}

pub(super) fn interpolate_mesh3d(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<SeriesSpec> {
    match (from, to) {
        (
            SeriesSpec::Mesh3D {
                vertices: v0,
                indices: i0,
                vertex_colors: vc0,
                face_color: fc0,
                alpha: a0,
                label: lbl0,
            },
            SeriesSpec::Mesh3D {
                vertices: v1,
                indices: i1,
                vertex_colors: vc1,
                face_color: fc1,
                alpha: a1,
                label: lbl1,
            },
        ) if v0.len() == v1.len() && i0 == i1 => Some(SeriesSpec::Mesh3D {
            vertices: v0
                .iter()
                .zip(v1.iter())
                .map(|(a, b)| {
                    [
                        lerp_f64_preserve_nan(a[0], b[0], raw_t, eased),
                        lerp_f64_preserve_nan(a[1], b[1], raw_t, eased),
                        lerp_f64_preserve_nan(a[2], b[2], raw_t, eased),
                    ]
                })
                .collect(),
            indices: i0.clone(),
            vertex_colors: match (vc0, vc1) {
                (Some(a), Some(b)) if a.len() == b.len() => Some(
                    a.iter()
                        .zip(b.iter())
                        .map(|(&ca, &cb)| lerp_color_linear_rgb(ca, cb, unit_t))
                        .collect(),
                ),
                _ => {
                    if raw_t < 0.5 {
                        vc0.clone()
                    } else {
                        vc1.clone()
                    }
                }
            },
            face_color: lerp_color_linear_rgb(*fc0, *fc1, unit_t),
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
        }),
        _ => None,
    }
}
