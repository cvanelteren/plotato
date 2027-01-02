//! Shared painter's-sort 3D primitive lowering (for SVG and PDF) and orthographic globe 3D series lowering.

use crate::CoreError;
use crate::depth3d::{
    DEFAULT_TILE_SIZE, DepthTri3D, ScreenTiles, ScreenTri, SegmentSplitter,
    split_intersecting_triangles_3d,
};
use crate::norm::ColorNorm;
use crate::scene3d::Frame3D;
use crate::scene3d::clip::{
    clip_positions_to_unit_cube, clip_segment_to_unit_cube, is_in_unit_cube,
};
pub use crate::scene3d::painter_profile::{
    OrthoGlobe3dSink, Vector3dProfile, try_lower_ortho_globe_3d_series,
};
use crate::spec::{AxesSpec, FigureSpec, SeriesSpec};
use glam::{Mat4, Vec3};
use plotato_style::{Color, LineStyle, Theme};

/// Projected 2D primitive emitted by [`collect_sorted_3d_prims`].
#[derive(Debug, Clone)]
pub enum Prim3dKind {
    Quad {
        pts: [[f64; 2]; 4],
        fill: Color,
        stroke: Option<(Color, f64)>,
        alpha: f32,
    },
    Tri {
        pts: [[f64; 2]; 3],
        fill: Color,
        stroke: Option<(Color, f64)>,
        alpha: f32,
    },
    Line {
        p0: [f64; 2],
        p1: [f64; 2],
        color: Color,
        width: f64,
        alpha: f32,
        linestyle: LineStyle,
        dash_pattern: Option<Vec<f64>>,
        dash_offset: Option<f64>,
    },
    Point {
        p: [f64; 2],
        radius: f64,
        color: Color,
        stroke: Option<(Color, f64)>,
        alpha: f32,
    },
}

/// Depth-tagged projected 3D primitive.
#[derive(Debug, Clone)]
pub struct Prim3d {
    pub depth: f64,
    pub kind: Prim3dKind,
}

#[derive(Clone)]
struct SplitTriMeta {
    fill: Color,
    stroke: Option<(Color, f64)>,
    alpha: f32,
}

struct PainterCtx<'a> {
    spec: &'a FigureSpec,
    frame: &'a Frame3D,
    vp: Mat4,
    color_norm: &'a ColorNorm,
    theme: &'a Theme,
    profile: &'a Vector3dProfile,
    light_dir: Vec3,
}

enum ClippedSurfaceFace {
    Quad([Vec3; 4], Option<[[f64; 3]; 4]>),
    Tri([Vec3; 3]),
}

fn for_each_surface_face(
    ctx: &PainterCtx<'_>,
    series: &SeriesSpec,
    single_solid: bool,
    mut emit: impl FnMut(ClippedSurfaceFace, Color, Option<(Color, f64)>, f32),
) -> Result<(), CoreError> {
    let SeriesSpec::Surface3D {
        x,
        y,
        z,
        nrows,
        ncols,
        colormap,
        vmin,
        vmax,
        wireframe,
        alpha,
        vertex_colors,
        ..
    } = series
    else {
        return Ok(());
    };
    let (nrows, ncols, alpha, wireframe) = (*nrows, *ncols, *alpha, *wireframe);
    if nrows < 2 || ncols < 2 || z.len() != nrows * ncols {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let valid_vc = vertex_colors
        .as_deref()
        .filter(|vc| vc.len() == nrows * ncols);
    let cmap = if valid_vc.is_some() {
        None
    } else {
        Some(
            ctx.profile
                .resolve_cmap(ctx.spec, colormap, &ctx.theme.cmap_sequential)?,
        )
    };
    let (lo, hi) = ctx.profile.resolve_bounds(z, *vmin, *vmax);
    let a_mul = alpha.clamp(0.0, 1.0);

    // Precompute unit-cube coordinates (and projected screen coords in single-solid mode)
    // once per vertex instead of 4x per quad.
    let n_verts = nrows * ncols;
    let mut unit_grid: Vec<Option<Vec3>> = Vec::with_capacity(n_verts);
    let mut proj_grid: Vec<[f64; 3]> = if single_solid {
        Vec::with_capacity(n_verts)
    } else {
        Vec::new()
    };
    if is_1d {
        let nx_1d: Vec<Option<f32>> = x.iter().map(|&xv| ctx.frame.norm_x(xv)).collect();
        let ny_1d: Vec<Option<f32>> = y.iter().map(|&yv| ctx.frame.norm_y(yv)).collect();
        for (r, &yn) in ny_1d.iter().enumerate() {
            let row_off = r * ncols;
            for (c, &xn) in nx_1d.iter().enumerate() {
                let u = match (xn, yn, ctx.frame.norm_z(z[row_off + c])) {
                    (Some(ux), Some(uy), Some(uz)) => Some(Vec3::new(ux, uy, uz)),
                    _ => None,
                };
                unit_grid.push(u);
                if single_solid {
                    proj_grid.push(u.map_or([0.0; 3], |v| ctx.frame.project_pt_with_vp(ctx.vp, v)));
                }
            }
        }
    } else {
        for idx in 0..n_verts {
            let u = ctx.frame.to_unit([x[idx], y[idx], z[idx]]);
            unit_grid.push(u);
            if single_solid {
                proj_grid.push(u.map_or([0.0; 3], |v| ctx.frame.project_pt_with_vp(ctx.vp, v)));
            }
        }
    }

    for r in 0..(nrows - 1) {
        let row0 = r * ncols;
        let row1 = (r + 1) * ncols;
        for c in 0..(ncols - 1) {
            let i0 = row0 + c;
            let i1 = row0 + c + 1;
            let i2 = row1 + c + 1;
            let i3 = row1 + c;
            let (Some(n0), Some(n1), Some(n2), Some(n3)) =
                (unit_grid[i0], unit_grid[i1], unit_grid[i2], unit_grid[i3])
            else {
                continue;
            };
            let shaded = if let Some(vc) = valid_vc {
                let c0 = vc[i0];
                let c1 = vc[i1];
                let c2 = vc[i2];
                let c3 = vc[i3];
                let a_fac = if ctx.profile.bake_alpha_into_color {
                    a_mul
                } else {
                    1.0
                };
                Color::rgba(
                    0.25 * (c0.r + c1.r + c2.r + c3.r),
                    0.25 * (c0.g + c1.g + c2.g + c3.g),
                    0.25 * (c0.b + c1.b + c2.b + c3.b),
                    0.25 * (c0.a + c1.a + c2.a + c3.a) * a_fac,
                )
            } else {
                let mean_z = 0.25 * (z[i0] + z[i1] + z[i2] + z[i3]);
                let base_col = cmap
                    .as_ref()
                    .map(|cm| cm.sample(ctx.color_norm.normalize(mean_z, lo, hi)))
                    .unwrap_or(Color::TRANSPARENT);
                let normal = (n2 - n0).cross(n3 - n1);
                ctx.profile.shade(base_col, normal, ctx.light_dir, a_mul)
            };
            let stroke =
                ctx.profile
                    .surface_stroke(shaded, wireframe, alpha, single_solid, ctx.theme);
            if is_in_unit_cube(n0)
                && is_in_unit_cube(n1)
                && is_in_unit_cube(n2)
                && is_in_unit_cube(n3)
            {
                let pre_proj = single_solid
                    .then(|| [proj_grid[i0], proj_grid[i1], proj_grid[i2], proj_grid[i3]]);
                emit(
                    ClippedSurfaceFace::Quad([n0, n1, n2, n3], pre_proj),
                    shaded,
                    stroke,
                    alpha,
                );
            } else {
                let clipped = clip_positions_to_unit_cube(&[n0, n1, n2, n3]);
                if clipped.len() == 4 {
                    emit(
                        ClippedSurfaceFace::Quad(
                            [clipped[0], clipped[1], clipped[2], clipped[3]],
                            None,
                        ),
                        shaded,
                        stroke,
                        alpha,
                    );
                } else if clipped.len() >= 3 {
                    for k in 1..(clipped.len() - 1) {
                        emit(
                            ClippedSurfaceFace::Tri([clipped[0], clipped[k], clipped[k + 1]]),
                            shaded,
                            stroke,
                            alpha,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn for_each_mesh_tri(
    ctx: &PainterCtx<'_>,
    series: &SeriesSpec,
    single_solid: bool,
    mut emit: impl FnMut([Vec3; 3], Color, Option<(Color, f64)>, f32),
) {
    let SeriesSpec::Mesh3D {
        vertices,
        indices,
        vertex_colors,
        face_color,
        alpha,
        ..
    } = series
    else {
        return;
    };
    let a_mul = alpha.clamp(0.0, 1.0);
    for &[i0, i1, i2] in indices {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let (Some(n0), Some(n1), Some(n2)) = (
            ctx.frame.to_unit(v0),
            ctx.frame.to_unit(v1),
            ctx.frame.to_unit(v2),
        ) else {
            continue;
        };
        let base_col = if let Some(vc) = vertex_colors.as_deref()
            && let (Some(c0), Some(c1), Some(c2)) = (
                vc.get(i0 as usize),
                vc.get(i1 as usize),
                vc.get(i2 as usize),
            ) {
            Color::rgba(
                (c0.r + c1.r + c2.r) / 3.0,
                (c0.g + c1.g + c2.g) / 3.0,
                (c0.b + c1.b + c2.b) / 3.0,
                (c0.a + c1.a + c2.a) / 3.0,
            )
        } else {
            *face_color
        };
        let shaded = ctx
            .profile
            .shade(base_col, (n1 - n0).cross(n2 - n0), ctx.light_dir, a_mul);
        let stroke = ctx.profile.mesh_stroke(shaded, *alpha, single_solid);
        if is_in_unit_cube(n0) && is_in_unit_cube(n1) && is_in_unit_cube(n2) {
            emit([n0, n1, n2], shaded, stroke, *alpha);
        } else {
            let clipped = clip_positions_to_unit_cube(&[n0, n1, n2]);
            for k in 1..clipped.len().saturating_sub(1) {
                emit(
                    [clipped[0], clipped[k], clipped[k + 1]],
                    shaded,
                    stroke,
                    *alpha,
                );
            }
        }
    }
}

fn collect_scatter_prims(
    ctx: &PainterCtx<'_>,
    series: &SeriesSpec,
    prims: &mut Vec<Prim3d>,
    tiles: Option<&ScreenTiles>,
) -> Result<(), CoreError> {
    let SeriesSpec::Scatter3D {
        x,
        y,
        z,
        sizes,
        color,
        c_values,
        colormap,
        vmin,
        vmax,
        alpha,
        ..
    } = series
    else {
        return Ok(());
    };
    let n = x.len().min(y.len()).min(z.len());
    if n == 0 {
        return Ok(());
    }
    let cmap_ctx = if let Some(cv) = c_values.as_deref() {
        let name = colormap.as_deref().unwrap_or(&ctx.theme.cmap_sequential);
        let cmap = ctx
            .profile
            .resolve_cmap(ctx.spec, name, &ctx.theme.cmap_sequential)?;
        let (lo, hi) = ctx.profile.resolve_bounds(cv, *vmin, *vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };
    let default_area = ctx.theme.marker_size * ctx.theme.marker_size;
    let stroke = Some((
        ctx.theme
            .axes_edgecolor
            .with_alpha(ctx.profile.point_stroke_alpha_factor * *alpha),
        ctx.profile.point_stroke_width,
    ));
    for i in 0..n {
        let Some(np) = ctx.frame.to_unit([x[i], y[i], z[i]]) else {
            continue;
        };
        if !is_in_unit_cube(np) {
            continue;
        }
        let area = if sizes.is_empty() {
            default_area
        } else if sizes.len() == 1 {
            sizes[0]
        } else {
            sizes.get(i).copied().unwrap_or(default_area)
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let base_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(ctx.color_norm.normalize(v, lo, hi))
        } else {
            *color
        };
        let pt_col = if ctx.profile.bake_alpha_into_color {
            base_col.with_alpha(base_col.a * *alpha)
        } else {
            base_col
        };
        let p = ctx.frame.project_pt_with_vp(ctx.vp, np);
        let depth = tiles.map_or(p[2], |t| t.adjusted_point_depth(p[0], p[1], p[2]));
        prims.push(Prim3d {
            depth,
            kind: Prim3dKind::Point {
                p: [p[0], p[1]],
                radius: 0.5 * area.sqrt(),
                color: pt_col,
                stroke,
                alpha: *alpha,
            },
        });
    }
    Ok(())
}

fn segment_has_dash_ink(start_phase: f64, seg_len: f64, dashes: &[f64], cycle: f64) -> bool {
    if dashes.is_empty() || cycle <= 0.0 || seg_len <= 1e-6 {
        return seg_len > 1e-6;
    }
    if seg_len >= cycle {
        return true;
    }
    let mut rem = start_phase.rem_euclid(cycle);
    let mut idx = 0usize;
    let mut drawing = true;
    while rem >= dashes[idx] {
        rem -= dashes[idx];
        idx = (idx + 1) % dashes.len();
        drawing = !drawing;
    }
    let left_in_current = dashes[idx] - rem;
    // Either already in an "on" dash, or segment crosses past the current gap into an "on" dash.
    drawing || seg_len > left_in_current + 1e-5
}

fn collect_line_prims(
    ctx: &PainterCtx<'_>,
    series: &SeriesSpec,
    prims: &mut Vec<Prim3d>,
    splitter: Option<&SegmentSplitter>,
) {
    let SeriesSpec::Line3D {
        x,
        y,
        z,
        color,
        linewidth,
        alpha,
        linestyle,
        dash_pattern,
        dash_offset,
        ..
    } = series
    else {
        return;
    };
    let n = x.len().min(y.len()).min(z.len());
    if n < 2
        || (ctx.profile.strict_colormap && *linewidth <= 0.0)
        || (*linestyle == LineStyle::None && dash_pattern.is_none())
    {
        return;
    }
    let out_col = if ctx.profile.bake_alpha_into_color {
        color.with_alpha(color.a * *alpha)
    } else {
        *color
    };
    let (resolved_dashes, _) =
        crate::render_math::resolve_dashes_pt(*linestyle, *linewidth, dash_pattern.as_deref());
    let dash_cycle: f64 = resolved_dashes.iter().sum();
    let is_dashed = !resolved_dashes.is_empty() && dash_cycle > 0.0;
    let base_off = dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
    let mut cum_len = 0.0_f64;
    let mut prev: Option<Vec3> = None;
    let mut emit_seg = |sa: Vec3, sb: Vec3, cum: &mut f64| {
        let pa = ctx.frame.project_pt_with_vp(ctx.vp, sa);
        let pb = ctx.frame.project_pt_with_vp(ctx.vp, sb);
        let seg_len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
        if !is_dashed
            || segment_has_dash_ink(base_off + *cum, seg_len, &resolved_dashes, dash_cycle)
        {
            let seg_off = if is_dashed {
                Some((base_off + *cum).rem_euclid(dash_cycle))
            } else {
                *dash_offset
            };
            prims.push(Prim3d {
                depth: 0.5 * (pa[2] + pb[2]),
                kind: Prim3dKind::Line {
                    p0: [pa[0], pa[1]],
                    p1: [pb[0], pb[1]],
                    color: out_col,
                    width: *linewidth,
                    alpha: *alpha,
                    linestyle: *linestyle,
                    dash_pattern: dash_pattern.clone(),
                    dash_offset: seg_off,
                },
            });
        }
        if seg_len.is_finite() {
            *cum += seg_len;
        }
    };
    for i in 0..n {
        if let Some(cur) = ctx.frame.to_unit([x[i], y[i], z[i]]) {
            if let Some(p0) = prev
                && let Some((ca, cb)) = clip_segment_to_unit_cube(p0, cur)
            {
                if let Some(sp) = splitter {
                    for (sa, sb) in sp.split(ca, cb) {
                        emit_seg(sa, sb, &mut cum_len);
                    }
                } else {
                    emit_seg(ca, cb, &mut cum_len);
                }
            }
            prev = Some(cur);
        } else {
            prev = None;
            cum_len = 0.0;
        }
    }
}

/// Collect, depth-split (when >=2 solid series coexist), refine scatter occlusion,
/// and painter's-sort all 3D series primitives in `ax`.
pub fn collect_sorted_3d_prims(
    spec: &FigureSpec,
    ax: &AxesSpec,
    frame: &Frame3D,
    theme: &Theme,
    profile: &Vector3dProfile,
) -> Result<Vec<Prim3d>, CoreError> {
    let vp = frame.view_proj();
    let ctx = PainterCtx {
        spec,
        frame,
        vp,
        color_norm: &ax.config.color_norm,
        theme,
        profile,
        light_dir: Vec3::from_array(profile.light_dir).normalize(),
    };
    let est_prims: usize = ax
        .series
        .iter()
        .map(|s| match s {
            SeriesSpec::Surface3D { nrows, ncols, .. } => nrows
                .saturating_sub(1)
                .saturating_mul(ncols.saturating_sub(1)),
            SeriesSpec::Mesh3D { indices, .. } => indices.len(),
            SeriesSpec::Scatter3D { x, .. } | SeriesSpec::Line3D { x, .. } => x.len(),
            _ => 0,
        })
        .sum();
    let mut prims: Vec<Prim3d> = Vec::with_capacity(est_prims);
    let solid_series_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Surface3D { .. } | SeriesSpec::Mesh3D { .. }))
        .count();
    let has_scatter = ax
        .series
        .iter()
        .any(|s| matches!(s, SeriesSpec::Scatter3D { .. }));

    if solid_series_count >= 2 {
        let mut raw_tris: Vec<DepthTri3D<SplitTriMeta>> = Vec::with_capacity(est_prims * 2);
        for (series_id, series) in ax.series.iter().enumerate() {
            for_each_surface_face(&ctx, series, false, |face, fill, stroke, alpha| {
                let meta = SplitTriMeta {
                    fill,
                    stroke,
                    alpha,
                };
                match face {
                    ClippedSurfaceFace::Quad([n0, n1, n2, n3], _) => {
                        raw_tris.push(DepthTri3D {
                            verts: [n0, n1, n2],
                            series_id,
                            meta: meta.clone(),
                        });
                        raw_tris.push(DepthTri3D {
                            verts: [n0, n2, n3],
                            series_id,
                            meta,
                        });
                    }
                    ClippedSurfaceFace::Tri(verts) => {
                        raw_tris.push(DepthTri3D {
                            verts,
                            series_id,
                            meta,
                        });
                    }
                }
            })?;
            for_each_mesh_tri(&ctx, series, false, |verts, fill, stroke, alpha| {
                raw_tris.push(DepthTri3D {
                    verts,
                    series_id,
                    meta: SplitTriMeta {
                        fill,
                        stroke,
                        alpha,
                    },
                });
            });
        }
        let split_tris = split_intersecting_triangles_3d(raw_tris);
        let seg_splitter = SegmentSplitter::new(&split_tris);
        let mut screen_tris = Vec::with_capacity(split_tris.len());
        for tri in &split_tris {
            let p0 = frame.project_pt_with_vp(vp, tri.verts[0]);
            let p1 = frame.project_pt_with_vp(vp, tri.verts[1]);
            let p2 = frame.project_pt_with_vp(vp, tri.verts[2]);
            let depth = (p0[2] + p1[2] + p2[2]) / 3.0;
            screen_tris.push(ScreenTri {
                p0,
                p1,
                p2,
                sort_depth: depth,
            });
            prims.push(Prim3d {
                depth,
                kind: Prim3dKind::Tri {
                    pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                    fill: tri.meta.fill,
                    stroke: tri.meta.stroke,
                    alpha: tri.meta.alpha,
                },
            });
        }
        let tiles = ScreenTiles::build(screen_tris, DEFAULT_TILE_SIZE);
        for series in &ax.series {
            collect_scatter_prims(&ctx, series, &mut prims, Some(&tiles))?;
            collect_line_prims(&ctx, series, &mut prims, Some(&seg_splitter));
        }
    } else {
        let mut screen_tris: Vec<ScreenTri> = Vec::new();
        for series in &ax.series {
            for_each_surface_face(&ctx, series, true, |face, fill, stroke, alpha| match face {
                ClippedSurfaceFace::Quad([n0, n1, n2, n3], pre_proj) => {
                    let [p0, p1, p2, p3] = pre_proj.unwrap_or_else(|| {
                        [
                            frame.project_pt_with_vp(vp, n0),
                            frame.project_pt_with_vp(vp, n1),
                            frame.project_pt_with_vp(vp, n2),
                            frame.project_pt_with_vp(vp, n3),
                        ]
                    });
                    let depth = 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]);
                    if has_scatter {
                        screen_tris.push(ScreenTri {
                            p0,
                            p1,
                            p2,
                            sort_depth: depth,
                        });
                        screen_tris.push(ScreenTri {
                            p0,
                            p1: p2,
                            p2: p3,
                            sort_depth: depth,
                        });
                    }
                    prims.push(Prim3d {
                        depth,
                        kind: Prim3dKind::Quad {
                            pts: [
                                [p0[0], p0[1]],
                                [p1[0], p1[1]],
                                [p2[0], p2[1]],
                                [p3[0], p3[1]],
                            ],
                            fill,
                            stroke,
                            alpha,
                        },
                    });
                }
                ClippedSurfaceFace::Tri([n0, n1, n2]) => {
                    let p0 = frame.project_pt_with_vp(vp, n0);
                    let p1 = frame.project_pt_with_vp(vp, n1);
                    let p2 = frame.project_pt_with_vp(vp, n2);
                    let depth = (p0[2] + p1[2] + p2[2]) / 3.0;
                    if has_scatter {
                        screen_tris.push(ScreenTri {
                            p0,
                            p1,
                            p2,
                            sort_depth: depth,
                        });
                    }
                    prims.push(Prim3d {
                        depth,
                        kind: Prim3dKind::Tri {
                            pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                            fill,
                            stroke,
                            alpha,
                        },
                    });
                }
            })?;
            for_each_mesh_tri(&ctx, series, true, |[n0, n1, n2], fill, stroke, alpha| {
                let p0 = frame.project_pt_with_vp(vp, n0);
                let p1 = frame.project_pt_with_vp(vp, n1);
                let p2 = frame.project_pt_with_vp(vp, n2);
                let depth = (p0[2] + p1[2] + p2[2]) / 3.0;
                if has_scatter {
                    screen_tris.push(ScreenTri {
                        p0,
                        p1,
                        p2,
                        sort_depth: depth,
                    });
                }
                prims.push(Prim3d {
                    depth,
                    kind: Prim3dKind::Tri {
                        pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                        fill,
                        stroke,
                        alpha,
                    },
                });
            });
            collect_scatter_prims(&ctx, series, &mut prims, None)?;
            collect_line_prims(&ctx, series, &mut prims, None);
        }
        if !screen_tris.is_empty() {
            let tiles = ScreenTiles::build(screen_tris, DEFAULT_TILE_SIZE);
            for prim in &mut prims {
                if let Prim3dKind::Point { p, .. } = prim.kind {
                    prim.depth = tiles.adjusted_point_depth(p[0], p[1], prim.depth);
                }
            }
        }
    }

    prims.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    Ok(prims)
}
