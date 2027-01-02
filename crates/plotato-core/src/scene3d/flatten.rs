//! Flattening pipeline converting lowered [`SceneContent`] into a backend-agnostic 2D
//! [`DisplayList`] (vector depth-sorted polygons within budget, or a single native-DPI
//! straight-alpha RGBA8 [`PaintCmd::Raster`] inset).

use crate::CoreError;
use crate::depth3d::{
    DEFAULT_TILE_SIZE, DepthTri3D, ScreenTiles, ScreenTri, SegmentSplitter,
    split_intersecting_triangles_3d_with_limit,
};
use crate::display_list::{
    CoordSpace, DisplayList, DisplayRect, FillStyle, LineJoin, PaintCmd, StrokeStyle,
};
use crate::raster3d::rasterize_scene;
use crate::scene3d::content::{SceneContent, SceneLines, SceneMesh, ScenePoints};
use crate::scene3d::frame::Frame3D;
use crate::scene3d::lower::lower_layer;
use crate::scene3d::material::shade_studio;
use crate::spec::{
    AxesSpec, FigureSpec, Interpolation, RasterPolicy, Scene3DOptions, SeriesSpec, Shading,
};
use glam::Vec3;
use plotato_style::{Color, LineCap};
use std::f64::consts::TAU;

const DISC_SEGMENTS: usize = 16;

/// Compute the native raster inset pixel dimensions `ceil(plot_rect_pt * raster_dpi / 72)`
/// guaranteed to be at least `1x1`.
#[inline]
pub fn raster_inset_dimensions(frame: &Frame3D, raster_dpi: f64) -> (u32, u32) {
    let w = (frame.plot_rect_pt.width * raster_dpi / 72.0)
        .ceil()
        .max(1.0) as u32;
    let h = (frame.plot_rect_pt.height * raster_dpi / 72.0)
        .ceil()
        .max(1.0) as u32;
    (w, h)
}

/// Flatten lowered 3D [`SceneContent`] into a [`DisplayList`] in [`CoordSpace::AxesFraction`]
/// targeting `backend`.
///
/// - Volumes always rasterize; [`RasterPolicy::Never`] returns a typed error when volumes exist.
/// - Under [`RasterPolicy::Auto`], scenes within `vector_triangle_budget` emit depth-sorted
///   vector polygons, polylines, and discs; denser scenes emit one straight-alpha RGBA8
///   [`PaintCmd::Raster`] inset at `options.raster_dpi`.
/// - Under [`RasterPolicy::Always`], any non-empty scene emits one RGBA8 inset at `raster_dpi`.
pub fn flatten(
    content: &SceneContent,
    frame: &Frame3D,
    options: &Scene3DOptions,
    backend: &str,
) -> Result<DisplayList, CoreError> {
    options.validate()?;
    if content.is_empty() {
        return Ok(DisplayList::new());
    }
    if options.rasterize == RasterPolicy::Never && !content.volumes.is_empty() {
        return Err(CoreError::InvalidSpec(format!(
            "layer 'volume' cannot be flattened with RasterPolicy::Never on backend '{backend}'"
        )));
    }

    let total_points: usize = content.points.iter().map(|p| p.positions.len()).sum();
    let total_vector_items = content.total_triangles().saturating_add(total_points);
    let use_raster = !content.volumes.is_empty()
        || options.rasterize == RasterPolicy::Always
        || (options.rasterize == RasterPolicy::Auto
            && total_vector_items > options.vector_triangle_budget as usize);

    if use_raster {
        let (width, height) = raster_inset_dimensions(frame, options.raster_dpi);
        let raster = rasterize_scene(content, frame, width, height, &options.lighting)?;
        let mut dl = DisplayList::new();
        dl.commands.push(PaintCmd::Raster {
            rect: DisplayRect::unit(),
            width: raster.width,
            height: raster.height,
            rgba: raster.rgba,
            alpha: 1.0,
            interpolation: Interpolation::Nearest,
            rotation_deg: 0.0,
            space: CoordSpace::AxesFraction,
        });
        return Ok(dl);
    }

    Ok(flatten_vector(content, frame, options))
}

#[derive(Clone)]
struct VecTriMeta {
    fill: Color,
    stroke: Option<StrokeStyle>,
}

struct VectorPrim {
    depth: f64,
    order: usize,
    cmd: PaintCmd,
}

fn flatten_vector(
    content: &SceneContent,
    frame: &Frame3D,
    options: &Scene3DOptions,
) -> DisplayList {
    let eye_h = frame.eye_h();
    let lighting = &options.lighting;

    // 1. Collect triangles from all meshes with studio shading.
    let mut raw_tris: Vec<DepthTri3D<VecTriMeta>> = Vec::with_capacity(content.total_triangles());
    for (mesh_id, mesh) in content.meshes.iter().enumerate() {
        for &[ia, ib, ic] in &mesh.indices {
            let (i0, i1, i2) = (ia as usize, ib as usize, ic as usize);
            if i0 >= mesh.positions.len()
                || i1 >= mesh.positions.len()
                || i2 >= mesh.positions.len()
            {
                continue;
            }
            let p0 = Vec3::from_array(mesh.positions[i0]);
            let p1 = Vec3::from_array(mesh.positions[i1]);
            let p2 = Vec3::from_array(mesh.positions[i2]);
            let c0 = mesh.colors[i0];
            let c1 = mesh.colors[i1];
            let c2 = mesh.colors[i2];
            let a_avg = (f32::from(c0[3]) + f32::from(c1[3]) + f32::from(c2[3])) / (3.0 * 255.0);
            if a_avg <= 0.0 {
                continue;
            }
            let rgb_avg = Vec3::new(
                (f32::from(c0[0]) + f32::from(c1[0]) + f32::from(c2[0])) / (3.0 * 255.0),
                (f32::from(c0[1]) + f32::from(c1[1]) + f32::from(c2[1])) / (3.0 * 255.0),
                (f32::from(c0[2]) + f32::from(c1[2]) + f32::from(c2[2])) / (3.0 * 255.0),
            );
            let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
            let shaded = match mesh.shading {
                Shading::Unlit => rgb_avg.clamp(Vec3::ZERO, Vec3::ONE),
                Shading::Flat => {
                    let fnrm = (p1 - p0).cross(p2 - p0);
                    shade_studio(rgb_avg, fnrm, centroid, eye_h, lighting)
                }
                Shading::Smooth => {
                    let n_avg = Vec3::from_array(mesh.normals[i0])
                        + Vec3::from_array(mesh.normals[i1])
                        + Vec3::from_array(mesh.normals[i2]);
                    shade_studio(rgb_avg, n_avg, centroid, eye_h, lighting)
                }
            };
            let fill = Color::rgba(shaded.x, shaded.y, shaded.z, a_avg);
            let stroke = if a_avg >= 0.99 {
                Some(
                    StrokeStyle::solid(fill, 0.25)
                        .with_join(LineJoin::Round)
                        .with_cap(LineCap::Round),
                )
            } else {
                None
            };
            raw_tris.push(DepthTri3D {
                verts: [p0, p1, p2],
                series_id: mesh_id,
                meta: VecTriMeta { fill, stroke },
            });
        }
    }

    let split_limit = (options.vector_triangle_budget as usize)
        .max(48_000)
        .saturating_mul(2);
    let split_tris = split_intersecting_triangles_3d_with_limit(raw_tris, split_limit);

    let vp = frame.view_proj();
    let need_screen_tris = !content.points.is_empty();
    let mut prims: Vec<VectorPrim> = Vec::with_capacity(split_tris.len());
    let mut screen_tris: Vec<ScreenTri> = if need_screen_tris {
        Vec::with_capacity(split_tris.len())
    } else {
        Vec::new()
    };
    let mut order = 0usize;

    for tri in &split_tris {
        let f0 = frame.to_axes_fraction_with_vp(vp, tri.verts[0]);
        let f1 = frame.to_axes_fraction_with_vp(vp, tri.verts[1]);
        let f2 = frame.to_axes_fraction_with_vp(vp, tri.verts[2]);
        let depth = (f0[2] + f1[2] + f2[2]) / 3.0;
        if !depth.is_finite() {
            continue;
        }
        if need_screen_tris {
            let s0 = frame.project_pt_with_vp(vp, tri.verts[0]);
            let s1 = frame.project_pt_with_vp(vp, tri.verts[1]);
            let s2 = frame.project_pt_with_vp(vp, tri.verts[2]);
            screen_tris.push(ScreenTri {
                p0: s0,
                p1: s1,
                p2: s2,
                sort_depth: depth,
            });
        }
        prims.push(VectorPrim {
            depth,
            order,
            cmd: PaintCmd::Polygon {
                exterior: vec![[f0[0], f0[1]], [f1[0], f1[1]], [f2[0], f2[1]]],
                holes: Vec::new(),
                fill: Some(FillStyle::solid(tri.meta.fill)),
                stroke: tri.meta.stroke.clone(),
                space: CoordSpace::AxesFraction,
            },
        });
        order += 1;
    }

    // 2. Split every 3D line segment against triangles via BVH SegmentSplitter.
    let seg_splitter = if !content.lines.is_empty() && !split_tris.is_empty() {
        Some(SegmentSplitter::new(&split_tris))
    } else {
        None
    };

    for line_set in &content.lines {
        if line_set.color[3] == 0 || !line_set.width_pt.is_finite() || line_set.width_pt <= 0.0 {
            continue;
        }
        let col = Color::from_rgba8(
            line_set.color[0],
            line_set.color[1],
            line_set.color[2],
            line_set.color[3],
        );
        let stroke = StrokeStyle::solid(col, f64::from(line_set.width_pt))
            .with_cap(LineCap::Round)
            .with_join(LineJoin::Round);
        for &[a_arr, b_arr] in &line_set.segments {
            let p0 = Vec3::from_array(a_arr);
            let p1 = Vec3::from_array(b_arr);
            let pieces = if let Some(splitter) = &seg_splitter {
                splitter.split(p0, p1)
            } else {
                vec![(p0, p1)]
            };
            for (sa, sb) in pieces {
                let fa = frame.to_axes_fraction_with_vp(vp, sa);
                let fb = frame.to_axes_fraction_with_vp(vp, sb);
                let depth = 0.5 * (fa[2] + fb[2]);
                if !depth.is_finite() {
                    continue;
                }
                prims.push(VectorPrim {
                    depth,
                    order,
                    cmd: PaintCmd::Polyline {
                        points: vec![[fa[0], fa[1]], [fb[0], fb[1]]],
                        stroke: stroke.clone(),
                        closed: false,
                        space: CoordSpace::AxesFraction,
                    },
                });
                order += 1;
            }
        }
    }

    // 3. Adjust 3D point depths against covering triangles via ScreenTiles and emit true
    //    aspect-preserving circular polygons in AxesFraction coordinates.
    if !content.points.is_empty() {
        let tiles = ScreenTiles::build(screen_tris, DEFAULT_TILE_SIZE);
        let inv_w = 1.0 / frame.plot_rect_pt.width.max(1e-6);
        let inv_h = 1.0 / frame.plot_rect_pt.height.max(1e-6);

        for set in &content.points {
            for i in 0..set.positions.len() {
                let c = set.colors[i];
                if c[3] == 0 {
                    continue;
                }
                let pos = Vec3::from_array(set.positions[i]);
                let f = frame.to_axes_fraction_with_vp(vp, pos);
                let s = frame.project_pt_with_vp(vp, pos);
                if !f[0].is_finite() || !f[1].is_finite() || !f[2].is_finite() {
                    continue;
                }
                let depth = if tiles.is_empty() {
                    f[2]
                } else {
                    tiles.adjusted_point_depth(s[0], s[1], s[2])
                };
                let r_pt = f64::from(set.radii_pt[i].max(0.5));
                let rx = r_pt * inv_w;
                let ry = r_pt * inv_h;
                let mut ring = Vec::with_capacity(DISC_SEGMENTS);
                for k in 0..DISC_SEGMENTS {
                    let theta = TAU * (k as f64) / (DISC_SEGMENTS as f64);
                    ring.push([f[0] + rx * theta.cos(), f[1] + ry * theta.sin()]);
                }
                let fill_col = Color::from_rgba8(c[0], c[1], c[2], c[3]);
                prims.push(VectorPrim {
                    depth,
                    order,
                    cmd: PaintCmd::Polygon {
                        exterior: ring,
                        holes: Vec::new(),
                        fill: Some(FillStyle::solid(fill_col)),
                        stroke: None,
                        space: CoordSpace::AxesFraction,
                    },
                });
                order += 1;
            }
        }
    }

    // Painter's sort: farthest (largest ndc_z) first, closest last.
    prims.sort_by(|a, b| {
        b.depth
            .total_cmp(&a.depth)
            .then_with(|| a.order.cmp(&b.order))
    });

    let mut dl = DisplayList::new();
    dl.commands = prims.into_iter().map(|p| p.cmd).collect();
    dl
}

fn resolve_finite_minmax(vals: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    (
        vmin.filter(|v| v.is_finite()).unwrap_or(lo),
        vmax.filter(|v| v.is_finite()).unwrap_or(hi),
    )
}

fn compute_area_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for &[ia, ib, ic] in indices {
        let a = Vec3::from_array(positions[ia as usize]);
        let b = Vec3::from_array(positions[ib as usize]);
        let c = Vec3::from_array(positions[ic as usize]);
        let fnrm = (b - a).cross(c - a);
        if fnrm.is_finite() {
            acc[ia as usize] += fnrm;
            acc[ib as usize] += fnrm;
            acc[ic as usize] += fnrm;
        }
    }
    acc.into_iter()
        .map(|n| {
            let len = n.length();
            if len.is_finite() && len > 1e-12 {
                (n / len).to_array()
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

/// Lower every 3D series in `ax` (both [`SeriesSpec::Layer`] and any coexisting legacy 3D
/// series in a mixed axes) into one combined [`SceneContent`] so all depth-interacting
/// primitives composite in the same z-buffer or painter's pass.
pub fn lower_axes_3d_content(
    spec: &FigureSpec,
    ax: &AxesSpec,
    frame: &Frame3D,
    default_cmap: &str,
    default_marker_size_pt: f64,
    default_edge_color: Color,
) -> Result<SceneContent, CoreError> {
    let mut content = SceneContent::default();
    let default_area = default_marker_size_pt * default_marker_size_pt;

    for (idx, series) in ax.series.iter().enumerate() {
        match series {
            SeriesSpec::Layer(layer) => {
                content.extend(lower_layer(spec, layer, frame)?);
            }
            SeriesSpec::Surface3D {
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
            } => {
                if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                    continue;
                }
                let is_1d = x.len() == *ncols && y.len() == *nrows;
                let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
                if !is_1d && !is_2d {
                    continue;
                }
                let valid_vc = vertex_colors
                    .as_deref()
                    .filter(|vc| vc.len() == *nrows * *ncols);
                let cmap = if valid_vc.is_some() {
                    None
                } else {
                    Some(spec.resolve_colormap(colormap)?)
                };
                let (lo, hi) = resolve_finite_minmax(z, *vmin, *vmax);
                let n = *nrows * *ncols;
                let mut positions = Vec::with_capacity(n);
                let mut valid = Vec::with_capacity(n);
                let mut colors = Vec::with_capacity(n);
                let a_mul = alpha.clamp(0.0, 1.0);

                for r in 0..*nrows {
                    for c in 0..*ncols {
                        let k = r * *ncols + c;
                        let (xv, yv) = if is_1d { (x[c], y[r]) } else { (x[k], y[k]) };
                        let zv = z[k];
                        if let Some(u) = frame.to_unit([xv, yv, zv]) {
                            positions.push(u.to_array());
                            valid.push(true);
                            let col = if let Some(vc) = valid_vc {
                                vc[k]
                            } else if let Some(cm) = cmap.as_ref() {
                                cm.sample(ax.config.color_norm.normalize(zv, lo, hi))
                            } else {
                                Color::BLACK
                            };
                            colors.push(col.with_alpha((col.a * a_mul).clamp(0.0, 1.0)).to_rgba8());
                        } else {
                            positions.push([0.0; 3]);
                            valid.push(false);
                            colors.push([0; 4]);
                        }
                    }
                }
                let mut indices = Vec::with_capacity((*nrows - 1) * (*ncols - 1) * 2);
                let mut wire_segs = Vec::new();
                for r in 0..(*nrows - 1) {
                    for c in 0..(*ncols - 1) {
                        let i00 = r * *ncols + c;
                        let i01 = i00 + 1;
                        let i10 = (r + 1) * *ncols + c;
                        let i11 = i10 + 1;
                        if valid[i00] && valid[i01] && valid[i11] && valid[i10] {
                            indices.push([i00 as u32, i01 as u32, i11 as u32]);
                            indices.push([i00 as u32, i11 as u32, i10 as u32]);
                            if *wireframe {
                                wire_segs.push([positions[i00], positions[i01]]);
                                wire_segs.push([positions[i00], positions[i10]]);
                            }
                        }
                    }
                }
                let normals = compute_area_normals(&positions, &indices);
                let translucent = colors.iter().any(|c| c[3] < 255);
                content.meshes.push(SceneMesh {
                    positions,
                    normals,
                    colors,
                    indices,
                    shading: Shading::Smooth,
                    translucent,
                    content_key: idx as u64,
                });
                if !wire_segs.is_empty() {
                    content.lines.push(SceneLines {
                        segments: wire_segs,
                        color: default_edge_color
                            .with_alpha((0.45 * a_mul).clamp(0.0, 1.0))
                            .to_rgba8(),
                        width_pt: 0.45,
                        content_key: (idx as u64) ^ 0x5749_5245,
                    });
                }
            }
            SeriesSpec::Mesh3D {
                vertices,
                indices: src_idx,
                vertex_colors,
                face_color,
                alpha,
                ..
            } => {
                let n = vertices.len();
                let mut positions = Vec::with_capacity(n);
                let mut valid = Vec::with_capacity(n);
                let mut colors = Vec::with_capacity(n);
                let a_mul = alpha.clamp(0.0, 1.0);
                for (i, &[x, y, z]) in vertices.iter().enumerate() {
                    if let Some(u) = frame.to_unit([x, y, z]) {
                        positions.push(u.to_array());
                        valid.push(true);
                    } else {
                        positions.push([0.0; 3]);
                        valid.push(false);
                    }
                    let base = vertex_colors
                        .as_deref()
                        .and_then(|vc| vc.get(i).copied())
                        .unwrap_or(*face_color);
                    colors.push(base.with_alpha((base.a * a_mul).clamp(0.0, 1.0)).to_rgba8());
                }
                let mut indices = Vec::with_capacity(src_idx.len());
                for &[a, b, c] in src_idx {
                    if (a as usize) < n
                        && (b as usize) < n
                        && (c as usize) < n
                        && valid[a as usize]
                        && valid[b as usize]
                        && valid[c as usize]
                    {
                        indices.push([a, b, c]);
                    }
                }
                let normals = compute_area_normals(&positions, &indices);
                let translucent = colors.iter().any(|c| c[3] < 255);
                content.meshes.push(SceneMesh {
                    positions,
                    normals,
                    colors,
                    indices,
                    shading: Shading::Flat,
                    translucent,
                    content_key: idx as u64,
                });
            }
            SeriesSpec::Scatter3D {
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
            } => {
                let n = x.len().min(y.len()).min(z.len());
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let name = colormap.as_deref().unwrap_or(default_cmap);
                    let cm = spec.resolve_colormap(name)?;
                    let (lo, hi) = resolve_finite_minmax(cv, *vmin, *vmax);
                    Some((cv, cm, lo, hi))
                } else {
                    None
                };
                let mut positions = Vec::with_capacity(n);
                let mut colors = Vec::with_capacity(n);
                let mut radii_pt = Vec::with_capacity(n);
                let mut translucent = false;
                let a_mul = alpha.clamp(0.0, 1.0);
                for i in 0..n {
                    let Some(u) = frame.to_unit([x[i], y[i], z[i]]) else {
                        continue;
                    };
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
                    let col = if let Some((cv, ref cm, lo, hi)) = cmap_ctx {
                        let v = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !v.is_finite() {
                            continue;
                        }
                        cm.sample(ax.config.color_norm.normalize(v, lo, hi))
                    } else {
                        *color
                    };
                    let rgba = col.with_alpha((col.a * a_mul).clamp(0.0, 1.0)).to_rgba8();
                    if rgba[3] < 255 {
                        translucent = true;
                    }
                    positions.push(u.to_array());
                    colors.push(rgba);
                    radii_pt.push((0.5 * area.sqrt()) as f32);
                }
                content.points.push(ScenePoints {
                    positions,
                    colors,
                    radii_pt,
                    translucent,
                    content_key: idx as u64,
                });
            }
            SeriesSpec::Line3D {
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
            } => {
                let n = x.len().min(y.len()).min(z.len());
                if n < 2
                    || !linewidth.is_finite()
                    || *linewidth <= 0.0
                    || (*linestyle == plotato_style::LineStyle::None && dash_pattern.is_none())
                {
                    continue;
                }
                let mut segments = Vec::new();
                let mut run: Vec<Vec3> = Vec::with_capacity(n);
                let mut flush = |pts: &mut Vec<Vec3>| {
                    if pts.len() >= 2 {
                        for [p0, p1] in crate::scene3d::series_lower::dash_3d_polyline_projected(
                            pts,
                            frame,
                            *linestyle,
                            *linewidth,
                            dash_pattern.as_deref(),
                            *dash_offset,
                            0.5 * *linewidth,
                        ) {
                            segments.push([p0.to_array(), p1.to_array()]);
                        }
                    }
                    pts.clear();
                };
                for i in 0..n {
                    if let Some(u) = frame.to_unit([x[i], y[i], z[i]]) {
                        run.push(u);
                    } else {
                        flush(&mut run);
                    }
                }
                flush(&mut run);
                if !segments.is_empty() {
                    let a_mul = alpha.clamp(0.0, 1.0);
                    content.lines.push(SceneLines {
                        segments,
                        color: color
                            .with_alpha((color.a * a_mul).clamp(0.0, 1.0))
                            .to_rgba8(),
                        width_pt: *linewidth as f32,
                        content_key: idx as u64,
                    });
                }
            }
            _ => {}
        }
    }

    Ok(content)
}
