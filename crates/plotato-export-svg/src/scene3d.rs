use crate::SvgError;
use crate::util::{push_opacity_attr, push_text, resolve_vmin_vmax};
use glam::Vec3;
use plotato_core::depth3d::{
    DEFAULT_TILE_SIZE, DepthTri3D, ScreenTiles, ScreenTri, SegmentSplitter,
    split_intersecting_triangles_3d,
};
use plotato_core::{
    AxesSpec, Camera3D, ColorNorm, FigureSpec, ScaleKind, SeriesSpec, scale_normalize,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight, TextAlign, Theme};
use std::fmt::Write as _;

struct Mapper3D<'a> {
    cam: &'a Camera3D,
    pb_x: f64,
    pb_y: f64,
    pb_w: f64,
    pb_h: f64,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    z_bounds: (f64, f64),
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    zscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
    color_norm: &'a ColorNorm,
}

impl<'a> Mapper3D<'a> {
    fn to_norm(&self, x: f64, y: f64, z: f64) -> Option<Vec3> {
        let mut nx = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        let mut ny = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        let nz = scale_normalize(z, self.z_bounds.0, self.z_bounds.1, self.zscale);
        if !nx.is_finite() || !ny.is_finite() || !nz.is_finite() {
            return None;
        }
        if self.invert_x {
            nx = 1.0 - nx;
        }
        if self.invert_y {
            ny = 1.0 - ny;
        }
        Some(Vec3::new(
            (nx - 0.5) as f32,
            (ny - 0.5) as f32,
            (nz - 0.5) as f32,
        ))
    }

    #[inline]
    fn project_norm(&self, p: Vec3) -> [f64; 3] {
        self.cam
            .project_normalized(p, self.pb_x, self.pb_y, self.pb_w, self.pb_h)
    }

    #[inline]
    fn norm_x(&self, x: f64) -> Option<f32> {
        let mut nx = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if !nx.is_finite() {
            return None;
        }
        if self.invert_x {
            nx = 1.0 - nx;
        }
        Some((nx - 0.5) as f32)
    }

    #[inline]
    fn norm_y(&self, y: f64) -> Option<f32> {
        let mut ny = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if !ny.is_finite() {
            return None;
        }
        if self.invert_y {
            ny = 1.0 - ny;
        }
        Some((ny - 0.5) as f32)
    }

    #[inline]
    fn norm_z(&self, z: f64) -> Option<f32> {
        let nz = scale_normalize(z, self.z_bounds.0, self.z_bounds.1, self.zscale);
        if !nz.is_finite() {
            return None;
        }
        Some((nz - 0.5) as f32)
    }
}

enum PrimKind {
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
    },
    Point {
        p: [f64; 2],
        radius: f64,
        color: Color,
        alpha: f32,
    },
}

struct Prim3D {
    depth: f64,
    kind: PrimKind,
}

pub fn render_axes_3d(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    clip_id: &str,
) -> Result<(), SvgError> {
    let pb = al.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let _ = write!(
        out,
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"",
        pb.x,
        pb.y,
        pb.width,
        pb.height,
        bg.to_svg_rgb()
    );
    push_opacity_attr(out, "fill-opacity", bg.a);
    out.push_str("/>\n");

    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let mapper = Mapper3D {
        cam,
        pb_x: pb.x,
        pb_y: pb.y,
        pb_w: pb.width,
        pb_h: pb.height,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        z_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        zscale: &ax.config.zscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
        color_norm: &ax.config.color_norm,
    };

    let eye = cam.eye_position();
    let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
    let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
    let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
    let fx: f32 = -bx;
    let fy: f32 = -by;
    let fz: f32 = -bz;

    // 1. Back grid planes + faint grid lines
    let pane_fill = bg.lerp(theme.axes_edgecolor, 0.035);
    let back_faces = [
        // XY plane at z = bz
        [
            Vec3::new(bx, by, bz),
            Vec3::new(fx, by, bz),
            Vec3::new(fx, fy, bz),
            Vec3::new(bx, fy, bz),
        ],
        // XZ plane at y = by
        [
            Vec3::new(bx, by, bz),
            Vec3::new(fx, by, bz),
            Vec3::new(fx, by, fz),
            Vec3::new(bx, by, fz),
        ],
        // YZ plane at x = bx
        [
            Vec3::new(bx, by, bz),
            Vec3::new(bx, fy, bz),
            Vec3::new(bx, fy, fz),
            Vec3::new(bx, by, fz),
        ],
    ];
    for face in &back_faces {
        let pts: Vec<[f64; 3]> = face.iter().map(|&p| mapper.project_norm(p)).collect();
        let _ = write!(
            out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
            pts[0][0],
            pts[0][1],
            pts[1][0],
            pts[1][1],
            pts[2][0],
            pts[2][1],
            pts[3][0],
            pts[3][1],
            pane_fill.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", pane_fill.a);
        out.push_str("/>\n");
    }

    let grid_alpha = theme.grid_alpha.max(0.08);
    let grid_lw = (theme.grid_linewidth * 0.85).max(0.45);
    let grid_col = theme.grid_color;

    // X grid lines across XY(bz) and XZ(by)
    for t in &al.x_ticks.major {
        if let Some(nx) = mapper.norm_x(t.value)
            && (-0.501..=0.501).contains(&nx)
        {
            push_3d_line(
                out,
                &mapper,
                Vec3::new(nx, by, bz),
                Vec3::new(nx, fy, bz),
                grid_col,
                grid_lw,
                grid_alpha,
            );
            push_3d_line(
                out,
                &mapper,
                Vec3::new(nx, by, bz),
                Vec3::new(nx, by, fz),
                grid_col,
                grid_lw,
                grid_alpha,
            );
        }
    }
    // Y grid lines across XY(bz) and YZ(bx)
    for t in &al.y_ticks.major {
        if let Some(ny) = mapper.norm_y(t.value)
            && (-0.501..=0.501).contains(&ny)
        {
            push_3d_line(
                out,
                &mapper,
                Vec3::new(bx, ny, bz),
                Vec3::new(fx, ny, bz),
                grid_col,
                grid_lw,
                grid_alpha,
            );
            push_3d_line(
                out,
                &mapper,
                Vec3::new(bx, ny, bz),
                Vec3::new(bx, ny, fz),
                grid_col,
                grid_lw,
                grid_alpha,
            );
        }
    }
    // Z grid lines across XZ(by) and YZ(bx)
    if let Some(zt) = &al.z_ticks {
        for t in &zt.major {
            if let Some(nz) = mapper.norm_z(t.value)
                && (-0.501..=0.501).contains(&nz)
            {
                push_3d_line(
                    out,
                    &mapper,
                    Vec3::new(bx, by, nz),
                    Vec3::new(fx, by, nz),
                    grid_col,
                    grid_lw,
                    grid_alpha,
                );
                push_3d_line(
                    out,
                    &mapper,
                    Vec3::new(bx, by, nz),
                    Vec3::new(bx, fy, nz),
                    grid_col,
                    grid_lw,
                    grid_alpha,
                );
            }
        }
    }

    // 2. Wireframe bounding cube (9 back edges full + 3 front edges subtle)
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;
    let back_edges = [
        (Vec3::new(bx, by, bz), Vec3::new(fx, by, bz)),
        (Vec3::new(bx, by, bz), Vec3::new(bx, fy, bz)),
        (Vec3::new(bx, by, bz), Vec3::new(bx, by, fz)),
        (Vec3::new(fx, by, bz), Vec3::new(fx, fy, bz)),
        (Vec3::new(fx, by, bz), Vec3::new(fx, by, fz)),
        (Vec3::new(bx, fy, bz), Vec3::new(fx, fy, bz)),
        (Vec3::new(bx, fy, bz), Vec3::new(bx, fy, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(fx, by, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(bx, fy, fz)),
    ];
    for (a, b) in back_edges {
        push_3d_line(out, &mapper, a, b, edge_col, edge_lw, edge_col.a);
    }

    // 3. Collect and depth-sort all 3D series primitives.
    if crate::scene3d_layers::has_layer_series(ax) {
        crate::scene3d_layers::render_axes_3d_layers(out, spec, ax, al, cam, theme, clip_id)?;
    } else {
        // When multiple solid surfaces/meshes or lines+solids coexist, split intersecting 3D
        // triangles along their exact 3D intersection lines and split piercing 3D line segments
        // so vector SVG renders accurate occlusion seams with zero popping or z-fighting.
        let mut prims: Vec<Prim3D> = Vec::new();
        let light_dir = Vec3::new(0.38, -0.52, 0.76).normalize();

        let solid_series_count = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Surface3D { .. } | SeriesSpec::Mesh3D { .. }))
            .count();
        let has_scatter_or_line = ax
            .series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Scatter3D { .. } | SeriesSpec::Line3D { .. }));
        let use_depth_splitting = solid_series_count >= 2;

        if use_depth_splitting {
            #[derive(Clone)]
            struct TriMeta {
                fill: Color,
                stroke: Option<(Color, f64)>,
                alpha: f32,
            }
            let mut raw_tris: Vec<DepthTri3D<TriMeta>> = Vec::new();
            for (series_id, series) in ax.series.iter().enumerate() {
                match series {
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
                        collect_surface_3d_tris(
                            &mut raw_tris,
                            series_id,
                            &mapper,
                            spec,
                            x,
                            y,
                            z,
                            *nrows,
                            *ncols,
                            colormap,
                            *vmin,
                            *vmax,
                            *wireframe,
                            *alpha,
                            vertex_colors.as_deref(),
                            light_dir,
                            |fill, stroke, alpha| TriMeta {
                                fill,
                                stroke,
                                alpha,
                            },
                        )?;
                    }
                    SeriesSpec::Mesh3D {
                        vertices,
                        indices,
                        vertex_colors,
                        face_color,
                        alpha,
                        ..
                    } => {
                        collect_mesh_3d_tris(
                            &mut raw_tris,
                            series_id,
                            &mapper,
                            vertices,
                            indices,
                            vertex_colors.as_deref(),
                            *face_color,
                            *alpha,
                            light_dir,
                            |fill, stroke, alpha| TriMeta {
                                fill,
                                stroke,
                                alpha,
                            },
                        );
                    }
                    _ => {}
                }
            }
            let split_tris = split_intersecting_triangles_3d(raw_tris);
            let mut proj_tris: Vec<([f64; 3], [f64; 3], [f64; 3], f64, bool)> =
                Vec::with_capacity(split_tris.len());
            for tri in &split_tris {
                let p0 = mapper.project_norm(tri.verts[0]);
                let p1 = mapper.project_norm(tri.verts[1]);
                let p2 = mapper.project_norm(tri.verts[2]);
                let depth = (p0[2] + p1[2] + p2[2]) / 3.0;
                let opaque = tri.meta.fill.a * tri.meta.alpha >= 0.99;
                proj_tris.push((p0, p1, p2, depth, opaque));
                prims.push(Prim3D {
                    depth,
                    kind: PrimKind::Tri {
                        pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                        fill: tri.meta.fill,
                        stroke: tri.meta.stroke,
                        alpha: tri.meta.alpha,
                    },
                });
            }
            for series in &ax.series {
                match series {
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
                        let start = prims.len();
                        collect_scatter_3d(
                            &mut prims,
                            &mapper,
                            spec,
                            x,
                            y,
                            z,
                            sizes,
                            *color,
                            c_values.as_deref(),
                            colormap.as_deref(),
                            *vmin,
                            *vmax,
                            *alpha,
                            theme,
                        )?;
                        adjust_scatter_depths_against_tris(&mut prims[start..], &proj_tris);
                    }
                    SeriesSpec::Line3D {
                        x,
                        y,
                        z,
                        color,
                        linewidth,
                        alpha,
                        ..
                    } => {
                        collect_line_3d_split(
                            &mut prims,
                            &mapper,
                            x,
                            y,
                            z,
                            *color,
                            *linewidth,
                            *alpha,
                            &split_tris,
                        );
                    }
                    _ => {}
                }
            }
        } else {
            for series in &ax.series {
                match series {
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
                        collect_surface_3d(
                            &mut prims,
                            &mapper,
                            spec,
                            x,
                            y,
                            z,
                            *nrows,
                            *ncols,
                            colormap,
                            *vmin,
                            *vmax,
                            *wireframe,
                            *alpha,
                            vertex_colors.as_deref(),
                            light_dir,
                        )?;
                    }
                    SeriesSpec::Mesh3D {
                        vertices,
                        indices,
                        vertex_colors,
                        face_color,
                        alpha,
                        ..
                    } => {
                        collect_mesh_3d(
                            &mut prims,
                            &mapper,
                            vertices,
                            indices,
                            vertex_colors.as_deref(),
                            *face_color,
                            *alpha,
                            light_dir,
                        );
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
                        collect_scatter_3d(
                            &mut prims,
                            &mapper,
                            spec,
                            x,
                            y,
                            z,
                            sizes,
                            *color,
                            c_values.as_deref(),
                            colormap.as_deref(),
                            *vmin,
                            *vmax,
                            *alpha,
                            theme,
                        )?;
                    }
                    SeriesSpec::Line3D {
                        x,
                        y,
                        z,
                        color,
                        linewidth,
                        alpha,
                        ..
                    } => {
                        collect_line_3d(&mut prims, &mapper, x, y, z, *color, *linewidth, *alpha);
                    }
                    _ => {}
                }
            }
            // When a single solid surface/mesh coexists with Scatter3D, refine scatter depth
            // against the exact barycentric depth of any covering surface quad/triangle.
            if solid_series_count == 1 && has_scatter_or_line {
                let mut proj_tris: Vec<([f64; 3], [f64; 3], [f64; 3], f64, bool)> = Vec::new();
                for series in &ax.series {
                    if let SeriesSpec::Surface3D {
                        x,
                        y,
                        z,
                        nrows,
                        ncols,
                        alpha,
                        ..
                    } = series
                    {
                        collect_surface_proj_tris(
                            &mut proj_tris,
                            &mapper,
                            x,
                            y,
                            z,
                            *nrows,
                            *ncols,
                            *alpha >= 0.99,
                        );
                    } else if let SeriesSpec::Mesh3D {
                        vertices,
                        indices,
                        face_color,
                        alpha,
                        ..
                    } = series
                    {
                        let opaque = face_color.a * *alpha >= 0.99;
                        for &[i0, i1, i2] in indices {
                            if let (Some(&v0), Some(&v1), Some(&v2)) = (
                                vertices.get(i0 as usize),
                                vertices.get(i1 as usize),
                                vertices.get(i2 as usize),
                            ) && let (Some(n0), Some(n1), Some(n2)) = (
                                mapper.to_norm(v0[0], v0[1], v0[2]),
                                mapper.to_norm(v1[0], v1[1], v1[2]),
                                mapper.to_norm(v2[0], v2[1], v2[2]),
                            ) {
                                let p0 = mapper.project_norm(n0);
                                let p1 = mapper.project_norm(n1);
                                let p2 = mapper.project_norm(n2);
                                let d = (p0[2] + p1[2] + p2[2]) / 3.0;
                                proj_tris.push((p0, p1, p2, d, opaque));
                            }
                        }
                    }
                }
                if !proj_tris.is_empty() {
                    adjust_scatter_depths_against_tris(&mut prims, &proj_tris);
                }
            }
        }

        // Painter's sort: farthest depth (largest ndc_z) first, closest last.
        prims.sort_by(|a, b| b.depth.total_cmp(&a.depth));

        let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        for prim in &prims {
            match &prim.kind {
                PrimKind::Quad {
                    pts,
                    fill,
                    stroke,
                    alpha,
                } => {
                    let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
                        pts[0][0],
                        pts[0][1],
                        pts[1][0],
                        pts[1][1],
                        pts[2][0],
                        pts[2][1],
                        pts[3][0],
                        pts[3][1],
                        fill.to_svg_rgb()
                    );
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    if let Some((sc, sw)) = stroke {
                        let sa = (sc.a * alpha).clamp(0.0, 1.0);
                        let _ = write!(
                            out,
                            " stroke=\"{}\" stroke-width=\"{sw:.2}\" stroke-linejoin=\"round\"",
                            sc.to_svg_rgb()
                        );
                        push_opacity_attr(out, "stroke-opacity", sa);
                    } else {
                        out.push_str(" stroke=\"none\"");
                    }
                    out.push_str("/>\n");
                }
                PrimKind::Tri {
                    pts,
                    fill,
                    stroke,
                    alpha,
                } => {
                    let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{}\"",
                        pts[0][0],
                        pts[0][1],
                        pts[1][0],
                        pts[1][1],
                        pts[2][0],
                        pts[2][1],
                        fill.to_svg_rgb()
                    );
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    if let Some((sc, sw)) = stroke {
                        let sa = (sc.a * alpha).clamp(0.0, 1.0);
                        let _ = write!(
                            out,
                            " stroke=\"{}\" stroke-width=\"{sw:.2}\" stroke-linejoin=\"round\"",
                            sc.to_svg_rgb()
                        );
                        push_opacity_attr(out, "stroke-opacity", sa);
                    } else {
                        out.push_str(" stroke=\"none\"");
                    }
                    out.push_str("/>\n");
                }
                PrimKind::Line {
                    p0,
                    p1,
                    color,
                    width,
                    alpha,
                } => {
                    let sa = (color.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"",
                        p0[0],
                        p0[1],
                        p1[0],
                        p1[1],
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                    out.push_str("/>\n");
                }
                PrimKind::Point {
                    p,
                    radius,
                    color,
                    alpha,
                } => {
                    let fa = (color.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"{radius:.2}\" fill=\"{}\"",
                        p[0],
                        p[1],
                        color.to_svg_rgb()
                    );
                    push_opacity_attr(out, "fill-opacity", fa);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"0.35\"",
                        theme.axes_edgecolor.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", (0.45 * alpha).clamp(0.0, 1.0));
                    out.push_str("/>\n");
                }
            }
        }
        out.push_str("</g>\n");
    }

    // 4. Subtle front wireframe edges so bounding volume reads cleanly
    let front_edges = [
        (Vec3::new(fx, fy, fz), Vec3::new(bx, fy, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, by, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, fy, bz)),
    ];
    for (a, b) in front_edges {
        push_3d_line(out, &mapper, a, b, edge_col, edge_lw * 0.7, 0.35);
    }

    // 5. Tick marks & tick labels along front bottom X/Y edges and side Z edge
    let tick_len = theme.tick_major_size;
    let tick_lw = theme.tick_major_width;
    let tick_col = theme.tick_color;

    if al.show_x_ticklabels {
        let p_in = mapper.project_norm(Vec3::new(0.0, by, bz));
        let p_out = mapper.project_norm(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.x_ticks.major {
            if let Some(nx) = mapper.norm_x(t.value)
                && (-0.501..=0.501).contains(&nx)
            {
                let p = mapper.project_norm(Vec3::new(nx, fy, bz));
                let _ = writeln!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{tick_lw:.2}\"/>",
                    p[0],
                    p[1],
                    p[0] + ox * tick_len,
                    p[1] + oy * tick_len,
                    tick_col.to_svg_rgb()
                );
                let dist = tick_len + theme.tick_major_pad + 3.0;
                let align = align_from_dir(ox);
                push_text(
                    out,
                    &t.label,
                    p[0] + ox * dist,
                    p[1] + oy * dist,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    tick_col,
                    align,
                    0.0,
                );
            }
        }
    }

    if al.show_y_ticklabels {
        let p_in = mapper.project_norm(Vec3::new(bx, 0.0, bz));
        let p_out = mapper.project_norm(Vec3::new(fx, 0.0, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.y_ticks.major {
            if let Some(ny) = mapper.norm_y(t.value)
                && (-0.501..=0.501).contains(&ny)
            {
                let p = mapper.project_norm(Vec3::new(fx, ny, bz));
                let _ = writeln!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{tick_lw:.2}\"/>",
                    p[0],
                    p[1],
                    p[0] + ox * tick_len,
                    p[1] + oy * tick_len,
                    tick_col.to_svg_rgb()
                );
                let dist = tick_len + theme.tick_major_pad + 3.0;
                let align = align_from_dir(ox);
                push_text(
                    out,
                    &t.label,
                    p[0] + ox * dist,
                    p[1] + oy * dist,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    tick_col,
                    align,
                    0.0,
                );
            }
        }
    }

    if let Some(zt) = &al.z_ticks {
        let cand_a = mapper.project_norm(Vec3::new(fx, by, 0.0));
        let cand_b = mapper.project_norm(Vec3::new(bx, fy, 0.0));
        let center = mapper.project_norm(Vec3::ZERO);
        let (zx, zy) = if (cand_a[0] - center[0]).abs() >= (cand_b[0] - center[0]).abs() {
            (fx, by)
        } else {
            (bx, fy)
        };
        let edge_pt = mapper.project_norm(Vec3::new(zx, zy, 0.0));
        let ox = if edge_pt[0] >= center[0] { 1.0 } else { -1.0 };
        let align = if ox > 0.0 {
            TextAlign::Left
        } else {
            TextAlign::Right
        };
        for t in &zt.major {
            if let Some(nz) = mapper.norm_z(t.value)
                && (-0.501..=0.501).contains(&nz)
            {
                let p = mapper.project_norm(Vec3::new(zx, zy, nz));
                let _ = writeln!(
                    out,
                    "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{tick_lw:.2}\"/>",
                    p[0],
                    p[1],
                    p[0] + ox * tick_len,
                    p[1],
                    tick_col.to_svg_rgb()
                );
                let dist = tick_len + theme.tick_major_pad + 1.0;
                push_text(
                    out,
                    &t.label,
                    p[0] + ox * dist,
                    p[1],
                    theme.tick_label_size,
                    FontWeight::Normal,
                    tick_col,
                    align,
                    0.0,
                );
            }
        }
        if let Some(zlabel) = ax
            .config
            .zlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let p_mid = mapper.project_norm(Vec3::new(zx, zy, 0.0));
            let label_offset = tick_len + theme.tick_major_pad + 26.0;
            push_text(
                out,
                zlabel,
                p_mid[0] + ox * label_offset,
                p_mid[1],
                theme.label_size,
                FontWeight::Normal,
                theme.label_color,
                TextAlign::Center,
                -90.0,
            );
        }
    }

    Ok(())
}

fn push_3d_line(
    out: &mut String,
    mapper: &Mapper3D<'_>,
    a: Vec3,
    b: Vec3,
    color: Color,
    width: f64,
    alpha: f32,
) {
    let pa = mapper.project_norm(a);
    let pb = mapper.project_norm(b);
    let _ = write!(
        out,
        "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"",
        pa[0],
        pa[1],
        pb[0],
        pb[1],
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", alpha);
    out.push_str("/>\n");
}

fn unit_dir_2d(from: [f64; 3], to: [f64; 3]) -> (f64, f64) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let len = dx.hypot(dy);
    if len < 1e-6 {
        (0.0, 1.0)
    } else {
        (dx / len, dy / len)
    }
}

fn align_from_dir(ox: f64) -> TextAlign {
    if ox > 0.25 {
        TextAlign::Left
    } else if ox < -0.25 {
        TextAlign::Right
    } else {
        TextAlign::Center
    }
}

fn shade_lambert(color: Color, n: Vec3, light_dir: Vec3) -> Color {
    let len_sq = n.length_squared();
    if len_sq <= 1e-12 || !len_sq.is_finite() {
        return color;
    }
    let ndotl = n.normalize().dot(light_dir).abs();
    let factor = 0.58 + 0.42 * ndotl;
    Color::rgba(
        (color.r * factor).clamp(0.0, 1.0),
        (color.g * factor).clamp(0.0, 1.0),
        (color.b * factor).clamp(0.0, 1.0),
        color.a,
    )
}

#[allow(clippy::too_many_arguments)]
fn collect_surface_3d(
    prims: &mut Vec<Prim3D>,
    mapper: &Mapper3D<'_>,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    wireframe: bool,
    alpha: f32,
    vertex_colors: Option<&[Color]>,
    light_dir: Vec3,
) -> Result<(), SvgError> {
    if nrows < 2 || ncols < 2 || z.len() != nrows * ncols {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let valid_vc = vertex_colors.filter(|vc| vc.len() == nrows * ncols);
    let cmap = if valid_vc.is_some() {
        None
    } else {
        Some(spec.resolve_colormap(colormap)?)
    };
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    let get_xyz = |r: usize, c: usize| -> (f64, f64, f64) {
        let idx = r * ncols + c;
        if is_1d {
            (x[c], y[r], z[idx])
        } else {
            (x[idx], y[idx], z[idx])
        }
    };

    for r in 0..(nrows - 1) {
        for c in 0..(ncols - 1) {
            let (x0, y0, z0) = get_xyz(r, c);
            let (x1, y1, z1) = get_xyz(r, c + 1);
            let (x2, y2, z2) = get_xyz(r + 1, c + 1);
            let (x3, y3, z3) = get_xyz(r + 1, c);

            let (Some(n0), Some(n1), Some(n2), Some(n3)) = (
                mapper.to_norm(x0, y0, z0),
                mapper.to_norm(x1, y1, z1),
                mapper.to_norm(x2, y2, z2),
                mapper.to_norm(x3, y3, z3),
            ) else {
                continue;
            };

            let p0 = mapper.project_norm(n0);
            let p1 = mapper.project_norm(n1);
            let p2 = mapper.project_norm(n2);
            let p3 = mapper.project_norm(n3);
            let depth = 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]);

            let shaded = if let Some(vc) = valid_vc {
                let c0 = vc[r * ncols + c];
                let c1 = vc[r * ncols + (c + 1)];
                let c2 = vc[(r + 1) * ncols + (c + 1)];
                let c3 = vc[(r + 1) * ncols + c];
                Color::rgba(
                    0.25 * (c0.r + c1.r + c2.r + c3.r),
                    0.25 * (c0.g + c1.g + c2.g + c3.g),
                    0.25 * (c0.b + c1.b + c2.b + c3.b),
                    0.25 * (c0.a + c1.a + c2.a + c3.a),
                )
            } else {
                let mean_z = 0.25 * (z0 + z1 + z2 + z3);
                let base_col = cmap
                    .as_ref()
                    .unwrap()
                    .sample(mapper.color_norm.normalize(mean_z, lo, hi));
                let normal = (n2 - n0).cross(n3 - n1);
                shade_lambert(base_col, normal, light_dir)
            };

            let stroke = if wireframe {
                Some((Color::from_rgba8(30, 34, 42, 165), 0.45))
            } else if alpha >= 0.99 {
                Some((shaded, 0.25))
            } else {
                None
            };

            prims.push(Prim3D {
                depth,
                kind: PrimKind::Quad {
                    pts: [
                        [p0[0], p0[1]],
                        [p1[0], p1[1]],
                        [p2[0], p2[1]],
                        [p3[0], p3[1]],
                    ],
                    fill: shaded,
                    stroke,
                    alpha,
                },
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_mesh_3d(
    prims: &mut Vec<Prim3D>,
    mapper: &Mapper3D<'_>,
    vertices: &[[f64; 3]],
    indices: &[[u32; 3]],
    vertex_colors: Option<&[Color]>,
    face_color: Color,
    alpha: f32,
    light_dir: Vec3,
) {
    for &[i0, i1, i2] in indices {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let (Some(n0), Some(n1), Some(n2)) = (
            mapper.to_norm(v0[0], v0[1], v0[2]),
            mapper.to_norm(v1[0], v1[1], v1[2]),
            mapper.to_norm(v2[0], v2[1], v2[2]),
        ) else {
            continue;
        };
        let p0 = mapper.project_norm(n0);
        let p1 = mapper.project_norm(n1);
        let p2 = mapper.project_norm(n2);
        let depth = (p0[2] + p1[2] + p2[2]) / 3.0;

        let base_col = if let Some(vc) = vertex_colors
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
            face_color
        };

        let normal = (n1 - n0).cross(n2 - n0);
        let shaded = shade_lambert(base_col, normal, light_dir);
        let stroke = if alpha >= 0.99 {
            Some((shaded, 0.25))
        } else {
            None
        };

        prims.push(Prim3D {
            depth,
            kind: PrimKind::Tri {
                pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                fill: shaded,
                stroke,
                alpha,
            },
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_scatter_3d(
    prims: &mut Vec<Prim3D>,
    mapper: &Mapper3D<'_>,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    theme: &Theme,
) -> Result<(), SvgError> {
    let n = x.len().min(y.len()).min(z.len());
    if n == 0 {
        return Ok(());
    }
    let cmap_ctx = if let Some(cv) = c_values {
        let cmap = spec.resolve_colormap(colormap.unwrap_or(&theme.cmap_sequential))?;
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let default_area = theme.marker_size * theme.marker_size;
    for i in 0..n {
        let Some(np) = mapper.to_norm(x[i], y[i], z[i]) else {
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
        let radius = 0.5 * area.sqrt();
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(mapper.color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        let p = mapper.project_norm(np);
        prims.push(Prim3D {
            depth: p[2],
            kind: PrimKind::Point {
                p: [p[0], p[1]],
                radius,
                color: pt_col,
                alpha,
            },
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_line_3d(
    prims: &mut Vec<Prim3D>,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    color: Color,
    linewidth: f64,
    alpha: f32,
) {
    let n = x.len().min(y.len()).min(z.len());
    if n < 2 || linewidth <= 0.0 {
        return;
    }
    let mut prev: Option<[f64; 3]> = None;
    for i in 0..n {
        if let Some(np) = mapper.to_norm(x[i], y[i], z[i]) {
            let cur = mapper.project_norm(np);
            if let Some(p0) = prev {
                prims.push(Prim3D {
                    depth: 0.5 * (p0[2] + cur[2]),
                    kind: PrimKind::Line {
                        p0: [p0[0], p0[1]],
                        p1: [cur[0], cur[1]],
                        color,
                        width: linewidth,
                        alpha,
                    },
                });
            }
            prev = Some(cur);
        } else {
            prev = None;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_surface_3d_tris<M: Clone, F: Fn(Color, Option<(Color, f64)>, f32) -> M>(
    out: &mut Vec<DepthTri3D<M>>,
    series_id: usize,
    mapper: &Mapper3D<'_>,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    wireframe: bool,
    alpha: f32,
    vertex_colors: Option<&[Color]>,
    light_dir: Vec3,
    make_meta: F,
) -> Result<(), SvgError> {
    if nrows < 2 || ncols < 2 || z.len() != nrows * ncols {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
    if !is_1d && !is_2d {
        return Ok(());
    }
    let valid_vc = vertex_colors.filter(|vc| vc.len() == nrows * ncols);
    let cmap = if valid_vc.is_some() {
        None
    } else {
        Some(spec.resolve_colormap(colormap)?)
    };
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let get_xyz = |r: usize, c: usize| -> (f64, f64, f64) {
        let idx = r * ncols + c;
        if is_1d {
            (x[c], y[r], z[idx])
        } else {
            (x[idx], y[idx], z[idx])
        }
    };
    for r in 0..(nrows - 1) {
        for c in 0..(ncols - 1) {
            let (x0, y0, z0) = get_xyz(r, c);
            let (x1, y1, z1) = get_xyz(r, c + 1);
            let (x2, y2, z2) = get_xyz(r + 1, c + 1);
            let (x3, y3, z3) = get_xyz(r + 1, c);
            let (Some(n0), Some(n1), Some(n2), Some(n3)) = (
                mapper.to_norm(x0, y0, z0),
                mapper.to_norm(x1, y1, z1),
                mapper.to_norm(x2, y2, z2),
                mapper.to_norm(x3, y3, z3),
            ) else {
                continue;
            };
            let shaded = if let Some(vc) = valid_vc {
                let c0 = vc[r * ncols + c];
                let c1 = vc[r * ncols + (c + 1)];
                let c2 = vc[(r + 1) * ncols + (c + 1)];
                let c3 = vc[(r + 1) * ncols + c];
                Color::rgba(
                    0.25 * (c0.r + c1.r + c2.r + c3.r),
                    0.25 * (c0.g + c1.g + c2.g + c3.g),
                    0.25 * (c0.b + c1.b + c2.b + c3.b),
                    0.25 * (c0.a + c1.a + c2.a + c3.a),
                )
            } else {
                let mean_z = 0.25 * (z0 + z1 + z2 + z3);
                let base_col = cmap
                    .as_ref()
                    .unwrap()
                    .sample(mapper.color_norm.normalize(mean_z, lo, hi));
                let normal = (n2 - n0).cross(n3 - n1);
                shade_lambert(base_col, normal, light_dir)
            };
            let stroke = if wireframe {
                Some((Color::from_rgba8(30, 34, 42, 165), 0.45))
            } else if alpha >= 0.99 {
                Some((shaded, 0.25))
            } else {
                None
            };
            let meta = make_meta(shaded, stroke, alpha);
            out.push(DepthTri3D {
                verts: [n0, n1, n2],
                series_id,
                meta: meta.clone(),
            });
            out.push(DepthTri3D {
                verts: [n0, n2, n3],
                series_id,
                meta,
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_mesh_3d_tris<M: Clone, F: Fn(Color, Option<(Color, f64)>, f32) -> M>(
    out: &mut Vec<DepthTri3D<M>>,
    series_id: usize,
    mapper: &Mapper3D<'_>,
    vertices: &[[f64; 3]],
    indices: &[[u32; 3]],
    vertex_colors: Option<&[Color]>,
    face_color: Color,
    alpha: f32,
    light_dir: Vec3,
    make_meta: F,
) {
    for &[i0, i1, i2] in indices {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let (Some(n0), Some(n1), Some(n2)) = (
            mapper.to_norm(v0[0], v0[1], v0[2]),
            mapper.to_norm(v1[0], v1[1], v1[2]),
            mapper.to_norm(v2[0], v2[1], v2[2]),
        ) else {
            continue;
        };
        let base_col = if let Some(vc) = vertex_colors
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
            face_color
        };
        let normal = (n1 - n0).cross(n2 - n0);
        let shaded = shade_lambert(base_col, normal, light_dir);
        let stroke = if alpha >= 0.99 {
            Some((shaded, 0.25))
        } else {
            None
        };
        out.push(DepthTri3D {
            verts: [n0, n1, n2],
            series_id,
            meta: make_meta(shaded, stroke, alpha),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_surface_proj_tris(
    out: &mut Vec<([f64; 3], [f64; 3], [f64; 3], f64, bool)>,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    opaque: bool,
) {
    if nrows < 2 || ncols < 2 || z.len() != nrows * ncols {
        return;
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
    if !is_1d && !is_2d {
        return;
    }
    let get_xyz = |r: usize, c: usize| -> (f64, f64, f64) {
        let idx = r * ncols + c;
        if is_1d {
            (x[c], y[r], z[idx])
        } else {
            (x[idx], y[idx], z[idx])
        }
    };
    for r in 0..(nrows - 1) {
        for c in 0..(ncols - 1) {
            let (x0, y0, z0) = get_xyz(r, c);
            let (x1, y1, z1) = get_xyz(r, c + 1);
            let (x2, y2, z2) = get_xyz(r + 1, c + 1);
            let (x3, y3, z3) = get_xyz(r + 1, c);
            let (Some(n0), Some(n1), Some(n2), Some(n3)) = (
                mapper.to_norm(x0, y0, z0),
                mapper.to_norm(x1, y1, z1),
                mapper.to_norm(x2, y2, z2),
                mapper.to_norm(x3, y3, z3),
            ) else {
                continue;
            };
            let p0 = mapper.project_norm(n0);
            let p1 = mapper.project_norm(n1);
            let p2 = mapper.project_norm(n2);
            let p3 = mapper.project_norm(n3);
            let quad_depth = 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]);
            out.push((p0, p1, p2, quad_depth, opaque));
            out.push((p0, p2, p3, quad_depth, opaque));
        }
    }
}

fn adjust_scatter_depths_against_tris(
    prims: &mut [Prim3D],
    proj_tris: &[([f64; 3], [f64; 3], [f64; 3], f64, bool)],
) {
    let screen_tris: Vec<ScreenTri> = proj_tris
        .iter()
        .map(|&(p0, p1, p2, sort_depth, _)| ScreenTri {
            p0,
            p1,
            p2,
            sort_depth,
        })
        .collect();
    let tiles = ScreenTiles::build(screen_tris, DEFAULT_TILE_SIZE);
    for prim in prims.iter_mut() {
        let PrimKind::Point { p, .. } = prim.kind else {
            continue;
        };
        prim.depth = tiles.adjusted_point_depth(p[0], p[1], prim.depth);
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_line_3d_split<M>(
    prims: &mut Vec<Prim3D>,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    color: Color,
    linewidth: f64,
    alpha: f32,
    tris: &[DepthTri3D<M>],
) {
    let n = x.len().min(y.len()).min(z.len());
    if n < 2 || linewidth <= 0.0 {
        return;
    }
    let splitter = SegmentSplitter::new(tris);
    let mut prev: Option<Vec3> = None;
    for i in 0..n {
        if let Some(cur) = mapper.to_norm(x[i], y[i], z[i]) {
            if let Some(p0) = prev {
                for (sa, sb) in splitter.split(p0, cur) {
                    let pa = mapper.project_norm(sa);
                    let pb = mapper.project_norm(sb);
                    prims.push(Prim3D {
                        depth: 0.5 * (pa[2] + pb[2]),
                        kind: PrimKind::Line {
                            p0: [pa[0], pa[1]],
                            p1: [pb[0], pb[1]],
                            color,
                            width: linewidth,
                            alpha,
                        },
                    });
                }
            }
            prev = Some(cur);
        } else {
            prev = None;
        }
    }
}
