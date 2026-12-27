//! Globe3D orthographic sphere rendering and 3D axes rendering.

use super::axes_2d::*;
use super::geo::*;
use super::geo_series::*;
use super::prelude::*;
use super::primitives::*;
use plotato_core::depth3d::{
    DEFAULT_TILE_SIZE, DepthTri3D, ScreenTiles, ScreenTri, SegmentSplitter,
    split_intersecting_triangles_3d,
};

// ---------------------------------------------------------------------------
// Globe3D Rendering (Crisp Vector Orthographic Projection)
// ---------------------------------------------------------------------------

pub(super) fn globe_disc_rect(plot_box: Rect) -> Rect {
    let size = plot_box.width.min(plot_box.height).max(0.0);
    let radius_pt = 0.44 * size; // ~88% diameter inside square plot_box
    let cx = plot_box.center_x();
    let cy = plot_box.center_y();
    Rect::new(
        cx - radius_pt,
        cy - radius_pt,
        2.0 * radius_pt,
        2.0 * radius_pt,
    )
}

pub(super) fn map_globe_3d_unit(x: f64, y: f64, z: f64) -> Option<[f64; 3]> {
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    let norm = (x * x + y * y + z * z).sqrt();
    if norm <= 1.5 {
        if norm < 1e-12 {
            None
        } else {
            Some([x / norm, y / norm, z / norm])
        }
    } else {
        Some(lonlat_to_sphere3d(x, y, 1.0))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_globe3d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Color,
    land_color: Color,
    show_borders: bool,
    show_rivers: bool,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    plotato_core::scene3d::ensure_no_unimplemented_layers(&ax.series, "pdf")
        .map_err(|e| PdfError::Generation(e.to_string()))?;
    let pb = ax_layout.plot_box;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    fill_rect(surface, pb, bg);

    let disc_box = globe_disc_rect(pb);
    let radius_pt = 0.5 * disc_box.width;
    if !radius_pt.is_finite() || radius_pt <= 0.0 {
        draw_axes_texts(surface, ax_layout, fonts);
        return Ok(());
    }
    let cx = disc_box.center_x();
    let cy = disc_box.center_y();
    let circle_path = build_circle_path(cx, cy, radius_pt);

    let projection = GeoProjection::Orthographic {
        center_lon: cam.azim_deg,
        center_lat: cam.elev_deg,
    };
    let mapper = DataMapper2D {
        plot_box: disc_box,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };

    // 1. Clean circular ocean disc
    if ocean_color.a > 0.0
        && let Some(ref cp) = circle_path
    {
        surface.set_fill(Some(make_fill(ocean_color)));
        surface.set_stroke(None);
        surface.draw_path(cp);
    }

    // 2. Clipped globe interior: graticules, land polygons, coastlines, borders, rivers, data overlays
    with_path_clip(surface, circle_path.as_ref(), |surface| {
        if show_graticules {
            let grat_col = theme.grid_color.with_alpha(0.22);
            for line in graticule_lines(projection, 20.0, 20.0) {
                let mapped: Vec<[f64; 2]> = line
                    .iter()
                    .filter_map(|p| mapper.map_point(p[0], p[1]))
                    .collect();
                stroke_polyline(surface, &mapped, grat_col, 0.45, &[], false);
            }
        }

        if show_coastlines {
            let coast_col = Color::from_rgba8(0x4A, 0x55, 0x68, 255);
            for poly in world_coastlines() {
                let clipped = orthographic_clip_polygon(poly, cam.azim_deg, cam.elev_deg);
                if land_color.a > 0.0 {
                    for ring in &clipped.fills {
                        let mapped: Vec<[f64; 2]> = ring
                            .iter()
                            .filter_map(|p| mapper.map_point(p[0], p[1]))
                            .collect();
                        fill_stroke_polygon(surface, &mapped, Some(land_color), None);
                    }
                }
                for seg in &clipped.arcs {
                    let mapped: Vec<[f64; 2]> = seg
                        .iter()
                        .filter_map(|p| mapper.map_point(p[0], p[1]))
                        .collect();
                    stroke_polyline(surface, &mapped, coast_col, 0.55, &[], false);
                }
            }
        }

        if show_borders {
            let border_col = Color::from_rgba8(0x64, 0x74, 0x8B, 255);
            render_geo_polylines(
                surface,
                world_borders(),
                projection,
                0.0,
                &mapper,
                border_col,
                0.45,
            );
        }

        if show_rivers {
            let river_col = Color::from_rgba8(0x4A, 0x90, 0xD9, 255);
            render_geo_polylines(
                surface,
                world_rivers(),
                projection,
                0.0,
                &mapper,
                river_col,
                0.5,
            );
        }

        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        let basis = OrthoBasis::new(cam.azim_deg, cam.elev_deg);

        for idx in order {
            match &ax.series[idx] {
                SeriesSpec::Line3D {
                    x,
                    y,
                    z,
                    color,
                    linewidth,
                    alpha,
                    ..
                } => {
                    if let Some(ref b) = basis {
                        let n = x.len().min(y.len()).min(z.len());
                        let c = color.with_alpha(color.a * *alpha);
                        let mut seg: Vec<[f64; 2]> = Vec::new();
                        for i in 0..n {
                            if let Some(u) = map_globe_3d_unit(x[i], y[i], z[i])
                                && OrthoBasis::dot3(u, b.view_dir) >= 0.0
                            {
                                let p = b.project(u);
                                if let Some(mp) = mapper.map_point(p[0], p[1]) {
                                    seg.push(mp);
                                    continue;
                                }
                            }
                            if seg.len() >= 2 {
                                stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                            }
                            seg.clear();
                        }
                        if seg.len() >= 2 {
                            stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                        }
                    }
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
                    if let Some(ref b) = basis {
                        let n = x.len().min(y.len()).min(z.len());
                        let cmap = c_values.as_ref().map(|_| {
                            let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                            resolve_colormap(spec, name, &theme.cmap_sequential)
                        });
                        let (cmin, cmax) = if let Some(cv) = c_values {
                            let (dmin, dmax) = finite_minmax(cv);
                            (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
                        } else {
                            (0.0, 1.0)
                        };
                        let default_area = theme.marker_size * theme.marker_size;
                        for i in 0..n {
                            let Some(u) = map_globe_3d_unit(x[i], y[i], z[i]) else {
                                continue;
                            };
                            if OrthoBasis::dot3(u, b.view_dir) < 0.0 {
                                continue;
                            }
                            let p = b.project(u);
                            let Some([sx, sy]) = mapper.map_point(p[0], p[1]) else {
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
                            let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                                let val = cv.get(i).copied().unwrap_or(f64::NAN);
                                if !val.is_finite() {
                                    continue;
                                }
                                let base =
                                    cm.sample(ax.config.color_norm.normalize(val, cmin, cmax));
                                base.with_alpha(base.a * *alpha)
                            } else {
                                color.with_alpha(color.a * *alpha)
                            };
                            draw_marker(
                                surface,
                                sx,
                                sy,
                                0.5 * area.sqrt(),
                                MarkerShape::Circle,
                                fill,
                                Some((theme.axes_edgecolor.with_alpha(0.3 * *alpha), 0.3)),
                            );
                        }
                    }
                }
                series => {
                    render_geo_series(
                        surface,
                        spec,
                        series,
                        projection,
                        0.0,
                        None,
                        None,
                        None,
                        &mapper,
                        &ax.config.color_norm,
                        ax.config.hatch,
                        theme,
                        fonts,
                    )?;
                }
            }
        }

        for ann in &ax.annotations {
            let pos = if ann.in_axes_fraction {
                Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
            } else {
                project_lonlat(ann.x, ann.y, projection).and_then(|p| mapper.map_point(p[0], p[1]))
            };
            if let Some([ax_x, ax_y]) = pos {
                draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
            }
        }

        for patch in &ax.patches {
            render_geo_patch(surface, patch, projection, 0.0, &mapper, theme, fonts);
        }

        Ok(())
    })?;

    // 3. Sharp outer circular horizon border
    let globe_border_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(Color::from_rgba8(0x22, 0x25, 0x2A, 255));
    if let Some(ref cp) = circle_path
        && let Some(stroke) =
            make_stroke(globe_border_col, 0.85, &[], LineCap::Round, LineJoin::Round)
    {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(cp);
    }

    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

// ---------------------------------------------------------------------------
// 3D Axes Rendering (Camera3D + Wireframe Box + Painter's Sort)
// ---------------------------------------------------------------------------

pub(super) enum Primitive3D {
    Quad {
        pts: [[f64; 2]; 4],
        fill: Color,
        stroke: Option<(Color, f64)>,
        depth: f64,
    },
    Tri {
        pts: [[f64; 2]; 3],
        fill: Color,
        stroke: Option<(Color, f64)>,
        depth: f64,
    },
    Segment {
        a: [f64; 2],
        b: [f64; 2],
        color: Color,
        width: f64,
        depth: f64,
    },
    Circle {
        c: [f64; 2],
        r: f64,
        fill: Color,
        stroke: Option<(Color, f64)>,
        depth: f64,
    },
}

impl Primitive3D {
    fn depth(&self) -> f64 {
        match self {
            Self::Quad { depth, .. }
            | Self::Tri { depth, .. }
            | Self::Segment { depth, .. }
            | Self::Circle { depth, .. } => *depth,
        }
    }
}

pub(super) fn render_axes_3d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let z_bounds = ax_layout.z_bounds.unwrap_or((-1.0, 1.0));

    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    fill_rect(surface, pb, bg);

    let proj = |nx: f32, ny: f32, nz: f32| -> [f64; 3] {
        cam.project_normalized(Vec3::new(nx, ny, nz), pb.x, pb.y, pb.width, pb.height)
    };
    let map_norm = |x: f64, y: f64, z: f64| -> Option<Vec3> {
        let tx = scale_normalize(
            x,
            ax_layout.x_bounds.0,
            ax_layout.x_bounds.1,
            &ax.config.xscale,
        );
        let ty = scale_normalize(
            y,
            ax_layout.y_bounds.0,
            ax_layout.y_bounds.1,
            &ax.config.yscale,
        );
        let tz = scale_normalize(z, z_bounds.0, z_bounds.1, &ax.config.zscale);
        if !tx.is_finite() || !ty.is_finite() || !tz.is_finite() {
            return None;
        }
        let nx = if ax.config.invert_x { 1.0 - tx } else { tx } - 0.5;
        let ny = if ax.config.invert_y { 1.0 - ty } else { ty } - 0.5;
        let nz = tz - 0.5;
        Some(Vec3::new(nx as f32, ny as f32, nz as f32))
    };

    // 1. Back panes and grid on the 3 cube faces facing away from the camera
    let eye = cam.eye_position();
    let faces: [([f32; 3], Vec3, [[f32; 3]; 4]); 6] = [
        (
            [-0.5, 0.0, 0.0],
            Vec3::NEG_X,
            [
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.5, 0.0, 0.0],
            Vec3::X,
            [
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
                [0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.0, -0.5, 0.0],
            Vec3::NEG_Y,
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.5, 0.0],
            Vec3::Y,
            [
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -0.5],
            Vec3::NEG_Z,
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 0.0, 0.5],
            Vec3::Z,
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
    ];

    let pane_fill = Color::rgba(0.0, 0.0, 0.0, 0.03);
    let grid_col = theme.grid_color.with_alpha(0.10);

    let mut is_back = [false; 6];
    for (fi, (center, normal, corners)) in faces.iter().enumerate() {
        let to_eye = eye - Vec3::from_array(*center);
        if normal.dot(to_eye) < 0.0 {
            is_back[fi] = true;
            let pts: [[f64; 2]; 4] = [
                {
                    let p = proj(corners[0][0], corners[0][1], corners[0][2]);
                    [p[0], p[1]]
                },
                {
                    let p = proj(corners[1][0], corners[1][1], corners[1][2]);
                    [p[0], p[1]]
                },
                {
                    let p = proj(corners[2][0], corners[2][1], corners[2][2]);
                    [p[0], p[1]]
                },
                {
                    let p = proj(corners[3][0], corners[3][1], corners[3][2]);
                    [p[0], p[1]]
                },
            ];
            fill_stroke_polygon(surface, &pts, Some(pane_fill), None);
        }
    }

    if is_back[4] || is_back[5] {
        let z_plane = if is_back[4] { -0.5 } else { 0.5 };
        for t in &ax_layout.x_ticks.major {
            if let Some(n) = map_norm(t.value, ax_layout.y_bounds.0, z_bounds.0) {
                let a = proj(n.x, -0.5, z_plane);
                let b = proj(n.x, 0.5, z_plane);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
        for t in &ax_layout.y_ticks.major {
            if let Some(n) = map_norm(ax_layout.x_bounds.0, t.value, z_bounds.0) {
                let a = proj(-0.5, n.y, z_plane);
                let b = proj(0.5, n.y, z_plane);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
    }
    if is_back[0] || is_back[1] {
        let x_plane = if is_back[0] { -0.5 } else { 0.5 };
        for t in &ax_layout.y_ticks.major {
            if let Some(n) = map_norm(ax_layout.x_bounds.0, t.value, z_bounds.0) {
                let a = proj(x_plane, n.y, -0.5);
                let b = proj(x_plane, n.y, 0.5);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
        if let Some(ref zt) = ax_layout.z_ticks {
            for t in &zt.major {
                if let Some(n) = map_norm(ax_layout.x_bounds.0, ax_layout.y_bounds.0, t.value) {
                    let a = proj(x_plane, -0.5, n.z);
                    let b = proj(x_plane, 0.5, n.z);
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        grid_col,
                        0.5,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }
    if is_back[2] || is_back[3] {
        let y_plane = if is_back[2] { -0.5 } else { 0.5 };
        for t in &ax_layout.x_ticks.major {
            if let Some(n) = map_norm(t.value, ax_layout.y_bounds.0, z_bounds.0) {
                let a = proj(n.x, y_plane, -0.5);
                let b = proj(n.x, y_plane, 0.5);
                stroke_line(
                    surface,
                    a[0],
                    a[1],
                    b[0],
                    b[1],
                    grid_col,
                    0.5,
                    &[],
                    LineCap::Butt,
                );
            }
        }
        if let Some(ref zt) = ax_layout.z_ticks {
            for t in &zt.major {
                if let Some(n) = map_norm(ax_layout.x_bounds.0, ax_layout.y_bounds.0, t.value) {
                    let a = proj(-0.5, y_plane, n.z);
                    let b = proj(0.5, y_plane, n.z);
                    stroke_line(
                        surface,
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                        grid_col,
                        0.5,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }

    // 2. Wireframe bounding cube edges
    let cube_verts = [
        [-0.5_f32, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let proj_verts: Vec<[f64; 3]> = cube_verts.iter().map(|v| proj(v[0], v[1], v[2])).collect();
    let cube_edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (i, j) in cube_edges {
        stroke_line(
            surface,
            proj_verts[i][0],
            proj_verts[i][1],
            proj_verts[j][0],
            proj_verts[j][1],
            theme.axes_edgecolor.with_alpha(0.65),
            theme.axes_linewidth,
            &[],
            LineCap::Round,
        );
    }

    // 3. Collect 3D primitives with exact 3D intersection splitting when multiple solid series
    // coexist, plus exact barycentric scatter occlusion and painter's sort back-to-front.
    if super::projection_3d_layers::has_layer_series(ax) {
        super::projection_3d_layers::render_axes_3d_layers(
            surface, spec, ax, ax_layout, cam, theme, fonts,
        )?;
    } else {
        let mut prims: Vec<Primitive3D> = Vec::new();
        let light_dir = Vec3::new(0.4, 0.3, 0.85).normalize();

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
            #[derive(Clone)]
            struct PdfTriMeta {
                fill: Color,
                stroke: Option<(Color, f64)>,
            }
            let mut raw_tris: Vec<DepthTri3D<PdfTriMeta>> = Vec::new();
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
                        let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
                        let (dmin, dmax) = finite_minmax(z);
                        let lo = vmin.unwrap_or(dmin);
                        let hi = vmax.unwrap_or(dmax);
                        let a_mul = alpha.clamp(0.0, 1.0);
                        let get_pt = |r: usize, c: usize| -> Option<(Vec3, f64)> {
                            let zv = z[r * *ncols + c];
                            let (xv, yv) = if is_1d {
                                (x[c], y[r])
                            } else {
                                let idx = r * *ncols + c;
                                (x[idx], y[idx])
                            };
                            Some((map_norm(xv, yv, zv)?, zv))
                        };
                        for r in 0..(*nrows - 1) {
                            for c in 0..(*ncols - 1) {
                                let (
                                    Some((n0, z0)),
                                    Some((n1, z1)),
                                    Some((n2, z2)),
                                    Some((n3, z3)),
                                ) = (
                                    get_pt(r, c),
                                    get_pt(r, c + 1),
                                    get_pt(r + 1, c + 1),
                                    get_pt(r + 1, c),
                                )
                                else {
                                    continue;
                                };
                                let shaded = if let Some(vc) = valid_vc {
                                    let c0 = vc[r * *ncols + c];
                                    let c1 = vc[r * *ncols + (c + 1)];
                                    let c2 = vc[(r + 1) * *ncols + (c + 1)];
                                    let c3 = vc[(r + 1) * *ncols + c];
                                    Color::rgba(
                                        0.25 * (c0.r + c1.r + c2.r + c3.r),
                                        0.25 * (c0.g + c1.g + c2.g + c3.g),
                                        0.25 * (c0.b + c1.b + c2.b + c3.b),
                                        0.25 * (c0.a + c1.a + c2.a + c3.a) * a_mul,
                                    )
                                } else {
                                    let z_avg = 0.25 * (z0 + z1 + z2 + z3);
                                    let base =
                                        cmap.sample(ax.config.color_norm.normalize(z_avg, lo, hi));
                                    let normal = (n2 - n0).cross(n3 - n1).normalize_or_zero();
                                    let shade =
                                        (0.84 + 0.16 * normal.dot(light_dir).abs()).clamp(0.0, 1.0);
                                    Color::rgba(
                                        base.r * shade,
                                        base.g * shade,
                                        base.b * shade,
                                        base.a * a_mul,
                                    )
                                };
                                let stroke = if *wireframe {
                                    Some((theme.axes_edgecolor.with_alpha(0.45 * a_mul), 0.4))
                                } else if a_mul >= 0.99 {
                                    Some((shaded, 0.2))
                                } else {
                                    None
                                };
                                let meta = PdfTriMeta {
                                    fill: shaded,
                                    stroke,
                                };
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
                        }
                    }
                    SeriesSpec::Mesh3D {
                        vertices,
                        indices,
                        vertex_colors,
                        face_color,
                        alpha,
                        ..
                    } => {
                        let a_mul = alpha.clamp(0.0, 1.0);
                        for tri in indices {
                            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                            let (Some(v0), Some(v1), Some(v2)) =
                                (vertices.get(i0), vertices.get(i1), vertices.get(i2))
                            else {
                                continue;
                            };
                            let (Some(n0), Some(n1), Some(n2)) = (
                                map_norm(v0[0], v0[1], v0[2]),
                                map_norm(v1[0], v1[1], v1[2]),
                                map_norm(v2[0], v2[1], v2[2]),
                            ) else {
                                continue;
                            };
                            let base = if let Some(vc) = vertex_colors {
                                let c0 = vc[i0];
                                let c1 = vc[i1];
                                let c2 = vc[i2];
                                Color::rgba(
                                    (c0.r + c1.r + c2.r) / 3.0,
                                    (c0.g + c1.g + c2.g) / 3.0,
                                    (c0.b + c1.b + c2.b) / 3.0,
                                    (c0.a + c1.a + c2.a) / 3.0,
                                )
                            } else {
                                *face_color
                            };
                            let normal = (n1 - n0).cross(n2 - n0).normalize_or_zero();
                            let shade = (0.84 + 0.16 * normal.dot(light_dir).abs()).clamp(0.0, 1.0);
                            let shaded = Color::rgba(
                                base.r * shade,
                                base.g * shade,
                                base.b * shade,
                                base.a * a_mul,
                            );
                            let stroke = if a_mul >= 0.99 {
                                Some((shaded, 0.2))
                            } else {
                                None
                            };
                            raw_tris.push(DepthTri3D {
                                verts: [n0, n1, n2],
                                series_id,
                                meta: PdfTriMeta {
                                    fill: shaded,
                                    stroke,
                                },
                            });
                        }
                    }
                    _ => {}
                }
            }
            let split_tris = split_intersecting_triangles_3d(raw_tris);
            let seg_splitter = SegmentSplitter::new(&split_tris);
            let mut proj_tris: Vec<ScreenTri> = Vec::with_capacity(split_tris.len());
            for tri in &split_tris {
                let p0 = proj(tri.verts[0].x, tri.verts[0].y, tri.verts[0].z);
                let p1 = proj(tri.verts[1].x, tri.verts[1].y, tri.verts[1].z);
                let p2 = proj(tri.verts[2].x, tri.verts[2].y, tri.verts[2].z);
                let depth = (p0[2] + p1[2] + p2[2]) / 3.0;
                proj_tris.push(ScreenTri {
                    p0,
                    p1,
                    p2,
                    sort_depth: depth,
                });
                prims.push(Primitive3D::Tri {
                    pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                    fill: tri.meta.fill,
                    stroke: tri.meta.stroke,
                    depth,
                });
            }
            let scatter_tiles = ScreenTiles::build(proj_tris, DEFAULT_TILE_SIZE);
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
                        let n = x.len().min(y.len()).min(z.len());
                        let cmap = c_values.as_ref().map(|_| {
                            let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                            resolve_colormap(spec, name, &theme.cmap_sequential)
                        });
                        let (cmin, cmax) = if let Some(cv) = c_values {
                            let (dmin, dmax) = finite_minmax(cv);
                            (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
                        } else {
                            (0.0, 1.0)
                        };
                        let default_area = theme.marker_size * theme.marker_size;
                        for i in 0..n {
                            let Some(norm_p) = map_norm(x[i], y[i], z[i]) else {
                                continue;
                            };
                            let p = proj(norm_p.x, norm_p.y, norm_p.z);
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
                            let r = 0.5 * area.sqrt();
                            let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                                let val = cv.get(i).copied().unwrap_or(f64::NAN);
                                if !val.is_finite() {
                                    continue;
                                }
                                let base =
                                    cm.sample(ax.config.color_norm.normalize(val, cmin, cmax));
                                base.with_alpha(base.a * alpha)
                            } else {
                                color.with_alpha(color.a * alpha)
                            };
                            let depth = scatter_tiles.adjusted_point_depth(p[0], p[1], p[2]);
                            prims.push(Primitive3D::Circle {
                                c: [p[0], p[1]],
                                r,
                                fill,
                                stroke: Some((theme.axes_edgecolor.with_alpha(0.3 * alpha), 0.3)),
                                depth,
                            });
                        }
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
                        let n = x.len().min(y.len()).min(z.len());
                        let c = color.with_alpha(color.a * alpha);
                        let mut prev: Option<Vec3> = None;
                        for i in 0..n {
                            if let Some(cur) = map_norm(x[i], y[i], z[i]) {
                                if let Some(p0) = prev {
                                    for (sa, sb) in seg_splitter.split(p0, cur) {
                                        let pa = proj(sa.x, sa.y, sa.z);
                                        let pb_pt = proj(sb.x, sb.y, sb.z);
                                        prims.push(Primitive3D::Segment {
                                            a: [pa[0], pa[1]],
                                            b: [pb_pt[0], pb_pt[1]],
                                            color: c,
                                            width: *linewidth,
                                            depth: 0.5 * (pa[2] + pb_pt[2]),
                                        });
                                    }
                                }
                                prev = Some(cur);
                            } else {
                                prev = None;
                            }
                        }
                    }
                    _ => {}
                }
            }
        } else {
            let mut proj_tris: Vec<([f64; 3], [f64; 3], [f64; 3], f64)> = Vec::new();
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
                        let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
                        let (dmin, dmax) = finite_minmax(z);
                        let lo = vmin.unwrap_or(dmin);
                        let hi = vmax.unwrap_or(dmax);
                        let a_mul = alpha.clamp(0.0, 1.0);

                        let get_pt = |r: usize, c: usize| -> Option<(Vec3, [f64; 3], f64)> {
                            let zv = z[r * *ncols + c];
                            let (xv, yv) = if is_1d {
                                (x[c], y[r])
                            } else {
                                let idx = r * *ncols + c;
                                (x[idx], y[idx])
                            };
                            let n = map_norm(xv, yv, zv)?;
                            let p = proj(n.x, n.y, n.z);
                            Some((n, p, zv))
                        };

                        for r in 0..(*nrows - 1) {
                            for c in 0..(*ncols - 1) {
                                let (
                                    Some((n0, p0, z0)),
                                    Some((n1, p1, z1)),
                                    Some((n2, p2, z2)),
                                    Some((n3, p3, z3)),
                                ) = (
                                    get_pt(r, c),
                                    get_pt(r, c + 1),
                                    get_pt(r + 1, c + 1),
                                    get_pt(r + 1, c),
                                )
                                else {
                                    continue;
                                };
                                let shaded = if let Some(vc) = valid_vc {
                                    let c0 = vc[r * *ncols + c];
                                    let c1 = vc[r * *ncols + (c + 1)];
                                    let c2 = vc[(r + 1) * *ncols + (c + 1)];
                                    let c3 = vc[(r + 1) * *ncols + c];
                                    Color::rgba(
                                        0.25 * (c0.r + c1.r + c2.r + c3.r),
                                        0.25 * (c0.g + c1.g + c2.g + c3.g),
                                        0.25 * (c0.b + c1.b + c2.b + c3.b),
                                        0.25 * (c0.a + c1.a + c2.a + c3.a) * a_mul,
                                    )
                                } else {
                                    let z_avg = 0.25 * (z0 + z1 + z2 + z3);
                                    let base =
                                        cmap.sample(ax.config.color_norm.normalize(z_avg, lo, hi));
                                    let normal = (n2 - n0).cross(n3 - n1).normalize_or_zero();
                                    let shade =
                                        (0.84 + 0.16 * normal.dot(light_dir).abs()).clamp(0.0, 1.0);
                                    Color::rgba(
                                        base.r * shade,
                                        base.g * shade,
                                        base.b * shade,
                                        base.a * a_mul,
                                    )
                                };
                                let depth = 0.25 * (p0[2] + p1[2] + p2[2] + p3[2]);
                                if has_scatter {
                                    proj_tris.push((p0, p1, p2, depth));
                                    proj_tris.push((p0, p2, p3, depth));
                                }
                                let stroke = if *wireframe {
                                    Some((theme.axes_edgecolor.with_alpha(0.45 * a_mul), 0.4))
                                } else {
                                    Some((shaded, 0.2))
                                };
                                prims.push(Primitive3D::Quad {
                                    pts: [
                                        [p0[0], p0[1]],
                                        [p1[0], p1[1]],
                                        [p2[0], p2[1]],
                                        [p3[0], p3[1]],
                                    ],
                                    fill: shaded,
                                    stroke,
                                    depth,
                                });
                            }
                        }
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
                        let cmap = c_values.as_ref().map(|_| {
                            let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                            resolve_colormap(spec, name, &theme.cmap_sequential)
                        });
                        let (cmin, cmax) = if let Some(cv) = c_values {
                            let (dmin, dmax) = finite_minmax(cv);
                            (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
                        } else {
                            (0.0, 1.0)
                        };
                        let default_area = theme.marker_size * theme.marker_size;

                        for i in 0..n {
                            let Some(norm_p) = map_norm(x[i], y[i], z[i]) else {
                                continue;
                            };
                            let p = proj(norm_p.x, norm_p.y, norm_p.z);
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
                            let r = 0.5 * area.sqrt();
                            let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                                let val = cv.get(i).copied().unwrap_or(f64::NAN);
                                if !val.is_finite() {
                                    continue;
                                }
                                let base =
                                    cm.sample(ax.config.color_norm.normalize(val, cmin, cmax));
                                base.with_alpha(base.a * alpha)
                            } else {
                                color.with_alpha(color.a * alpha)
                            };
                            prims.push(Primitive3D::Circle {
                                c: [p[0], p[1]],
                                r,
                                fill,
                                stroke: Some((theme.axes_edgecolor.with_alpha(0.3 * alpha), 0.3)),
                                depth: p[2],
                            });
                        }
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
                        let n = x.len().min(y.len()).min(z.len());
                        let c = color.with_alpha(color.a * alpha);
                        let mut prev: Option<[f64; 3]> = None;
                        for i in 0..n {
                            if let Some(norm_p) = map_norm(x[i], y[i], z[i]) {
                                let cur = proj(norm_p.x, norm_p.y, norm_p.z);
                                if let Some(p0) = prev {
                                    prims.push(Primitive3D::Segment {
                                        a: [p0[0], p0[1]],
                                        b: [cur[0], cur[1]],
                                        color: c,
                                        width: *linewidth,
                                        depth: 0.5 * (p0[2] + cur[2]),
                                    });
                                }
                                prev = Some(cur);
                            } else {
                                prev = None;
                            }
                        }
                    }

                    SeriesSpec::Mesh3D {
                        vertices,
                        indices,
                        vertex_colors,
                        face_color,
                        alpha,
                        ..
                    } => {
                        let a_mul = alpha.clamp(0.0, 1.0);
                        for tri in indices {
                            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                            let (Some(v0), Some(v1), Some(v2)) =
                                (vertices.get(i0), vertices.get(i1), vertices.get(i2))
                            else {
                                continue;
                            };
                            let (Some(n0), Some(n1), Some(n2)) = (
                                map_norm(v0[0], v0[1], v0[2]),
                                map_norm(v1[0], v1[1], v1[2]),
                                map_norm(v2[0], v2[1], v2[2]),
                            ) else {
                                continue;
                            };
                            let p0 = proj(n0.x, n0.y, n0.z);
                            let p1 = proj(n1.x, n1.y, n1.z);
                            let p2 = proj(n2.x, n2.y, n2.z);
                            let base = if let Some(vc) = vertex_colors {
                                let c0 = vc[i0];
                                let c1 = vc[i1];
                                let c2 = vc[i2];
                                Color::rgba(
                                    (c0.r + c1.r + c2.r) / 3.0,
                                    (c0.g + c1.g + c2.g) / 3.0,
                                    (c0.b + c1.b + c2.b) / 3.0,
                                    (c0.a + c1.a + c2.a) / 3.0,
                                )
                            } else {
                                *face_color
                            };
                            let normal = (n1 - n0).cross(n2 - n0).normalize_or_zero();
                            let shade = (0.84 + 0.16 * normal.dot(light_dir).abs()).clamp(0.0, 1.0);
                            let shaded = Color::rgba(
                                base.r * shade,
                                base.g * shade,
                                base.b * shade,
                                base.a * a_mul,
                            );
                            let depth = (p0[2] + p1[2] + p2[2]) / 3.0;
                            if has_scatter {
                                proj_tris.push((p0, p1, p2, depth));
                            }
                            prims.push(Primitive3D::Tri {
                                pts: [[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]],
                                fill: shaded,
                                stroke: Some((shaded, 0.2)),
                                depth,
                            });
                        }
                    }

                    _ => {}
                }
            }
            if !proj_tris.is_empty() {
                let tiles = ScreenTiles::build(
                    proj_tris
                        .into_iter()
                        .map(|(p0, p1, p2, sort_depth)| ScreenTri {
                            p0,
                            p1,
                            p2,
                            sort_depth,
                        })
                        .collect(),
                    DEFAULT_TILE_SIZE,
                );
                for prim in &mut prims {
                    if let Primitive3D::Circle { c, depth, .. } = prim {
                        *depth = tiles.adjusted_point_depth(c[0], c[1], *depth);
                    }
                }
            }
        }

        prims.sort_by(|a, b| b.depth().total_cmp(&a.depth()));

        with_rect_clip(surface, pb, |surface| {
            for prim in prims {
                match prim {
                    Primitive3D::Quad {
                        pts, fill, stroke, ..
                    } => {
                        fill_stroke_polygon(surface, &pts, Some(fill), stroke);
                    }
                    Primitive3D::Tri {
                        pts, fill, stroke, ..
                    } => {
                        fill_stroke_polygon(surface, &pts, Some(fill), stroke);
                    }
                    Primitive3D::Segment {
                        a, b, color, width, ..
                    } => {
                        stroke_line(
                            surface,
                            a[0],
                            a[1],
                            b[0],
                            b[1],
                            color,
                            width,
                            &[],
                            LineCap::Round,
                        );
                    }
                    Primitive3D::Circle {
                        c, r, fill, stroke, ..
                    } => {
                        draw_marker(surface, c[0], c[1], r, MarkerShape::Circle, fill, stroke);
                    }
                }
            }
            Ok(())
        })?;
    }

    render_3d_axis_labels(surface, ax, ax_layout, cam, theme, fonts);

    if let Some(ref t) = ax_layout.title {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    for t in &ax_layout.extra_titles {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    if let Some(ref abc) = ax_layout.abc_label {
        let pb = ax_layout.plot_box;
        let inside_plot =
            abc.x >= pb.x && abc.x <= pb.right() && abc.y >= pb.y && abc.y <= pb.bottom();
        draw_styled_positioned_text(
            surface,
            fonts,
            abc,
            ax_layout.abc_border || inside_plot,
            ax_layout.abc_bbox,
        );
    }

    Ok(())
}

pub(super) fn render_3d_axis_labels(
    surface: &mut Surface<'_>,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cam: &Camera3D,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = ax_layout.plot_box;
    let z_bounds = ax_layout.z_bounds.unwrap_or((-1.0, 1.0));
    let center = cam.project_normalized(Vec3::ZERO, pb.x, pb.y, pb.width, pb.height);
    let proj = |v: Vec3| cam.project_normalized(v, pb.x, pb.y, pb.width, pb.height);

    let x_y = {
        let p_neg = proj(Vec3::new(0.0, -0.5, -0.5));
        let p_pos = proj(Vec3::new(0.0, 0.5, -0.5));
        if p_neg[1] >= p_pos[1] {
            -0.5_f32
        } else {
            0.5_f32
        }
    };
    let x_dir = {
        let m = proj(Vec3::new(0.0, x_y, -0.5));
        let dx = m[0] - center[0];
        let dy = m[1] - center[1];
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        [dx / len, dy / len]
    };
    for t in &ax_layout.x_ticks.major {
        let tx = scale_normalize(
            t.value,
            ax_layout.x_bounds.0,
            ax_layout.x_bounds.1,
            &ax.config.xscale,
        );
        if !tx.is_finite() {
            continue;
        }
        let nx = (if ax.config.invert_x { 1.0 - tx } else { tx } - 0.5) as f32;
        let p = proj(Vec3::new(nx, x_y, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            &t.label,
            p[0] + x_dir[0] * 8.0,
            p[1] + x_dir[1] * 8.0,
            theme.tick_label_size * 0.9,
            FontWeight::Normal,
            theme.tick_color,
            TextAlign::Center,
            0.0,
        );
    }
    if let Some(ref lbl) = ax.config.xlabel {
        let m = proj(Vec3::new(0.0, x_y, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            lbl,
            m[0] + x_dir[0] * 20.0,
            m[1] + x_dir[1] * 20.0,
            theme.label_size * 0.95,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Center,
            0.0,
        );
    }

    let y_x = {
        let p_neg = proj(Vec3::new(-0.5, 0.0, -0.5));
        let p_pos = proj(Vec3::new(0.5, 0.0, -0.5));
        if p_neg[1] >= p_pos[1] {
            -0.5_f32
        } else {
            0.5_f32
        }
    };
    let y_dir = {
        let m = proj(Vec3::new(y_x, 0.0, -0.5));
        let dx = m[0] - center[0];
        let dy = m[1] - center[1];
        let len = (dx * dx + dy * dy).sqrt().max(1.0);
        [dx / len, dy / len]
    };
    for t in &ax_layout.y_ticks.major {
        let ty = scale_normalize(
            t.value,
            ax_layout.y_bounds.0,
            ax_layout.y_bounds.1,
            &ax.config.yscale,
        );
        if !ty.is_finite() {
            continue;
        }
        let ny = (if ax.config.invert_y { 1.0 - ty } else { ty } - 0.5) as f32;
        let p = proj(Vec3::new(y_x, ny, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            &t.label,
            p[0] + y_dir[0] * 8.0,
            p[1] + y_dir[1] * 8.0,
            theme.tick_label_size * 0.9,
            FontWeight::Normal,
            theme.tick_color,
            TextAlign::Center,
            0.0,
        );
    }
    if let Some(ref lbl) = ax.config.ylabel {
        let m = proj(Vec3::new(y_x, 0.0, -0.5));
        draw_text_anchored(
            surface,
            fonts,
            lbl,
            m[0] + y_dir[0] * 20.0,
            m[1] + y_dir[1] * 20.0,
            theme.label_size * 0.95,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Center,
            0.0,
        );
    }

    let z_corners = [[-0.5_f32, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let z_corner = *z_corners
        .iter()
        .max_by(|a, b| {
            let pa = proj(Vec3::new(a[0], a[1], 0.0))[0];
            let pb_x = proj(Vec3::new(b[0], b[1], 0.0))[0];
            pa.total_cmp(&pb_x)
        })
        .unwrap();
    if let Some(ref zt) = ax_layout.z_ticks {
        for t in &zt.major {
            let tz = scale_normalize(t.value, z_bounds.0, z_bounds.1, &ax.config.zscale);
            if !tz.is_finite() {
                continue;
            }
            let nz = (tz - 0.5) as f32;
            let p = proj(Vec3::new(z_corner[0], z_corner[1], nz));
            draw_text_anchored(
                surface,
                fonts,
                &t.label,
                p[0] + 6.0,
                p[1],
                theme.tick_label_size * 0.9,
                FontWeight::Normal,
                theme.tick_color,
                TextAlign::Left,
                0.0,
            );
        }
    }
    if let Some(ref lbl) = ax.config.zlabel {
        let m = proj(Vec3::new(z_corner[0], z_corner[1], 0.0));
        draw_text_anchored(
            surface,
            fonts,
            lbl,
            m[0] + 24.0,
            m[1],
            theme.label_size * 0.95,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Center,
            -90.0,
        );
    }
}
