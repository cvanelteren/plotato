//! Geographic projection framing, coastlines, borders, rivers, lakes, graticules, and dispatch.

use std::sync::{Arc, Mutex, OnceLock};

use plotato_core::geo_plots::marks::{GeoCtx, is_filled_geo_grid};
use plotato_core::{AxesSpec, GeoProjection, PatchSpec};
use plotato_geo::geo_marks::{
    project_geo_coastline_strokes, project_geo_feature_lines, project_geo_polygon,
    resolve_graticule_steps,
};
use plotato_geo::{
    graticule_lines_with_explicit, minor_graticule_lines_with_explicit, projection_extent_boundary,
    world_borders, world_coastlines, world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::AxesLayout;
use plotato_style::{Color, FontWeight};

use crate::WgpuError;
use crate::context::Vertex2D;
use crate::tessellate::{DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr, series_zorder};
use crate::text::TextLabel;

use super::cartesian::push_polygon_ear_clip;
use super::geo_series::{tessellate_geo_patch, tessellate_geo_series};

const MAX_GPU_GEO_CACHE: usize = 16;

type OrthoArcs = Arc<Vec<Vec<[f64; 2]>>>;

#[derive(Clone, PartialEq)]
struct GeoGpuKey {
    projection: GeoProjection,
    center_lon: u64,
    lonlim: Option<(u64, u64)>,
    latlim: Option<(u64, u64)>,
    boundinglat: Option<u64>,
    round_boundary: bool,
    plot_box: [u64; 4],
    x_bounds: (u64, u64),
    y_bounds: (u64, u64),
    invert_x: bool,
    invert_y: bool,
}

#[derive(Clone, PartialEq)]
struct GratSpecKey {
    lon_step: u64,
    lat_step: u64,
    lon_lines: Option<Vec<u64>>,
    lat_lines: Option<Vec<u64>>,
}

struct CachedMesh2D {
    positions: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl CachedMesh2D {
    fn from_builder(b2: MeshBuilder2D) -> Self {
        let positions = b2.verts.into_iter().map(|v| v.pos).collect();
        Self {
            positions,
            indices: b2.indices,
        }
    }

    fn replay_into(&self, b2: &mut MeshBuilder2D, col: [f32; 4]) {
        if self.positions.is_empty() || self.indices.is_empty() {
            return;
        }
        let base = b2.verts.len() as u32;
        b2.verts.reserve(self.positions.len());
        for &pos in &self.positions {
            b2.verts.push(Vertex2D { pos, color: col });
        }
        b2.indices.reserve(self.indices.len());
        for &idx in &self.indices {
            b2.indices.push(base + idx);
        }
    }
}

#[derive(Clone, Default)]
struct GeoGpuLayers {
    boundary_px: Option<Arc<Vec<(f64, f64)>>>,
    boundary_fill: Option<Arc<CachedMesh2D>>,
    boundary_stroke: Option<(u64, Arc<CachedMesh2D>)>,
    land_fill: Option<Arc<CachedMesh2D>>,
    ortho_coast_strokes: Option<OrthoArcs>,
    lakes_fill: Option<Arc<CachedMesh2D>>,
    rivers: Option<Arc<CachedMesh2D>>,
    borders: Option<Arc<CachedMesh2D>>,
    innerborders: Option<Arc<CachedMesh2D>>,
    coastlines: Option<(bool, Arc<CachedMesh2D>)>,
    minor_grat: Option<(GratSpecKey, Arc<CachedMesh2D>)>,
    major_grat: Option<(GratSpecKey, u64, Arc<CachedMesh2D>)>,
}

struct GeoGpuCacheEntry {
    key: GeoGpuKey,
    layers: GeoGpuLayers,
}

fn gpu_geo_cache() -> &'static Mutex<Vec<GeoGpuCacheEntry>> {
    static CACHE: OnceLock<Mutex<Vec<GeoGpuCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn lock_gpu_geo_cache() -> std::sync::MutexGuard<'static, Vec<GeoGpuCacheEntry>> {
    match gpu_geo_cache().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn lookup_gpu_geo_layers(key: &GeoGpuKey) -> GeoGpuLayers {
    let mut entries = lock_gpu_geo_cache();
    if let Some(pos) = entries.iter().position(|e| e.key == *key) {
        if pos > 0 {
            let entry = entries.remove(pos);
            entries.insert(0, entry);
        }
        return entries[0].layers.clone();
    }
    GeoGpuLayers::default()
}

fn store_gpu_geo_layers(key: GeoGpuKey, updated: &GeoGpuLayers) {
    let mut entries = lock_gpu_geo_cache();
    if let Some(pos) = entries.iter().position(|e| e.key == key) {
        if pos > 0 {
            let entry = entries.remove(pos);
            entries.insert(0, entry);
        }
        merge_layers(&mut entries[0].layers, updated);
    } else {
        entries.insert(
            0,
            GeoGpuCacheEntry {
                key,
                layers: updated.clone(),
            },
        );
        if entries.len() > MAX_GPU_GEO_CACHE {
            entries.truncate(MAX_GPU_GEO_CACHE);
        }
    }
}

fn merge_layers(dst: &mut GeoGpuLayers, src: &GeoGpuLayers) {
    if dst.boundary_px.is_none() {
        dst.boundary_px = src.boundary_px.clone();
    }
    if dst.boundary_fill.is_none() {
        dst.boundary_fill = src.boundary_fill.clone();
    }
    if let Some(ref v) = src.boundary_stroke {
        dst.boundary_stroke = Some(v.clone());
    }
    if dst.land_fill.is_none() {
        dst.land_fill = src.land_fill.clone();
    }
    if dst.ortho_coast_strokes.is_none() {
        dst.ortho_coast_strokes = src.ortho_coast_strokes.clone();
    }
    if dst.lakes_fill.is_none() {
        dst.lakes_fill = src.lakes_fill.clone();
    }
    if dst.rivers.is_none() {
        dst.rivers = src.rivers.clone();
    }
    if dst.borders.is_none() {
        dst.borders = src.borders.clone();
    }
    if dst.innerborders.is_none() {
        dst.innerborders = src.innerborders.clone();
    }
    if let Some(ref v) = src.coastlines {
        dst.coastlines = Some(v.clone());
    }
    if let Some(ref v) = src.minor_grat {
        dst.minor_grat = Some(v.clone());
    }
    if let Some(ref v) = src.major_grat {
        dst.major_grat = Some(v.clone());
    }
}

fn build_geo_polys_mesh(
    polys: &[&[(f64, f64)]],
    geo: GeoCtx,
    mapper: &DataMapper2D<'_>,
    collect_ortho_arcs: bool,
) -> (Arc<CachedMesh2D>, Option<OrthoArcs>) {
    let mut b2 = MeshBuilder2D::new(1000.0, 1000.0);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    let mut arcs = if collect_ortho_arcs {
        Some(Vec::new())
    } else {
        None
    };
    let clip = geo.clip();
    let dummy = [1.0_f32; 4];
    for &poly in polys {
        let projected = project_geo_polygon(poly, geo.projection, geo.center_lon, clip, true);
        for ring in projected.fills {
            pts.clear();
            pts.extend(ring.iter().filter_map(|&[mx, my]| mapper.map_point(mx, my)));
            if pts.len() >= 3 {
                push_polygon_ear_clip(&mut b2, &pts, dummy);
            }
        }
        if let Some(ref mut a) = arcs {
            a.extend(projected.ortho_arcs);
        }
    }
    (Arc::new(CachedMesh2D::from_builder(b2)), arcs.map(Arc::new))
}

fn build_polylines_mesh(
    segs: &[Vec<[f64; 2]>],
    lw: f64,
    mapper: &DataMapper2D<'_>,
) -> Arc<CachedMesh2D> {
    let mut b2 = MeshBuilder2D::new(1000.0, 1000.0);
    let mut pts: Vec<(f64, f64)> = Vec::new();
    let dummy = [1.0_f32; 4];
    for seg in segs {
        pts.clear();
        pts.extend(seg.iter().filter_map(|&[mx, my]| mapper.map_point(mx, my)));
        if pts.len() >= 2 {
            b2.push_solid_polyline(&pts, lw, dummy);
        }
    }
    Arc::new(CachedMesh2D::from_builder(b2))
}

pub(crate) struct GeoRenderParams<'a> {
    pub projection: GeoProjection,
    pub show_coastlines: bool,
    pub show_graticules: bool,
    pub ocean_color: Option<Color>,
    pub land_color: Option<Color>,
    pub show_borders: bool,
    pub show_rivers: bool,
    pub center_lon: f64,
    pub lonlim: Option<(f64, f64)>,
    pub latlim: Option<(f64, f64)>,
    pub boundinglat: Option<f64>,
    pub lon_step: Option<f64>,
    pub lat_step: Option<f64>,
    pub lon_lines: Option<&'a [f64]>,
    pub lat_lines: Option<&'a [f64]>,
    pub show_lakes: bool,
    pub round_boundary: bool,
    pub show_minor_graticules: Option<bool>,
    pub coast_color: Option<Color>,
    pub border_color: Option<Color>,
    pub river_color: Option<Color>,
    pub lake_color: Option<Color>,
    pub show_innerborders: bool,
    pub innerborders_color: Option<Color>,
}

pub(crate) fn tessellate_axes_geo(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    params: &GeoRenderParams<'_>,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let projection = params.projection;
    let center_lon = params.center_lon;
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &plotato_core::ScaleKind::Linear,
        yscale: &plotato_core::ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };
    let geo = GeoCtx {
        projection,
        center_lon,
        lonlim: params.lonlim,
        latlim: params.latlim,
        boundinglat: params.boundinglat,
        round_boundary: params.round_boundary,
        extent_clip: true,
    };
    let clip = geo.clip();

    let key = GeoGpuKey {
        projection,
        center_lon: center_lon.to_bits(),
        lonlim: params.lonlim.map(|(a, b)| (a.to_bits(), b.to_bits())),
        latlim: params.latlim.map(|(a, b)| (a.to_bits(), b.to_bits())),
        boundinglat: params.boundinglat.map(f64::to_bits),
        round_boundary: params.round_boundary,
        plot_box: [
            pb.x.to_bits(),
            pb.y.to_bits(),
            pb.width.to_bits(),
            pb.height.to_bits(),
        ],
        x_bounds: (al.x_bounds.0.to_bits(), al.x_bounds.1.to_bits()),
        y_bounds: (al.y_bounds.0.to_bits(), al.y_bounds.1.to_bits()),
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    let mut layers = lookup_gpu_geo_layers(&key);
    let mut dirty = false;

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));

    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    let eff_ocean = params.ocean_color.unwrap_or(bg);
    let eff_land = params.land_color.unwrap_or_else(|| {
        if bg_lum < 0.35 {
            bg.lerp(Color::WHITE, 0.35)
        } else {
            Color::BLACK
        }
    });
    let eff_lake = params
        .lake_color
        .or(params.ocean_color)
        .unwrap_or(eff_ocean);

    // 1. Fill projection boundary with ocean color
    let boundary_px = if let Some(ref cached) = layers.boundary_px {
        Arc::clone(cached)
    } else {
        let boundary_map = projection_extent_boundary(
            projection,
            center_lon,
            params.lonlim,
            params.latlim,
            params.boundinglat,
            params.round_boundary,
        );
        let mapped: Vec<(f64, f64)> = boundary_map
            .iter()
            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
            .collect();
        let arc = Arc::new(mapped);
        layers.boundary_px = Some(Arc::clone(&arc));
        dirty = true;
        arc
    };
    if boundary_px.len() >= 3 {
        let ocean_col = color_to_arr(eff_ocean, 1.0);
        if ocean_col[3] > 0.0 {
            let mesh = if let Some(ref cached) = layers.boundary_fill {
                Arc::clone(cached)
            } else {
                let mut b2 = MeshBuilder2D::new(1000.0, 1000.0);
                push_polygon_ear_clip(&mut b2, &boundary_px, [1.0; 4]);
                let arc = Arc::new(CachedMesh2D::from_builder(b2));
                layers.boundary_fill = Some(Arc::clone(&arc));
                dirty = true;
                arc
            };
            mesh.replay_into(&mut sb.b2, ocean_col);
        }
    }

    let (lon_step, lat_step) = resolve_graticule_steps(
        projection,
        params.lonlim,
        params.latlim,
        params.boundinglat,
        params.lon_step,
        params.lat_step,
    );

    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));

    // 2. Filled 2D gridded overlays underneath land polygons & coastlines
    for &idx in &order {
        if is_filled_geo_grid(&ax.series[idx]) {
            tessellate_geo_series(sb, ax, &ax.series[idx], geo, &mapper)?;
        }
    }

    // 3. Land polygons & lakes above filled gridded overlays
    let land_drawn = (params.land_color.is_some() || params.show_coastlines) && eff_land.a > 0.0;
    if land_drawn {
        let land_col = color_to_arr(eff_land, 1.0);
        if land_col[3] > 0.0 {
            let need_ortho_arcs =
                matches!(projection, GeoProjection::Orthographic { .. }) && params.show_coastlines;
            let mesh = if let Some(ref cached) = layers.land_fill
                && (!need_ortho_arcs || layers.ortho_coast_strokes.is_some())
            {
                Arc::clone(cached)
            } else {
                let (m, arcs) = build_geo_polys_mesh(
                    world_coastlines(),
                    geo,
                    &mapper,
                    matches!(projection, GeoProjection::Orthographic { .. }),
                );
                layers.land_fill = Some(Arc::clone(&m));
                if let Some(a) = arcs {
                    layers.ortho_coast_strokes = Some(a);
                }
                dirty = true;
                m
            };
            mesh.replay_into(&mut sb.b2, land_col);
        }
    }
    if params.show_lakes {
        let lake_col = color_to_arr(eff_lake, 1.0);
        if lake_col[3] > 0.0 {
            let mesh = if let Some(ref cached) = layers.lakes_fill {
                Arc::clone(cached)
            } else {
                let (m, _) = build_geo_polys_mesh(world_lakes(), geo, &mapper, false);
                layers.lakes_fill = Some(Arc::clone(&m));
                dirty = true;
                m
            };
            mesh.replay_into(&mut sb.b2, lake_col);
        }
    }

    // 3b-3c2. Rivers, international borders, sub-national inner borders
    if params.show_rivers {
        let river_col = params
            .river_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x4A, 0x90, 0xD9, 255), 0.9));
        let mesh = if let Some(ref cached) = layers.rivers {
            Arc::clone(cached)
        } else {
            let segs = project_geo_feature_lines(world_rivers(), projection, center_lon, clip);
            let m = build_polylines_mesh(&segs, 0.5, &mapper);
            layers.rivers = Some(Arc::clone(&m));
            dirty = true;
            m
        };
        mesh.replay_into(&mut sb.b2, river_col);
    }
    if params.show_borders {
        let border_col = params
            .border_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x64, 0x74, 0x8B, 255), 0.85));
        let mesh = if let Some(ref cached) = layers.borders {
            Arc::clone(cached)
        } else {
            let segs = project_geo_feature_lines(world_borders(), projection, center_lon, clip);
            let m = build_polylines_mesh(&segs, 0.4, &mapper);
            layers.borders = Some(Arc::clone(&m));
            dirty = true;
            m
        };
        mesh.replay_into(&mut sb.b2, border_col);
    }
    if params.show_innerborders {
        let inner_col = params
            .innerborders_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x80, 0x80, 0x80, 255), 0.85));
        let mesh = if let Some(ref cached) = layers.innerborders {
            Arc::clone(cached)
        } else {
            let segs =
                project_geo_feature_lines(world_innerborders(), projection, center_lon, clip);
            let m = build_polylines_mesh(&segs, 0.45, &mapper);
            layers.innerborders = Some(Arc::clone(&m));
            dirty = true;
            m
        };
        mesh.replay_into(&mut sb.b2, inner_col);
    }

    // 3d. World coastline strokes
    if params.show_coastlines {
        let coast_stroke = params
            .coast_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(theme.axes_edgecolor, 0.78));
        let use_ortho_arcs = matches!(projection, GeoProjection::Orthographic { .. })
            && land_drawn
            && layers
                .ortho_coast_strokes
                .as_ref()
                .is_some_and(|a| !a.is_empty());
        let mesh = if let Some((cached_ortho, ref cached)) = layers.coastlines
            && cached_ortho == use_ortho_arcs
        {
            Arc::clone(cached)
        } else {
            let m = if use_ortho_arcs && let Some(ref arcs) = layers.ortho_coast_strokes {
                build_polylines_mesh(arcs, 0.6, &mapper)
            } else {
                let segs = project_geo_coastline_strokes(projection, center_lon, false, clip);
                build_polylines_mesh(&segs, 0.6, &mapper)
            };
            layers.coastlines = Some((use_ortho_arcs, Arc::clone(&m)));
            dirty = true;
            m
        };
        mesh.replay_into(&mut sb.b2, coast_stroke);
    }

    // 3e. Graticule lines
    if params.show_graticules {
        let grat_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.24));
        let grat_lw = theme.grid_linewidth.clamp(0.45, 0.65);
        let minor_col = color_to_arr(theme.grid_color, 0.14);
        let grat_key = GratSpecKey {
            lon_step: lon_step.to_bits(),
            lat_step: lat_step.to_bits(),
            lon_lines: params
                .lon_lines
                .map(|s| s.iter().copied().map(f64::to_bits).collect()),
            lat_lines: params
                .lat_lines
                .map(|s| s.iter().copied().map(f64::to_bits).collect()),
        };
        if params.show_minor_graticules.unwrap_or(true) {
            let mesh = if let Some((ref ck, ref cached)) = layers.minor_grat
                && *ck == grat_key
            {
                Arc::clone(cached)
            } else {
                let segs = minor_graticule_lines_with_explicit(
                    projection,
                    center_lon,
                    lon_step,
                    lat_step,
                    params.lon_lines,
                    params.lat_lines,
                    params.lonlim,
                    params.latlim,
                    params.boundinglat,
                );
                let m = build_polylines_mesh(&segs, 0.40, &mapper);
                layers.minor_grat = Some((grat_key.clone(), Arc::clone(&m)));
                dirty = true;
                m
            };
            mesh.replay_into(&mut sb.b2, minor_col);
        }
        let grat_lw_bits = grat_lw.to_bits();
        let mesh = if let Some((ref ck, cw, ref cached)) = layers.major_grat
            && *ck == grat_key
            && cw == grat_lw_bits
        {
            Arc::clone(cached)
        } else {
            let segs = graticule_lines_with_explicit(
                projection,
                center_lon,
                lon_step,
                lat_step,
                params.lon_lines,
                params.lat_lines,
                params.lonlim,
                params.latlim,
                params.boundinglat,
            );
            let m = build_polylines_mesh(&segs, grat_lw, &mapper);
            layers.major_grat = Some((grat_key, grat_lw_bits, Arc::clone(&m)));
            dirty = true;
            m
        };
        mesh.replay_into(&mut sb.b2, grat_col);
    }

    // 3f. Projected polygon patches (e.g. choropleths)
    for patch in &ax.patches {
        if matches!(patch, PatchSpec::Polygon { .. }) {
            tessellate_geo_patch(sb, patch, geo, &mapper);
        }
    }

    // 4. Projected non-filled data series sorted by zorder
    for idx in order {
        if !is_filled_geo_grid(&ax.series[idx]) {
            tessellate_geo_series(sb, ax, &ax.series[idx], geo, &mapper)?;
        }
    }

    // 4b. Non-polygon lon/lat patches (HLine, VLine, Circle)
    for patch in &ax.patches {
        if !matches!(patch, PatchSpec::Polygon { .. }) {
            tessellate_geo_patch(sb, patch, geo, &mapper);
        }
    }

    // 5. Stroke projection boundary crisp on top
    if boundary_px.len() >= 2 {
        let geo_edge_col = ax
            .config
            .x_color
            .or(ax.config.y_color)
            .unwrap_or(theme.axes_edgecolor);
        let edge_lw = theme.axes_linewidth;
        let edge_lw_bits = edge_lw.to_bits();
        let mesh = if let Some((cw, ref cached)) = layers.boundary_stroke
            && cw == edge_lw_bits
        {
            Arc::clone(cached)
        } else {
            let mut b2 = MeshBuilder2D::new(1000.0, 1000.0);
            b2.push_solid_polyline(&boundary_px, edge_lw, [1.0; 4]);
            let m = Arc::new(CachedMesh2D::from_builder(b2));
            layers.boundary_stroke = Some((edge_lw_bits, Arc::clone(&m)));
            dirty = true;
            m
        };
        mesh.replay_into(&mut sb.b2, color_to_arr(geo_edge_col, 1.0));
    }

    if dirty {
        store_gpu_geo_layers(key, &layers);
    }
    sb.flush_2d();

    // 6. Pre-solved collision-free meridian / parallel edge labels and outward tick marks
    if !al.geo_labels.is_empty() {
        let tick_len = 2.5;
        let has_tick_marks =
            theme.tick_major_width > 0.0 && al.geo_labels.iter().any(|l| l.draw_tick_mark);
        if has_tick_marks {
            sb.begin_2d(None);
            for lbl in &al.geo_labels {
                if lbl.draw_tick_mark && lbl.color.a > 0.0 {
                    let x2 = lbl.anchor_x + lbl.normal[0] * tick_len;
                    let y2 = lbl.anchor_y + lbl.normal[1] * tick_len;
                    sb.b2.push_solid_polyline(
                        &[(lbl.anchor_x, lbl.anchor_y), (x2, y2)],
                        theme.tick_major_width,
                        color_to_arr(lbl.color, 1.0),
                    );
                }
            }
            sb.flush_2d();
        }
        for lbl in &al.geo_labels {
            sb.labels.push(TextLabel {
                text: lbl.text.clone(),
                x_pt: lbl.x,
                y_pt: lbl.y,
                font_size_pt: lbl.font_size,
                weight: FontWeight::Normal,
                color: lbl.color,
                align: lbl.align,
                rotation_deg: lbl.rotation_deg,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
                font_family: None,
            });
        }
    }

    Ok(())
}

#[cfg(test)]
fn clear_gpu_geo_cache_for_test() {
    lock_gpu_geo_cache().clear();
}

#[cfg(test)]
fn gpu_geo_cache_len_for_test() -> usize {
    lock_gpu_geo_cache().len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SceneCache;
    use plotato_core::{AxesProjection, FigureSpec, RenderOptions};
    use plotato_layout::solve_layout;

    fn build_geo_spec(proj: GeoProjection, center_lon: f64, land: Color) -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Geo {
            projection: proj,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(0xD8, 0xEA, 0xF6, 255)),
            land_color: Some(land),
            show_borders: true,
            show_rivers: true,
            center_lon,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: Some(60.0),
            lat_step: Some(30.0),
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
            show_lakes: true,
            round_boundary: false,
            show_minor_graticules: Some(true),
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: true,
            innerborders_color: None,
        };
        fig
    }

    #[test]
    fn gpu_geo_cache_hit_eviction_and_zero_mesh_diff() {
        let projs = [
            GeoProjection::Robinson,
            GeoProjection::PlateCarree,
            GeoProjection::Orthographic {
                center_lon: -20.0,
                center_lat: 35.0,
            },
        ];
        let opts = RenderOptions::quality(150.0);
        for proj in projs {
            let spec = build_geo_spec(proj, 0.0, Color::from_rgba8(0xED, 0xEA, 0xE2, 255));
            let layout = solve_layout(&spec).ok();
            assert!(layout.is_some());
            if let Some(layout) = layout {
                clear_gpu_geo_cache_for_test();
                let cold = SceneCache::build_with_options(&spec, &layout, &opts).ok();
                let warm = SceneCache::build_with_options(&spec, &layout, &opts).ok();
                assert!(cold.is_some() && warm.is_some());
                if let (Some(c), Some(w)) = (cold, warm) {
                    assert_eq!(
                        c.vertices_2d.len(),
                        w.vertices_2d.len(),
                        "{proj:?}: vert len"
                    );
                    assert_eq!(c.indices_2d, w.indices_2d, "{proj:?}: indices differ");
                    for (i, (va, vb)) in c.vertices_2d.iter().zip(&w.vertices_2d).enumerate() {
                        assert_eq!(va.pos, vb.pos, "{proj:?}: vert {i} pos differs");
                        assert_eq!(va.color, vb.color, "{proj:?}: vert {i} color differs");
                    }
                }
            }
        }

        // Verify LRU eviction with unique sentinel keys (immune to concurrent tests).
        let make_key = |tag: u64| GeoGpuKey {
            projection: GeoProjection::Robinson,
            center_lon: (tag as f64).to_bits(),
            lonlim: None,
            latlim: None,
            boundinglat: None,
            round_boundary: false,
            plot_box: [
                98765.0_f64.to_bits(),
                (tag as f64).to_bits(),
                200.0_f64.to_bits(),
                100.0_f64.to_bits(),
            ],
            x_bounds: ((-1.0_f64).to_bits(), 1.0_f64.to_bits()),
            y_bounds: ((-1.0_f64).to_bits(), 1.0_f64.to_bits()),
            invert_x: false,
            invert_y: false,
        };
        let marker_mesh = Arc::new(CachedMesh2D {
            positions: vec![[1.0, 2.0]],
            indices: vec![0, 0, 0],
        });
        for i in 0..(MAX_GPU_GEO_CACHE as u64 + 6) {
            let layers = GeoGpuLayers {
                land_fill: Some(Arc::clone(&marker_mesh)),
                ..Default::default()
            };
            store_gpu_geo_layers(make_key(i), &layers);
        }
        assert!(gpu_geo_cache_len_for_test() <= MAX_GPU_GEO_CACHE);
        assert!(lookup_gpu_geo_layers(&make_key(0)).land_fill.is_none());
        let newest = (MAX_GPU_GEO_CACHE as u64) + 5;
        assert!(lookup_gpu_geo_layers(&make_key(newest)).land_fill.is_some());
    }
}
