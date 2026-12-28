use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec, Interpolation, SeriesSpec};
use plotato_geo::{
    GeoProjection, HealpixOrder, centers_to_corners_2d, healpix_cell_polygons, npix_to_nside,
    rasterize_healpix_map, tri_mesh_to_cells,
};
use plotato_style::{Color, Theme};
use serde::{Deserialize, Serialize};

/// Configuration for unstructured spherical polygon/cell meshes (`SeriesSpec::GeoMesh`,
/// e.g., MPAS/Voronoi, ICON/Triangular, H3 hexagonal grids, and vector HEALPix cells)
/// and curvilinear 2D grids (`SeriesSpec::QuadMesh`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoMeshConfig {
    /// Built-in or custom colormap name (empty falls back to `theme.cmap_sequential`).
    pub colormap: String,
    /// Optional explicit lower bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper bound for colormap normalization.
    pub vmax: Option<f64>,
    /// Fill opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional cell outline color (`None` disables explicit cell borders).
    pub edgecolor: Option<Color>,
    /// Optional cell border width in points (`None` defaults to `0.4` when `edgecolor` is set).
    pub linewidth: Option<f64>,
    /// Optional series label.
    pub label: Option<String>,
    /// Layering hint (default `1`).
    pub zorder: i32,
}

impl Default for GeoMeshConfig {
    fn default() -> Self {
        Self {
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        }
    }
}

/// Configuration for native pure-Rust HEALPix spherical pixel map rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealpixConfig {
    /// HEALPix pixel ordering (`HealpixOrder::Ring` or `HealpixOrder::Nested`).
    pub order: HealpixOrder,
    /// Built-in or custom colormap name (empty falls back to `theme.cmap_sequential`).
    pub colormap: String,
    /// Optional explicit lower bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper bound for colormap normalization.
    pub vmax: Option<f64>,
    /// When `true` (default), directly rasterize pixels via inverse projection into a
    /// [`SeriesSpec::GeoRaster`] (`O(out_rows * out_cols)`, fast even for `Nside >= 1024`).
    /// When `false`, emit vector spherical diamond cells via [`SeriesSpec::GeoMesh`].
    pub rasterize: bool,
    /// Output raster height in pixels when `rasterize == true` (default `256`).
    pub out_rows: usize,
    /// Output raster width in pixels when `rasterize == true` (default `512`).
    pub out_cols: usize,
    /// Segments per HEALPix diamond edge when `rasterize == false` (default `2`).
    pub boundary_step: usize,
    /// Optional sentinel nodata value masked alongside `NaN`/`Inf`.
    pub nodata: Option<f64>,
    /// Global opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional cell outline color (used when `rasterize == false`).
    pub edgecolor: Option<Color>,
    /// Optional cell border width in points (used when `rasterize == false`).
    pub linewidth: Option<f64>,
    /// Optional series label.
    pub label: Option<String>,
    /// Layering hint (default `1`).
    pub zorder: i32,
}

impl Default for HealpixConfig {
    fn default() -> Self {
        Self {
            order: HealpixOrder::Ring,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            rasterize: true,
            out_rows: 256,
            out_cols: 512,
            boundary_step: 2,
            nodata: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        }
    }
}

fn resolve_finite_bounds(
    values: &[f64],
    vmin: Option<f64>,
    vmax: Option<f64>,
    nodata: Option<f64>,
) -> (f64, f64) {
    let mut lo_data = f64::INFINITY;
    let mut hi_data = f64::NEG_INFINITY;
    for &v in values {
        let is_nd =
            nodata.is_some_and(|nd| !nd.is_nan() && (v - nd).abs() <= 1e-12 * nd.abs().max(1.0));
        if v.is_finite() && !is_nd {
            lo_data = lo_data.min(v);
            hi_data = hi_data.max(v);
        }
    }
    let lo = vmin
        .filter(|v| v.is_finite())
        .unwrap_or(if lo_data.is_finite() { lo_data } else { 0.0 });
    let hi = vmax
        .filter(|v| v.is_finite())
        .unwrap_or(if hi_data.is_finite() { hi_data } else { 1.0 });
    (lo, hi)
}

/// Append a curvilinear 2D grid `(lon2d, lat2d, values)` as a [`SeriesSpec::QuadMesh`].
///
/// Accepts EITHER explicit corner grids of shape `(nrows + 1, ncols + 1)` OR cell-center
/// grids of shape `(nrows, ncols)` (automatically extrapolated to `(nrows + 1, ncols + 1)`
/// with spherical antimeridian unwrapping on Geo axes).
///
/// Returns the resolved `(vmin, vmax)` normalization bounds.
#[allow(clippy::too_many_arguments)]
pub fn apply_curvilinear_quadmesh(
    ax: &mut AxesSpec,
    lon2d: &[f64],
    lat2d: &[f64],
    values: &[f64],
    nrows: usize,
    ncols: usize,
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if nrows == 0 || ncols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "curvilinear quadmesh requires non-zero shape, got {nrows}x{ncols}"
        )));
    }
    let n_cells = nrows.checked_mul(ncols).ok_or_else(|| {
        CoreError::InvalidSpec(format!("curvilinear quadmesh {nrows}x{ncols} overflows"))
    })?;
    if values.len() != n_cells {
        return Err(CoreError::DataLengthMismatch(format!(
            "curvilinear quadmesh values.len() ({}) != nrows*ncols ({n_cells})",
            values.len()
        )));
    }
    let n_corners = (nrows + 1).checked_mul(ncols + 1).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "curvilinear quadmesh corners ({}+1)x({}+1) overflows",
            nrows, ncols
        ))
    })?;

    let is_geo = matches!(ax.projection, AxesProjection::Geo { .. });
    let (x_edges, y_edges) = if lon2d.len() == n_corners && lat2d.len() == n_corners {
        (lon2d.to_vec(), lat2d.to_vec())
    } else if lon2d.len() == n_cells && lat2d.len() == n_cells {
        centers_to_corners_2d(lon2d, lat2d, nrows, ncols, is_geo).ok_or_else(|| {
            CoreError::InvalidSpec(
                "curvilinear quadmesh failed to extrapolate cell centers to corners".to_string(),
            )
        })?
    } else {
        return Err(CoreError::DataLengthMismatch(format!(
            "curvilinear quadmesh expects lon2d/lat2d len {} (corners) or {} (centers), got {} and {}",
            n_corners,
            n_cells,
            lon2d.len(),
            lat2d.len()
        )));
    };

    if let Some(lw) = cfg.linewidth
        && (!lw.is_finite() || lw < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "curvilinear quadmesh linewidth must be finite and >= 0, got {lw}"
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.clone()
    } else {
        cfg.colormap.clone()
    };
    let (lo, hi) = resolve_finite_bounds(values, cfg.vmin, cfg.vmax, None);

    ax.add_series(SeriesSpec::QuadMesh {
        x_edges,
        y_edges,
        z: values.to_vec(),
        nrows,
        ncols,
        colormap: cmap_name,
        vmin: Some(lo),
        vmax: Some(hi),
        alpha: cfg.alpha.clamp(0.0, 1.0),
        edgecolor: cfg.edgecolor,
        linewidth: cfg.linewidth,
        label: cfg.label.clone(),
        zorder: cfg.zorder,
    });
    Ok((lo, hi))
}

/// Append an unstructured spherical polygon/cell mesh in flat CSR layout `(lons, lats, cell_offsets, values)`
/// as a [`SeriesSpec::GeoMesh`].
///
/// Supports MPAS/Voronoi polygons, ICON/triangular cells, H3 hexagons, and arbitrary spherical N-gons.
/// Returns the resolved `(vmin, vmax)` normalization bounds.
pub fn apply_geo_mesh(
    ax: &mut AxesSpec,
    lons: Vec<f64>,
    lats: Vec<f64>,
    cell_offsets: Vec<usize>,
    values: Vec<f64>,
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if lons.len() != lats.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_mesh lons.len() ({}) != lats.len() ({})",
            lons.len(),
            lats.len()
        )));
    }
    if cell_offsets.len() != values.len() + 1 {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_mesh cell_offsets.len() ({}) != values.len() + 1 ({})",
            cell_offsets.len(),
            values.len() + 1
        )));
    }
    if cell_offsets.first().copied() != Some(0)
        || cell_offsets.last().copied() != Some(lons.len())
        || cell_offsets.windows(2).any(|w| w[1] < w[0])
    {
        return Err(CoreError::InvalidSpec(
            "geo_mesh cell_offsets must start at 0, be non-decreasing, and end at lons.len()"
                .to_string(),
        ));
    }
    if let Some(lw) = cfg.linewidth
        && (!lw.is_finite() || lw < 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_mesh linewidth must be finite and >= 0, got {lw}"
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.clone()
    } else {
        cfg.colormap.clone()
    };
    let (lo, hi) = resolve_finite_bounds(&values, cfg.vmin, cfg.vmax, None);

    ax.add_series(SeriesSpec::GeoMesh {
        lons,
        lats,
        cell_offsets,
        values,
        colormap: cmap_name,
        vmin: Some(lo),
        vmax: Some(hi),
        alpha: cfg.alpha.clamp(0.0, 1.0),
        edgecolor: cfg.edgecolor,
        linewidth: cfg.linewidth,
        label: cfg.label.clone(),
        zorder: cfg.zorder,
    });
    Ok((lo, hi))
}

/// Append an unstructured spherical cell mesh from per-cell vertex rings `cells[i] = &[(lon, lat)]`
/// and per-cell scalar `values`.
pub fn apply_geo_mesh_rings(
    ax: &mut AxesSpec,
    cells: &[Vec<(f64, f64)>],
    values: &[f64],
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if cells.len() != values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "geo_mesh cells.len() ({}) != values.len() ({})",
            cells.len(),
            values.len()
        )));
    }
    let total_verts: usize = cells.iter().map(Vec::len).sum();
    let mut lons = Vec::with_capacity(total_verts);
    let mut lats = Vec::with_capacity(total_verts);
    let mut cell_offsets = Vec::with_capacity(cells.len() + 1);
    cell_offsets.push(0);
    for ring in cells {
        for &(lon, lat) in ring {
            lons.push(lon);
            lats.push(lat);
        }
        cell_offsets.push(lons.len());
    }
    apply_geo_mesh(ax, lons, lats, cell_offsets, values.to_vec(), cfg, theme)
}

/// Append a triangular spherical mesh (e.g. ICON atmosphere/ocean grid) from `(lons, lats, triangles, values)`.
///
/// Accepts EITHER per-triangle `values.len() == triangles.len()` OR per-vertex `values.len() == lons.len()`.
pub fn apply_geo_trimesh(
    ax: &mut AxesSpec,
    lons: &[f64],
    lats: &[f64],
    triangles: &[[u32; 3]],
    values: &[f64],
    cfg: &GeoMeshConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let (cl, ca, offsets, vals) =
        tri_mesh_to_cells(lons, lats, triangles, values).ok_or_else(|| {
            CoreError::DataLengthMismatch(format!(
                "geo_trimesh incompatible inputs: verts={}, tris={}, values={}",
                lons.len(),
                triangles.len(),
                values.len()
            ))
        })?;
    apply_geo_mesh(ax, cl, ca, offsets, vals, cfg, theme)
}

/// Render a HEALPix spherical pixel map (`values.len() == 12 * nside^2`, RING or NESTED) onto `ax`.
///
/// In default rasterized mode (`cfg.rasterize == true`), directly rasterizes HEALPix pixels
/// in a single pure-Rust inverse-projection scanline pass (`O(out_rows * out_cols)`), emitting
/// a transparent-masked [`SeriesSpec::GeoRaster`]. When `cfg.rasterize == false`, computes
/// exact spherical HEALPix pixel boundaries and emits a [`SeriesSpec::GeoMesh`].
///
/// Returns the resolved `(vmin, vmax)` normalization bounds.
pub fn apply_healpix(
    ax: &mut AxesSpec,
    values: &[f64],
    cfg: &HealpixConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let nside = npix_to_nside(values.len()).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "healpix values length ({}) must equal 12 * nside^2 for a power-of-2 nside",
            values.len()
        ))
    })?;
    if let Some(v) = cfg.vmin
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "healpix vmin must be finite, got {v}"
        )));
    }
    if let Some(v) = cfg.vmax
        && !v.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "healpix vmax must be finite, got {v}"
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.clone()
    } else {
        cfg.colormap.clone()
    };

    if !cfg.rasterize {
        let (lons, lats, offsets) =
            healpix_cell_polygons(nside, cfg.order, cfg.boundary_step.max(1)).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "healpix failed to generate spherical boundaries for nside={nside}"
                ))
            })?;
        let cleaned_vals: Vec<f64> = values
            .iter()
            .map(|&v| {
                let is_nd = cfg
                    .nodata
                    .is_some_and(|nd| !nd.is_nan() && (v - nd).abs() <= 1e-12 * nd.abs().max(1.0));
                if v.is_finite() && !is_nd { v } else { f64::NAN }
            })
            .collect();
        let mesh_cfg = GeoMeshConfig {
            colormap: cmap_name,
            vmin: cfg.vmin,
            vmax: cfg.vmax,
            alpha: cfg.alpha,
            edgecolor: cfg.edgecolor,
            linewidth: cfg.linewidth,
            label: cfg.label.clone(),
            zorder: cfg.zorder,
        };
        return apply_geo_mesh(ax, lons, lats, offsets, cleaned_vals, &mesh_cfg, theme);
    }

    if cfg.out_rows == 0 || cfg.out_cols == 0 {
        return Err(CoreError::InvalidSpec(format!(
            "healpix out_shape must be non-zero, got {}x{}",
            cfg.out_rows, cfg.out_cols
        )));
    }

    let (proj, center_lon, lonlim, latlim, boundinglat) = match ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            ..
        } => (projection, center_lon, lonlim, latlim, boundinglat),
        _ => (GeoProjection::PlateCarree, 0.0, None, None, None),
    };

    let reproj = rasterize_healpix_map(
        values,
        cfg.order,
        &proj,
        cfg.out_cols,
        cfg.out_rows,
        lonlim,
        latlim,
        center_lon,
        boundinglat,
        cfg.nodata,
    )
    .ok_or_else(|| {
        CoreError::InvalidSpec("healpix rasterization failed for target projection".to_string())
    })?;

    let (lo, hi) = resolve_finite_bounds(&reproj.values, cfg.vmin, cfg.vmax, None);
    let (lo, hi) = if !reproj.values.iter().any(|v| v.is_finite()) {
        resolve_finite_bounds(values, cfg.vmin, cfg.vmax, cfg.nodata)
    } else {
        (lo, hi)
    };

    ax.add_series(SeriesSpec::GeoRaster {
        values: reproj.values,
        rgba: None,
        nrows: reproj.height,
        ncols: reproj.width,
        x_bounds: reproj.x_bounds,
        y_bounds: reproj.y_bounds,
        colormap: cmap_name,
        vmin: Some(lo),
        vmax: Some(hi),
        interpolation: Interpolation::Nearest,
        alpha: cfg.alpha.clamp(0.0, 1.0),
        label: cfg.label.clone(),
        zorder: cfg.zorder,
        source_crs: None,
        affine: None,
    });

    Ok((lo, hi))
}
