use super::super::*;
use super::serde_helpers::{
    deserialize_opt_vec_f64_null_as_nan, deserialize_vec_f64_null_as_nan,
    deserialize_vec_f64_triple_null_as_nan,
};

/// Unified 2D + 3D scientific plot series specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SeriesSpec {
    Line {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        label: Option<String>,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        #[serde(default)]
        dash_pattern: Option<Vec<f64>>,
        #[serde(default)]
        dash_offset: Option<f64>,
        #[serde(default)]
        capstyle: Option<LineCap>,
        marker: MarkerShape,
        markersize: f64,
        #[serde(default)]
        markerfacecolor: Option<Color>,
        #[serde(default)]
        markeredgecolor: Option<Color>,
        #[serde(default)]
        markeredgewidth: Option<f64>,
        alpha: f32,
        step: StepMode,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bounds_override: Option<([f64; 2], [f64; 2])>,
        #[serde(default, skip_serializing_if = "is_false")]
        exclude_from_bounds: bool,
    },
    Scatter {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        sizes: Vec<f64>,
        color: Color,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        c_values: Option<Vec<f64>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        marker: MarkerShape,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_len: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_indices: Option<Vec<usize>>,
    },
    Bar {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        positions: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        heights: Vec<f64>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        bottoms: Option<Vec<f64>>,
        width: f64,
        horizontal: bool,
        color: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        category_labels: Option<Vec<String>>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    Histogram {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        values: Vec<f64>,
        bins: usize,
        range: Option<(f64, f64)>,
        density: bool,
        cumulative: bool,
        horizontal: bool,
        color: Color,
        edgecolor: Option<Color>,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    BoxPlot {
        groups: Vec<BoxGroupData>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        positions: Vec<f64>,
        width: f64,
        horizontal: bool,
        show_fliers: bool,
        show_means: bool,
        color: Color,
        edgecolor: Color,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    ViolinPlot {
        groups: Vec<ViolinGroupData>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        positions: Vec<f64>,
        width: f64,
        horizontal: bool,
        #[serde(default)]
        side: ViolinSide,
        show_box: bool,
        show_median: bool,
        color: Color,
        edgecolor: Color,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    FillBetween {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y1: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y2: Vec<f64>,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        edgewidth: f64,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        zorder: i32,
    },
    ErrorBar {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        xerr: Option<Vec<f64>>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        yerr: Option<Vec<f64>>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        xerr_low: Option<Vec<f64>>,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        yerr_low: Option<Vec<f64>>,
        color: Color,
        #[serde(default)]
        ecolor: Option<Color>,
        linewidth: f64,
        #[serde(default)]
        elinewidth: Option<f64>,
        capsize: f64,
        #[serde(default)]
        capthick: Option<f64>,
        marker: MarkerShape,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Image {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        data: Vec<f64>,
        nrows: usize,
        ncols: usize,
        /// `[xmin, xmax, ymin, ymax]`
        extent: Option<[f64; 4]>,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        origin_lower: bool,
        interpolation: Interpolation,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    /// Pre-reprojected geospatial raster in target map-projection coordinates.
    ///
    /// Row `0` corresponds to `y_bounds.1` (top / north). Non-finite (`NaN`) scalar
    /// pixels or zero-alpha RGBA pixels composite 100% transparently across SVG, PDF,
    /// CPU PNG, and WGPU renderers with zero opaque corner artifacts.
    GeoRaster {
        #[serde(default, deserialize_with = "deserialize_vec_f64_null_as_nan")]
        values: Vec<f64>,
        #[serde(default)]
        rgba: Option<Vec<u8>>,
        nrows: usize,
        ncols: usize,
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        interpolation: Interpolation,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_crs: Option<InputCrs>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        affine: Option<[f64; 6]>,
    },
    QuadMesh {
        /// Length `ncols + 1` (1D rectilinear) or `(nrows + 1) * (ncols + 1)` (2D curvilinear, row-major)
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x_edges: Vec<f64>,
        /// Length `nrows + 1` (1D rectilinear) or `(nrows + 1) * (ncols + 1)` (2D curvilinear, row-major)
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y_edges: Vec<f64>,
        /// Row-major `nrows * ncols`
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edgecolor: Option<Color>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: i32,
    },
    /// Unstructured spherical polygon/cell mesh (MPAS/Voronoi, ICON/Triangular, H3, HEALPix cells).
    ///
    /// Vertices are stored in flat CSR layout: cell `i` uses vertices
    /// `cell_offsets[i]..cell_offsets[i + 1]` in `(lons, lats)` (degrees).
    GeoMesh {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        lons: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        lats: Vec<f64>,
        /// Length `values.len() + 1`; monotonic offsets into `lons`/`lats`.
        cell_offsets: Vec<usize>,
        /// One scalar value per cell (non-finite values are skipped/masked).
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        values: Vec<f64>,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        edgecolor: Option<Color>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: i32,
    },
    Contour {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        levels: Vec<f64>,
        filled: bool,
        #[serde(default)]
        extend: ColorbarExtend,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidths: Option<Vec<f64>>,
        #[serde(default)]
        linestyles: Option<Vec<LineStyle>>,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Quiver {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        u: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        v: Vec<f64>,
        color: Color,
        scale: Option<f64>,
        linewidth: f64,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Surface3D {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        nrows: usize,
        ncols: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        wireframe: bool,
        alpha: f32,
        label: Option<String>,
        /// Optional pre-shaded per-vertex colors (`nrows * ncols`, e.g. draped hillshaded relief).
        /// When present, renderers drape these exact colors directly onto the surface mesh without
        /// double-applying generic Lambert shading.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vertex_colors: Option<Vec<Color>>,
    },
    Scatter3D {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        sizes: Vec<f64>,
        color: Color,
        #[serde(default, deserialize_with = "deserialize_opt_vec_f64_null_as_nan")]
        c_values: Option<Vec<f64>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
    },
    Line3D {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        color: Color,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        linestyle: LineStyle,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dash_pattern: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dash_offset: Option<f64>,
    },
    Mesh3D {
        #[serde(deserialize_with = "deserialize_vec_f64_triple_null_as_nan")]
        vertices: Vec<[f64; 3]>,
        indices: Vec<[u32; 3]>,
        vertex_colors: Option<Vec<Color>>,
        face_color: Color,
        alpha: f32,
        label: Option<String>,
    },
    HexBin {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        gridsize: usize,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        norm: ColorNorm,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Stem {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        baseline: f64,
        line_color: Color,
        marker_color: Color,
        linewidth: f64,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    Pie {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        values: Vec<f64>,
        labels: Vec<String>,
        colors: Vec<Color>,
        explode: Vec<f64>,
        start_angle_deg: f64,
        show_pct: bool,
        alpha: f32,
        zorder: i32,
    },
    StreamPlot {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        u: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        v: Vec<f64>,
        nrows: usize,
        ncols: usize,
        density: f64,
        /// Optional vertical streamline density when anisotropic `(dx, dy)` density is requested.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        density_y: Option<f64>,
        color: Option<Color>,
        colormap: Option<String>,
        linewidth: f64,
        arrow_size: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vmin: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vmax: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        linewidth_range: Option<(f64, f64)>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_opt_vec_f64_null_as_nan"
        )]
        linewidth_field: Option<Vec<f64>>,
    },
    Barbs {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        u: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        v: Vec<f64>,
        color: Color,
        length_pt: f64,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        increments: Option<crate::geo_vectors::BarbIncrements>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        flip_barb: Option<crate::geo_vectors::BarbFlip>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "deserialize_opt_vec_f64_null_as_nan"
        )]
        c_values: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        colormap: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vmin: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        vmax: Option<f64>,
    },
    TriColor {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        triangles: Option<Vec<[u32; 3]>>,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    TriContour {
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        x: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        y: Vec<f64>,
        #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
        z: Vec<f64>,
        triangles: Option<Vec<[u32; 3]>>,
        levels: Vec<f64>,
        filled: bool,
        colormap: String,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    },
    /// Backend-agnostic 2D paint display list (emitted by `PlotRecipe` plugins or custom plots).
    DisplayList {
        display_list: crate::display_list::DisplayList,
        #[serde(default)]
        label: Option<String>,
        #[serde(default)]
        legend_color: Option<Color>,
        #[serde(default)]
        zorder: i32,
    },
    /// Unified 3D and multidimensional layer specification (meshes, points, volumes, isosurfaces, cubes).
    Layer(Box<LayerSpec>),
}
