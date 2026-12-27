//! Unified 3D and multidimensional layer specifications (`LayerSpec`) and scene options.
//!
//! All new 3D primitives (meshes, point clouds, volumes, isosurfaces, and image cubes)
//! are represented behind a single [`crate::SeriesSpec::Layer`] variant so downstream
//! renderers consume lowered geometric primitives rather than plot types.

use crate::CoreError;
use crate::norm::ColorNorm;
use crate::scene3d::codec;
use crate::spec::{Interpolation, LegendEntry, LegendSwatchKind};
use plotato_style::{Color, Colormap, MarkerShape};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

fn default_layer_alpha() -> f32 {
    1.0
}
fn default_colormap() -> String {
    "Viridis".to_string()
}
fn default_point_radius_pt() -> f32 {
    3.0
}
fn default_volume_quality() -> f32 {
    2.0
}
fn default_volume_opacity() -> Vec<[f64; 2]> {
    vec![[0.0, 0.0], [1.0, 1.0]]
}
fn default_cube_interpolation() -> Interpolation {
    Interpolation::Bilinear
}
fn default_raster_dpi() -> f64 {
    300.0
}
fn default_vector_triangle_budget() -> u32 {
    20_000
}

/// Shared metadata carried by every [`LayerSpec`] variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerCommon {
    /// Optional legend label for the layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Global layer opacity in `[0.0, 1.0]`.
    #[serde(default = "default_layer_alpha")]
    pub alpha: f32,
    /// Drawing z-order when embedded in a 2D axes (such as an [`ImageCubeLayer`] slice).
    #[serde(default)]
    pub zorder: i32,
}

impl Default for LayerCommon {
    fn default() -> Self {
        Self {
            label: None,
            alpha: 1.0,
            zorder: 0,
        }
    }
}

/// Colormap and scalar normalization mapping for scalar-valued layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarMap {
    /// Built-in or figure-registered colormap name.
    #[serde(default = "default_colormap")]
    pub colormap: String,
    /// Normalization mapping data values into `[0.0, 1.0]`.
    #[serde(default)]
    pub norm: ColorNorm,
    /// Optional explicit lower scalar window bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vmin: Option<f64>,
    /// Optional explicit upper scalar window bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vmax: Option<f64>,
}

impl Default for ScalarMap {
    fn default() -> Self {
        Self {
            colormap: default_colormap(),
            norm: ColorNorm::Linear,
            vmin: None,
            vmax: None,
        }
    }
}

impl ScalarMap {
    /// Validate that colormap name is non-empty and explicit scalar bounds are finite.
    pub fn validate(&self, ctx: &str) -> Result<(), CoreError> {
        if self.colormap.trim().is_empty() {
            return Err(CoreError::InvalidSpec(format!(
                "{ctx}: colormap name must not be empty"
            )));
        }
        if self.vmin.is_some_and(|v| !v.is_finite()) || self.vmax.is_some_and(|v| !v.is_finite()) {
            return Err(CoreError::InvalidSpec(format!(
                "{ctx}: vmin and vmax must be finite"
            )));
        }
        Ok(())
    }
}

/// Color specification for mesh, point, and isosurface layers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum LayerColor {
    /// Uniform solid color across the entire layer.
    Solid {
        /// Base RGBA color.
        color: Color,
    },
    /// Explicit per-vertex (or per-level for isosurfaces) RGBA colors.
    PerVertex {
        /// Color array matching the vertex or level count.
        #[serde(with = "codec::color_arc")]
        colors: Arc<[Color]>,
    },
    /// Scalar values mapped through a [`ScalarMap`].
    Mapped {
        /// Scalar data array encoded as base64 little-endian `f32` or a JSON number/null array.
        #[serde(with = "codec::f32_arc")]
        values: Arc<[f32]>,
        /// Colormap and normalization specification.
        map: ScalarMap,
    },
}

impl LayerColor {
    /// Return the colormap name when this color uses [`LayerColor::Mapped`].
    pub fn colormap_name(&self) -> Option<&str> {
        match self {
            Self::Mapped { map, .. } => Some(map.colormap.as_str()),
            Self::Solid { .. } | Self::PerVertex { .. } => None,
        }
    }

    /// Return a representative swatch color for legends.
    pub fn swatch_color(&self) -> Color {
        match self {
            Self::Solid { color } => *color,
            Self::PerVertex { colors } => colors.first().copied().unwrap_or(Color::BLACK),
            Self::Mapped { map, .. } => Colormap::by_name(&map.colormap)
                .map(|cm| cm.sample(0.6))
                .unwrap_or(Color::from_rgba8(0x21, 0x91, 0x8c, 255)),
        }
    }
}

/// Surface shading mode for meshes and isosurfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shading {
    /// Smooth per-vertex normal interpolation with studio Blinn-Phong lighting.
    #[default]
    Smooth,
    /// Flat per-triangle geometric face normal with studio lighting.
    Flat,
    /// Unlit vertex or face color without directional shading.
    Unlit,
}

/// Wireframe edge overlay styling for [`MeshLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WireStyle {
    /// Edge stroke color.
    pub color: Color,
    /// Edge stroke width in typographic points.
    pub width_pt: f32,
    /// Edge opacity in `[0.0, 1.0]`.
    #[serde(default = "default_layer_alpha")]
    pub alpha: f32,
}

/// Indexed 3D triangle mesh layer with optional normals, shading, and wireframe overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshLayer {
    /// Vertex positions in data coordinates `[x, y, z]`.
    #[serde(with = "codec::f32x3_arc")]
    pub positions: Arc<[[f32; 3]]>,
    /// Triangle vertex indices `[i0, i1, i2]`.
    #[serde(with = "codec::u32x3_arc")]
    pub indices: Arc<[[u32; 3]]>,
    /// Optional per-vertex normals; when `None`, area-weighted vertex normals are computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "codec::opt_f32x3_arc")]
    pub normals: Option<Arc<[[f32; 3]]>>,
    /// Surface coloring mode.
    pub color: LayerColor,
    /// Surface shading model.
    #[serde(default)]
    pub shading: Shading,
    /// Optional deduplicated triangle edge wireframe overlay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wireframe: Option<WireStyle>,
    /// Shared label, alpha, and z-order metadata.
    #[serde(default)]
    pub common: LayerCommon,
}

/// Instanced 3D point cloud layer rendered with point-size screen-space discs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointsLayer {
    /// Point centers in data coordinates `[x, y, z]`.
    #[serde(with = "codec::f32x3_arc")]
    pub positions: Arc<[[f32; 3]]>,
    /// Point coloring mode.
    pub color: LayerColor,
    /// Default point radius in typographic points when `radii_pt` is `None`.
    #[serde(default = "default_point_radius_pt")]
    pub radius_pt: f32,
    /// Optional per-point radii in typographic points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[serde(with = "codec::opt_f32_arc")]
    pub radii_pt: Option<Arc<[f32]>>,
    /// Shared label, alpha, and z-order metadata.
    #[serde(default)]
    pub common: LayerCommon,
}

/// Regular 3D scalar grid backed by reference-counted storage for zero-copy cloning.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "ScalarGrid3Wire", into = "ScalarGrid3Wire")]
pub struct ScalarGrid3 {
    /// Flattened scalar field in z-major `[z][y][x]` order with length `nx * ny * nz`.
    pub values: Arc<[f32]>,
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// World data extent `[xmin, xmax, ymin, ymax, zmin, zmax]`.
    pub extent: [f64; 6],
    /// Deterministic 64-bit content hash computed once at construction for GPU caching.
    pub content_key: u64,
}

#[derive(Serialize, Deserialize)]
struct ScalarGrid3Wire {
    #[serde(with = "codec::f32_arc")]
    values: Arc<[f32]>,
    dims: [u32; 3],
    extent: [f64; 6],
}

impl From<ScalarGrid3Wire> for ScalarGrid3 {
    fn from(w: ScalarGrid3Wire) -> Self {
        Self::new(w.values, w.dims, w.extent)
    }
}

impl From<ScalarGrid3> for ScalarGrid3Wire {
    fn from(g: ScalarGrid3) -> Self {
        Self {
            values: g.values,
            dims: g.dims,
            extent: g.extent,
        }
    }
}

impl PartialEq for ScalarGrid3 {
    fn eq(&self, other: &Self) -> bool {
        self.dims == other.dims
            && self.extent == other.extent
            && self.values.as_ref() == other.values.as_ref()
    }
}

impl ScalarGrid3 {
    /// Construct a [`ScalarGrid3`] and compute its deterministic [`Self::content_key`] once.
    pub fn new(values: Arc<[f32]>, dims: [u32; 3], extent: [f64; 6]) -> Self {
        let content_key = hash_scalar_grid(&values, dims, extent);
        Self {
            values,
            dims,
            extent,
            content_key,
        }
    }

    /// Construct a [`ScalarGrid3`] from an owned `Vec<f32>`.
    pub fn from_vec(values: Vec<f32>, dims: [u32; 3], extent: [f64; 6]) -> Self {
        Self::new(Arc::from(values), dims, extent)
    }

    /// Compute checked element count `nx * ny * nz`, returning an error on zero or overflow.
    pub fn checked_len(&self) -> Result<usize, CoreError> {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(CoreError::InvalidSpec(format!(
                "ScalarGrid3: dimensions {:?} must all be non-zero",
                self.dims
            )));
        }
        (nx as usize)
            .checked_mul(ny as usize)
            .and_then(|n| n.checked_mul(nz as usize))
            .ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "ScalarGrid3: dimensions {:?} overflow usize",
                    self.dims
                ))
            })
    }

    /// Validate grid dimensions, length, and finite ordered extent bounds.
    pub fn validate(&self, ctx: &str) -> Result<(), CoreError> {
        let expected = self.checked_len()?;
        if self.values.len() != expected {
            return Err(CoreError::DataLengthMismatch(format!(
                "{ctx}: values length ({}) != nx*ny*nz ({expected})",
                self.values.len()
            )));
        }
        validate_extent(self.extent, ctx)
    }

    /// Compute the finite `(min, max)` scalar range across all grid entries.
    pub fn finite_range(&self) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &v in self.values.iter() {
            if v.is_finite() {
                lo = lo.min(f64::from(v));
                hi = hi.max(f64::from(v));
            }
        }
        (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
    }

    /// Return `true` if any voxel value is `NaN`.
    pub fn has_nan(&self) -> bool {
        self.values.iter().any(|v| v.is_nan())
    }
}

/// Raymarching compositing mode for [`VolumeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VolumeMode {
    /// Maximum intensity projection along each view ray.
    Mip,
    /// Front-to-back direct volume rendering with transfer-table alpha compositing.
    #[default]
    Alpha,
    /// Direct volume rendering with central-difference gradient studio shading.
    Shaded,
}

/// 3D volumetric scalar field layer (`Volume3D`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumeLayer {
    /// 3D scalar voxel grid.
    pub data: ScalarGrid3,
    /// Colormap and scalar normalization mapping.
    #[serde(default)]
    pub map: ScalarMap,
    /// Piecewise-linear `(normalized_value, alpha)` opacity transfer control points.
    #[serde(default = "default_volume_opacity")]
    pub opacity: Vec<[f64; 2]>,
    /// Volume compositing mode.
    #[serde(default)]
    pub mode: VolumeMode,
    /// Sampling rate in samples per voxel (default `2.0`).
    #[serde(default = "default_volume_quality")]
    pub quality: f32,
    /// Shared label, alpha, and z-order metadata.
    #[serde(default)]
    pub common: LayerCommon,
}

/// 3D isosurface layer extracted via marching cubes (`Isosurface3D`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsosurfaceLayer {
    /// 3D scalar voxel grid.
    pub data: ScalarGrid3,
    /// Iso-value thresholds at which surfaces are extracted.
    pub levels: Vec<f64>,
    /// Coloring mode (`Mapped` colors each level through its [`ScalarMap`]).
    pub color: LayerColor,
    /// Surface shading model.
    #[serde(default)]
    pub shading: Shading,
    /// Shared label, alpha, and z-order metadata.
    #[serde(default)]
    pub common: LayerCommon,
}

/// Axis orthogonal to the active slice plane of an [`ImageCubeLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SliceAxis {
    /// YZ plane at fixed `x = index`.
    X,
    /// XZ plane at fixed `y = index`.
    Y,
    /// XY plane at fixed `z = index`.
    #[default]
    Z,
}

/// Active slice plane and time step selector for [`ImageCubeLayer`].
///
/// The field names `axis`, `index`, and `time` are frozen for reactive JSON-pointer bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SliceView {
    /// Slice normal axis (`x`, `y`, or `z`).
    #[serde(default)]
    pub axis: SliceAxis,
    /// Spatial slice index along `axis`.
    #[serde(default)]
    pub index: u32,
    /// Time step index `t` (`0` for static 3D cubes).
    #[serde(default)]
    pub time: u32,
}

/// 3D or 4D `[t, z, y, x]` scalar image cube viewed through a [`SliceView`] (`ImageCube`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageCubeLayer {
    /// Flattened scalar data in `[t, z, y, x]` row-major order.
    #[serde(with = "codec::f32_arc")]
    pub data: Arc<[f32]>,
    /// Cube dimensions `[nt, nz, ny, nx]`.
    pub dims: [u32; 4],
    /// Spatial extent `[xmin, xmax, ymin, ymax, zmin, zmax]`.
    pub extent: [f64; 6],
    /// Currently visible slice plane and time index.
    #[serde(default)]
    pub view: SliceView,
    /// Colormap and normalization shared across all slices.
    #[serde(default)]
    pub map: ScalarMap,
    /// Image resampling mode for the displayed slice.
    #[serde(default = "default_cube_interpolation")]
    pub interpolation: Interpolation,
    /// Shared label, alpha, and z-order metadata.
    #[serde(default)]
    pub common: LayerCommon,
}

/// Policy controlling when static exporters emit a rasterized 3D inset vs vector polygons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RasterPolicy {
    /// Emit vector polygons up to `vector_triangle_budget`, and rasterize volumes or dense scenes.
    #[default]
    Auto,
    /// Always rasterize 3D layers into a plot-rect inset at `raster_dpi`.
    Always,
    /// Always emit vector polygons; returning a validation error when a volume layer is present.
    Never,
}

/// Shared studio Blinn-Phong + view-facing fill lighting parameters for CPU and GPU 3D scenes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Lighting {
    /// Unit-length directional key light vector in unit-cube space.
    pub direction: [f32; 3],
    /// Ambient illumination term.
    pub ambient: f32,
    /// Lambertian diffuse key-light weight.
    pub diffuse: f32,
    /// View-facing fill-light weight.
    pub fill: f32,
    /// Blinn-Phong specular highlight intensity (fixed exponent 32).
    pub specular: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        let len = (0.45_f32 * 0.45 + 0.55 * 0.55 + 0.70 * 0.70).sqrt();
        Self {
            direction: [0.45 / len, -0.55 / len, 0.70 / len],
            ambient: 0.22,
            diffuse: 0.58,
            fill: 0.20,
            specular: 0.18,
        }
    }
}

/// Per-axes options controlling 3D layer lighting and static export rasterization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Scene3DOptions {
    /// Resolution in DPI for rasterized 3D insets in SVG/PDF/Typst (default `300`, range `72..=1200`).
    #[serde(default = "default_raster_dpi")]
    pub raster_dpi: f64,
    /// Policy choosing between vector polygon export and raster inset export.
    #[serde(default)]
    pub rasterize: RasterPolicy,
    /// Maximum triangle count exported as vector polygons under [`RasterPolicy::Auto`] (default `20_000`).
    #[serde(default = "default_vector_triangle_budget")]
    pub vector_triangle_budget: u32,
    /// Studio lighting parameters shared between CPU and GPU renderers.
    #[serde(default)]
    pub lighting: Lighting,
}

impl Default for Scene3DOptions {
    fn default() -> Self {
        Self {
            raster_dpi: default_raster_dpi(),
            rasterize: RasterPolicy::Auto,
            vector_triangle_budget: default_vector_triangle_budget(),
            lighting: Lighting::default(),
        }
    }
}

impl Scene3DOptions {
    /// Validate `raster_dpi` bounds and lighting parameters.
    pub fn validate(&self) -> Result<(), CoreError> {
        if !self.raster_dpi.is_finite() || !(72.0..=1200.0).contains(&self.raster_dpi) {
            return Err(CoreError::InvalidSpec(format!(
                "Scene3DOptions: raster_dpi ({}) must be finite and in 72..=1200",
                self.raster_dpi
            )));
        }
        let l = &self.lighting;
        if l.direction.iter().any(|v| !v.is_finite())
            || !l.ambient.is_finite()
            || !l.diffuse.is_finite()
            || !l.fill.is_finite()
            || !l.specular.is_finite()
        {
            return Err(CoreError::InvalidSpec(
                "Scene3DOptions: lighting fields must be finite".into(),
            ));
        }
        let len2 = l.direction[0].powi(2) + l.direction[1].powi(2) + l.direction[2].powi(2);
        if len2 <= 1e-12 {
            return Err(CoreError::InvalidSpec(
                "Scene3DOptions: lighting direction must be non-zero".into(),
            ));
        }
        Ok(())
    }
}

/// Extensible 3D and multidimensional layer specification attached via [`crate::SeriesSpec::Layer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum LayerSpec {
    /// Indexed 3D triangle mesh layer.
    Mesh(MeshLayer),
    /// Instanced 3D point cloud layer.
    Points(PointsLayer),
    /// 3D scalar volume raymarching layer (`Volume3D`).
    Volume(VolumeLayer),
    /// 3D scalar isosurface layer (`Isosurface3D`).
    Isosurface(IsosurfaceLayer),
    /// 3D/4D image cube viewed through a slice plane (`ImageCube`).
    Cube(ImageCubeLayer),
}

impl LayerSpec {
    /// Canonical lowercase layer kind name (`"mesh"`, `"points"`, `"volume"`, `"isosurface"`, `"cube"`).
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Mesh(_) => "mesh",
            Self::Points(_) => "points",
            Self::Volume(_) => "volume",
            Self::Isosurface(_) => "isosurface",
            Self::Cube(_) => "cube",
        }
    }

    /// Borrow shared [`LayerCommon`] metadata.
    pub fn common(&self) -> &LayerCommon {
        match self {
            Self::Mesh(m) => &m.common,
            Self::Points(p) => &p.common,
            Self::Volume(v) => &v.common,
            Self::Isosurface(i) => &i.common,
            Self::Cube(c) => &c.common,
        }
    }

    /// Mutably borrow shared [`LayerCommon`] metadata.
    pub fn common_mut(&mut self) -> &mut LayerCommon {
        match self {
            Self::Mesh(m) => &mut m.common,
            Self::Points(p) => &mut p.common,
            Self::Volume(v) => &mut v.common,
            Self::Isosurface(i) => &mut i.common,
            Self::Cube(c) => &mut c.common,
        }
    }

    /// Optional legend label for this layer.
    pub fn label(&self) -> Option<&str> {
        self.common().label.as_deref()
    }
    /// Global layer opacity.
    pub fn alpha(&self) -> f32 {
        self.common().alpha
    }
    /// Update the layer's global opacity clamped to `[0.0, 1.0]`.
    pub fn set_alpha(&mut self, alpha: f32) {
        self.common_mut().alpha = alpha.clamp(0.0, 1.0);
    }
    /// Drawing z-order (`0` by default for 3D layers).
    pub fn zorder(&self) -> i32 {
        self.common().zorder
    }

    /// Return `true` for intrinsically 3D layers (`Mesh`, `Points`, `Volume`, `Isosurface`).
    pub fn is_3d(&self) -> bool {
        !matches!(self, Self::Cube(_))
    }

    /// Return the colormap name referenced by this layer, if any.
    pub fn colormap_name(&self) -> Option<&str> {
        match self {
            Self::Mesh(m) => m.color.colormap_name(),
            Self::Points(p) => p.color.colormap_name(),
            Self::Volume(v) => Some(v.map.colormap.as_str()),
            Self::Isosurface(i) => i.color.colormap_name(),
            Self::Cube(c) => Some(c.map.colormap.as_str()),
        }
    }

    /// Construct a [`LegendEntry`] when this layer has a non-empty label.
    pub fn legend_entry(&self) -> Option<LegendEntry> {
        let label = self.label()?.to_string();
        if label.trim().is_empty() {
            return None;
        }
        let cmap_swatch = |name: &str| {
            Colormap::by_name(name)
                .map(|cm| cm.sample(0.6))
                .unwrap_or(Color::from_rgba8(0x21, 0x91, 0x8c, 255))
        };
        let (color, kind) = match self {
            Self::Mesh(m) => (m.color.swatch_color(), LegendSwatchKind::Patch),
            Self::Points(p) => (
                p.color.swatch_color(),
                LegendSwatchKind::Marker {
                    marker: MarkerShape::Circle,
                },
            ),
            Self::Volume(v) => (cmap_swatch(&v.map.colormap), LegendSwatchKind::Patch),
            Self::Isosurface(i) => (i.color.swatch_color(), LegendSwatchKind::Patch),
            Self::Cube(c) => (cmap_swatch(&c.map.colormap), LegendSwatchKind::Patch),
        };
        Some(LegendEntry {
            label,
            color,
            kind,
            markersize: None,
            edgecolor: None,
            hatch: None,
            markerfacecolor: None,
            markeredgewidth: None,
            text_color: None,
            entry_id: None,
            source: None,
        })
    }

    /// Return the 3D data bounding box `([xmin, xmax], [ymin, ymax], [zmin, zmax])` when finite.
    pub fn bounds(&self) -> Option<([f64; 2], [f64; 2], [f64; 2])> {
        match self {
            Self::Mesh(m) => points3_bounds(&m.positions),
            Self::Points(p) => points3_bounds(&p.positions),
            Self::Volume(v) => extent_bounds(v.data.extent),
            Self::Isosurface(i) => extent_bounds(i.data.extent),
            Self::Cube(c) => extent_bounds(c.extent),
        }
    }

    /// Return the 2D display bounds `([xmin, xmax], [ymin, ymax])` for the active cube slice.
    pub fn slice_2d_bounds(&self) -> Option<([f64; 2], [f64; 2])> {
        let Self::Cube(c) = self else { return None };
        let (xb, yb, zb) = extent_bounds(c.extent)?;
        Some(match c.view.axis {
            SliceAxis::Z => (xb, yb),
            SliceAxis::Y => (xb, zb),
            SliceAxis::X => (yb, zb),
        })
    }

    /// Validate array lengths, dimensions, index ranges, extent ordering, and opacity curves.
    pub fn validate(&self) -> Result<(), CoreError> {
        crate::spec::validation::validate_layer(self)
    }

    /// Decode a [`LayerSpec`] from JSON metadata plus raw little-endian binary buffers.
    pub fn from_meta_and_buffers(
        meta_json: &str,
        buffers: &[(&str, &[u8])],
    ) -> Result<Self, CoreError> {
        crate::scene3d::decode_layer_from_buffers(meta_json, buffers)
    }
}

pub(super) fn validate_extent(extent: [f64; 6], ctx: &str) -> Result<(), CoreError> {
    if extent.iter().any(|v| !v.is_finite())
        || extent[0] >= extent[1]
        || extent[2] >= extent[3]
        || extent[4] >= extent[5]
    {
        return Err(CoreError::InvalidSpec(format!(
            "{ctx}: extent {extent:?} must be finite with min < max on every axis"
        )));
    }
    Ok(())
}

fn points3_bounds(pts: &[[f32; 3]]) -> Option<([f64; 2], [f64; 2], [f64; 2])> {
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut zmin, mut zmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y, z] in pts {
        if x.is_finite() && y.is_finite() && z.is_finite() {
            xmin = xmin.min(f64::from(x));
            xmax = xmax.max(f64::from(x));
            ymin = ymin.min(f64::from(y));
            ymax = ymax.max(f64::from(y));
            zmin = zmin.min(f64::from(z));
            zmax = zmax.max(f64::from(z));
        }
    }
    (xmin.is_finite() && ymin.is_finite() && zmin.is_finite()).then_some((
        [xmin, xmax],
        [ymin, ymax],
        [zmin, zmax],
    ))
}

fn extent_bounds(extent: [f64; 6]) -> Option<([f64; 2], [f64; 2], [f64; 2])> {
    extent.iter().all(|v| v.is_finite()).then_some((
        [extent[0].min(extent[1]), extent[0].max(extent[1])],
        [extent[2].min(extent[3]), extent[2].max(extent[3])],
        [extent[4].min(extent[5]), extent[4].max(extent[5])],
    ))
}

fn hash_scalar_grid(values: &[f32], dims: [u32; 3], extent: [f64; 6]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET;
    for d in dims {
        h = (h ^ u64::from(d)).wrapping_mul(FNV_PRIME);
    }
    for e in extent {
        h = (h ^ e.to_bits()).wrapping_mul(FNV_PRIME);
    }
    let (chunks, rem) = values.as_chunks::<2>();
    for pair in chunks {
        let word = u64::from(pair[0].to_bits()) | (u64::from(pair[1].to_bits()) << 32);
        h = (h ^ word).wrapping_mul(FNV_PRIME);
    }
    if let Some(&last) = rem.first() {
        h = (h ^ u64::from(last.to_bits())).wrapping_mul(FNV_PRIME);
    }
    h
}
