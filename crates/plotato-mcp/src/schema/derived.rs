//! Auto-derived schema metadata backed directly by `plotato-core`, `plotato-style`,
//! and `plotato-layout` registries and enum definitions.
//!
//! Compile-time exhaustive matches guarantee that adding a new variant to
//! [`SeriesSpec`], [`ScaleKind`], [`PaintCmd`], or [`GeoProjection`] triggers a
//! build failure until reflected here. Unit tests additionally verify
//! `#[non_exhaustive]` enums ([`LayerSpec`] and [`ControlSpec`]) against their
//! definitions in `plotato-core`.

use plotato::GeoProjection;
use plotato_core::{
    ControlSpec, DisplayList, LayerSpec as CoreLayerSpec, PaintCmd, ScaleKind, SeriesSpec,
};
use serde_json::{Value, json};

/// Compact schema descriptor for an enum variant.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VariantDescriptor {
    pub(crate) name: &'static str,
    pub(crate) key_fields: &'static [&'static str],
    pub(crate) summary: &'static str,
}

/// Compact schema descriptor for an axis scale variant.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScaleDescriptor {
    pub(crate) name: &'static str,
    pub(crate) domain: &'static str,
}

macro_rules! vd {
    ($name:expr, [$($field:expr),* $(,)?], $summary:expr) => {
        VariantDescriptor {
            name: $name,
            key_fields: &[$($field),*],
            summary: $summary,
        }
    };
}

/// Compile-time exhaustive variant name mapping for [`SeriesSpec`].
pub fn series_variant_name(spec: &SeriesSpec) -> &'static str {
    match spec {
        SeriesSpec::Line { .. } => "Line",
        SeriesSpec::Scatter { .. } => "Scatter",
        SeriesSpec::Bar { .. } => "Bar",
        SeriesSpec::Histogram { .. } => "Histogram",
        SeriesSpec::BoxPlot { .. } => "BoxPlot",
        SeriesSpec::ViolinPlot { .. } => "ViolinPlot",
        SeriesSpec::FillBetween { .. } => "FillBetween",
        SeriesSpec::ErrorBar { .. } => "ErrorBar",
        SeriesSpec::Image { .. } => "Image",
        SeriesSpec::GeoRaster { .. } => "GeoRaster",
        SeriesSpec::QuadMesh { .. } => "QuadMesh",
        SeriesSpec::GeoMesh { .. } => "GeoMesh",
        SeriesSpec::Contour { .. } => "Contour",
        SeriesSpec::Quiver { .. } => "Quiver",
        SeriesSpec::Surface3D { .. } => "Surface3D",
        SeriesSpec::Scatter3D { .. } => "Scatter3D",
        SeriesSpec::Line3D { .. } => "Line3D",
        SeriesSpec::Mesh3D { .. } => "Mesh3D",
        SeriesSpec::HexBin { .. } => "HexBin",
        SeriesSpec::Stem { .. } => "Stem",
        SeriesSpec::Pie { .. } => "Pie",
        SeriesSpec::StreamPlot { .. } => "StreamPlot",
        SeriesSpec::Barbs { .. } => "Barbs",
        SeriesSpec::TriColor { .. } => "TriColor",
        SeriesSpec::TriContour { .. } => "TriContour",
        SeriesSpec::DisplayList { .. } => "DisplayList",
        SeriesSpec::Layer(_) => "Layer",
    }
}

/// Compile-time exhaustive variant name mapping for [`ScaleKind`].
pub fn scale_variant_name(scale: &ScaleKind) -> &'static str {
    match scale {
        ScaleKind::Linear => "Linear",
        ScaleKind::Log { .. } => "Log",
        ScaleKind::Symlog { .. } => "Symlog",
        ScaleKind::Categorical(_) => "Categorical",
        ScaleKind::DateTime => "DateTime",
        ScaleKind::Logit => "Logit",
        ScaleKind::Power { .. } => "Power",
        ScaleKind::Inverse => "Inverse",
        ScaleKind::SineLat => "SineLat",
        ScaleKind::MercatorLat { .. } => "MercatorLat",
        ScaleKind::Exp { .. } => "Exp",
        ScaleKind::Cutoff { .. } => "Cutoff",
        ScaleKind::Asinh { .. } => "Asinh",
        ScaleKind::Logicle { .. } => "Logicle",
    }
}

/// Compile-time exhaustive variant name mapping for [`PaintCmd`].
pub fn paint_cmd_variant_name(cmd: &PaintCmd) -> &'static str {
    match cmd {
        PaintCmd::Polyline { .. } => "Polyline",
        PaintCmd::Polygon { .. } => "Polygon",
        PaintCmd::Circle { .. } => "Circle",
        PaintCmd::Arc { .. } => "Arc",
        PaintCmd::Wedge { .. } => "Wedge",
        PaintCmd::Rect { .. } => "Rect",
        PaintCmd::Text { .. } => "Text",
        PaintCmd::Path { .. } => "Path",
        PaintCmd::Raster { .. } => "Raster",
        PaintCmd::PushClip { .. } => "PushClip",
        PaintCmd::PopClip => "PopClip",
        PaintCmd::Group { .. } => "Group",
    }
}

/// Canonical kind name mapping for [`CoreLayerSpec`] (`#[non_exhaustive]`).
pub fn layer_variant_name(layer: &CoreLayerSpec) -> &'static str {
    match layer {
        CoreLayerSpec::Mesh(_) => "mesh",
        CoreLayerSpec::Points(_) => "points",
        CoreLayerSpec::Volume(_) => "volume",
        CoreLayerSpec::Isosurface(_) => "isosurface",
        CoreLayerSpec::Cube(_) => "cube",
        other => other.kind_name(),
    }
}

/// Canonical kind name mapping for [`ControlSpec`] (`#[non_exhaustive]`).
pub fn control_variant_name(ctrl: &ControlSpec) -> &'static str {
    match ctrl {
        ControlSpec::Slider { .. } => "slider",
        ControlSpec::Toggle { .. } => "toggle",
        ControlSpec::Dropdown { .. } => "dropdown",
        ControlSpec::Custom { .. } => "custom",
        _ => "unknown",
    }
}

/// Compile-time exhaustive check over every [`GeoProjection`] enum variant.
pub fn geo_projection_variant_name(proj: &GeoProjection) -> &'static str {
    match proj {
        GeoProjection::PlateCarree => "plate_carree",
        GeoProjection::Mercator => "mercator",
        GeoProjection::Robinson => "robinson",
        GeoProjection::Mollweide => "mollweide",
        GeoProjection::Orthographic { .. } => "orthographic",
        GeoProjection::EqualEarth => "equal_earth",
        GeoProjection::Hammer => "hammer",
        GeoProjection::Aitoff => "aitoff",
        GeoProjection::Sinusoidal => "sinusoidal",
        GeoProjection::EckertIV => "eckert_iv",
        GeoProjection::NorthPolarStereo { .. } => "north_polar_stereo",
        GeoProjection::SouthPolarStereo { .. } => "south_polar_stereo",
        GeoProjection::KavrayskiyVII { .. } => "kavrayskiy_vii",
        GeoProjection::WinkelTripel { .. } => "winkel_tripel",
        GeoProjection::NorthPolarAeqd { .. } => "north_polar_azimuthal_equidistant",
        GeoProjection::SouthPolarAeqd { .. } => "south_polar_azimuthal_equidistant",
        GeoProjection::NorthPolarLaea { .. } => "north_polar_lambert_azimuthal_equal_area",
        GeoProjection::SouthPolarLaea { .. } => "south_polar_lambert_azimuthal_equal_area",
        GeoProjection::NorthPolarGnomonic { .. } => "north_polar_gnomonic",
        GeoProjection::SouthPolarGnomonic { .. } => "south_polar_gnomonic",
        GeoProjection::LambertConformal { .. } => "lambert_conformal",
        GeoProjection::AlbersEqualArea { .. } => "albers_equal_area",
        GeoProjection::LambertAzimuthalEqualArea { .. } => "lambert_azimuthal_equal_area",
        GeoProjection::AzimuthalEquidistant { .. } => "azimuthal_equidistant",
        GeoProjection::Stereographic { .. } => "stereographic",
        GeoProjection::Gnomonic { .. } => "gnomonic",
        GeoProjection::TransverseMercator { .. } => "transverse_mercator",
        GeoProjection::Miller { .. } => "miller",
        GeoProjection::EquidistantConic { .. } => "equidistant_conic",
        GeoProjection::Geostationary { .. } => "geostationary",
        GeoProjection::RotatedPole { .. } => "rotated_pole",
        GeoProjection::InterruptedGoodeHomolosine { .. } => "interrupted_goode_homolosine",
        GeoProjection::UTM { .. } => "utm",
        GeoProjection::NearsidePerspective { .. } => "nearside_perspective",
        GeoProjection::EckertI { .. } => "eckert_i",
        GeoProjection::EckertII { .. } => "eckert_ii",
        GeoProjection::EckertIII { .. } => "eckert_iii",
        GeoProjection::EckertV { .. } => "eckert_v",
        GeoProjection::EckertVI { .. } => "eckert_vi",
        GeoProjection::Cassini { .. } => "cassini",
        GeoProjection::Polyconic { .. } => "polyconic",
        GeoProjection::CylindricalEqualArea { .. } => "cylindrical_equal_area",
        GeoProjection::Healpix { .. } => "healpix",
        GeoProjection::Spilhaus => "spilhaus",
        GeoProjection::ObliqueMercator { .. } => "oblique_mercator",
        GeoProjection::NaturalEarth { .. } => "natural_earth",
        GeoProjection::NaturalEarthII { .. } => "natural_earth2",
        GeoProjection::WagnerIV { .. } => "wagner4",
        GeoProjection::WagnerVII { .. } => "wagner7",
        GeoProjection::Bonne { .. } => "bonne",
        GeoProjection::TwoPointEquidistant { .. } => "two_point_equidistant",
    }
}

/// Canonical descriptors for all 27 [`SeriesSpec`] variants.
#[rustfmt::skip]
pub(crate) const SERIES_VARIANTS: &[VariantDescriptor] = &[
    vd!("Line", ["x", "y", "label", "color", "linewidth", "linestyle", "dash_pattern", "dash_offset", "capstyle", "marker", "markersize", "markerfacecolor", "markeredgecolor", "markeredgewidth", "alpha", "step", "zorder", "bounds_override", "exclude_from_bounds"], "2D line or step curve with optional markers and custom dashes"),
    vd!("Scatter", ["x", "y", "sizes", "color", "c_values", "colormap", "vmin", "vmax", "marker", "edgecolor", "edgewidth", "alpha", "label", "zorder"], "2D scatter points with per-point sizes and optional scalar colormap"),
    vd!("Bar", ["positions", "heights", "bottoms", "width", "horizontal", "color", "edgecolor", "edgewidth", "alpha", "label", "category_labels", "hatch", "zorder"], "Vertical or horizontal bar chart with optional stacking and hatching"),
    vd!("Histogram", ["values", "bins", "range", "density", "cumulative", "horizontal", "color", "edgecolor", "alpha", "label", "hatch", "zorder"], "1D binned frequency or density histogram"),
    vd!("BoxPlot", ["groups", "positions", "width", "horizontal", "show_fliers", "show_means", "color", "edgecolor", "alpha", "label", "hatch", "zorder"], "Tukey box-and-whisker distribution summary"),
    vd!("ViolinPlot", ["groups", "positions", "width", "horizontal", "side", "show_box", "show_median", "color", "edgecolor", "alpha", "label", "zorder"], "Kernel density violin distribution (both, left, or right half)"),
    vd!("FillBetween", ["x", "y1", "y2", "color", "alpha", "edgecolor", "edgewidth", "label", "hatch", "zorder"], "Shaded confidence band or area between y1 and y2"),
    vd!("ErrorBar", ["x", "y", "xerr", "yerr", "xerr_low", "yerr_low", "color", "ecolor", "linewidth", "elinewidth", "capsize", "capthick", "marker", "markersize", "alpha", "label", "zorder"], "Symmetric or asymmetric X/Y error bars with optional markers"),
    vd!("Image", ["data", "nrows", "ncols", "extent", "colormap", "vmin", "vmax", "origin_lower", "interpolation", "alpha", "label", "zorder"], "Regular 2D scalar image or heatmap"),
    vd!("GeoRaster", ["values", "rgba", "nrows", "ncols", "x_bounds", "y_bounds", "colormap", "vmin", "vmax", "interpolation", "alpha", "label", "zorder", "source_crs", "affine"], "Pre-reprojected geospatial scalar or RGBA raster (also used by datashade)"),
    vd!("QuadMesh", ["x_edges", "y_edges", "z", "nrows", "ncols", "colormap", "vmin", "vmax", "alpha", "edgecolor", "linewidth", "label", "zorder"], "Rectilinear or 2D curvilinear quadrilateral mesh (pcolormesh)"),
    vd!("GeoMesh", ["lons", "lats", "cell_offsets", "values", "colormap", "vmin", "vmax", "alpha", "edgecolor", "linewidth", "label", "zorder"], "Unstructured spherical CSR polygon mesh (HEALPix, ICON, MPAS, H3)"),
    vd!("Contour", ["x", "y", "z", "nrows", "ncols", "levels", "filled", "extend", "colormap", "vmin", "vmax", "linewidth", "linewidths", "linestyles", "alpha", "label", "zorder"], "Line or filled 2D isoline contours on a regular grid"),
    vd!("Quiver", ["x", "y", "u", "v", "color", "scale", "linewidth", "head_length", "head_width", "alpha", "label", "zorder"], "2D vector arrow field"),
    vd!("Surface3D", ["x", "y", "z", "nrows", "ncols", "colormap", "vmin", "vmax", "wireframe", "alpha", "label", "vertex_colors"], "3D gridded height surface with optional draped vertex colors"),
    vd!("Scatter3D", ["x", "y", "z", "sizes", "color", "c_values", "colormap", "vmin", "vmax", "alpha", "label"], "3D scatter points"),
    vd!("Line3D", ["x", "y", "z", "color", "linewidth", "alpha", "label"], "3D polyline curve"),
    vd!("Mesh3D", ["vertices", "indices", "vertex_colors", "face_color", "alpha", "label"], "Legacy indexed 3D triangle mesh"),
    vd!("HexBin", ["x", "y", "gridsize", "colormap", "vmin", "vmax", "norm", "alpha", "label", "zorder"], "Hexagonal 2D density binning"),
    vd!("Stem", ["x", "y", "baseline", "line_color", "marker_color", "linewidth", "markersize", "alpha", "label", "zorder"], "Discrete stem / lollipop plot"),
    vd!("Pie", ["values", "labels", "colors", "explode", "start_angle_deg", "show_pct", "alpha", "zorder"], "Circular proportional wedge chart"),
    vd!("StreamPlot", ["x", "y", "u", "v", "nrows", "ncols", "density", "density_y", "color", "colormap", "linewidth", "arrow_size", "alpha", "label", "zorder", "vmin", "vmax", "linewidth_range", "linewidth_field"], "2D/spherical streamline integral curves"),
    vd!("Barbs", ["x", "y", "u", "v", "color", "length_pt", "linewidth", "alpha", "label", "zorder", "increments", "flip_barb", "c_values", "colormap", "vmin", "vmax"], "Meteorological WMO wind barbs with optional scalar coloring"),
    vd!("TriColor", ["x", "y", "z", "triangles", "colormap", "vmin", "vmax", "edgecolor", "edgewidth", "alpha", "label", "zorder"], "Unstructured Delaunay or explicit triangle pseudocolor mesh"),
    vd!("TriContour", ["x", "y", "z", "triangles", "levels", "filled", "colormap", "vmin", "vmax", "linewidth", "alpha", "label", "zorder"], "Unstructured triangular line or filled contours"),
    vd!("DisplayList", ["display_list", "label", "legend_color", "zorder"], "Backend-agnostic 2D PaintCmd display list (custom recipes & plugins)"),
    vd!("Layer", ["kind", "positions", "indices", "normals", "color", "shading", "wireframe", "common"], "Unified GPU 3D & multidimensional LayerSpec (mesh, points, volume, isosurface, cube)"),
];

/// Canonical descriptors for all [`CoreLayerSpec`] variants (`kind` tag).
#[rustfmt::skip]
pub(crate) const LAYER_VARIANTS: &[VariantDescriptor] = &[
    vd!("mesh", ["positions", "indices", "normals", "color", "shading", "wireframe", "common"], "Indexed 3D triangle mesh with flat/smooth/PBR shading and optional wireframe"),
    vd!("points", ["positions", "color", "radius_pt", "radii_pt", "common"], "Instanced 3D point cloud with scalar colormap or per-point radii"),
    vd!("volume", ["data", "map", "opacity", "mode", "quality", "common"], "3D scalar volume raymarching (MIP, Alpha, MinIP, Additive) with transfer function"),
    vd!("isosurface", ["data", "levels", "color", "shading", "common"], "3D scalar field isosurface extraction via marching cubes"),
    vd!("cube", ["data", "dims", "extent", "view", "map", "interpolation", "common"], "3D/4D image cube sliced along X/Y/Z axis with interactive slice index"),
];

/// Canonical descriptors for all [`ControlSpec`] variants (`kind` tag).
#[rustfmt::skip]
pub(crate) const CONTROL_VARIANTS: &[VariantDescriptor] = &[
    vd!("slider", ["id", "label", "min", "max", "step", "value", "unit", "format", "play", "bindings", "throttle_ms", "host_callback"], "Continuous/stepped numeric slider with optional play/pause/loop transport"),
    vd!("toggle", ["id", "label", "value", "bindings", "host_callback"], "Boolean checkbox/switch controlling visibility, overlays, or reactive bindings"),
    vd!("dropdown", ["id", "label", "options", "selected", "bindings", "host_callback"], "Discrete option selector bound to patch templates or host callbacks"),
    vd!("custom", ["id", "label", "plugin_kind", "value", "config", "bindings", "host_callback"], "Forward-compatible plugin extension control with arbitrary JSON value/config"),
];

/// Canonical descriptors for all 12 [`PaintCmd`] variants.
#[rustfmt::skip]
pub(crate) const PAINT_CMD_VARIANTS: &[VariantDescriptor] = &[
    vd!("Polyline", ["points", "stroke", "closed", "space"], "Open or closed stroked polyline (NaN breaks subpaths)"),
    vd!("Polygon", ["exterior", "holes", "fill", "stroke", "space"], "Filled and/or stroked polygon with optional interior holes and hatch"),
    vd!("Circle", ["cx", "cy", "radius", "fill", "stroke", "space"], "Circle or filled disc"),
    vd!("Arc", ["cx", "cy", "radius", "start_deg", "end_deg", "stroke", "space"], "Open circular arc swept CCW from +x in degrees"),
    vd!("Wedge", ["cx", "cy", "radius", "inner_radius", "start_deg", "end_deg", "fill", "stroke", "space"], "Solid sector or annular wedge"),
    vd!("Rect", ["rect", "fill", "stroke", "space"], "Axis-aligned rectangle {x, y, width, height}"),
    vd!("Text", ["x", "y", "text", "style", "space"], "Positioned plain or mathtext label"),
    vd!("Path", ["segments", "fill", "fill_rule", "stroke", "space"], "General vector path with lines and quadratic/cubic Beziers"),
    vd!("Raster", ["rect", "width", "height", "rgba", "alpha", "interpolation", "rotation_deg", "space"], "Inline straight-alpha RGBA8 raster"),
    vd!("PushClip", ["rect", "space"], "Push rectangular clip region (must pair with PopClip)"),
    vd!("PopClip", [], "Pop most recent clip region"),
    vd!("Group", ["id", "zorder", "clip_on", "opacity", "rotation_deg", "pivot", "commands"], "Logical command group with optional id, zorder, clip flag, isolated opacity, and rotation"),
];

/// Canonical descriptors for all 14 [`ScaleKind`] variants.
#[rustfmt::skip]
pub(crate) const SCALE_VARIANTS: &[ScaleDescriptor] = &[
    ScaleDescriptor { name: "Linear", domain: "(-inf, +inf)" },
    ScaleDescriptor { name: "Log", domain: "(0, +inf)" },
    ScaleDescriptor { name: "Symlog", domain: "(-inf, +inf)" },
    ScaleDescriptor { name: "Categorical", domain: "discrete" },
    ScaleDescriptor { name: "DateTime", domain: "Unix timestamps in UTC seconds" },
    ScaleDescriptor { name: "Logit", domain: "(0, 1)" },
    ScaleDescriptor { name: "Power", domain: "(-inf, +inf)" },
    ScaleDescriptor { name: "Inverse", domain: "(0, +inf)" },
    ScaleDescriptor { name: "SineLat", domain: "[-90, 90] deg" },
    ScaleDescriptor { name: "MercatorLat", domain: "(-thresh, +thresh) deg" },
    ScaleDescriptor { name: "Exp", domain: "(-inf, +inf)" },
    ScaleDescriptor { name: "Cutoff", domain: "piecewise" },
    ScaleDescriptor { name: "Asinh", domain: "(-inf, +inf)" },
    ScaleDescriptor { name: "Logicle", domain: "biexponential flow cytometry" },
];

/// Build the `layers` schema topic directly from [`LAYER_VARIANTS`].
pub(crate) fn topic_layers() -> Value {
    let variants: Vec<Value> = LAYER_VARIANTS
        .iter()
        .map(|v| json!({"kind": v.name, "fields": v.key_fields, "summary": v.summary}))
        .collect();
    json!({
        "topic": "layers",
        "encoding": "SeriesSpec::Layer(LayerSpec) with internal serde tag `kind`",
        "count": variants.len(),
        "variants": variants,
        "notes": [
            "Use AxesProjection::ThreeD for mesh, points, volume, and isosurface layers.",
            "Cube layers render 2D axis-aligned slices in Cartesian2D axes and can be driven by a Slider control.",
            "Large float/index buffers serialize as base64 little-endian f32/u32 or JSON number arrays."
        ]
    })
}

/// Build the `controls` schema topic directly from [`CONTROL_VARIANTS`].
pub(crate) fn topic_controls() -> Value {
    let variants: Vec<Value> = CONTROL_VARIANTS
        .iter()
        .map(|v| json!({"kind": v.name, "fields": v.key_fields, "summary": v.summary}))
        .collect();
    json!({
        "topic": "controls",
        "encoding": "FigureSpec.interactive.controls: ControlSpec with internal serde tag `kind`",
        "count": variants.len(),
        "variants": variants,
        "layout_docks": ["bottom", "top", "left", "right"],
        "linking": ["axis_links (AxisLinkSpec: X/Y/Both)", "camera_links (CameraLinkSpec: 3D orbit sync)"],
        "notes": [
            "Controls bind declaratively via ControlBinding (patch templates, slice index, opacity, visibility, camera).",
            "Export with fmt='html' or 'embed' to obtain zero-dependency interactive HTML5 controls."
        ]
    })
}

/// Build the `display_list` schema topic directly from [`PAINT_CMD_VARIANTS`].
pub(crate) fn topic_display_list() -> Value {
    let commands: Vec<Value> = PAINT_CMD_VARIANTS
        .iter()
        .map(|v| json!({"command": v.name, "fields": v.key_fields, "summary": v.summary}))
        .collect();
    let mut dl_builder = DisplayList::builder();
    dl_builder
        .rect(
            0.1,
            0.1,
            0.8,
            0.8,
            Some(plotato_core::FillStyle::solid(
                plotato_style::Color::from_srgb_u8(0x00, 0x72, 0xb2),
            )),
            None,
        )
        .text(0.5, 0.5, "Recipe Layer", plotato_core::TextStyle::default());
    let sample_dl = dl_builder.build();
    json!({
        "topic": "display_list",
        "encoding": "DisplayList { commands: Vec<PaintCmd>, bounds_override?, exclude_from_bounds?, clip_on?, tight_bounds? }",
        "coord_spaces": ["Data", "AxesFraction", "PointsOffsetFromData { x, y }", "PointsOffsetFromAxesFraction { x, y }"],
        "count": commands.len(),
        "commands": commands,
        "exec_usage": "Pass `display_list` directly to plotato_exec (standalone or combined with spec/figure_id + optional axes_id).",
        "example": serde_json::to_value(&sample_dl).unwrap_or_else(|_| json!({}))
    })
}

/// Return all canonical projection names derived directly from [`GeoProjection::builtin_names`].
pub(crate) fn derived_geo_projection_names() -> &'static [&'static str] {
    GeoProjection::builtin_names()
}
