use super::*;

/// Step-function interpolation mode for line series.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepMode {
    None,
    Pre,
    Mid,
    Post,
}

impl StepMode {
    /// Parse a step mode name (`""|"none"|"false"|"default"`, `"pre"|"steps-pre"`,
    /// `"mid"|"steps-mid"`, `"post"|"steps"|"steps-post"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "none" | "false" | "default" => Some(Self::None),
            "pre" | "steps-pre" => Some(Self::Pre),
            "mid" | "steps-mid" => Some(Self::Mid),
            "post" | "steps" | "steps-post" => Some(Self::Post),
            _ => None,
        }
    }
}

impl std::str::FromStr for StepMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s).ok_or_else(|| CoreError::InvalidSpec(format!("unknown step mode: {s}")))
    }
}

/// Deserialize a `Vec<f64>` where JSON `null` elements map to `f64::NAN`.
///
/// `serde_json` serializes non-finite `f64` values (`NaN`, `±INFINITY`) as JSON `null`,
/// which standard `Vec<f64>` deserialization rejects. Mapping `null` back to `f64::NAN`
/// restores lossless round-trips for pen-up polyline breaks and masked data values.
/// Note that serialized `±INFINITY` also collapses to `f64::NAN`, which is benign because
/// all layout and render checks guard on `!v.is_finite()`.
pub(crate) fn deserialize_vec_f64_null_as_nan<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct VecF64NullAsNanVisitor;

    impl<'de> serde::de::Visitor<'de> for VecF64NullAsNanVisitor {
        type Value = Vec<f64>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of numbers or nulls")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
            while let Some(v) = seq.next_element::<Option<f64>>()? {
                out.push(v.unwrap_or(f64::NAN));
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(VecF64NullAsNanVisitor)
}

/// Deserialize an `Option<Vec<f64>>` where explicit JSON `null` (or a missing field with
/// `#[serde(default)]`) yields `None`, while a sequence containing `null` elements yields
/// `Some(vec)` with `null` mapped to `f64::NAN`.
///
/// Note that serialized `±INFINITY` also collapses to `f64::NAN`, which is benign because
/// all layout and render checks guard on `!v.is_finite()`.
pub(super) fn deserialize_opt_vec_f64_null_as_nan<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<f64>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct OptVecF64NullAsNanVisitor;

    impl<'de> serde::de::Visitor<'de> for OptVecF64NullAsNanVisitor {
        type Value = Option<Vec<f64>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("null or a sequence of numbers or nulls")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserialize_vec_f64_null_as_nan(deserializer).map(Some)
        }
    }

    deserializer.deserialize_option(OptVecF64NullAsNanVisitor)
}

/// Deserialize a `Vec<[f64; 3]>` where JSON `null` vertex coordinates map to `f64::NAN`.
///
/// Note that serialized `±INFINITY` also collapses to `f64::NAN`, which is benign because
/// all layout and render checks guard on `!v.is_finite()`.
pub(super) fn deserialize_vec_f64_triple_null_as_nan<'de, D>(
    deserializer: D,
) -> Result<Vec<[f64; 3]>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct VecF64TripleNullAsNanVisitor;

    impl<'de> serde::de::Visitor<'de> for VecF64TripleNullAsNanVisitor {
        type Value = Vec<[f64; 3]>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of 3-element coordinate arrays of numbers or nulls")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
            while let Some([a, b, c]) = seq.next_element::<[Option<f64>; 3]>()? {
                out.push([
                    a.unwrap_or(f64::NAN),
                    b.unwrap_or(f64::NAN),
                    c.unwrap_or(f64::NAN),
                ]);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(VecF64TripleNullAsNanVisitor)
}

/// Sample distribution for a single group inside a [`SeriesSpec::BoxPlot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxGroupData {
    /// Optional categorical label rendered along the group axis.
    pub label: Option<String>,
    /// Raw numeric observations summarized into quartiles, whiskers, and fliers.
    #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
    pub values: Vec<f64>,
}

/// Which side(s) of a violin KDE body to draw (`"both"`, `"low"`, or `"high"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ViolinSide {
    #[default]
    Both,
    Low,
    High,
}

impl ViolinSide {
    /// Parse a side string (`"both"|"full"`, `"low"|"left"|"bottom"`, `"high"|"right"|"top"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "both" | "full" => Ok(Self::Both),
            "low" | "left" | "bottom" | "neg" | "negative" => Ok(Self::Low),
            "high" | "right" | "top" | "pos" | "positive" => Ok(Self::High),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid violin side {other:?}; expected 'both', 'low', or 'high'"
            ))),
        }
    }
}

/// Sample distribution for a single group inside a [`SeriesSpec::ViolinPlot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViolinGroupData {
    /// Optional categorical label rendered along the group axis.
    pub label: Option<String>,
    /// Raw numeric observations used to estimate the kernel density profile.
    #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
    pub values: Vec<f64>,
}

/// Resampling filter applied when displaying 2D raster images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Interpolation {
    Nearest,
    Bilinear,
}

impl Interpolation {
    /// Parse an image interpolation mode (`"nearest"|"none"`, `"bilinear"|"linear"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "nearest" | "none" => Some(Self::Nearest),
            "bilinear" | "linear" => Some(Self::Bilinear),
            _ => None,
        }
    }
}

impl std::str::FromStr for Interpolation {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown interpolation: {s}")))
    }
}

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

impl SeriesSpec {
    /// Return the series legend label, if one was specified.
    pub fn label(&self) -> Option<&str> {
        match self {
            Self::Line { label, .. }
            | Self::Scatter { label, .. }
            | Self::Bar { label, .. }
            | Self::Histogram { label, .. }
            | Self::BoxPlot { label, .. }
            | Self::ViolinPlot { label, .. }
            | Self::FillBetween { label, .. }
            | Self::ErrorBar { label, .. }
            | Self::Image { label, .. }
            | Self::GeoRaster { label, .. }
            | Self::QuadMesh { label, .. }
            | Self::GeoMesh { label, .. }
            | Self::Contour { label, .. }
            | Self::Quiver { label, .. }
            | Self::Surface3D { label, .. }
            | Self::Scatter3D { label, .. }
            | Self::Line3D { label, .. }
            | Self::Mesh3D { label, .. }
            | Self::HexBin { label, .. }
            | Self::Stem { label, .. }
            | Self::StreamPlot { label, .. }
            | Self::Barbs { label, .. }
            | Self::TriColor { label, .. }
            | Self::TriContour { label, .. }
            | Self::DisplayList { label, .. } => label.as_deref(),
            Self::Layer(l) => l.label(),
            Self::Pie { .. } => None,
        }
    }

    /// Construct an automatic [`LegendEntry`] representing this series, if labeled.
    pub fn legend_entry(&self) -> Option<LegendEntry> {
        let label = self.label()?.to_string();
        match self {
            Self::Line {
                color,
                linewidth,
                linestyle,
                marker,
                markersize,
                markerfacecolor,
                markeredgecolor,
                markeredgewidth,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    marker: *marker,
                },
                markersize: if *marker != MarkerShape::None {
                    Some(*markersize)
                } else {
                    None
                },
                edgecolor: *markeredgecolor,
                markerfacecolor: *markerfacecolor,
                markeredgewidth: *markeredgewidth,
                hatch: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Scatter {
                color,
                marker,
                sizes,
                edgecolor,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker { marker: *marker },
                markersize: sizes
                    .first()
                    .copied()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(f64::sqrt),
                edgecolor: *edgecolor,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Bar {
                color,
                edgecolor,
                hatch,
                ..
            }
            | Self::Histogram {
                color,
                edgecolor,
                hatch,
                ..
            }
            | Self::FillBetween {
                color,
                edgecolor,
                hatch,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: *edgecolor,
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::BoxPlot {
                color,
                edgecolor,
                hatch,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: Some(*edgecolor),
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::ViolinPlot {
                color, edgecolor, ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: Some(*edgecolor),
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::ErrorBar {
                color,
                linewidth,
                marker,
                markersize,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: *marker,
                },
                markersize: if *marker != MarkerShape::None {
                    Some(*markersize)
                } else {
                    None
                },
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Stem {
                line_color,
                linewidth,
                markersize,
                ..
            } => Some(LegendEntry {
                label,
                color: *line_color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::Circle,
                },
                markersize: Some(*markersize),
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::StreamPlot {
                color,
                colormap,
                linewidth,
                ..
            } => {
                let resolved_color = color.unwrap_or_else(|| {
                    colormap
                        .as_deref()
                        .and_then(|name| Colormap::by_name(name).ok())
                        .map(|cm| cm.sample(0.5))
                        .unwrap_or(Color::BLACK)
                });
                Some(LegendEntry {
                    label,
                    color: resolved_color,
                    kind: LegendSwatchKind::Line {
                        linewidth: *linewidth,
                        linestyle: LineStyle::Solid,
                        marker: MarkerShape::None,
                    },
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
            Self::Quiver {
                color, linewidth, ..
            }
            | Self::Line3D {
                color, linewidth, ..
            }
            | Self::Barbs {
                color, linewidth, ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Scatter3D { color, .. } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker {
                    marker: MarkerShape::Circle,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Mesh3D { face_color, .. } => Some(LegendEntry {
                label,
                color: *face_color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::GeoRaster { colormap, .. } => {
                if label.trim().is_empty() {
                    return None;
                }
                let color = Colormap::by_name(colormap)
                    .map(|cm| cm.sample(0.65))
                    .unwrap_or(Color::from_rgba8(0x21, 0x91, 0x8c, 255));
                Some(LegendEntry {
                    label,
                    color,
                    kind: LegendSwatchKind::Patch,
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
            Self::DisplayList { legend_color, .. } => {
                if label.trim().is_empty() {
                    return None;
                }
                Some(LegendEntry {
                    label,
                    color: legend_color.unwrap_or(Color::BLACK),
                    kind: LegendSwatchKind::Patch,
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
            Self::Layer(l) => l.legend_entry(),
            Self::Image { .. }
            | Self::QuadMesh { .. }
            | Self::GeoMesh { .. }
            | Self::Contour { .. }
            | Self::Surface3D { .. }
            | Self::HexBin { .. }
            | Self::Pie { .. }
            | Self::TriColor { .. }
            | Self::TriContour { .. } => None,
        }
    }
}
