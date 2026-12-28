use super::super::*;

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
pub(in crate::spec::series) fn deserialize_opt_vec_f64_null_as_nan<'de, D>(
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
pub(in crate::spec::series) fn deserialize_vec_f64_triple_null_as_nan<'de, D>(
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
