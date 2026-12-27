mod axes;
mod figure;
mod guides;
mod interactive;
mod layer;
mod patches;
mod schema;
mod series;
#[cfg(test)]
mod tests;
mod validation;

pub use axes::*;
pub use figure::*;
pub use guides::*;
pub use interactive::*;
pub use layer::*;
pub use patches::*;
pub use schema::*;
pub use series::*;
use validation::*;

use crate::CoreError;
use crate::camera::Camera3D;
use crate::norm::ColorNorm;
use crate::scale::ScaleKind;
use crate::ticks::{FormatterSpec, LocatorSpec};
use plotato_style::{
    Color, ColorCycle, Colormap, FontWeight, HatchPattern, LineCap, LineStyle, MarkerShape,
    SpineVisibility, TextAlign, TextVAlign, Theme, TickDirection,
};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

pub use plotato_geo::{
    CelestialFrame, GeoLabelSide, GeoLabelSides, GeoProjection, InputCrs, WcsBeamSpec,
    WcsOverlaySpec, WcsProjection, WcsScalebarSpec, WcsSip, WcsSpec, WcsTickFormat,
    format_angular_length, format_dec_sexagesimal, format_ra_sexagesimal,
    transform_celestial_frame,
};

/// Controls how text labels, titles, and annotations are interpreted and rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TextMode {
    /// Default Plotato LaTeX-style `$...$` mathtext parsing.
    #[default]
    MathText,
    /// Verbatim valid Typst markup for labels, titles, annotations, etc.
    Typst,
    /// Literal text without `$...$` math parsing.
    Plain,
}

fn is_default_text_mode(mode: &TextMode) -> bool {
    *mode == TextMode::MathText
}

impl TextMode {
    /// Canonical lowercase name (`"mathtext"`, `"typst"`, or `"plain"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MathText => "mathtext",
            Self::Typst => "typst",
            Self::Plain => "plain",
        }
    }
}

impl std::fmt::Display for TextMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<TextMode> for plotato_style::TextMetricsMode {
    #[inline]
    fn from(mode: TextMode) -> Self {
        match mode {
            TextMode::MathText => Self::MathText,
            TextMode::Typst => Self::Typst,
            TextMode::Plain => Self::Plain,
        }
    }
}

impl std::str::FromStr for TextMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mathtext" | "math" | "latex" | "default" => Ok(Self::MathText),
            "typst" | "typ" => Ok(Self::Typst),
            "plain" | "raw" | "literal" | "none" => Ok(Self::Plain),
            other => Err(CoreError::InvalidSpec(format!(
                "unknown text_mode '{other}'; expected 'mathtext', 'typst', or 'plain'"
            ))),
        }
    }
}
