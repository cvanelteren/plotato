//! Pure-Rust sanitized SVG vector parser and [`crate::DisplayList`] compiler.
//!
//! Converts inline SVG markup into true vector [`crate::PaintCmd::Path`] primitives so placed
//! icons and diagrams render as native vector paths in SVG and PDF (`krilla`), and as crisp
//! DPI-scaled vector geometry in CPU/WGPU PNG and interactive HTML embeds.

mod color;
mod compile;
mod path_data;
mod xml;

#[cfg(test)]
mod tests;

pub use compile::compile_svg_to_display_list;
pub use xml::{
    MAX_SVG_BYTES, MAX_SVG_DEPTH, MAX_SVG_ELEMENTS, ParsedSvg, SvgNode, parse_and_sanitize_svg,
};

use crate::CoreError;
use crate::display_list::CoordSpace;
use plotato_style::Color;

/// Anchor alignment point for point-sized SVG and image overlays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvgAnchor {
    #[default]
    Center,
    LowerLeft,
    LowerRight,
    UpperLeft,
    UpperRight,
    CenterLeft,
    CenterRight,
    LowerCenter,
    UpperCenter,
}

impl SvgAnchor {
    /// Parse Matplotlib/UltraPlot-style anchor names (`"center"`, `"lower left"`, `"ur"`, etc.).
    pub fn parse(raw: &str) -> Result<Self, CoreError> {
        let norm: String = raw
            .trim()
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c == '_' || c == '-' { ' ' } else { c })
            .collect();
        let compact = norm.split_whitespace().collect::<Vec<_>>().join(" ");
        match compact.as_str() {
            "center" | "centre" | "c" => Ok(Self::Center),
            "lower left" | "bottom left" | "ll" | "bl" | "sw" => Ok(Self::LowerLeft),
            "lower right" | "bottom right" | "lr" | "br" | "se" => Ok(Self::LowerRight),
            "upper left" | "top left" | "ul" | "tl" | "nw" => Ok(Self::UpperLeft),
            "upper right" | "top right" | "ur" | "tr" | "ne" => Ok(Self::UpperRight),
            "center left" | "centre left" | "middle left" | "left" | "cl" | "w" => {
                Ok(Self::CenterLeft)
            }
            "center right" | "centre right" | "middle right" | "right" | "cr" | "e" => {
                Ok(Self::CenterRight)
            }
            "lower center" | "lower centre" | "bottom center" | "bottom" | "lc" | "bc" | "s" => {
                Ok(Self::LowerCenter)
            }
            "upper center" | "upper centre" | "top center" | "top" | "uc" | "tc" | "n" => {
                Ok(Self::UpperCenter)
            }
            _ => Err(CoreError::InvalidSpec(format!(
                "unknown anchor {raw:?}; expected 'center', 'lower left', 'upper right', etc."
            ))),
        }
    }

    /// Fractional anchor position `(ax, ay)` in `[0, 1]^2` (`0` = left/bottom, `1` = right/top).
    pub const fn fractions(self) -> (f64, f64) {
        match self {
            Self::Center => (0.5, 0.5),
            Self::LowerLeft => (0.0, 0.0),
            Self::LowerRight => (1.0, 0.0),
            Self::UpperLeft => (0.0, 1.0),
            Self::UpperRight => (1.0, 1.0),
            Self::CenterLeft => (0.0, 0.5),
            Self::CenterRight => (1.0, 0.5),
            Self::LowerCenter => (0.5, 0.0),
            Self::UpperCenter => (0.5, 1.0),
        }
    }
}

/// Anchor coordinate frame for point-sized SVG placement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SvgAnchorSpace {
    #[default]
    Data,
    AxesFraction,
}

/// Target placement mode for compiling an SVG into a [`crate::DisplayList`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SvgPlacement {
    /// Point-sized placement anchored at `(x, y)` in data or axes-fraction space.
    Anchored {
        x: f64,
        y: f64,
        space: SvgAnchorSpace,
        size_pt: Option<f64>,
        width_pt: Option<f64>,
        height_pt: Option<f64>,
        anchor: SvgAnchor,
    },
    /// Bounding-box placement spanning `(xmin, xmax, ymin, ymax)` in `space`.
    Extent {
        xmin: f64,
        xmax: f64,
        ymin: f64,
        ymax: f64,
        space: CoordSpace,
        reference_size_pt: f64,
    },
}

/// Compilation options controlling tinting, opacity, rotation, clipping, and bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvgOptions {
    pub placement: SvgPlacement,
    pub color: Option<Color>,
    pub alpha: f32,
    pub rotation_deg: f64,
    pub clip_on: bool,
    pub exclude_from_bounds: bool,
}

impl SvgOptions {
    /// Default options for anchored placement at `(x, y)` with `size_pt` points.
    pub fn anchored(x: f64, y: f64, space: SvgAnchorSpace, size_pt: f64) -> Self {
        Self {
            placement: SvgPlacement::Anchored {
                x,
                y,
                space,
                size_pt: Some(size_pt),
                width_pt: None,
                height_pt: None,
                anchor: SvgAnchor::Center,
            },
            color: None,
            alpha: 1.0,
            rotation_deg: 0.0,
            clip_on: true,
            exclude_from_bounds: true,
        }
    }
}
