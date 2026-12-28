use super::assert_valid_svg_xml;
use crate::{SvgError, render_svg, render_svg_with_layout};
use base64::Engine as _;
use plotato_core::{
    AbcConfig, AbcLocation, AxesProjection, BoxGroupData, FigureSpec, GuideTarget, Interpolation,
    LegendLocation, SeriesSpec, Side, StepMode, ViolinGroupData,
};
use plotato_layout::solve_layout;
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

mod core_and_patches;
mod hatching_fields_and_markers;
