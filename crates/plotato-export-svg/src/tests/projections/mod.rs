use super::{assert_valid_svg_xml, geo_proj_default};
use crate::render_svg;
use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, Interpolation, PolarConfig, SeriesSpec, StepMode,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};

mod core_3d_polar_and_geo;
mod geo_and_polar_series;
mod wave_b_wave_2_and_tier2;
