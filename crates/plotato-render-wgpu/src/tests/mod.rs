use super::*;
use plotato_layout::solve_layout;
use std::time::Instant;

use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D, GuideTarget,
    InsetSpec, Interpolation, LegendLocation, SecondaryAxisSpec, SeriesSpec, Side, StepMode,
    ViolinGroupData,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, pt_to_px};

fn count_non_bg_pixels(img: &RgbaImage, bg: [u8; 4]) -> usize {
    img.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            (px[0] as i16 - bg[0] as i16).abs() > 3
                || (px[1] as i16 - bg[1] as i16).abs() > 3
                || (px[2] as i16 - bg[2] as i16).abs() > 3
        })
        .count()
}

mod backends_and_decimation;
mod basic_and_3d;
mod clipping_and_safety;
mod geo_and_polar_series;
mod geo_retained_and_taylor;
mod legend_colors_and_capstyle;
mod panels_and_globe;
mod regressions_georaster_and_zorder;
mod streamplot_hatch_and_insets;
mod textures_markers_and_dashes;
mod visual_and_alignment_parity;
mod wave2_and_regional;
mod wcs_and_wave_b_geo;
