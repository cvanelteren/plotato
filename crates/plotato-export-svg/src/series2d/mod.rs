//! Cartesian series dispatch backed by `plotato_core::marks::try_lower_cartesian_series`.

mod distributions;
mod fields;
mod lines;
mod sink;

use crate::SvgError;
use crate::hatch::HatchRegistry;
pub(super) use crate::polar::push_polar_simple_line as push_simple_line;
use crate::util::DataMapper2D;
pub(crate) use fields::{GeoRasterParams, render_geo_raster};
use plotato_core::marks::try_lower_cartesian_series;
use plotato_core::{FigureSpec, SeriesSpec};
use plotato_style::{HatchPattern, Theme};
pub(crate) use sink::SvgSink;

pub(crate) fn render_series_2d(
    out: &mut String,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let mut sink = SvgSink::new(out, mapper, theme, hatches);
    try_lower_cartesian_series(series, spec, mapper.color_norm, ax_hatch, theme, &mut sink)?;
    sink.take_error()
}
