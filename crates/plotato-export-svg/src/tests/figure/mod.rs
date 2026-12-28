use super::assert_valid_svg_xml;
use crate::{SvgBackend, render_svg};
use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, BackendKind, FigureSpec, GuideTarget, Interpolation,
    LegendEntry, LegendLocation, LegendSwatchKind, RenderBackend, RenderOptions, RenderOutput,
    ScaleKind, SeriesSpec, Side,
};
use plotato_style::{
    Color, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme,
};

mod structure_and_guides;
mod wave2_and_typography;
