use super::{assert_valid_svg_xml, geo_proj_default};
use crate::{render_svg, render_svg_with_layout};
use plotato_core::{FigureSpec, Interpolation, SeriesSpec, StepMode};
use plotato_layout::solve_layout;
use plotato_style::{Color, HatchPattern, MarkerShape, TextAlign, Theme};

mod annotations_markers_and_dashes;
mod audit_zorder_and_issues;
mod parity_and_alignment;
