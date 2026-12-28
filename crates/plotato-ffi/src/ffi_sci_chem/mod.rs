//! FFI scientific projections and chemistry/spectroscopy entry points.

#[allow(unused_imports)]
use crate::json_parse::*;
use crate::prelude::*;
#[allow(unused_imports)]
use crate::*;

mod chem_spectro;
mod extra;
mod projections;

pub use chem_spectro::*;
pub use extra::*;
pub use projections::*;

pub(crate) fn parse_opt_cycle_color(
    opt_str: Option<String>,
    ax: &AxesSpec,
    theme: &Theme,
) -> Result<Option<Color>, String> {
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    opt_str
        .as_deref()
        .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
        .transpose()
}
