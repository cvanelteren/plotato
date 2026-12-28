//! Taylor diagram and polar projection rendering.

mod polar;
mod polar_patches;
mod polar_sink;
mod taylor;

pub(super) use polar::render_axes_polar;
pub(super) use taylor::{TaylorConfig, render_axes_taylor};
