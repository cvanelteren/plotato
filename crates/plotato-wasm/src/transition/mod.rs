//! Pure-Rust deterministic `FigureSpec` keyframe / state tweening engine.
//!
//! Provides D3-style smooth transitions between any two [`FigureSpec`] states
//! (including enter/exit alpha fades, element-wise numeric array interpolation
//! preserving `NaN` gaps, linear-RGB color blending, axis limit and 3D camera
//! tweening, and easing curves).

mod easing;
mod series;
mod series_1d;
mod series_2d_3d;
mod series_dist;
mod specs;
#[cfg(test)]
mod tests;

pub use easing::{Easing, lerp_color_linear_rgb};
pub use specs::interpolate_specs;
