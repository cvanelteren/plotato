//! Pure-Rust bivariate choropleth engine with 3x3 / 4x4 perceptual palettes,
//! quantile/equal/manual 2D binning, and automatic square or 45-degree diamond inset legends.

mod choropleth;
mod palette;
#[cfg(test)]
mod tests;

pub use choropleth::*;
pub use palette::*;
