//! Transfer functions, spreading, shading, and categorical aggregation.

mod render;
mod transfer;

#[allow(unused_imports)]
pub(super) use render::build_categorical_colorbar_lut;
pub use render::{
    aggregate_categorical_points, shade_grid, shade_grid_with_options, try_shade_grid,
};
#[allow(unused_imports)]
pub(super) use transfer::{
    TransferOutput, compute_eqhist_counting, compute_eqhist_sort, compute_transfer,
};
