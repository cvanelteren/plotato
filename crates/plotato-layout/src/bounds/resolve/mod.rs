mod all;
mod single;

pub use all::resolve_all_bounds;
pub use single::resolve_single_axes_bounds;
pub(crate) use single::{cells_overlap_cols, cells_overlap_rows};
