//! GPU compute datashader (`GpuPointBinner` + `bin.wgsl`) and interactive `R32Float`
//! image-cube slice engine (`GpuSliceRenderer` + `slice.wgsl`).

pub mod binner;
pub mod slice;
pub mod slice_cache;

pub use binner::{BIN_WGSL, GpuPointBinner, compute_dispatch_2d, validate_bin_wgsl};
pub use slice::{GpuSliceRenderer, SLICE_WGSL, validate_slice_wgsl};
pub use slice_cache::{
    MAX_SLICE_CACHE_LAYERS, SLICE_PREFETCH_RADIUS, SliceLruCache, SlicePlaneKey,
    prefetch_neighbor_indices, render_slice_cpu_rgba, supports_shader_norm,
};

use crate::WgpuError;
use plotato_core::FigureSpec;
use plotato_layout::LayoutResult;

/// Draw hook invoked from [`crate::RetainedGpuScene::render_interactive`] for 2D image-cube slices.
pub(crate) fn draw_slices(
    spec: &FigureSpec,
    layout: &LayoutResult,
    rpass: &mut wgpu::RenderPass<'_>,
) -> Result<(), WgpuError> {
    slice::draw_slices_shared(spec, layout, rpass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::SliceAxis;

    #[test]
    fn wgsl_shaders_pass_naga_validation_without_gpu() {
        validate_bin_wgsl().expect("bin.wgsl must pass naga validation");
        validate_slice_wgsl().expect("slice.wgsl must pass naga validation");
    }

    #[test]
    fn dispatch_2d_stays_below_65535_even_for_hundreds_of_millions_of_points() {
        for &n in &[0u32, 1, 255, 256, 257, 1_000_000, 16_777_216, 200_000_000] {
            let (wx, wy, stride) = compute_dispatch_2d(n);
            assert!(wx < 65_535 && wy < 65_535, "n={n} gave ({wx}, {wy})");
            if n > 0 {
                assert!(u64::from(wx) * u64::from(wy) * 256 >= u64::from(n));
                assert_eq!(stride, wx * 256);
            }
        }
    }

    #[test]
    fn slice_lru_ring_evicts_least_recently_used_and_prefetches_two_neighbors() {
        let mut lru = SliceLruCache::new(4);
        assert_eq!(lru.capacity(), 4);
        let mk = |idx: u32| SlicePlaneKey {
            cube_key: 7,
            axis: SliceAxis::Z,
            index: idx,
            time: 0,
        };
        for i in 0..4 {
            let (slot, hit) = lru.acquire(mk(i));
            assert!(!hit);
            assert_eq!(slot, i);
        }
        // Touch 0 so 1 becomes least-recently-used.
        assert_eq!(lru.get_touch(mk(0)), Some(0));
        let (slot, hit) = lru.acquire(mk(99));
        assert!(!hit);
        assert_eq!(slot, 1);
        assert_eq!(lru.get_touch(mk(1)), None);
        assert_eq!(lru.get_touch(mk(99)), Some(1));

        assert_eq!(prefetch_neighbor_indices(0, 10), vec![1, 2]);
        assert_eq!(prefetch_neighbor_indices(5, 10), vec![4, 6, 3, 7]);
        assert_eq!(prefetch_neighbor_indices(9, 10), vec![8, 7]);
    }
}
