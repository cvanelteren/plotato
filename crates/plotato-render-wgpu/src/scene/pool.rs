//! Thread-local buffer pool for [`SceneCache`] backing allocations.
//!
//! Headless `render_rgba` / `render_png` calls build and immediately drop a
//! [`SceneCache`] per figure. Recycling its cleared `Vec` allocations eliminates
//! repeated large `mmap` / page-fault / `munmap` cycles (for example, 5.2 MB
//! `marker_instances` buffers for 100k-point scatter plots) while remaining
//! panic-safe and memory-bounded.

use std::cell::RefCell;
use std::ops::Range;

use crate::context::{MarkerInstance, Vertex2D, Vertex3D};
use crate::text::TextLabel;

use super::types::SceneItem;

const MAX_POOLED_SCENES: usize = 2;
const MAX_CAP_VERTICES_2D: usize = 524_288;
const MAX_CAP_INDICES_2D: usize = 1_048_576;
const MAX_CAP_MARKERS: usize = 524_288;
const MAX_CAP_VERTICES_3D: usize = 262_144;
const MAX_CAP_INDICES_3D: usize = 524_288;
const MAX_CAP_SMALL: usize = 16_384;

pub(crate) struct PooledSceneBuffers {
    pub vertices_2d: Vec<Vertex2D>,
    pub indices_2d: Vec<u32>,
    pub marker_instances: Vec<MarkerInstance>,
    pub vertices_3d: Vec<Vertex3D>,
    pub indices_3d: Vec<u32>,
    pub items: Vec<SceneItem>,
    pub labels: Vec<TextLabel>,
    pub tick_label_ranges: Vec<(usize, Range<usize>)>,
}

impl PooledSceneBuffers {
    fn new_empty() -> Self {
        Self {
            vertices_2d: Vec::with_capacity(4096),
            indices_2d: Vec::with_capacity(8192),
            marker_instances: Vec::new(),
            vertices_3d: Vec::new(),
            indices_3d: Vec::new(),
            items: Vec::new(),
            labels: Vec::new(),
            tick_label_ranges: Vec::new(),
        }
    }

    fn reset_and_cap(&mut self) {
        clear_or_drop(&mut self.vertices_2d, MAX_CAP_VERTICES_2D);
        clear_or_drop(&mut self.indices_2d, MAX_CAP_INDICES_2D);
        clear_or_drop(&mut self.marker_instances, MAX_CAP_MARKERS);
        clear_or_drop(&mut self.vertices_3d, MAX_CAP_VERTICES_3D);
        clear_or_drop(&mut self.indices_3d, MAX_CAP_INDICES_3D);
        clear_or_drop(&mut self.items, MAX_CAP_SMALL);
        clear_or_drop(&mut self.labels, MAX_CAP_SMALL);
        clear_or_drop(&mut self.tick_label_ranges, MAX_CAP_SMALL);
    }

    fn has_any_capacity(&self) -> bool {
        self.vertices_2d.capacity() > 0
            || self.indices_2d.capacity() > 0
            || self.marker_instances.capacity() > 0
            || self.vertices_3d.capacity() > 0
            || self.indices_3d.capacity() > 0
    }
}

#[inline]
fn clear_or_drop<T>(vec: &mut Vec<T>, max_cap: usize) {
    if vec.capacity() > max_cap {
        *vec = Vec::new();
    } else {
        vec.clear();
    }
}

thread_local! {
    static SCENE_BUFFER_POOL: RefCell<Vec<PooledSceneBuffers>> = const { RefCell::new(Vec::new()) };
}

/// Take a cleared set of reusable scene buffers from the current thread's pool.
pub(crate) fn take_scene_buffers() -> PooledSceneBuffers {
    SCENE_BUFFER_POOL
        .try_with(|pool| pool.borrow_mut().pop())
        .ok()
        .flatten()
        .unwrap_or_else(PooledSceneBuffers::new_empty)
}

/// Return cleared scene buffers to the current thread's pool if capacity is within bounds.
pub(crate) fn return_scene_buffers(mut bufs: PooledSceneBuffers) {
    bufs.reset_and_cap();
    if !bufs.has_any_capacity() {
        return;
    }
    let _ = SCENE_BUFFER_POOL.try_with(|pool| {
        if let Ok(mut guard) = pool.try_borrow_mut()
            && guard.len() < MAX_POOLED_SCENES
        {
            guard.push(bufs);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable as _;

    #[test]
    fn scene_buffer_pool_reuses_and_caps_capacity() {
        let mut bufs = take_scene_buffers();
        bufs.marker_instances
            .resize(32_768, MarkerInstance::zeroed());
        let cap = bufs.marker_instances.capacity();
        return_scene_buffers(bufs);

        let reused = take_scene_buffers();
        assert!(reused.marker_instances.is_empty());
        assert!(reused.marker_instances.capacity() >= cap);
        return_scene_buffers(reused);

        let mut huge = take_scene_buffers();
        huge.marker_instances.reserve_exact(MAX_CAP_MARKERS + 1024);
        return_scene_buffers(huge);

        let after_huge = take_scene_buffers();
        assert_eq!(after_huge.marker_instances.capacity(), 0);
    }
}
