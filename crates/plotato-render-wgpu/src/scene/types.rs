//! Data types for retained GPU display lists (`SceneCache` and `SceneItem` batches).

use std::ops::Range;
use std::sync::Arc;

use plotato_core::Camera3D;
use plotato_layout::Rect;
use plotato_style::Color;

use crate::context::{MarkerInstance, Vertex2D, Vertex3D};
use crate::text::TextLabel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Batch2DKind {
    Static,
    Data(usize),
    Grid(usize),
    Ticks(usize),
}

#[derive(Debug, Clone)]
pub struct DrawBatch2D {
    pub scissor: Option<Rect>,
    pub kind: Batch2DKind,
    pub index_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchMarkers {
    pub scissor: Option<Rect>,
    pub data_axes_id: Option<usize>,
    pub instance_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatch3D {
    pub axes_id: usize,
    pub plot_box: Rect,
    pub camera: Camera3D,
    pub back_solid_range: Range<u32>,
    pub back_line_range: Range<u32>,
    pub solid_range: Range<u32>,
    pub line_range: Range<u32>,
    pub translucent_solid_range: Range<u32>,
    pub front_line_range: Range<u32>,
    pub(crate) translucent_base_indices: Vec<u32>,
    pub(crate) layer_content: Option<Arc<crate::scene3d_gpu::Scene3DBatchContent>>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchGlobe {
    pub axes_id: usize,
    pub plot_box: Rect,
    pub camera: Camera3D,
    pub ocean_color: [f32; 4],
    pub land_color: [f32; 4],
    pub globe_range: Range<u32>,
    pub solid_range: Range<u32>,
    pub line_range: Range<u32>,
}

#[derive(Debug, Clone)]
pub struct DrawBatchImage {
    pub scissor: Option<Rect>,
    pub data_axes_id: Option<usize>,
    pub rect_pt: Rect,
    pub uv_rect: [f32; 4],
    pub nearest: bool,
    pub preserve_coverage: bool,
    pub texture_key: u64,
    pub width: u32,
    pub height: u32,
    pub rgba_pixels: Option<Arc<Vec<u8>>>,
    pub rotation_deg: f32,
}

#[derive(Debug, Clone)]
pub enum SceneItem {
    Batch2D(DrawBatch2D),
    BatchMarkers(DrawBatchMarkers),
    BatchImage(DrawBatchImage),
    Batch3D(DrawBatch3D),
    BatchGlobe(DrawBatchGlobe),
}

/// Retained GPU display list built from `FigureSpec` + `LayoutResult`.
#[derive(Debug, Clone)]
pub struct SceneCache {
    pub fig_width_pt: f64,
    pub fig_height_pt: f64,
    pub clear_color: Color,
    pub default_msaa: bool,
    pub vertices_2d: Vec<Vertex2D>,
    pub indices_2d: Vec<u32>,
    pub marker_instances: Vec<MarkerInstance>,
    pub vertices_3d: Vec<Vertex3D>,
    pub indices_3d: Vec<u32>,
    pub items: Vec<SceneItem>,
    pub labels: Vec<TextLabel>,
    pub pre_overlay_label_end: usize,
    pub overlay_occluders: Vec<(Rect, f32)>,
    pub tick_label_ranges: Vec<(usize, Range<usize>)>,
    pub font_family: String,
    pub text_mode: plotato_core::TextMode,
}

impl Drop for SceneCache {
    fn drop(&mut self) {
        super::pool::return_scene_buffers(super::pool::PooledSceneBuffers {
            vertices_2d: std::mem::take(&mut self.vertices_2d),
            indices_2d: std::mem::take(&mut self.indices_2d),
            marker_instances: std::mem::take(&mut self.marker_instances),
            vertices_3d: std::mem::take(&mut self.vertices_3d),
            indices_3d: std::mem::take(&mut self.indices_3d),
            items: std::mem::take(&mut self.items),
            labels: std::mem::take(&mut self.labels),
            tick_label_ranges: std::mem::take(&mut self.tick_label_ranges),
        });
    }
}
