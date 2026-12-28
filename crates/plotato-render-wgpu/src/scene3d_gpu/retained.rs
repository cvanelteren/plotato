//! Retained GPU LRU cache for Scene3D meshes, point clouds, line lists, volumes,
//! and persistent 128-byte per-axes scene uniform slots.

use std::collections::HashMap;

use glam::{Mat4, Vec3};
use plotato_core::scene3d::{SceneContent, SceneLines, SceneMesh, ScenePoints, oct_encode_snorm16};
use plotato_core::{Shading, VolumeMode};

use crate::WgpuError;
use crate::scene3d_gpu::pipelines::Scene3DPipelineBundle;
use crate::scene3d_gpu::upload::{
    LineVertex, MeshColorVertex, MeshGeomVertex, PointInstance, Scene3DUniform, UPLOAD_CHUNK_BYTES,
    UploadStats, fnv1a_bytes, upload_buffer_chunked, write_buffer_chunked,
};
use crate::scene3d_gpu::volume::GpuVolume;

/// Maximum triangle count for live per-orbit CPU translucent triangle re-sorting.
pub(crate) const MAX_LIVE_SORT_TRIS: usize = 250_000;

/// Default GPU cache memory cap (`1 GiB`).
const DEFAULT_CACHE_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;
/// Minimum cache budget floor (`64 MiB`).
const MIN_CACHE_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// Cache key identifying a retained 3D layer resource: `(axes_id, series_index, content_key)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LayerCacheKey {
    pub axes_id: usize,
    pub series_index: usize,
    pub content_key: u64,
}

pub(crate) struct SceneUniformSlot {
    pub buf: wgpu::Buffer,
    pub bg: wgpu::BindGroup,
}

pub(crate) struct MeshChunk {
    pub geom_buf: wgpu::Buffer,
    pub color_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    pub index_count: u32,
}

pub(crate) struct GpuMesh {
    pub chunks: Vec<MeshChunk>,
    pub shading: Shading,
    pub color_hash: u64,
    pub byte_size: u64,
    /// Original vertex positions + unsorted indices retained only for live-sortable translucent meshes.
    pub sort_positions: Vec<[f32; 3]>,
    pub sort_orig_indices: Vec<[u32; 3]>,
    pub last_sort_vp_bits: Option<[u32; 16]>,
}

pub(crate) struct PointChunk {
    pub inst_buf: wgpu::Buffer,
    pub count: u32,
}

pub(crate) struct GpuPoints {
    pub chunks: Vec<PointChunk>,
    pub byte_size: u64,
}

pub(crate) struct LineChunk {
    pub vert_buf: wgpu::Buffer,
    pub vert_count: u32,
}

pub(crate) struct GpuLines {
    pub chunks: Vec<LineChunk>,
    pub byte_size: u64,
}

enum CachedResource {
    Mesh(GpuMesh),
    Points(GpuPoints),
    Lines(GpuLines),
    Volume(GpuVolume),
}

impl CachedResource {
    fn byte_size(&self) -> u64 {
        match self {
            Self::Mesh(m) => m.byte_size,
            Self::Points(p) => p.byte_size,
            Self::Lines(l) => l.byte_size,
            Self::Volume(v) => v.byte_size,
        }
    }
}

struct CacheEntry {
    resource: CachedResource,
    last_used_frame: u64,
}

/// Resolved keys for one 3D axes ready to execute Pass A, Pass B, and Pass C.
#[derive(Clone, Debug, Default)]
pub(crate) struct PreparedAxes3D {
    pub axes_id: usize,
    pub opaque_meshes: Vec<LayerCacheKey>,
    pub translucent_meshes: Vec<LayerCacheKey>,
    pub opaque_points: Vec<LayerCacheKey>,
    pub translucent_points: Vec<LayerCacheKey>,
    pub lines: Vec<LayerCacheKey>,
    pub volumes: Vec<LayerCacheKey>,
}

impl PreparedAxes3D {
    #[inline]
    pub(crate) fn has_volumes(&self) -> bool {
        !self.volumes.is_empty()
    }
}

/// LRU-bounded retained GPU resource cache for Scene3D layers and per-axes uniform slots.
pub(crate) struct Scene3DLruCache {
    entries: HashMap<LayerCacheKey, CacheEntry>,
    uniform_slots: HashMap<usize, SceneUniformSlot>,
    used_bytes: u64,
    byte_budget: u64,
    frame_counter: u64,
    last_frame_stats: UploadStats,
}

impl Scene3DLruCache {
    /// Create a new LRU cache sized to `min(1 GiB, 25% of adapter max_buffer_size)` with a 64 MiB floor.
    pub(crate) fn new(adapter_max_buffer_size: u64) -> Self {
        let quarter = adapter_max_buffer_size / 4;
        let budget = if quarter > 0 {
            quarter.clamp(MIN_CACHE_BUDGET_BYTES, DEFAULT_CACHE_BUDGET_BYTES)
        } else {
            DEFAULT_CACHE_BUDGET_BYTES
        };
        Self {
            entries: HashMap::new(),
            uniform_slots: HashMap::new(),
            used_bytes: 0,
            byte_budget: budget,
            frame_counter: 0,
            last_frame_stats: UploadStats::default(),
        }
    }

    /// Begin a new frame, advancing the LRU clock and resetting per-frame upload counters.
    pub(crate) fn begin_frame(&mut self) {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.last_frame_stats = UploadStats::default();
    }

    /// Return the upload byte counters recorded during the most recent frame.
    #[inline]
    pub(crate) fn last_frame_stats(&self) -> UploadStats {
        self.last_frame_stats
    }

    /// Upload/update the 128-byte `Scene3DUniform` and ensure all primitives in `content` are resident.
    pub(crate) fn prepare_axes(
        &mut self,
        ctx: &crate::context::GpuContext,
        bundle: &Scene3DPipelineBundle,
        axes_id: usize,
        content: &SceneContent,
        uniform: &Scene3DUniform,
        view_proj: Mat4,
    ) -> Result<PreparedAxes3D, WgpuError> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let float32_filterable = ctx.float32_filterable;
        let mut stats = UploadStats::default();

        // 1. Update persistent 128-byte scene uniform buffer via `queue.write_buffer`.
        let slot = self.uniform_slots.entry(axes_id).or_insert_with(|| {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("plotato-scene3d-ubuf"),
                size: std::mem::size_of::<Scene3DUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("plotato-scene3d-bg"),
                layout: &bundle.bgl_scene,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buf.as_entire_binding(),
                }],
            });
            SceneUniformSlot { buf, bg }
        });
        let u_bytes = bytemuck::bytes_of(uniform);
        queue.write_buffer(&slot.buf, 0, u_bytes);
        stats.scene_uniform_bytes += u_bytes.len() as u64;

        let mut prepared = PreparedAxes3D {
            axes_id,
            ..Default::default()
        };
        let frame_id = self.frame_counter;

        // 2. Meshes (key namespace offset 0)
        for (idx, mesh) in content.meshes.iter().enumerate() {
            if mesh.positions.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let key = LayerCacheKey {
                axes_id,
                series_index: idx,
                content_key: mesh.content_key,
            };
            let hit = matches!(
                self.entries.get(&key).map(|e| &e.resource),
                Some(CachedResource::Mesh(_))
            );
            if hit {
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.last_used_frame = frame_id;
                    if let CachedResource::Mesh(gm) = &mut entry.resource {
                        sync_mesh_if_needed(queue, gm, mesh, view_proj, &mut stats);
                    }
                }
            } else {
                let gm = upload_mesh(device, queue, mesh, view_proj, &mut stats)?;
                self.insert(key, CachedResource::Mesh(gm), frame_id);
            }
            if mesh.translucent {
                prepared.translucent_meshes.push(key);
            } else {
                prepared.opaque_meshes.push(key);
            }
        }

        // 3. Points (key namespace offset 1 << 20)
        for (idx, pts) in content.points.iter().enumerate() {
            if pts.positions.is_empty() {
                continue;
            }
            let key = LayerCacheKey {
                axes_id,
                series_index: (1 << 20) + idx,
                content_key: pts.content_key,
            };
            let hit = matches!(
                self.entries.get(&key).map(|e| &e.resource),
                Some(CachedResource::Points(_))
            );
            if hit {
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.last_used_frame = frame_id;
                }
            } else {
                let gp = upload_points(device, queue, pts, &mut stats)?;
                self.insert(key, CachedResource::Points(gp), frame_id);
            }
            if pts.translucent {
                prepared.translucent_points.push(key);
            } else {
                prepared.opaque_points.push(key);
            }
        }

        // 4. Lines & wireframes (key namespace offset 2 << 20)
        for (idx, lines) in content.lines.iter().enumerate() {
            if lines.segments.is_empty() {
                continue;
            }
            let key = LayerCacheKey {
                axes_id,
                series_index: (2 << 20) + idx,
                content_key: lines.content_key,
            };
            let hit = matches!(
                self.entries.get(&key).map(|e| &e.resource),
                Some(CachedResource::Lines(_))
            );
            if hit {
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.last_used_frame = frame_id;
                }
            } else {
                let gl = upload_lines(device, queue, lines, &mut stats)?;
                self.insert(key, CachedResource::Lines(gl), frame_id);
            }
            prepared.lines.push(key);
        }

        // 5. Volumes (key namespace offset 3 << 20)
        for (idx, vol) in content.volumes.iter().enumerate() {
            let key = LayerCacheKey {
                axes_id,
                series_index: (3 << 20) + idx,
                content_key: vol.content_key,
            };
            let hit = matches!(
                self.entries.get(&key).map(|e| &e.resource),
                Some(CachedResource::Volume(_))
            );
            if hit {
                if let Some(entry) = self.entries.get_mut(&key) {
                    entry.last_used_frame = frame_id;
                    if let CachedResource::Volume(gv) = &mut entry.resource {
                        gv.sync_if_needed(queue, vol, 1.0, &mut stats);
                    }
                }
            } else {
                let gv =
                    GpuVolume::upload_scalar(device, queue, vol, float32_filterable, &mut stats)?;
                self.insert(key, CachedResource::Volume(gv), frame_id);
            }
            prepared.volumes.push(key);
        }

        self.evict_over_budget(frame_id);
        self.last_frame_stats.accumulate(stats);
        Ok(prepared)
    }

    /// Pass A: draw opaque meshes, opaque instanced points, and 3D lines/wireframes.
    pub(crate) fn draw_pass_a(
        &self,
        rpass: &mut wgpu::RenderPass<'_>,
        bundle: &Scene3DPipelineBundle,
        prepared: &PreparedAxes3D,
        msaa: bool,
    ) {
        let Some(slot) = self.uniform_slots.get(&prepared.axes_id) else {
            return;
        };
        let pipes = bundle.pipelines(msaa);
        rpass.set_bind_group(0, &slot.bg, &[]);

        for key in &prepared.opaque_meshes {
            let Some(CachedResource::Mesh(gm)) = self.entries.get(key).map(|e| &e.resource) else {
                continue;
            };
            let pipe = match gm.shading {
                Shading::Smooth => &pipes.mesh_smooth_opaque,
                Shading::Flat => &pipes.mesh_flat_opaque,
                Shading::Unlit => &pipes.mesh_unlit_opaque,
            };
            rpass.set_pipeline(pipe);
            for chunk in &gm.chunks {
                rpass.set_vertex_buffer(0, chunk.geom_buf.slice(..));
                rpass.set_vertex_buffer(1, chunk.color_buf.slice(..));
                rpass.set_index_buffer(chunk.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..chunk.index_count, 0, 0..1);
            }
        }

        if !prepared.opaque_points.is_empty() {
            rpass.set_pipeline(&pipes.points_opaque);
            for key in &prepared.opaque_points {
                let Some(CachedResource::Points(gp)) = self.entries.get(key).map(|e| &e.resource)
                else {
                    continue;
                };
                for chunk in &gp.chunks {
                    rpass.set_vertex_buffer(0, chunk.inst_buf.slice(..));
                    rpass.draw(0..4, 0..chunk.count);
                }
            }
        }

        if !prepared.lines.is_empty() {
            rpass.set_pipeline(&pipes.wire_line);
            for key in &prepared.lines {
                let Some(CachedResource::Lines(gl)) = self.entries.get(key).map(|e| &e.resource)
                else {
                    continue;
                };
                for chunk in &gl.chunks {
                    rpass.set_vertex_buffer(0, chunk.vert_buf.slice(..));
                    rpass.draw(0..chunk.vert_count, 0..1);
                }
            }
        }
    }

    /// Pass B: draw volumetric proxy cubes reading the Pass A depth texture.
    pub(crate) fn draw_pass_b_volumes(
        &mut self,
        device: &wgpu::Device,
        rpass: &mut wgpu::RenderPass<'_>,
        bundle: &Scene3DPipelineBundle,
        prepared: &PreparedAxes3D,
        depth: (&wgpu::TextureView, u64),
        msaa: bool,
    ) {
        let (depth_view, depth_gen) = depth;
        if prepared.volumes.is_empty() {
            return;
        }
        let Some(slot) = self.uniform_slots.get(&prepared.axes_id) else {
            return;
        };
        let pipes = bundle.pipelines(msaa);
        rpass.set_bind_group(0, &slot.bg, &[]);

        for key in &prepared.volumes {
            let Some(entry) = self.entries.get_mut(key) else {
                continue;
            };
            let CachedResource::Volume(gv) = &mut entry.resource else {
                continue;
            };
            let pipe = match gv.mode {
                VolumeMode::Alpha => &pipes.volume_dvr,
                VolumeMode::Shaded => &pipes.volume_shaded,
                VolumeMode::Mip => &pipes.volume_mip,
            };
            let vol_bg = gv.bind_group(device, bundle, depth_view, depth_gen, msaa);
            rpass.set_pipeline(pipe);
            rpass.set_bind_group(1, vol_bg, &[]);
            rpass.draw(0..36, 0..1);
        }
    }

    /// Pass C: draw translucent meshes and translucent instanced points over depth (read-only).
    pub(crate) fn draw_pass_c_overlay(
        &self,
        rpass: &mut wgpu::RenderPass<'_>,
        bundle: &Scene3DPipelineBundle,
        prepared: &PreparedAxes3D,
        msaa: bool,
    ) {
        if prepared.translucent_meshes.is_empty() && prepared.translucent_points.is_empty() {
            return;
        }
        let Some(slot) = self.uniform_slots.get(&prepared.axes_id) else {
            return;
        };
        let pipes = bundle.pipelines(msaa);
        rpass.set_bind_group(0, &slot.bg, &[]);

        for key in &prepared.translucent_meshes {
            let Some(CachedResource::Mesh(gm)) = self.entries.get(key).map(|e| &e.resource) else {
                continue;
            };
            let pipe = match gm.shading {
                Shading::Smooth => &pipes.mesh_smooth_translucent,
                Shading::Flat => &pipes.mesh_flat_translucent,
                Shading::Unlit => &pipes.mesh_unlit_translucent,
            };
            rpass.set_pipeline(pipe);
            for chunk in &gm.chunks {
                rpass.set_vertex_buffer(0, chunk.geom_buf.slice(..));
                rpass.set_vertex_buffer(1, chunk.color_buf.slice(..));
                rpass.set_index_buffer(chunk.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..chunk.index_count, 0, 0..1);
            }
        }

        if !prepared.translucent_points.is_empty() {
            rpass.set_pipeline(&pipes.points_translucent);
            for key in &prepared.translucent_points {
                let Some(CachedResource::Points(gp)) = self.entries.get(key).map(|e| &e.resource)
                else {
                    continue;
                };
                for chunk in &gp.chunks {
                    rpass.set_vertex_buffer(0, chunk.inst_buf.slice(..));
                    rpass.draw(0..4, 0..chunk.count);
                }
            }
        }
    }

    fn insert(&mut self, key: LayerCacheKey, resource: CachedResource, frame_id: u64) {
        let new_bytes = resource.byte_size();
        if let Some(old) = self.entries.insert(
            key,
            CacheEntry {
                resource,
                last_used_frame: frame_id,
            },
        ) {
            self.used_bytes = self.used_bytes.saturating_sub(old.resource.byte_size());
        }
        self.used_bytes = self.used_bytes.saturating_add(new_bytes);
    }

    fn evict_over_budget(&mut self, current_frame: u64) {
        while self.used_bytes > self.byte_budget {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.last_used_frame != current_frame)
                .min_by_key(|(_, e)| e.last_used_frame)
                .map(|(k, _)| *k);
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.resource.byte_size());
            }
        }
    }
}

fn mat4_bits(m: Mat4) -> [u32; 16] {
    let arr = m.to_cols_array();
    let mut bits = [0u32; 16];
    for i in 0..16 {
        bits[i] = arr[i].to_bits();
    }
    bits
}

fn sort_mesh_indices_back_to_front(
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
    view_proj: Mat4,
) -> Vec<u32> {
    let mut order: Vec<(f32, usize)> = Vec::with_capacity(indices.len());
    for (t, &[i0, i1, i2]) in indices.iter().enumerate() {
        let p0 = Vec3::from_array(positions[i0 as usize]);
        let p1 = Vec3::from_array(positions[i1 as usize]);
        let p2 = Vec3::from_array(positions[i2 as usize]);
        let c = (p0 + p1 + p2) * (1.0 / 3.0);
        let clip = view_proj * c.extend(1.0);
        let w = if clip.w.abs() < 1e-6 { 1e-6 } else { clip.w };
        order.push((clip.z / w, t));
    }
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut flat = Vec::with_capacity(indices.len() * 3);
    for (_, t) in order {
        let [a, b, c] = indices[t];
        flat.push(a);
        flat.push(b);
        flat.push(c);
    }
    flat
}

fn upload_mesh(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mesh: &SceneMesh,
    view_proj: Mat4,
    stats: &mut UploadStats,
) -> Result<GpuMesh, WgpuError> {
    let n_verts = mesh.positions.len();
    let mut geom = Vec::with_capacity(n_verts);
    for i in 0..n_verts {
        let nrm = mesh.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        geom.push(MeshGeomVertex {
            pos: mesh.positions[i],
            oct_normal: oct_encode_snorm16(Vec3::from_array(nrm)),
        });
    }
    let colors: Vec<MeshColorVertex> = mesh
        .colors
        .iter()
        .map(|&rgba| MeshColorVertex { rgba })
        .collect();
    let color_bytes: &[u8] = bytemuck::cast_slice(&colors);
    let color_hash = fnv1a_bytes(color_bytes);

    let live_sort = mesh.translucent && mesh.indices.len() <= MAX_LIVE_SORT_TRIS;
    let flat_indices: Vec<u32> = if live_sort {
        sort_mesh_indices_back_to_front(&mesh.positions, &mesh.indices, view_proj)
    } else {
        let mut flat = Vec::with_capacity(mesh.indices.len() * 3);
        for &[a, b, c] in &mesh.indices {
            flat.push(a);
            flat.push(b);
            flat.push(c);
        }
        flat
    };

    let geom_bytes: &[u8] = bytemuck::cast_slice(&geom);
    let idx_bytes: &[u8] = bytemuck::cast_slice(&flat_indices);
    let (geom_buf, _) = upload_buffer_chunked(
        device,
        queue,
        "plotato-scene3d-mesh-geom",
        geom_bytes,
        wgpu::BufferUsages::VERTEX,
        UPLOAD_CHUNK_BYTES,
    )?;
    let (color_buf, _) = upload_buffer_chunked(
        device,
        queue,
        "plotato-scene3d-mesh-color",
        color_bytes,
        wgpu::BufferUsages::VERTEX,
        UPLOAD_CHUNK_BYTES,
    )?;
    let (index_buf, _) = upload_buffer_chunked(
        device,
        queue,
        "plotato-scene3d-mesh-idx",
        idx_bytes,
        wgpu::BufferUsages::INDEX,
        UPLOAD_CHUNK_BYTES,
    )?;

    stats.mesh_geometry_bytes += geom_bytes.len() as u64;
    stats.mesh_color_bytes += color_bytes.len() as u64;
    stats.mesh_index_bytes += idx_bytes.len() as u64;

    let byte_size = (geom_bytes.len() + color_bytes.len() + idx_bytes.len()) as u64;
    Ok(GpuMesh {
        chunks: vec![MeshChunk {
            geom_buf,
            color_buf,
            index_buf,
            index_count: flat_indices.len() as u32,
        }],
        shading: mesh.shading,
        color_hash,
        byte_size,
        sort_positions: if live_sort {
            mesh.positions.clone()
        } else {
            Vec::new()
        },
        sort_orig_indices: if live_sort {
            mesh.indices.clone()
        } else {
            Vec::new()
        },
        last_sort_vp_bits: if live_sort {
            Some(mat4_bits(view_proj))
        } else {
            None
        },
    })
}

fn sync_mesh_if_needed(
    queue: &wgpu::Queue,
    gm: &mut GpuMesh,
    mesh: &SceneMesh,
    view_proj: Mat4,
    stats: &mut UploadStats,
) {
    gm.shading = mesh.shading;
    if gm.chunks.len() == 1 {
        let color_bytes: &[u8] = bytemuck::cast_slice(&mesh.colors);
        let new_hash = fnv1a_bytes(color_bytes);
        if new_hash != gm.color_hash {
            write_buffer_chunked(
                queue,
                &gm.chunks[0].color_buf,
                color_bytes,
                UPLOAD_CHUNK_BYTES,
            );
            gm.color_hash = new_hash;
            stats.mesh_color_bytes += color_bytes.len() as u64;
        }
        if !gm.sort_orig_indices.is_empty() {
            let vp_bits = mat4_bits(view_proj);
            if gm.last_sort_vp_bits != Some(vp_bits) {
                let sorted = sort_mesh_indices_back_to_front(
                    &gm.sort_positions,
                    &gm.sort_orig_indices,
                    view_proj,
                );
                let idx_bytes: &[u8] = bytemuck::cast_slice(&sorted);
                write_buffer_chunked(
                    queue,
                    &gm.chunks[0].index_buf,
                    idx_bytes,
                    UPLOAD_CHUNK_BYTES,
                );
                gm.last_sort_vp_bits = Some(vp_bits);
                stats.mesh_index_bytes += idx_bytes.len() as u64;
            }
        }
    }
}

fn upload_points(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pts: &ScenePoints,
    stats: &mut UploadStats,
) -> Result<GpuPoints, WgpuError> {
    let n = pts.positions.len();
    let max_per_buf = (UPLOAD_CHUNK_BYTES / std::mem::size_of::<PointInstance>()).max(1);
    let mut chunks = Vec::with_capacity(n.div_ceil(max_per_buf));
    let mut total_bytes = 0u64;
    let mut start = 0usize;
    while start < n {
        let end = (start + max_per_buf).min(n);
        let mut inst = Vec::with_capacity(end - start);
        for i in start..end {
            inst.push(PointInstance {
                center: pts.positions[i],
                rgba: pts.colors[i],
                radius_pt: pts.radii_pt[i],
            });
        }
        let bytes: &[u8] = bytemuck::cast_slice(&inst);
        let (inst_buf, _) = upload_buffer_chunked(
            device,
            queue,
            "plotato-scene3d-points-inst",
            bytes,
            wgpu::BufferUsages::VERTEX,
            UPLOAD_CHUNK_BYTES,
        )?;
        stats.points_bytes += bytes.len() as u64;
        total_bytes += bytes.len() as u64;
        chunks.push(PointChunk {
            inst_buf,
            count: inst.len() as u32,
        });
        start = end;
    }
    Ok(GpuPoints {
        chunks,
        byte_size: total_bytes,
    })
}

fn upload_lines(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    lines: &SceneLines,
    stats: &mut UploadStats,
) -> Result<GpuLines, WgpuError> {
    let n_segs = lines.segments.len();
    let seg_bytes = std::mem::size_of::<LineVertex>() * 2;
    let max_segs_per_buf = (UPLOAD_CHUNK_BYTES / seg_bytes).max(1);
    let mut chunks = Vec::with_capacity(n_segs.div_ceil(max_segs_per_buf));
    let mut total_bytes = 0u64;
    let mut start = 0usize;
    while start < n_segs {
        let end = (start + max_segs_per_buf).min(n_segs);
        let mut verts = Vec::with_capacity((end - start) * 2);
        for &[a, b] in &lines.segments[start..end] {
            verts.push(LineVertex {
                pos: a,
                rgba: lines.color,
            });
            verts.push(LineVertex {
                pos: b,
                rgba: lines.color,
            });
        }
        let bytes: &[u8] = bytemuck::cast_slice(&verts);
        let (vert_buf, _) = upload_buffer_chunked(
            device,
            queue,
            "plotato-scene3d-lines-vbuf",
            bytes,
            wgpu::BufferUsages::VERTEX,
            UPLOAD_CHUNK_BYTES,
        )?;
        stats.lines_bytes += bytes.len() as u64;
        total_bytes += bytes.len() as u64;
        chunks.push(LineChunk {
            vert_buf,
            vert_count: verts.len() as u32,
        });
        start = end;
    }
    Ok(GpuLines {
        chunks,
        byte_size: total_bytes,
    })
}
