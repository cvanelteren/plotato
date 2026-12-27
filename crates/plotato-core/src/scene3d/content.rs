//! Lowered 3D rendering primitives consumed by GPU and CPU backends.

use crate::scene3d::transfer::TransferTable;
use crate::spec::{ScalarGrid3, Shading, VolumeMode};

/// Collection of backend-agnostic 3D geometry and volume primitives lowered from [`crate::LayerSpec`].
#[derive(Debug, Clone, Default)]
pub struct SceneContent {
    /// Indexed triangle meshes in normalized unit-cube space `[-0.5, 0.5]^3`.
    pub meshes: Vec<SceneMesh>,
    /// Instanced 3D point clouds in unit-cube space.
    pub points: Vec<ScenePoints>,
    /// Line segments (including mesh wireframes) in unit-cube space.
    pub lines: Vec<SceneLines>,
    /// Volumetric scalar grids paired with precomputed 4096-entry transfer tables.
    pub volumes: Vec<SceneVolume>,
}

impl SceneContent {
    /// Return `true` when no primitive has been lowered.
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
            && self.points.is_empty()
            && self.lines.is_empty()
            && self.volumes.is_empty()
    }

    /// Return the total number of triangles across all lowered meshes.
    pub fn total_triangles(&self) -> usize {
        self.meshes.iter().map(|m| m.indices.len()).sum()
    }

    /// Return a descriptive name for the primary primitive kind present in this scene.
    pub fn primary_kind_name(&self) -> &'static str {
        if !self.volumes.is_empty() {
            "volume"
        } else if !self.meshes.is_empty() {
            "mesh"
        } else if !self.points.is_empty() {
            "points"
        } else if !self.lines.is_empty() {
            "lines"
        } else {
            "empty"
        }
    }

    /// Append all primitives from `other` into `self`.
    pub fn extend(&mut self, mut other: Self) {
        self.meshes.append(&mut other.meshes);
        self.points.append(&mut other.points);
        self.lines.append(&mut other.lines);
        self.volumes.append(&mut other.volumes);
    }
}

/// Lowered indexed 3D triangle mesh in normalized unit-cube coordinates.
#[derive(Debug, Clone)]
pub struct SceneMesh {
    /// Vertex positions in `[-0.5, 0.5]^3`.
    pub positions: Vec<[f32; 3]>,
    /// Unit-length per-vertex normals in unit-cube space.
    pub normals: Vec<[f32; 3]>,
    /// Straight-alpha RGBA8 per-vertex colors (already incorporating layer `alpha`).
    pub colors: Vec<[u8; 4]>,
    /// Triangle index triples referencing `positions`, `normals`, and `colors`.
    pub indices: Vec<[u32; 3]>,
    /// Surface shading model.
    pub shading: Shading,
    /// `true` when any vertex has alpha `< 255`.
    pub translucent: bool,
    /// Deterministic content hash for GPU buffer caching.
    pub content_key: u64,
}

/// Lowered 3D point cloud in normalized unit-cube coordinates.
#[derive(Debug, Clone)]
pub struct ScenePoints {
    /// Point centers in `[-0.5, 0.5]^3`.
    pub positions: Vec<[f32; 3]>,
    /// Straight-alpha RGBA8 per-point colors.
    pub colors: Vec<[u8; 4]>,
    /// Per-point disc radii in typographic points.
    pub radii_pt: Vec<f32>,
    /// `true` when any point has alpha `< 255`.
    pub translucent: bool,
    /// Deterministic content hash for GPU buffer caching.
    pub content_key: u64,
}

/// Lowered 3D line segment list in normalized unit-cube coordinates.
#[derive(Debug, Clone)]
pub struct SceneLines {
    /// Endpoint pairs `[p0, p1]` in `[-0.5, 0.5]^3`.
    pub segments: Vec<[[f32; 3]; 2]>,
    /// Straight-alpha RGBA8 stroke color.
    pub color: [u8; 4],
    /// Stroke width in typographic points.
    pub width_pt: f32,
    /// Deterministic content hash for GPU buffer caching.
    pub content_key: u64,
}

/// Lowered 3D scalar volume prepared for raymarching on GPU or CPU.
#[derive(Debug, Clone)]
pub struct SceneVolume {
    /// Reference-counted 3D voxel grid (cloned without copying voxel data).
    pub data: ScalarGrid3,
    /// Lower corner of the volume bounding box in unit-cube space.
    pub box_min: [f32; 3],
    /// Upper corner of the volume bounding box in unit-cube space.
    pub box_max: [f32; 3],
    /// Resolved scalar window `(vmin, vmax)`.
    pub window: (f64, f64),
    /// Precomputed 4096-entry RGBA transfer table with step-size opacity correction.
    pub transfer: TransferTable,
    /// Volume compositing mode.
    pub mode: VolumeMode,
    /// Samples per voxel.
    pub quality: f32,
    /// Global volume opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// `true` if `data` contains any `NaN` voxel.
    pub has_nan: bool,
    /// Deterministic content hash copied from `data.content_key`.
    pub content_key: u64,
}
