//! 2D screen-space tile index (`ScreenTiles`) for O(1) scatter-point depth adjustment against
//! projected 3D triangles.

use crate::depth3d::tri_depth_at_screen_pt;

/// Default screen tile side length in typographic points / pixels.
pub const DEFAULT_TILE_SIZE: f64 = 32.0;

const MAX_TILE_CELLS: usize = 65_536;
const TRI_BBOX_PAD: f64 = 1e-6;

/// Projected 2D triangle record stored inside [`ScreenTiles`].
#[derive(Debug, Clone, Copy)]
pub struct ScreenTri {
    /// First projected vertex `[screen_x, screen_y, ndc_z]`.
    pub p0: [f64; 3],
    /// Second projected vertex `[screen_x, screen_y, ndc_z]`.
    pub p1: [f64; 3],
    /// Third projected vertex `[screen_x, screen_y, ndc_z]`.
    pub p2: [f64; 3],
    /// Painter's sort depth associated with this triangle (or parent quad).
    pub sort_depth: f64,
}

/// Uniform 2D screen-space tile grid accelerating point-in-triangle depth queries.
///
/// Each triangle is binned into every tile intersecting its padded 2D bounding box so
/// [`ScreenTiles::adjusted_point_depth`] visits a strict superset of covering triangles and
/// evaluates the exact same min/max reduction as a full linear scan.
#[derive(Debug, Clone)]
pub struct ScreenTiles {
    tris: Vec<ScreenTri>,
    origin_x: f64,
    origin_y: f64,
    inv_tile: f64,
    nx: usize,
    ny: usize,
    offsets: Vec<u32>,
    indices: Vec<u32>,
}

impl ScreenTiles {
    /// Build a screen-space tile index over `tris` using `tile_size` (defaulting to
    /// [`DEFAULT_TILE_SIZE`] when `tile_size` is non-positive or non-finite).
    pub fn build(tris: Vec<ScreenTri>, tile_size: f64) -> Self {
        if tris.is_empty() {
            return Self {
                tris,
                origin_x: 0.0,
                origin_y: 0.0,
                inv_tile: 1.0 / DEFAULT_TILE_SIZE,
                nx: 0,
                ny: 0,
                offsets: Vec::new(),
                indices: Vec::new(),
            };
        }

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        for t in &tris {
            for p in [t.p0, t.p1, t.p2] {
                if p[0].is_finite() && p[1].is_finite() {
                    min_x = min_x.min(p[0]);
                    max_x = max_x.max(p[0]);
                    min_y = min_y.min(p[1]);
                    max_y = max_y.max(p[1]);
                }
            }
        }

        if !min_x.is_finite() || !max_x.is_finite() || !min_y.is_finite() || !max_y.is_finite() {
            return Self {
                tris: Vec::new(),
                origin_x: 0.0,
                origin_y: 0.0,
                inv_tile: 1.0 / DEFAULT_TILE_SIZE,
                nx: 0,
                ny: 0,
                offsets: Vec::new(),
                indices: Vec::new(),
            };
        }

        let origin_x = min_x - TRI_BBOX_PAD;
        let origin_y = min_y - TRI_BBOX_PAD;
        let span_x = (max_x - min_x + 2.0 * TRI_BBOX_PAD).max(1e-6);
        let span_y = (max_y - min_y + 2.0 * TRI_BBOX_PAD).max(1e-6);

        let mut eff_tile = if tile_size.is_finite() && tile_size > 0.0 {
            tile_size
        } else {
            DEFAULT_TILE_SIZE
        };
        let mut nx = (span_x / eff_tile).ceil().max(1.0) as usize;
        let mut ny = (span_y / eff_tile).ceil().max(1.0) as usize;
        if nx.saturating_mul(ny) > MAX_TILE_CELLS {
            let scale = ((nx as f64 * ny as f64) / MAX_TILE_CELLS as f64).sqrt();
            eff_tile *= scale;
            nx = (span_x / eff_tile).ceil().max(1.0) as usize;
            ny = (span_y / eff_tile).ceil().max(1.0) as usize;
            while nx.saturating_mul(ny) > MAX_TILE_CELLS {
                eff_tile *= 1.5;
                nx = (span_x / eff_tile).ceil().max(1.0) as usize;
                ny = (span_y / eff_tile).ceil().max(1.0) as usize;
            }
        }

        let inv_tile = 1.0 / eff_tile;
        let n_cells = nx * ny;
        let mut counts = vec![0u32; n_cells];

        let tile_range = |t: &ScreenTri| -> Option<(usize, usize, usize, usize)> {
            let x0 = t.p0[0].min(t.p1[0]).min(t.p2[0]) - TRI_BBOX_PAD;
            let x1 = t.p0[0].max(t.p1[0]).max(t.p2[0]) + TRI_BBOX_PAD;
            let y0 = t.p0[1].min(t.p1[1]).min(t.p2[1]) - TRI_BBOX_PAD;
            let y1 = t.p0[1].max(t.p1[1]).max(t.p2[1]) + TRI_BBOX_PAD;
            if !x0.is_finite() || !x1.is_finite() || !y0.is_finite() || !y1.is_finite() {
                return None;
            }
            let tx0 =
                (((x0 - origin_x) * inv_tile).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let tx1 =
                (((x1 - origin_x) * inv_tile).floor() as isize).clamp(0, nx as isize - 1) as usize;
            let ty0 =
                (((y0 - origin_y) * inv_tile).floor() as isize).clamp(0, ny as isize - 1) as usize;
            let ty1 =
                (((y1 - origin_y) * inv_tile).floor() as isize).clamp(0, ny as isize - 1) as usize;
            Some((tx0, tx1, ty0, ty1))
        };

        for t in &tris {
            if let Some((tx0, tx1, ty0, ty1)) = tile_range(t) {
                for ty in ty0..=ty1 {
                    let row = ty * nx;
                    for tx in tx0..=tx1 {
                        counts[row + tx] = counts[row + tx].saturating_add(1);
                    }
                }
            }
        }

        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut total = 0u32;
        offsets.push(0);
        for &c in &counts {
            total = total.saturating_add(c);
            offsets.push(total);
        }

        let mut cursor = offsets[..n_cells].to_vec();
        let mut indices = vec![0u32; total as usize];
        for (tri_idx, t) in tris.iter().enumerate() {
            if let Some((tx0, tx1, ty0, ty1)) = tile_range(t) {
                for ty in ty0..=ty1 {
                    let row = ty * nx;
                    for tx in tx0..=tx1 {
                        let cell = row + tx;
                        let pos = cursor[cell] as usize;
                        if pos < indices.len() {
                            indices[pos] = tri_idx as u32;
                            cursor[cell] = cursor[cell].saturating_add(1);
                        }
                    }
                }
            }
        }

        Self {
            tris,
            origin_x,
            origin_y,
            inv_tile,
            nx,
            ny,
            offsets,
            indices,
        }
    }

    /// Return `true` when the index contains no triangles.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    /// Visit every triangle index overlapping the tile containing screen point `(sx, sy)`.
    #[inline]
    pub fn query_point(&self, sx: f64, sy: f64, mut visit: impl FnMut(usize)) {
        if self.nx == 0 || self.ny == 0 || !sx.is_finite() || !sy.is_finite() {
            return;
        }
        let tx = ((sx - self.origin_x) * self.inv_tile).floor() as isize;
        let ty = ((sy - self.origin_y) * self.inv_tile).floor() as isize;
        if tx < 0 || ty < 0 || tx >= self.nx as isize || ty >= self.ny as isize {
            return;
        }
        let cell = (ty as usize) * self.nx + (tx as usize);
        let start = self.offsets[cell] as usize;
        let end = self.offsets[cell + 1] as usize;
        for &idx in &self.indices[start..end] {
            visit(idx as usize);
        }
    }

    /// Compute the scatter-point painter's sort depth adjusted against all covering triangles
    /// at screen position `(sx, sy)` with initial NDC depth `pt_z`.
    ///
    /// Produces the exact same result as a full linear scan over all triangles.
    pub fn adjusted_point_depth(&self, sx: f64, sy: f64, pt_z: f64) -> f64 {
        let mut occluded_max = f64::NEG_INFINITY;
        let mut in_front_min = f64::INFINITY;
        self.query_point(sx, sy, |idx| {
            let t = self.tris[idx];
            if let Some(tri_z) = tri_depth_at_screen_pt(t.p0, t.p1, t.p2, sx, sy) {
                if tri_z + 1e-4 < pt_z {
                    occluded_max = occluded_max.max(t.sort_depth);
                } else if pt_z + 1e-4 < tri_z {
                    in_front_min = in_front_min.min(t.sort_depth);
                }
            }
        });
        if occluded_max.is_finite() && pt_z <= occluded_max {
            occluded_max + 1e-4
        } else if !occluded_max.is_finite() && in_front_min.is_finite() && pt_z >= in_front_min {
            in_front_min - 1e-4
        } else {
            pt_z
        }
    }
}
