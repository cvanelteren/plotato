//! Bounding Volume Hierarchy (BVH) over 3D axis-aligned bounding boxes for triangle and
//! segment intersection acceleration.

use glam::Vec3;

/// Plane classification and AABB overlap tolerance in normalized unit-cube space.
pub(crate) const PLANE_EPS: f32 = 1e-5;

/// Axis-aligned bounding box in normalized 3D coordinates.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Aabb3 {
    pub(crate) min: Vec3,
    pub(crate) max: Vec3,
}

impl Aabb3 {
    /// Construct the tight AABB enclosing triangle `v`.
    #[inline]
    pub(crate) fn from_tri(v: [Vec3; 3]) -> Self {
        Self {
            min: v[0].min(v[1]).min(v[2]),
            max: v[0].max(v[1]).max(v[2]),
        }
    }

    /// Construct the tight AABB enclosing line segment `(a, b)`.
    #[inline]
    pub(crate) fn from_seg(a: Vec3, b: Vec3) -> Self {
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    /// Expand `self` in-place to enclose `other`.
    #[inline]
    pub(crate) fn expand(&mut self, other: Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    /// Return `true` when `self` and `other` overlap within [`PLANE_EPS`] along every axis.
    #[inline]
    pub(crate) fn overlaps(&self, other: Self) -> bool {
        self.min.x <= other.max.x + PLANE_EPS
            && self.max.x + PLANE_EPS >= other.min.x
            && self.min.y <= other.max.y + PLANE_EPS
            && self.max.y + PLANE_EPS >= other.min.y
            && self.min.z <= other.max.z + PLANE_EPS
            && self.max.z + PLANE_EPS >= other.min.z
    }
}

/// Flat median-split BVH over [`Aabb3`] primitives.
///
/// Internal nodes store `(bounds, right_child_idx, 0)` with left child immediately at `id + 1`.
/// Leaf nodes store `(bounds, lo, hi | LEAF_BIT)` referencing a slice of `order`.
pub(crate) struct Bvh {
    nodes: Vec<(Aabb3, u32, u32)>,
    order: Vec<u32>,
}

const LEAF_BIT: u32 = 0x8000_0000;
const LEAF_MASK: u32 = 0x7fff_ffff;
const MAX_LEAF_ITEMS: usize = 8;

impl Bvh {
    /// Build a BVH over primitive bounding boxes `boxes`.
    pub(crate) fn build(boxes: &[Aabb3]) -> Self {
        let mut bvh = Self {
            nodes: Vec::with_capacity(boxes.len().saturating_mul(2) / MAX_LEAF_ITEMS + 2),
            order: (0..boxes.len() as u32).collect(),
        };
        if !boxes.is_empty() {
            bvh.split(boxes, 0, boxes.len());
        }
        bvh
    }

    fn split(&mut self, boxes: &[Aabb3], lo: usize, hi: usize) -> usize {
        let mut bb = boxes[self.order[lo] as usize];
        for &i in &self.order[lo + 1..hi] {
            bb.expand(boxes[i as usize]);
        }
        let id = self.nodes.len();
        self.nodes.push((bb, lo as u32, hi as u32 | LEAF_BIT));
        if hi - lo > MAX_LEAF_ITEMS {
            let ext = bb.max - bb.min;
            let key = |i: &u32| {
                let c = boxes[*i as usize].min + boxes[*i as usize].max;
                if ext.x >= ext.y && ext.x >= ext.z {
                    c.x
                } else if ext.y >= ext.z {
                    c.y
                } else {
                    c.z
                }
            };
            let mid = (lo + hi) / 2;
            self.order[lo..hi].select_nth_unstable_by(mid - lo, |p, q| {
                key(p).total_cmp(&key(q)).then_with(|| p.cmp(q))
            });
            self.split(boxes, lo, mid);
            let right = self.split(boxes, mid, hi);
            self.nodes[id].1 = right as u32;
            self.nodes[id].2 = 0;
        }
        id
    }

    /// Visit every primitive index whose leaf resides under nodes overlapping `query`.
    #[inline]
    pub(crate) fn query(&self, query: Aabb3, mut visit: impl FnMut(usize)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let i = stack[sp] as usize;
            let (bb, a, h) = self.nodes[i];
            if !query.overlaps(bb) {
                continue;
            }
            if h & LEAF_BIT != 0 {
                for &idx in &self.order[a as usize..(h & LEAF_MASK) as usize] {
                    visit(idx as usize);
                }
            } else {
                debug_assert!(sp + 2 <= stack.len());
                stack[sp] = a;
                stack[sp + 1] = i as u32 + 1;
                sp += 2;
            }
        }
    }
}
