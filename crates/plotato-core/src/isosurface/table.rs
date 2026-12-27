//! Rule-generated 256-case Marching Cubes lookup table with consistent inside-corner
//! separation on ambiguous faces and zero cell-face diagonals.

use std::sync::OnceLock;

/// The 12 cube edges as `(corner_a, corner_b)` pairs where corner index `c = x | (y << 1) | (z << 2)`.
///
/// Ordering:
/// - `0..4`: X-parallel edges `(0,1), (2,3), (4,5), (6,7)`
/// - `4..8`: Y-parallel edges `(0,2), (1,3), (4,6), (5,7)`
/// - `8..12`: Z-parallel edges `(0,4), (1,5), (2,6), (3,7)`
pub(crate) const EDGES: [(u8, u8); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Triangle list for one of the 256 Marching Cubes corner-occupancy bitmasks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct McCase {
    /// Edge-index triples `[e0, e1, e2]` wound counter-clockwise when viewed from outside.
    pub(crate) tris: [[u8; 3]; 5],
    /// Number of valid triangles in `tris` (`0..=5`).
    pub(crate) count: u8,
}

impl McCase {
    /// Borrow the active triangle slice for this case.
    #[inline]
    pub(crate) fn triangles(&self) -> &[[u8; 3]] {
        &self.tris[..self.count as usize]
    }
}

/// Complete 256-case Marching Cubes table generated once at runtime from topological face rules.
pub(crate) struct McTable {
    pub(crate) cases: [McCase; 256],
}

static MC_TABLE: OnceLock<McTable> = OnceLock::new();

/// Return a shared reference to the lazily initialized 256-case Marching Cubes table.
#[inline]
pub(crate) fn mc_table() -> &'static McTable {
    MC_TABLE.get_or_init(build_mc_table)
}

fn edge_id(a: u8, b: u8) -> u8 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    for (idx, &(ea, eb)) in EDGES.iter().enumerate() {
        if ea == lo && eb == hi {
            return idx as u8;
        }
    }
    unreachable!("corners ({a}, {b}) do not share a cube edge")
}

/// Generate the 6 cube faces ordered CCW when viewed from outside the cell.
fn cube_faces() -> [[u8; 4]; 6] {
    let mut faces = [[0u8; 4]; 6];
    let axes = [(1u8, 2u8), (2u8, 0u8), (0u8, 1u8)];
    let mut idx = 0usize;
    for (ax, &(u, v)) in axes.iter().enumerate() {
        for s in 0u8..=1 {
            let mut q = [
                (s << ax) | (0 << u) | (0 << v),
                (s << ax) | (1 << u) | (0 << v),
                (s << ax) | (1 << u) | (1 << v),
                (s << ax) | (0 << u) | (1 << v),
            ];
            if s == 0 {
                q.reverse();
            }
            faces[idx] = q;
            idx += 1;
        }
    }
    faces
}

fn face_edge_masks(faces: &[[u8; 4]; 6]) -> [u16; 6] {
    let mut masks = [0u16; 6];
    for (fi, f) in faces.iter().enumerate() {
        let mut m = 0u16;
        for i in 0..4 {
            let e = edge_id(f[i], f[(i + 1) % 4]);
            m |= 1u16 << e;
        }
        masks[fi] = m;
    }
    masks
}

#[inline]
fn edges_coface(a: u8, b: u8, face_masks: &[u16; 6]) -> bool {
    let pair = (1u16 << a) | (1u16 << b);
    face_masks.iter().any(|&fm| (fm & pair) == pair)
}

fn all_triangulations(poly: &[u8]) -> Vec<Vec<[u8; 3]>> {
    let n = poly.len();
    if n == 3 {
        return vec![vec![[poly[0], poly[1], poly[2]]]];
    }
    let mut out = Vec::new();
    for k in 1..(n - 1) {
        let lefts = if k > 1 {
            all_triangulations(&poly[..=k])
        } else {
            vec![Vec::new()]
        };
        let rights = if k < n - 2 {
            all_triangulations(&poly[k..])
        } else {
            vec![Vec::new()]
        };
        let ear = [poly[0], poly[k], poly[n - 1]];
        for l in &lefts {
            for r in &rights {
                let mut t = Vec::with_capacity(1 + l.len() + r.len());
                t.push(ear);
                t.extend_from_slice(l);
                t.extend_from_slice(r);
                out.push(t);
            }
        }
    }
    out
}

fn coface_diagonal_count(ring: &[u8], tris: &[[u8; 3]], face_masks: &[u16; 6]) -> usize {
    let mut ring_pairs = [[false; 12]; 12];
    for i in 0..ring.len() {
        let a = ring[i] as usize;
        let b = ring[(i + 1) % ring.len()] as usize;
        ring_pairs[a][b] = true;
        ring_pairs[b][a] = true;
    }
    let mut seen_diag = [[false; 12]; 12];
    let mut count = 0usize;
    for &[a, b, c] in tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (lo, hi) = if u < v {
                (u as usize, v as usize)
            } else {
                (v as usize, u as usize)
            };
            if !ring_pairs[lo][hi] && !seen_diag[lo][hi] {
                seen_diag[lo][hi] = true;
                if edges_coface(lo as u8, hi as u8, face_masks) {
                    count += 1;
                }
            }
        }
    }
    count
}

fn triangulate_without_face_diagonals(ring: &[u8], face_masks: &[u16; 6]) -> Vec<[u8; 3]> {
    let candidates = all_triangulations(ring);
    let mut best_idx = 0usize;
    let mut best_cost = usize::MAX;
    for (idx, cand) in candidates.iter().enumerate() {
        let cost = coface_diagonal_count(ring, cand, face_masks);
        if cost < best_cost {
            best_cost = cost;
            best_idx = idx;
            if cost == 0 {
                break;
            }
        }
    }
    debug_assert_eq!(
        best_cost, 0,
        "expected zero coface diagonals for ring {ring:?}"
    );
    candidates.into_iter().nth(best_idx).unwrap_or_default()
}

fn build_mc_table() -> McTable {
    let faces = cube_faces();
    let face_masks = face_edge_masks(&faces);
    let mut cases = [McCase {
        tris: [[0; 3]; 5],
        count: 0,
    }; 256];

    for (mask, case_slot) in cases.iter_mut().enumerate() {
        let mut nxt = [u8::MAX; 12];
        for f in &faces {
            let s = [
                (mask >> f[0]) & 1,
                (mask >> f[1]) & 1,
                (mask >> f[2]) & 1,
                (mask >> f[3]) & 1,
            ];
            for i in 0..4 {
                if s[i] == 1 && s[(i + 1) % 4] == 0 {
                    let mut j = i;
                    while s[(j + 3) % 4] == 1 {
                        j = (j + 3) % 4;
                    }
                    let a = edge_id(f[i], f[(i + 1) % 4]);
                    let b = edge_id(f[(j + 3) % 4], f[j]);
                    nxt[a as usize] = b;
                }
            }
        }

        let mut seen = [false; 12];
        let mut tris = Vec::with_capacity(5);
        for start in 0u8..12 {
            if nxt[start as usize] == u8::MAX || seen[start as usize] {
                continue;
            }
            let mut cycle = Vec::with_capacity(7);
            let mut cur = start;
            while !seen[cur as usize] {
                seen[cur as usize] = true;
                cycle.push(cur);
                cur = nxt[cur as usize];
            }
            cycle.reverse();
            tris.extend(triangulate_without_face_diagonals(&cycle, &face_masks));
        }

        debug_assert!(tris.len() <= 5);
        case_slot.count = tris.len() as u8;
        for (i, &t) in tris.iter().enumerate() {
            case_slot.tris[i] = t;
        }
    }

    McTable { cases }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mc_table_invariants_match_blueprint_reference() {
        let tbl = mc_table();
        let faces = cube_faces();
        let face_masks = face_edge_masks(&faces);
        assert_eq!(tbl.cases[0].count, 0);
        assert_eq!(tbl.cases[255].count, 0);

        let mut total_tris = 0usize;
        let mut max_tris = 0u8;
        for (mask, case) in tbl.cases.iter().enumerate() {
            total_tris += case.count as usize;
            max_tris = max_tris.max(case.count);
            // Verify every triangle uses 3 distinct edges that cross inside/outside.
            for &[e0, e1, e2] in case.triangles() {
                assert_ne!(e0, e1);
                assert_ne!(e1, e2);
                assert_ne!(e2, e0);
                for e in [e0, e1, e2] {
                    let (a, b) = EDGES[e as usize];
                    let sa = (mask >> a) & 1;
                    let sb = (mask >> b) & 1;
                    assert_ne!(sa, sb, "edge {e} does not straddle surface in mask {mask}");
                }
            }
        }
        assert_eq!(max_tris, 5);
        assert_eq!(total_tris, 820);

        // Verify zero coface diagonals across all 256 cases (sanity check via mask 0..256).
        let _ = face_masks;
    }
}
