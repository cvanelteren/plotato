//! 3D mesh builder and icosphere geometry templates.

use glam::Vec3;

use crate::context::Vertex3D;

pub(crate) struct MeshBuilder3D {
    pub verts: Vec<Vertex3D>,
    pub indices: Vec<u32>,
}

impl MeshBuilder3D {
    pub(crate) fn new() -> Self {
        Self {
            verts: Vec::with_capacity(2048),
            indices: Vec::with_capacity(4096),
        }
    }

    #[inline]
    pub(crate) fn idx_pos(&self) -> u32 {
        self.indices.len() as u32
    }

    #[inline]
    pub(crate) fn push_vert(&mut self, pos: Vec3, normal: Vec3, col: [f32; 4]) -> u32 {
        let idx = self.verts.len() as u32;
        self.verts.push(Vertex3D {
            pos: pos.to_array(),
            normal: normal.to_array(),
            color: col,
        });
        idx
    }

    #[inline]
    pub(crate) fn push_tri_idx(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    pub(crate) fn push_line(&mut self, a: Vec3, b: Vec3, col: [f32; 4]) {
        if col[3] <= 0.0 || !a.is_finite() || !b.is_finite() {
            return;
        }
        let ia = self.push_vert(a, Vec3::ZERO, col);
        let ib = self.push_vert(b, Vec3::ZERO, col);
        self.indices.push(ia);
        self.indices.push(ib);
    }

    pub(crate) fn push_quad(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        normal: Vec3,
        col: [f32; 4],
    ) {
        if col[3] <= 0.0 || !p0.is_finite() || !p1.is_finite() || !p2.is_finite() || !p3.is_finite()
        {
            return;
        }
        let n = if normal.is_finite() {
            normal
        } else {
            Vec3::ZERO
        };
        let i0 = self.push_vert(p0, n, col);
        let i1 = self.push_vert(p1, n, col);
        let i2 = self.push_vert(p2, n, col);
        let i3 = self.push_vert(p3, n, col);
        self.push_tri_idx(i0, i1, i2);
        self.push_tri_idx(i0, i2, i3);
    }

    pub(crate) fn push_icosphere(
        &mut self,
        center: Vec3,
        radius: f32,
        col: [f32; 4],
        subdivide: bool,
    ) {
        if col[3] <= 0.0 || !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let (unit_verts, tris) = if subdivide {
            subdivided_icosphere_template()
        } else {
            icosahedron_template()
        };
        let base = self.verts.len() as u32;
        for &n in unit_verts {
            self.push_vert(center + n * radius, n, col);
        }
        for &[a, b, c] in tris {
            self.push_tri_idx(base + a, base + b, base + c);
        }
    }
}

fn icosahedron_template() -> (&'static [Vec3], &'static [[u32; 3]]) {
    use std::sync::OnceLock;
    static ICO: OnceLock<(Vec<Vec3>, Vec<[u32; 3]>)> = OnceLock::new();
    let (v, t) = ICO.get_or_init(build_icosahedron);
    (v.as_slice(), t.as_slice())
}

fn subdivided_icosphere_template() -> (&'static [Vec3], &'static [[u32; 3]]) {
    use std::sync::OnceLock;
    static SUB_ICO: OnceLock<(Vec<Vec3>, Vec<[u32; 3]>)> = OnceLock::new();
    let (v, t) = SUB_ICO.get_or_init(|| {
        let (mut verts, tris) = build_icosahedron();
        let mut mid_cache = std::collections::HashMap::<(u32, u32), u32>::new();
        let mut out_tris = Vec::with_capacity(tris.len() * 4);
        let mut get_mid = |a: u32, b: u32, verts: &mut Vec<Vec3>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let mid = (verts[a as usize] + verts[b as usize]).normalize();
            let idx = verts.len() as u32;
            verts.push(mid);
            mid_cache.insert(key, idx);
            idx
        };
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            out_tris.push([a, ab, ca]);
            out_tris.push([b, bc, ab]);
            out_tris.push([c, ca, bc]);
            out_tris.push([ab, bc, ca]);
        }
        (verts, out_tris)
    });
    (v.as_slice(), t.as_slice())
}

fn build_icosahedron() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw = [
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ];
    let verts = raw.into_iter().map(|v| v.normalize()).collect();
    let tris = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (verts, tris)
}
