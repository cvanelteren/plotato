// Exact 32-bit fixed-point 2D point binning compute shader for Plotato Datashader.
//
// Coordinates are pre-quantized to u32 in f64 on the CPU over the full data range;
// zooming changes only `q_lo`, `q_span`, `shift`, `m_hi`, and `m_lo`.
// Fixed-point division `cell_1d` matches `floor(d * dim / q_span)` exactly (Lean 4 `cell_exact`).

struct BinUniform {
    q_lo: vec2<u32>,
    q_span: vec2<u32>,
    shift: vec2<u32>,
    m_hi: vec2<u32>,
    m_lo: vec2<u32>,
    dims: vec2<u32>,
    n_points: u32,
    agg: u32,
    row_stride: u32,
    pad0: u32,
};

@group(0) @binding(0) var<uniform> b: BinUniform;
@group(0) @binding(1) var<storage, read> pts: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> vals: array<u32>;
@group(0) @binding(3) var<storage, read_write> cells: array<atomic<u32>>;

fn mulhi(a: u32, c: u32) -> u32 {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let c0 = c & 0xffffu;
    let c1 = c >> 16u;
    let p01 = a0 * c1 + ((a0 * c0) >> 16u);
    let p10 = a1 * c0 + (p01 & 0xffffu);
    return a1 * c1 + (p01 >> 16u) + (p10 >> 16u);
}

fn cell_1d(d_in: u32, shift: u32, m_hi: u32, m_lo: u32) -> u32 {
    let d = d_in << shift;
    let lo = d * m_hi;
    let s = lo + mulhi(d, m_lo);
    return mulhi(d, m_hi) + select(0u, 1u, s < lo);
}

fn add64(slot: u32, x: u32) {
    let old = atomicAdd(&cells[slot], x);
    if (old + x < old) {
        atomicAdd(&cells[slot + 1u], 1u);
    }
}

@compute @workgroup_size(256)
fn cs_bin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * b.row_stride + gid.x;
    if (i >= b.n_points) {
        return;
    }
    let q = pts[i];
    if (q.x == 0xffffffffu || q.y == 0xffffffffu) {
        return;
    }
    if (any(q < b.q_lo)) {
        return;
    }
    let d = q - b.q_lo;
    if (any(d > b.q_span)) {
        return;
    }
    let col = min(cell_1d(d.x, b.shift.x, b.m_hi.x, b.m_lo.x), b.dims.x - 1u);
    let iy = min(cell_1d(d.y, b.shift.y, b.m_hi.y, b.m_lo.y), b.dims.y - 1u);
    let cell = (b.dims.y - 1u - iy) * b.dims.x + col;
    if (b.agg == 0u) {
        atomicAdd(&cells[cell], 1u);
        return;
    }
    let v = vals[i];
    if (v == 0xffffffffu) {
        return;
    }
    let k = cell * 5u;
    atomicAdd(&cells[k], 1u);
    switch (b.agg) {
        case 1u: {
            add64(k + 1u, v);
        }
        case 2u: {
            atomicMin(&cells[k + 1u], v);
        }
        case 3u: {
            atomicMax(&cells[k + 1u], v);
        }
        default: {
            add64(k + 1u, v);
            let sq_lo = v * v;
            let sq_hi = mulhi(v, v);
            add64(k + 3u, sq_lo);
            atomicAdd(&cells[k + 4u], sq_hi);
        }
    }
}
