//! Triangle scalar band clipping helper shared by PDF geo/polar contour renderers.

/// Clip a triangle `[(pt, scalar); 3]` against `lo <= scalar <= hi` via Sutherland-Hodgman.
pub(in crate::draw) fn clip_tri_scalar_band(
    tri: &[([f64; 2], f64); 3],
    lo: f64,
    hi: f64,
) -> Vec<[f64; 2]> {
    fn clip_halfplane(
        poly: &[([f64; 2], f64)],
        threshold: f64,
        keep_ge: bool,
    ) -> Vec<([f64; 2], f64)> {
        if poly.is_empty() {
            return Vec::new();
        }
        let inside = |v: f64| {
            if keep_ge {
                v >= threshold
            } else {
                v <= threshold
            }
        };
        let mut out = Vec::with_capacity(poly.len() + 2);
        let n = poly.len();
        for i in 0..n {
            let (pa, va) = poly[i];
            let (pb, vb) = poly[(i + 1) % n];
            let ina = inside(va);
            let inb = inside(vb);
            let interp = || -> ([f64; 2], f64) {
                let denom = vb - va;
                let t = if denom.abs() < 1e-15 {
                    0.5
                } else {
                    ((threshold - va) / denom).clamp(0.0, 1.0)
                };
                (
                    [pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])],
                    threshold,
                )
            };
            match (ina, inb) {
                (true, true) => out.push((pb, vb)),
                (true, false) => out.push(interp()),
                (false, true) => {
                    out.push(interp());
                    out.push((pb, vb));
                }
                (false, false) => {}
            }
        }
        out
    }

    let step1 = clip_halfplane(tri, lo, true);
    let step2 = clip_halfplane(&step1, hi, false);
    step2.into_iter().map(|(p, _)| p).collect()
}
