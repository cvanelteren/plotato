//! Additional pure-Rust geographic map projection implementations and preset metadata.

pub mod healpix;
pub mod historic_and_presets;
pub mod oblique_mercator;
pub mod pseudocylindrical;
pub mod spilhaus;

/// Wraps a longitude in degrees into `[-180.0, 180.0]`, preserving exact `-180.0` and `+180.0`
/// without overflowing near `f64::MAX` or losing precision on large multi-wrap inputs.
#[inline]
pub(crate) fn normalize_lon_keep_180(lon_deg: f64) -> f64 {
    if (-180.0..=180.0).contains(&lon_deg) {
        lon_deg
    } else {
        let r = lon_deg.rem_euclid(360.0);
        if r > 180.0 {
            r - 360.0
        } else if r == 180.0 && lon_deg < 0.0 {
            -180.0
        } else {
            r
        }
    }
}

/// Error-free transformation `a + b = s + e` (Knuth TwoSum).
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// Error-free transformation `a * b = p + e` using hardware FMA.
#[inline]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

#[inline]
pub(crate) fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = two_sum(a.0, b.0);
    two_sum(s, e + a.1 + b.1)
}

#[inline]
pub(crate) fn dd_sub(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    dd_add(a, (-b.0, -b.1))
}

#[inline]
pub(crate) fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p, e) = two_prod(a.0, b.0);
    two_sum(p, e + a.0 * b.1 + a.1 * b.0)
}

#[inline]
pub(crate) fn dd_sqr(a: (f64, f64)) -> (f64, f64) {
    dd_mul(a, a)
}

#[inline]
pub(crate) fn dd_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let q1 = a.0 / b.0;
    let r = dd_sub(a, dd_mul((q1, 0.0), b));
    two_sum(q1, r.0 / b.0)
}

#[inline]
pub(crate) fn dd_sqrt(a: (f64, f64)) -> (f64, f64) {
    if a.0 <= 0.0 {
        return (0.0, 0.0);
    }
    let x = a.0.sqrt();
    let r = dd_sub(a, dd_sqr((x, 0.0)));
    two_sum(x, r.0 / (2.0 * x))
}
