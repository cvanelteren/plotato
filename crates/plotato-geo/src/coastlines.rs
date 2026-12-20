//! Public-domain Natural Earth 110m world land/coastline polygons (CC0).
//!
//! Packed at 0.01-degree fixed-point precision (`data/ne_110m_land.bin`, ~20.8 KB,
//! 127 land polygons / 5,091 vertices) and decoded lazily once on first access.

use std::sync::OnceLock;

static NE_110M_LAND_BYTES: &[u8] = include_bytes!("../data/ne_110m_land.bin");

pub(crate) fn decode_polygons(bytes: &[u8]) -> &'static [&'static [(f64, f64)]] {
    assert!(bytes.len() >= 4, "invalid packed geo polygon buffer");
    let count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let mut offset = 4usize;
    let mut slices: Vec<&'static [(f64, f64)]> = Vec::with_capacity(count);
    for _ in 0..count {
        let n_pts = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        offset += 4;
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_pts);
        for _ in 0..n_pts {
            let ilon = i16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
            let ilat = i16::from_le_bytes(bytes[offset + 2..offset + 4].try_into().unwrap());
            offset += 4;
            pts.push((ilon as f64 / 100.0, ilat as f64 / 100.0));
        }
        slices.push(Box::leak(pts.into_boxed_slice()));
    }
    Box::leak(slices.into_boxed_slice())
}

/// Returns the 127 public-domain Natural Earth 110m land/coastline polygons in `(lon_deg, lat_deg)`.
pub fn world_coastlines() -> &'static [&'static [(f64, f64)]] {
    static LAND: OnceLock<&'static [&'static [(f64, f64)]]> = OnceLock::new();
    LAND.get_or_init(|| decode_polygons(NE_110M_LAND_BYTES))
}

#[cfg(test)]
pub(crate) fn fnv1a_polylines(lines: &[&[(f64, f64)]]) -> u64 {
    let mut h = 0xCBF29CE484222325_u64;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001B3);
        }
    };
    feed(&(lines.len() as u32).to_le_bytes());
    for line in lines {
        feed(&(line.len() as u32).to_le_bytes());
        for &(lon, lat) in *line {
            feed(&lon.to_le_bytes());
            feed(&lat.to_le_bytes());
        }
    }
    h
}
