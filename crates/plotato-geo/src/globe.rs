//! 3D spherical globe geometry and fast land/ocean classification.

use crate::coastlines::world_coastlines;
use std::sync::OnceLock;

/// Converts `(lon_deg, lat_deg)` on a sphere of `radius` to right-handed 3D Cartesian `[x, y, z]`.
#[inline]
pub fn lonlat_to_sphere3d(lon_deg: f64, lat_deg: f64, radius: f64) -> [f64; 3] {
    let lon = lon_deg.to_radians();
    let lat = lat_deg.to_radians();
    let cos_lat = lat.cos();
    [
        radius * cos_lat * lon.cos(),
        radius * cos_lat * lon.sin(),
        radius * lat.sin(),
    ]
}

/// UV-sphere triangle mesh for hardware Z-buffered 3D globe rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobeMesh {
    pub vertices: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub lonlats: Vec<[f64; 2]>,
    pub indices: Vec<[u32; 3]>,
}

/// Builds a clean UV sphere mesh with `n_lat` latitude bands and `n_lon` longitude segments.
pub fn build_globe_mesh(n_lat: usize, n_lon: usize, radius: f64) -> GlobeMesh {
    if n_lat == 0 || n_lon == 0 {
        return GlobeMesh {
            vertices: Vec::new(),
            normals: Vec::new(),
            lonlats: Vec::new(),
            indices: Vec::new(),
        };
    }

    let n_lat = n_lat.max(2);
    let n_lon = n_lon.max(3);
    let stride = n_lon + 1;
    let n_verts = (n_lat + 1) * stride;
    let n_tris = 2 * (n_lat - 1) * n_lon;

    let mut vertices = Vec::with_capacity(n_verts);
    let mut normals = Vec::with_capacity(n_verts);
    let mut lonlats = Vec::with_capacity(n_verts);
    let mut indices = Vec::with_capacity(n_tris);

    for i in 0..=n_lat {
        let lat_deg = -90.0 + 180.0 * (i as f64) / (n_lat as f64);
        for j in 0..=n_lon {
            let lon_deg = -180.0 + 360.0 * (j as f64) / (n_lon as f64);
            let n = lonlat_to_sphere3d(lon_deg, lat_deg, 1.0);
            vertices.push([radius * n[0], radius * n[1], radius * n[2]]);
            normals.push(n);
            lonlats.push([lon_deg, lat_deg]);
        }
    }

    for i in 0..n_lat {
        for j in 0..n_lon {
            let v00 = (i * stride + j) as u32;
            let v01 = v00 + 1;
            let v10 = ((i + 1) * stride + j) as u32;
            let v11 = v10 + 1;

            // Outward CCW winding: skip degenerate triangles touching the South/North poles.
            if i > 0 {
                indices.push([v00, v01, v11]);
            }
            if i < n_lat - 1 {
                indices.push([v00, v11, v10]);
            }
        }
    }

    GlobeMesh {
        vertices,
        normals,
        lonlats,
        indices,
    }
}

fn coastline_bboxes() -> &'static [[f64; 4]] {
    static BBOXES: OnceLock<Vec<[f64; 4]>> = OnceLock::new();
    BBOXES
        .get_or_init(|| {
            world_coastlines()
                .iter()
                .map(|poly| {
                    let mut min_lon = f64::INFINITY;
                    let mut max_lon = f64::NEG_INFINITY;
                    let mut min_lat = f64::INFINITY;
                    let mut max_lat = f64::NEG_INFINITY;
                    for &(lon, lat) in *poly {
                        min_lon = min_lon.min(lon);
                        max_lon = max_lon.max(lon);
                        min_lat = min_lat.min(lat);
                        max_lat = max_lat.max(lat);
                    }
                    [min_lon, max_lon, min_lat, max_lat]
                })
                .collect()
        })
        .as_slice()
}

/// Fast ray-casting point-in-polygon check against `world_coastlines()`.
pub fn point_in_land(lon_deg: f64, lat_deg: f64) -> bool {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !(-90.0..=90.0).contains(&lat_deg) {
        return false;
    }
    if lat_deg <= -89.999 {
        return true;
    }

    let lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    let polygons = world_coastlines();
    let bboxes = coastline_bboxes();

    for (poly, bbox) in polygons.iter().zip(bboxes.iter()) {
        if lon < bbox[0] || lon > bbox[1] || lat_deg < bbox[2] || lat_deg > bbox[3] {
            continue;
        }
        let mut inside = false;
        for edge in poly.windows(2) {
            let (x1, y1) = edge[0];
            let (x2, y2) = edge[1];
            if (y1 > lat_deg) != (y2 > lat_deg) {
                let x_intersect = x1 + (lat_deg - y1) * (x2 - x1) / (y2 - y1);
                if lon < x_intersect {
                    inside = !inside;
                }
            }
        }
        if inside {
            return true;
        }
    }
    false
}

/// Fast 2x2-supersampled scanline rasterization of `world_coastlines()` into an equirectangular
/// grayscale land mask (`0` = ocean, `255` = land).
///
/// Pixel `(col, row)` maps to `lon = -180 + (col + 0.5) / width * 360`,
/// `lat = 90 - (row + 0.5) / height * 180` (row 0 = North Pole, row `height-1` = South Pole).
pub fn land_mask_equirectangular(width: usize, height: usize) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let polygons = world_coastlines();
    let bboxes = coastline_bboxes();
    let mut out = vec![0u8; width * height];
    let mut crossings: Vec<f64> = Vec::with_capacity(64);
    let sub_offsets = [-0.25_f64, 0.25_f64];

    for row in 0..height {
        let mut row_accum = vec![0u8; width];
        for &dy in &sub_offsets {
            let lat = 90.0 - ((row as f64 + 0.5 + dy) / height as f64) * 180.0;
            if lat <= -89.99 {
                for v in &mut row_accum {
                    *v = v.saturating_add(2);
                }
                continue;
            }
            for (poly, bbox) in polygons.iter().zip(bboxes.iter()) {
                if lat < bbox[2] || lat > bbox[3] {
                    continue;
                }
                crossings.clear();
                for edge in poly.windows(2) {
                    let (x1, y1) = edge[0];
                    let (x2, y2) = edge[1];
                    if (y1 > lat) != (y2 > lat) {
                        crossings.push(x1 + (lat - y1) * (x2 - x1) / (y2 - y1));
                    }
                }
                if crossings.len() < 2 {
                    continue;
                }
                crossings.sort_by(|a, b| a.total_cmp(b));
                for pair in crossings.as_chunks::<2>().0 {
                    let x_lo = ((pair[0] + 180.0) / 360.0) * width as f64;
                    let x_hi = ((pair[1] + 180.0) / 360.0) * width as f64;
                    let c_start = (x_lo.floor() as isize).clamp(0, width as isize) as usize;
                    let c_end = (x_hi.ceil() as isize).clamp(0, width as isize) as usize;
                    for (col, acc) in row_accum.iter_mut().enumerate().take(c_end).skip(c_start) {
                        for &dx in &sub_offsets {
                            let sx = col as f64 + 0.5 + dx;
                            if sx >= x_lo && sx < x_hi {
                                *acc = acc.saturating_add(1);
                            }
                        }
                    }
                }
            }
        }
        let row_slice = &mut out[row * width..(row + 1) * width];
        for col in 0..width {
            // 0..=4 sub-samples -> 0, 64, 128, 191, 255
            let hits = row_accum[col].min(4);
            row_slice[col] = match hits {
                0 => 0,
                1 => 64,
                2 => 128,
                3 => 191,
                _ => 255,
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_coordinates_match_right_handed_convention() {
        let p0 = lonlat_to_sphere3d(0.0, 0.0, 2.0);
        assert!((p0[0] - 2.0).abs() < 1e-12 && p0[1].abs() < 1e-12 && p0[2].abs() < 1e-12);

        let p90 = lonlat_to_sphere3d(90.0, 0.0, 2.0);
        assert!(p90[0].abs() < 1e-12 && (p90[1] - 2.0).abs() < 1e-12 && p90[2].abs() < 1e-12);

        let np = lonlat_to_sphere3d(37.0, 90.0, 2.0);
        assert!(np[0].abs() < 1e-12 && np[1].abs() < 1e-12 && (np[2] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn globe_mesh_topology_normals_and_outward_winding() {
        let mesh = build_globe_mesh(18, 36, 1.5);
        assert_eq!(mesh.vertices.len(), 19 * 37);
        assert_eq!(mesh.normals.len(), mesh.vertices.len());
        assert_eq!(mesh.lonlats.len(), mesh.vertices.len());
        assert_eq!(mesh.indices.len(), 2 * 17 * 36);

        for (v, n) in mesh.vertices.iter().zip(mesh.normals.iter()) {
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((r - 1.5).abs() < 1e-12);
            assert!((nl - 1.0).abs() < 1e-12);
        }

        // Verify every triangle has positive area and outward CCW normal
        for &[a, b, c] in &mesh.indices {
            let va = mesh.vertices[a as usize];
            let vb = mesh.vertices[b as usize];
            let vc = mesh.vertices[c as usize];
            let ab = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
            let ac = [vc[0] - va[0], vc[1] - va[1], vc[2] - va[2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            let centroid = [
                (va[0] + vb[0] + vc[0]) / 3.0,
                (va[1] + vb[1] + vc[1]) / 3.0,
                (va[2] + vb[2] + vc[2]) / 3.0,
            ];
            let dot = cross[0] * centroid[0] + cross[1] * centroid[1] + cross[2] * centroid[2];
            assert!(
                dot > 0.0,
                "triangle [{a},{b},{c}] has inward/zero normal: dot={dot}"
            );
        }

        let empty = build_globe_mesh(0, 10, 1.0);
        assert!(empty.vertices.is_empty() && empty.indices.is_empty());
    }

    #[test]
    fn coastlines_structure_and_point_in_land() {
        let polys = world_coastlines();
        assert!(polys.len() >= 100);
        let total_verts: usize = polys.iter().map(|p| p.len()).sum();
        assert!(
            total_verts >= 4000,
            "expected Natural Earth 110m coastline vertices (>=4000), got {total_verts}"
        );
        for poly in polys {
            assert!(poly.len() >= 4);
            assert_eq!(poly.first(), poly.last());
        }

        // Major land points across continents & islands
        let land_cities = [
            ("London", -0.1, 51.5),
            ("Chicago", -87.6, 41.9),
            ("Sydney", 150.8, -33.87),
            ("Tokyo", 139.7, 35.7),
            ("Paris", 2.35, 48.85),
            ("Cairo", 31.2, 30.0),
            ("Beijing", 116.4, 39.9),
            ("Moscow", 37.6, 55.75),
            ("Cape Town", 18.4, -33.9),
            ("Sao Paulo", -46.6, -23.55),
            ("Mexico City", -99.13, 19.43),
            ("Dublin", -6.26, 53.35),
            ("Reykjavik", -21.9, 64.15),
            ("Nuuk", -51.7, 64.18),
            ("Havana", -82.36, 23.13),
            ("Jakarta", 106.8, -6.2),
            ("Antananarivo", 47.5, -18.9),
            ("South Pole", 0.0, -90.0),
        ];
        for (name, lon, lat) in land_cities {
            assert!(
                point_in_land(lon, lat),
                "{name} ({lon}, {lat}) should be land"
            );
        }

        // Major oceans & seas
        let ocean_points = [
            ("Pacific", -140.0, 0.0),
            ("North Atlantic", -35.0, 25.0),
            ("South Atlantic", -15.0, -25.0),
            ("Indian Ocean", 75.0, -20.0),
            ("Arctic Ocean", 0.0, 85.0),
            ("Mediterranean Sea", 18.0, 35.0),
            ("Gulf of Mexico", -90.0, 25.0),
            ("Hudson Bay", -85.0, 60.0),
            ("Red Sea", 38.0, 20.0),
        ];
        for (name, lon, lat) in ocean_points {
            assert!(
                !point_in_land(lon, lat),
                "{name} ({lon}, {lat}) should be ocean"
            );
        }
    }
}
