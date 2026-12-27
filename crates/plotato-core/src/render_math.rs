//! Shared renderer math helpers used across core, SVG, PDF, Typst, CPU-direct, and GPU backends.

use crate::SeriesSpec;

/// Return the 2D drawing z-order of a series (`0` for 3D series variants).
#[inline]
pub fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::GeoMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

/// Clip a triangle of `(point, scalar_value)` vertices against `[blo, bhi]` into a stack buffer.
///
/// Returns the number of output vertices written to `out` (`0` if clipped to fewer than 3 vertices).
pub fn clip_tri_to_band_stack(
    tri: &[([f64; 2], f64); 3],
    blo: f64,
    bhi: f64,
    out: &mut [(f64, f64); 8],
) -> usize {
    let mut tmp1 = [([0.0; 2], 0.0); 8];
    let n1 = clip_poly_halfplane_stack(tri, blo, true, &mut tmp1);
    if n1 < 3 {
        return 0;
    }
    let mut tmp2 = [([0.0; 2], 0.0); 8];
    let n2 = clip_poly_halfplane_stack(&tmp1[..n1], bhi, false, &mut tmp2);
    if n2 < 3 {
        return 0;
    }
    for (dst, &(p, _)) in out[..n2].iter_mut().zip(tmp2[..n2].iter()) {
        *dst = (p[0], p[1]);
    }
    n2
}

fn clip_poly_halfplane_stack(
    poly: &[([f64; 2], f64)],
    thresh: f64,
    keep_ge: bool,
    out: &mut [([f64; 2], f64); 8],
) -> usize {
    let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
    let intersect = |a: ([f64; 2], f64), b: ([f64; 2], f64)| -> ([f64; 2], f64) {
        let dv = b.1 - a.1;
        let t = if dv.abs() < 1e-18 {
            0.5
        } else {
            ((thresh - a.1) / dv).clamp(0.0, 1.0)
        };
        (
            [
                a.0[0] + t * (b.0[0] - a.0[0]),
                a.0[1] + t * (b.0[1] - a.0[1]),
            ],
            thresh,
        )
    };

    if poly.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev.1);
    for &curr in poly {
        let curr_in = inside(curr.1);
        if curr_in {
            if !prev_in && count < out.len() {
                out[count] = intersect(prev, curr);
                count += 1;
            }
            if count < out.len() {
                out[count] = curr;
                count += 1;
            }
        } else if prev_in && count < out.len() {
            out[count] = intersect(prev, curr);
            count += 1;
        }
        prev = curr;
        prev_in = curr_in;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StepMode;
    use plotato_style::{Color, LineStyle, MarkerShape};

    #[test]
    fn series_zorder_preserves_2d_and_zeroes_3d_variants() {
        let line = SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            label: None,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 7,
            bounds_override: None,
            exclude_from_bounds: false,
        };
        assert_eq!(series_zorder(&line), 7);

        let geo_mesh = SeriesSpec::GeoMesh {
            lons: vec![0.0, 1.0, 1.0],
            lats: vec![0.0, 0.0, 1.0],
            cell_offsets: vec![0, 3],
            values: vec![1.0],
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: -3,
        };
        assert_eq!(series_zorder(&geo_mesh), -3);

        let surface = SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 1.0, 1.0],
            z: vec![0.0, 1.0, 1.0, 2.0],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        };
        assert_eq!(series_zorder(&surface), 0);
    }

    fn clip_tri_reference_vec(tri: &[([f64; 2], f64); 3], blo: f64, bhi: f64) -> Vec<(f64, f64)> {
        fn clip_halfplane(
            poly: &[([f64; 2], f64)],
            thresh: f64,
            keep_ge: bool,
        ) -> Vec<([f64; 2], f64)> {
            let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
            let intersect = |a: ([f64; 2], f64), b: ([f64; 2], f64)| -> ([f64; 2], f64) {
                let dv = b.1 - a.1;
                let t = if dv.abs() < 1e-18 {
                    0.5
                } else {
                    ((thresh - a.1) / dv).clamp(0.0, 1.0)
                };
                (
                    [
                        a.0[0] + t * (b.0[0] - a.0[0]),
                        a.0[1] + t * (b.0[1] - a.0[1]),
                    ],
                    thresh,
                )
            };
            let mut out = Vec::with_capacity(poly.len() + 2);
            if poly.is_empty() {
                return out;
            }
            let mut prev = poly[poly.len() - 1];
            let mut prev_in = inside(prev.1);
            for &curr in poly {
                let curr_in = inside(curr.1);
                if curr_in {
                    if !prev_in {
                        out.push(intersect(prev, curr));
                    }
                    out.push(curr);
                } else if prev_in {
                    out.push(intersect(prev, curr));
                }
                prev = curr;
                prev_in = curr_in;
            }
            out
        }
        let p1 = clip_halfplane(tri, blo, true);
        if p1.len() < 3 {
            return Vec::new();
        }
        let p2 = clip_halfplane(&p1, bhi, false);
        if p2.len() < 3 {
            return Vec::new();
        }
        p2.into_iter().map(|(p, _)| (p[0], p[1])).collect()
    }

    #[test]
    fn clip_tri_to_band_stack_handles_edges_plateaus_nans_and_exact_parity() {
        let mut out = [(0.0, 0.0); 8];

        // Fully inside band preserves all 3 vertices in order.
        let inside_tri = [([0.0, 0.0], 1.0), ([2.0, 0.0], 1.5), ([0.0, 2.0], 2.0)];
        let n = clip_tri_to_band_stack(&inside_tri, 0.5, 2.5, &mut out);
        assert_eq!(&out[..n], &[(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)]);

        // Fully outside band or inverted band yields 0.
        assert_eq!(clip_tri_to_band_stack(&inside_tri, 3.0, 4.0, &mut out), 0);
        assert_eq!(clip_tri_to_band_stack(&inside_tri, -2.0, 0.0, &mut out), 0);
        assert_eq!(clip_tri_to_band_stack(&inside_tri, 2.0, 1.0, &mut out), 0);

        // Plateau sitting exactly on lower or upper boundary is kept (inclusive bounds).
        let plateau = [([0.0, 0.0], 1.0), ([1.0, 0.0], 1.0), ([0.0, 1.0], 1.0)];
        let n_lo = clip_tri_to_band_stack(&plateau, 1.0, 2.0, &mut out);
        assert_eq!(&out[..n_lo], &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);
        let n_hi = clip_tri_to_band_stack(&plateau, 0.0, 1.0, &mut out);
        assert_eq!(&out[..n_hi], &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);
        let n_eq = clip_tri_to_band_stack(&plateau, 1.0, 1.0, &mut out);
        assert_eq!(&out[..n_eq], &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);

        // Straddling both blo and bhi produces a 4-vertex trapezoid in exact vertex order.
        let ramp = [([0.0, 0.0], 0.0), ([4.0, 0.0], 4.0), ([0.0, 4.0], 4.0)];
        let n_band = clip_tri_to_band_stack(&ramp, 1.0, 3.0, &mut out);
        assert_eq!(n_band, 4);
        assert_eq!(out[..n_band], clip_tri_reference_vec(&ramp, 1.0, 3.0)[..]);

        // NaN scalar values are treated as outside both half-planes and match bit-for-bit.
        let nan_tri = [([0.0, 0.0], f64::NAN), ([2.0, 0.0], 1.0), ([0.0, 2.0], 2.0)];
        let n_nan = clip_tri_to_band_stack(&nan_tri, 0.0, 3.0, &mut out);
        let expected_nan = clip_tri_reference_vec(&nan_tri, 0.0, 3.0);
        assert_eq!(n_nan, expected_nan.len());
        for (&(ax, ay), &(bx, by)) in out[..n_nan].iter().zip(expected_nan.iter()) {
            assert_eq!(ax.is_nan(), bx.is_nan());
            assert_eq!(ay.is_nan(), by.is_nan());
            if !ax.is_nan() {
                assert_eq!(ax.to_bits(), bx.to_bits());
            }
            if !ay.is_nan() {
                assert_eq!(ay.to_bits(), by.to_bits());
            }
        }
        let all_nan = [
            ([0.0, 0.0], f64::NAN),
            ([1.0, 0.0], f64::NAN),
            ([0.0, 1.0], f64::NAN),
        ];
        assert_eq!(clip_tri_to_band_stack(&all_nan, 0.0, 1.0, &mut out), 0);

        // Near-zero scalar delta exercises the 1e-18 midpoint fallback.
        let tiny_dv = [
            ([0.0, 0.0], 1.0 - 1e-19),
            ([2.0, 0.0], 1.0 + 1e-19),
            ([0.0, 2.0], 2.0),
        ];
        let n_tiny = clip_tri_to_band_stack(&tiny_dv, 1.0, 1.5, &mut out);
        assert_eq!(
            out[..n_tiny],
            clip_tri_reference_vec(&tiny_dv, 1.0, 1.5)[..]
        );

        // Sweep varied triangles and band thresholds for exact bit-for-bit parity.
        let tris = [
            [([0.0, 0.0], 0.0), ([1.0, 0.0], 0.5), ([0.5, 1.0], 1.0)],
            [([0.0, 0.0], 1.0), ([1.0, 0.0], 0.0), ([0.5, 1.0], 0.5)],
            [([0.0, 0.0], 0.5), ([1.0, 0.0], 0.5), ([0.5, 1.0], 1.0)],
            [([0.0, 0.0], 0.0), ([1.0, 0.0], 0.5), ([0.5, 1.0], 0.5)],
            [([-2.0, 3.0], -5.0), ([4.0, -1.0], 2.5), ([1.0, 6.0], 10.0)],
        ];
        let bands = [
            (-10.0, 20.0),
            (0.0, 0.25),
            (0.25, 0.75),
            (0.5, 0.5),
            (0.5, 1.0),
            (0.0, 0.5),
            (1.0, 2.0),
        ];
        for tri in &tris {
            for &(blo, bhi) in &bands {
                let n_s = clip_tri_to_band_stack(tri, blo, bhi, &mut out);
                let expected = clip_tri_reference_vec(tri, blo, bhi);
                assert_eq!(&out[..n_s], &expected[..]);
            }
        }
    }
}
