//! GPU vertex-colored triangle mesh and contour polyline emitters for `MeshSink`.

use std::collections::HashSet;

use plotato_core::marks::{ColoredVert, ContourLineStyle, Ink};
use plotato_style::{Color, LineStyle};

use crate::tessellate::{MeshBuilder2D, color_to_arr};

/// Emit Gouraud vertex-colored triangles with deduplicated edge strokes (`TriColor`).
pub(crate) fn tessellate_tricolor(
    b2: &mut MeshBuilder2D,
    verts: &[Option<ColoredVert<f64>>],
    tris: &[[u32; 3]],
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    let n = verts.len();
    let mut mapped: Vec<Option<(f64, f64, u32)>> = vec![None; n];
    for (i, v) in verts.iter().enumerate() {
        if let Some((px, py, col)) = *v {
            let vid = b2.push_vert(px, py, color_to_arr(col, alpha));
            mapped[i] = Some((px, py, vid));
        }
    }

    let draw_fill = alpha > 0.0;
    let draw_edges = edgecolor.is_some() && edgewidth.is_finite() && edgewidth > 0.0;
    let mut seen_edges: HashSet<(u32, u32)> = if draw_edges {
        HashSet::with_capacity(tris.len() * 2)
    } else {
        HashSet::new()
    };
    let ecol = edgecolor
        .map(|ec| color_to_arr(ec, alpha))
        .unwrap_or([0.0; 4]);

    for &[i0, i1, i2] in tris {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        if let (Some(p0), Some(p1), Some(p2)) = (mapped[u0], mapped[u1], mapped[u2]) {
            if draw_fill {
                b2.push_tri(p0.2, p1.2, p2.2);
            }
            if draw_edges && ecol[3] > 0.0 {
                for (a, b, pa, pb) in [
                    (i0, i1, (p0.0, p0.1), (p1.0, p1.1)),
                    (i1, i2, (p1.0, p1.1), (p2.0, p2.1)),
                    (i2, i0, (p2.0, p2.1), (p0.0, p0.1)),
                ] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if seen_edges.insert(key) {
                        b2.push_line_segment(pa.0, pa.1, pb.0, pb.1, edgewidth, ecol);
                    }
                }
            }
        }
    }
}

/// Emit stroked contour polyline runs (`Contour` and `TriContour`).
pub(crate) fn tessellate_tricontour(
    b2: &mut MeshBuilder2D,
    runs: &[Vec<(f64, f64)>],
    ink: Ink,
    style: ContourLineStyle,
) {
    let col = color_to_arr(ink.color, ink.alpha);
    if col[3] <= 0.0 {
        return;
    }
    let ls = match style {
        ContourLineStyle::DefaultSolid => LineStyle::Solid,
        ContourLineStyle::Explicit(ls) => ls,
        ContourLineStyle::MonoNegDash => LineStyle::Dashed,
    };
    for run in runs {
        if run.len() >= 2 {
            b2.push_polyline(run, ink.width_pt, ls, col);
        }
    }
}
