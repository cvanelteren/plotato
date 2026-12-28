//! Shared 2D Cartesian wind-barb and hexbin lowering (`Barbs`, `HexBin`).

use super::{Ink, MarkSink, Role, Scalar, ShapeStyle};
use crate::{
    BarbFlip, BarbIncrements, ColorNorm, CoreError, FigureSpec, build_barb_geometry,
    compute_hexbin, resolve_barb_flip, resolve_barb_scalar_bounds,
};
use plotato_style::{Color, HatchPattern};

fn resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    (
        vmin.filter(|v| v.is_finite()).unwrap_or(lo),
        vmax.filter(|v| v.is_finite()).unwrap_or(hi),
    )
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::HexBin`.
pub struct HexBinMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub gridsize: usize,
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub norm: &'a ColorNorm,
    pub alpha: f32,
}

/// Lower a Cartesian hexbin series into `k`.
pub fn lower_hexbin<K: MarkSink>(
    m: &HexBinMark<'_>,
    spec: &FigureSpec,
    k: &mut K,
) -> Result<(), CoreError> {
    let cells = compute_hexbin(m.x, m.y, m.gridsize);
    if cells.is_empty() {
        return Ok(());
    }
    let cmap = k.resolve_colormap(spec, m.colormap)?;
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_vmin_vmax(&counts, m.vmin, m.vmax);
    let eff_alpha = m.alpha.clamp(0.0, 1.0);
    let edge_w = K::PROFILE.hexbin_edge_width;

    k.crisp_group(true);
    for cell in &cells {
        let t = m.norm.normalize(cell.count as f64, lo, hi);
        let col = cmap.sample(t);
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            continue;
        }
        let mut pts = [(K::S::from_f64(0.0), K::S::from_f64(0.0)); 6];
        let mut ok = true;
        for (idx, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = k.map(vx, vy) {
                pts[idx] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let edge = (edge_w > 0.0).then_some((col, edge_w));
        k.convex_polygon(
            &pts,
            ShapeStyle::new(col, edge, eff_alpha, HatchPattern::None),
        );
    }
    k.crisp_group(false);
    Ok(())
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Barbs`.
pub struct BarbsMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub u: &'a [f64],
    pub v: &'a [f64],
    pub color: Color,
    pub length_pt: f64,
    pub linewidth: f64,
    pub alpha: f32,
    pub increments: Option<BarbIncrements>,
    pub flip_barb: Option<&'a BarbFlip>,
    pub c_values: Option<&'a [f64]>,
    pub colormap: Option<&'a str>,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
}

/// Lower a Cartesian wind-barb series into `k`.
pub fn lower_barbs<K: MarkSink>(
    m: &BarbsMark<'_>,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    k: &mut K,
) -> Result<(), CoreError> {
    let n = m.x.len().min(m.y.len()).min(m.u.len()).min(m.v.len());
    if n == 0 {
        return Ok(());
    }
    let cmap = match m.colormap {
        Some(name) => Some(k.resolve_colormap(spec, name)?),
        None => None,
    };
    let (cmin, cmax) = if cmap.is_some() {
        resolve_barb_scalar_bounds(&m.u[..n], &m.v[..n], m.c_values, m.vmin, m.vmax)
    } else {
        (0.0, 1.0)
    };
    let inc = m.increments.unwrap_or_default();
    let p = K::PROFILE;
    let lw = if p.barb_lw_floor > 0.0 {
        m.linewidth.max(p.barb_lw_floor)
    } else if m.linewidth.is_finite() && m.linewidth > 0.0 {
        m.linewidth
    } else {
        p.barb_lw_fallback
    };
    let (invert_x, invert_y) = k.axis_invert();
    let sx_dir = if invert_x { -1.0 } else { 1.0 };
    let sy_dir = if invert_y { 1.0 } else { -1.0 };

    for i in 0..n {
        let (ui, vi) = (m.u[i], m.v[i]);
        if !ui.is_finite() || !vi.is_finite() {
            continue;
        }
        let Some((px, py)) = k.map(m.x[i], m.y[i]) else {
            continue;
        };
        let speed = ui.hypot(vi);
        if !speed.is_finite() {
            continue;
        }
        let pt_col = if let Some(ref cm) = cmap {
            let scalar = m
                .c_values
                .and_then(|cv| cv.get(i).copied())
                .unwrap_or(speed);
            if !scalar.is_finite() {
                continue;
            }
            cm.sample(color_norm.normalize(scalar, cmin, cmax))
        } else {
            m.color
        };
        let eff_alpha = (pt_col.a * m.alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            continue;
        }
        let ink = Ink {
            color: pt_col,
            alpha: m.alpha,
            width_pt: lw,
        };
        let flip = resolve_barb_flip(m.flip_barb, i, false, m.y[i]);
        let geom = build_barb_geometry(
            px.to_f64(),
            py.to_f64(),
            ui * sx_dir,
            vi * sy_dir,
            speed,
            m.length_pt,
            flip,
            inc,
        );
        if let Some(r) = geom.calm_radius {
            k.calm_circle((px, py), k.len(r), ink);
            continue;
        }
        if let Some((a, b)) = geom.shaft {
            k.segment(
                Role::Round,
                (K::S::from_f64(a[0]), K::S::from_f64(a[1])),
                (K::S::from_f64(b[0]), K::S::from_f64(b[1])),
                ink,
            );
        }
        for tri in &geom.flags {
            let pts = [
                (K::S::from_f64(tri[0][0]), K::S::from_f64(tri[0][1])),
                (K::S::from_f64(tri[1][0]), K::S::from_f64(tri[1][1])),
                (K::S::from_f64(tri[2][0]), K::S::from_f64(tri[2][1])),
            ];
            k.convex_polygon(
                &pts,
                ShapeStyle::new(pt_col, None, m.alpha, HatchPattern::None),
            );
        }
        for &(a, b) in &geom.barbs {
            k.segment(
                Role::Round,
                (K::S::from_f64(a[0]), K::S::from_f64(a[1])),
                (K::S::from_f64(b[0]), K::S::from_f64(b[1])),
                ink,
            );
        }
    }

    Ok(())
}
