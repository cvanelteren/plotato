//! Shared 2D Cartesian lowering for `SeriesSpec::Contour` (entrypoint and stroked contours).

use super::contour_filled::lower_contour_filled;
use super::meshes::resolve_contour_levels_and_bounds;
use super::{ContourLineStyle, Ink, MarkSink};
use crate::{ColorNorm, ColorbarExtend, CoreError, FigureSpec, compute_contours};
use plotato_style::LineStyle;

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Contour`.
pub struct ContourMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub z: &'a [f64],
    pub nrows: usize,
    pub ncols: usize,
    pub levels: &'a [f64],
    pub filled: bool,
    pub extend: ColorbarExtend,
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub linewidth: f64,
    pub linewidths: Option<&'a [f64]>,
    pub linestyles: Option<&'a [LineStyle]>,
    pub alpha: f32,
}

/// Lower a Cartesian `Contour` series into `k`.
pub fn lower_contour<K: MarkSink>(
    m: &ContourMark<'_>,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    k: &mut K,
) -> Result<(), CoreError> {
    if m.nrows < 2 || m.ncols < 2 || m.nrows.checked_mul(m.ncols) != Some(m.z.len()) {
        return Ok(());
    }
    let is_1d = m.x.len() == m.ncols && m.y.len() == m.nrows;
    let is_2d = m.x.len() == m.z.len() && m.y.len() == m.z.len();
    if !is_1d && !is_2d {
        return Ok(());
    }

    let cmap = k.resolve_colormap(spec, m.colormap)?;
    let (resolved_levels, lo, hi, zmin, zmax) = resolve_contour_levels_and_bounds(
        m.z,
        m.levels,
        m.filled,
        m.vmin,
        m.vmax,
        K::PROFILE.contour_levels_use_vmin_vmax,
        false,
    );
    if resolved_levels.is_empty() {
        return Ok(());
    }
    if K::PROFILE.contour_skip_zero_alpha && m.alpha.clamp(0.0, 1.0) <= 0.0 {
        return Ok(());
    }

    if m.filled {
        lower_contour_filled(
            m,
            is_1d,
            &cmap,
            &resolved_levels,
            lo,
            hi,
            zmin,
            zmax,
            color_norm,
            k,
        );
    } else {
        lower_contour_lines(m, is_1d, &cmap, &resolved_levels, lo, hi, color_norm, k);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_contour_lines<K: MarkSink>(
    m: &ContourMark<'_>,
    is_1d: bool,
    cmap: &plotato_style::Colormap,
    resolved_levels: &[f64],
    lo: f64,
    hi: f64,
    color_norm: &ColorNorm,
    k: &mut K,
) {
    let custom_lw = m.linewidths.filter(|v| !v.is_empty());
    if custom_lw.is_none() && K::PROFILE.contour_skip_nonpositive_lw && m.linewidth <= 0.0 {
        return;
    }
    let (row_idx, col_idx) = contour_stride_indices(m.nrows, m.ncols, k.contour_max_grid_dim());
    let contour_levels = if row_idx.len() == m.nrows && col_idx.len() == m.ncols {
        compute_contours(m.x, m.y, m.z, m.nrows, m.ncols, resolved_levels)
    } else {
        let sr = row_idx.len();
        let sc = col_idx.len();
        let mut sz = Vec::with_capacity(sr * sc);
        let (sx, sy) = if is_1d {
            let sx: Vec<f64> = col_idx.iter().map(|&c| m.x[c]).collect();
            let sy: Vec<f64> = row_idx.iter().map(|&r| m.y[r]).collect();
            for &r in &row_idx {
                for &c in &col_idx {
                    sz.push(m.z[r * m.ncols + c]);
                }
            }
            (sx, sy)
        } else {
            let mut sx = Vec::with_capacity(sr * sc);
            let mut sy = Vec::with_capacity(sr * sc);
            for &r in &row_idx {
                for &c in &col_idx {
                    let idx = r * m.ncols + c;
                    sx.push(m.x[idx]);
                    sy.push(m.y[idx]);
                    sz.push(m.z[idx]);
                }
            }
            (sx, sy)
        };
        compute_contours(&sx, &sy, &sz, sr, sc, resolved_levels)
    };

    let default_lw = if K::PROFILE.contour_lw_floor > 0.0 {
        m.linewidth.max(K::PROFILE.contour_lw_floor)
    } else {
        m.linewidth
    };
    let eff_alpha = if K::PROFILE.contour_skip_zero_alpha {
        m.alpha.clamp(0.0, 1.0)
    } else {
        m.alpha
    };
    let neg_dashed = m.colormap.starts_with("__mono_dash_");
    let custom_ls = m.linestyles.filter(|v| !v.is_empty());
    let auto_dash_neg = K::PROFILE.contour_auto_dash_neg
        && m.linestyles.is_none()
        && resolved_levels.iter().any(|&v| v > 0.0)
        && resolved_levels.iter().any(|&v| v < 0.0);

    for (level_idx, cl) in contour_levels.into_iter().enumerate() {
        if cl.polylines.is_empty() {
            continue;
        }
        let lw = if let Some(lws) = custom_lw {
            let raw = lws[level_idx % lws.len()];
            if !raw.is_finite() {
                default_lw
            } else if K::PROFILE.contour_skip_nonpositive_lw && raw <= 0.0 {
                continue;
            } else if K::PROFILE.contour_lw_floor > 0.0 {
                raw.max(K::PROFILE.contour_lw_floor)
            } else {
                raw
            }
        } else {
            default_lw
        };
        let style = if let Some(lss) = custom_ls {
            let ls = lss[level_idx % lss.len()];
            if ls == LineStyle::None {
                continue;
            }
            ContourLineStyle::Explicit(ls)
        } else if auto_dash_neg && cl.level < 0.0 {
            ContourLineStyle::Explicit(LineStyle::Dashed)
        } else if !K::PROFILE.contour_auto_dash_neg && neg_dashed && cl.level < 0.0 {
            ContourLineStyle::MonoNegDash
        } else {
            ContourLineStyle::DefaultSolid
        };
        let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
        if (col.a * eff_alpha).clamp(0.0, 1.0) <= 0.0 {
            continue;
        }
        let mut runs: Vec<Vec<(K::S, K::S)>> = Vec::new();
        for poly in &cl.polylines {
            let mut run = Vec::new();
            for &[px, py] in poly {
                if let Some(mp) = k.map(px, py) {
                    run.push(mp);
                } else if !run.is_empty() {
                    runs.push(std::mem::take(&mut run));
                }
            }
            if !run.is_empty() {
                runs.push(run);
            }
        }
        if !runs.is_empty() {
            k.contour_polylines(
                &runs,
                Ink {
                    color: col,
                    alpha: eff_alpha,
                    width_pt: lw,
                },
                style,
            );
        }
    }
}

pub(super) fn contour_stride_indices(
    nrows: usize,
    ncols: usize,
    max_dim: Option<usize>,
) -> (Vec<usize>, Vec<usize>) {
    let Some(max_d) = max_dim else {
        return ((0..nrows).collect(), (0..ncols).collect());
    };
    let step_r = (nrows / max_d).max(1);
    let step_c = (ncols / max_d).max(1);
    let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    if *row_idx.last().unwrap_or(&0) != nrows - 1 {
        row_idx.push(nrows - 1);
    }
    let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    if *col_idx.last().unwrap_or(&0) != ncols - 1 {
        col_idx.push(ncols - 1);
    }
    (row_idx, col_idx)
}
