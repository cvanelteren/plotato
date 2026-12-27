use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use plotato_style::{Color, Colormap, HatchPattern, LineStyle, MarkerShape, Theme};
use serde::{Deserialize, Serialize};

// ===========================================================================
// 3. Curved Quiver (Bilinear Interpolation + RK2 / RK4 Streamlines + Arrows)
// ===========================================================================

/// ODE integration scheme for [`compute_curved_quiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum IntegratorKind {
    /// 2nd-order Runge-Kutta (midpoint method).
    Rk2,
    /// 4th-order classical Runge-Kutta (default).
    #[default]
    Rk4,
}

/// Configuration for [`compute_curved_quiver`] and [`apply_curved_quiver`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvedQuiverConfig {
    /// Approximate seed density (used when `grains` is `None`; default `1.2`).
    pub density: f64,
    /// Optional explicit seed grid `(nx, ny)`.
    pub grains: Option<(usize, usize)>,
    /// Optional explicit seed points `[[x, y], ...]`.
    pub start_points: Option<Vec<[f64; 2]>>,
    /// Arc-length scaling multiplier (default `1.0`).
    pub scale: f64,
    /// When `true`, every arrow shares the same length; otherwise length scales with local speed.
    pub uniform_length: bool,
    /// Number of integration steps per arrow (clamped to `>= 4`; default `16`).
    pub n_steps: usize,
    /// Runge-Kutta scheme (`Rk2` or `Rk4`; default `Rk4`).
    pub integrator: IntegratorKind,
    /// Whether to emit filled arrowhead triangles at trajectory endpoints (default `true`).
    pub arrow_at_end: bool,
    /// Relative arrowhead size factor (default `6.5`).
    pub arrow_size: f64,
    /// Curve stroke width in pt (default `1.6`).
    pub linewidth: f64,
    /// Opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Optional fixed color (used when `colormap` is `None`).
    pub color: Option<Color>,
    /// Optional colormap name used to color trajectories by local seed speed.
    pub colormap: Option<String>,
    /// Optional legend label attached to the first emitted streamline.
    pub label: Option<String>,
}

impl Default for CurvedQuiverConfig {
    fn default() -> Self {
        Self {
            density: 1.2,
            grains: None,
            start_points: None,
            scale: 1.0,
            uniform_length: false,
            n_steps: 16,
            integrator: IntegratorKind::Rk4,
            arrow_at_end: true,
            arrow_size: 6.5,
            linewidth: 1.6,
            alpha: 1.0,
            color: None,
            colormap: None,
            label: None,
        }
    }
}

/// A single integrated curved quiver trajectory and its tangent-aligned arrowhead triangle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvedQuiverTrajectory {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Unit tangent `(tx, ty)` at the trajectory endpoint.
    pub end_tangent: [f64; 2],
    /// Local vector magnitude at the trajectory seed point.
    pub seed_speed: f64,
    /// Filled arrowhead triangle vertices `[tip, left_barb, right_barb]`.
    pub arrowhead: [[f64; 2]; 3],
}

/// Result returned by [`compute_curved_quiver`] and [`apply_curved_quiver`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvedQuiverResult {
    pub trajectories: Vec<CurvedQuiverTrajectory>,
    pub cell_len: f64,
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
}

/// Bilinearly sample a row-major 2D field `field[iy * ncols + ix]` defined on ascending
/// 1D coordinate axes `xg` (length `ncols`) and `yg` (length `nrows`) at `(px, py)`.
///
/// Returns `f64::NAN` if `(px, py)` falls outside the grid domain or if any surrounding
/// grid corner is non-finite.
pub fn bilinear_sample(
    xg: &[f64],
    yg: &[f64],
    field: &[f64],
    nrows: usize,
    ncols: usize,
    px: f64,
    py: f64,
) -> f64 {
    if ncols < 2
        || nrows < 2
        || xg.len() != ncols
        || yg.len() != nrows
        || field.len() != nrows * ncols
        || !px.is_finite()
        || !py.is_finite()
    {
        return f64::NAN;
    }
    if px < xg[0] || px > xg[ncols - 1] || py < yg[0] || py > yg[nrows - 1] {
        return f64::NAN;
    }

    let ix = xg
        .partition_point(|&v| v <= px)
        .saturating_sub(1)
        .min(ncols - 2);
    let iy = yg
        .partition_point(|&v| v <= py)
        .saturating_sub(1)
        .min(nrows - 2);

    let dx = xg[ix + 1] - xg[ix];
    let dy = yg[iy + 1] - yg[iy];
    let tx = if dx > 1e-15 { (px - xg[ix]) / dx } else { 0.0 };
    let ty = if dy > 1e-15 { (py - yg[iy]) / dy } else { 0.0 };

    let v00 = field[iy * ncols + ix];
    let v10 = field[iy * ncols + ix + 1];
    let v01 = field[(iy + 1) * ncols + ix];
    let v11 = field[(iy + 1) * ncols + ix + 1];
    if !(v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite()) {
        return f64::NAN;
    }

    (1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 + (1.0 - tx) * ty * v01 + tx * ty * v11
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = (pct / 100.0).clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Integrate curved vector arrows across a 2D gridded field `(xg, yg, u, v)` using bilinear
/// interpolation and RK2 or RK4 streamline integration.
///
/// `u` and `v` are row-major slices of length `yg.len() * xg.len()`.
pub fn compute_curved_quiver(
    xg: &[f64],
    yg: &[f64],
    u: &[f64],
    v: &[f64],
    cfg: &CurvedQuiverConfig,
) -> Result<CurvedQuiverResult, CoreError> {
    let ncols = xg.len();
    let nrows = yg.len();
    if ncols < 2 || nrows < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "curved_quiver requires grid axes of length >= 2, got ({ncols}, {nrows})"
        )));
    }
    let expected = nrows.checked_mul(ncols).ok_or_else(|| {
        CoreError::InvalidSpec("curved_quiver grid dimensions overflow".to_string())
    })?;
    if u.len() != expected || v.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "curved_quiver u ({}) and v ({}) must match nrows*ncols ({expected})",
            u.len(),
            v.len()
        )));
    }

    // Ensure ascending coordinate axes by flipping rows/columns if needed
    let flip_x = xg[0] > xg[ncols - 1];
    let flip_y = yg[0] > yg[nrows - 1];

    let xg_asc: Vec<f64> = if flip_x {
        xg.iter().rev().copied().collect()
    } else {
        xg.to_vec()
    };
    let yg_asc: Vec<f64> = if flip_y {
        yg.iter().rev().copied().collect()
    } else {
        yg.to_vec()
    };

    let mut u_grid = vec![0.0_f64; expected];
    let mut v_grid = vec![0.0_f64; expected];
    for r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - r } else { r };
        for c in 0..ncols {
            let src_c = if flip_x { ncols - 1 - c } else { c };
            let dst = r * ncols + c;
            let src = src_r * ncols + src_c;
            u_grid[dst] = u[src];
            v_grid[dst] = v[src];
        }
    }

    let xmin = xg_asc[0];
    let xmax = xg_asc[ncols - 1];
    let ymin = yg_asc[0];
    let ymax = yg_asc[nrows - 1];
    let dx_dom = (xmax - xmin).max(1e-12);
    let dy_dom = (ymax - ymin).max(1e-12);

    let (gx_n, gy_n) = match cfg.grains {
        Some((gx, gy)) => (gx.max(2), gy.max(2)),
        None => {
            let dens = if cfg.density.is_finite() {
                cfg.density.max(0.2)
            } else {
                1.2
            };
            let g = (11.0 * (dens / 1.2).sqrt()).round().max(5.0) as usize;
            (g, g)
        }
    };

    let cell_len = (dx_dom / (gx_n as f64)).min(dy_dom / (gy_n as f64));

    let seeds: Vec<[f64; 2]> = if let Some(ref pts) = cfg.start_points {
        pts.clone()
    } else {
        let pad_x = 0.25 * dx_dom / (gx_n as f64);
        let pad_y = 0.25 * dy_dom / (gy_n as f64);
        let mut out = Vec::with_capacity(gx_n * gy_n);
        for iy in 0..gy_n {
            let fy = if gy_n > 1 {
                iy as f64 / (gy_n - 1) as f64
            } else {
                0.5
            };
            let sy = (ymin + pad_y) + fy * ((ymax - pad_y) - (ymin + pad_y));
            for ix in 0..gx_n {
                let fx = if gx_n > 1 {
                    ix as f64 / (gx_n - 1) as f64
                } else {
                    0.5
                };
                let sx = (xmin + pad_x) + fx * ((xmax - pad_x) - (xmin + pad_x));
                out.push([sx, sy]);
            }
        }
        out
    };

    let mut finite_speeds: Vec<f64> = u_grid
        .iter()
        .zip(&v_grid)
        .filter_map(|(&uu, &vv)| {
            let sp = uu.hypot(vv);
            sp.is_finite().then_some(sp)
        })
        .collect();
    if finite_speeds.is_empty() {
        return Ok(CurvedQuiverResult {
            trajectories: Vec::new(),
            cell_len,
            xmin,
            xmax,
            ymin,
            ymax,
        });
    }
    finite_speeds.sort_by(f64::total_cmp);
    let max_speed = *finite_speeds.last().unwrap_or(&0.0);
    if max_speed <= 1e-15 {
        return Ok(CurvedQuiverResult {
            trajectories: Vec::new(),
            cell_len,
            xmin,
            xmax,
            ymin,
            ymax,
        });
    }
    let p95 = percentile_sorted(&finite_speeds, 95.0);
    let v_ref = if p95 > 1e-15 { p95 } else { max_speed };

    let sample_dir = |px: f64, py: f64| -> (f64, f64, f64) {
        let uu = bilinear_sample(&xg_asc, &yg_asc, &u_grid, nrows, ncols, px, py);
        let vv = bilinear_sample(&xg_asc, &yg_asc, &v_grid, nrows, ncols, px, py);
        if !(uu.is_finite() && vv.is_finite()) {
            return (0.0, 0.0, 0.0);
        }
        let sp = uu.hypot(vv);
        if sp <= 1e-15 {
            return (0.0, 0.0, 0.0);
        }
        (uu / sp, vv / sp, sp)
    };

    let scale = if cfg.scale.is_finite() && cfg.scale > 0.0 {
        cfg.scale
    } else {
        1.0
    };
    let steps = cfg.n_steps.max(4);
    let arrow_size = if cfg.arrow_size.is_finite() && cfg.arrow_size > 0.0 {
        cfg.arrow_size
    } else {
        6.5
    };
    let head_len = 0.30 * cell_len * (arrow_size / 4.5);
    let head_half_w = 0.48 * head_len;

    let mut trajectories = Vec::with_capacity(seeds.len());

    for [x0, y0] in seeds {
        let (d0x, d0y, sp0) = sample_dir(x0, y0);
        if sp0 <= 1e-12 * v_ref {
            continue;
        }
        let target_len = if cfg.uniform_length {
            scale * cell_len * 0.9
        } else {
            scale * cell_len * 1.15 * (sp0 / v_ref)
        };
        if target_len <= 1e-12 {
            continue;
        }

        let ds = target_len / (steps as f64);
        let mut xs = Vec::with_capacity(steps + 1);
        let mut ys = Vec::with_capacity(steps + 1);
        xs.push(x0);
        ys.push(y0);
        let mut px = x0;
        let mut py = y0;

        for _ in 0..steps {
            let (nx, ny) = match cfg.integrator {
                IntegratorKind::Rk2 => {
                    let (k1x, k1y, sp1) = sample_dir(px, py);
                    if sp1 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k2x, k2y, sp2) = sample_dir(px + 0.5 * ds * k1x, py + 0.5 * ds * k1y);
                    if sp2 <= 1e-12 * v_ref {
                        break;
                    }
                    (px + ds * k2x, py + ds * k2y)
                }
                IntegratorKind::Rk4 => {
                    let (k1x, k1y, sp1) = sample_dir(px, py);
                    if sp1 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k2x, k2y, sp2) = sample_dir(px + 0.5 * ds * k1x, py + 0.5 * ds * k1y);
                    if sp2 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k3x, k3y, sp3) = sample_dir(px + 0.5 * ds * k2x, py + 0.5 * ds * k2y);
                    if sp3 <= 1e-12 * v_ref {
                        break;
                    }
                    let (k4x, k4y, sp4) = sample_dir(px + ds * k3x, py + ds * k3y);
                    if sp4 <= 1e-12 * v_ref {
                        break;
                    }
                    (
                        px + (ds / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
                        py + (ds / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
                    )
                }
            };

            if nx < xmin || nx > xmax || ny < ymin || ny > ymax {
                break;
            }
            if (nx - px).hypot(ny - py) <= 1e-15 {
                break;
            }
            px = nx;
            py = ny;
            xs.push(px);
            ys.push(py);
        }

        if xs.len() < 2 {
            continue;
        }

        let last = xs.len() - 1;
        let (tx_f, ty_f, sp_f) = sample_dir(xs[last], ys[last]);
        let (ux, uy) = if sp_f > 1e-12 * v_ref {
            (tx_f, ty_f)
        } else {
            let dx_c = xs[last] - xs[last - 1];
            let dy_c = ys[last] - ys[last - 1];
            let seg_c = dx_c.hypot(dy_c);
            if seg_c > 1e-15 {
                (dx_c / seg_c, dy_c / seg_c)
            } else {
                (d0x, d0y)
            }
        };

        let px_n = -uy;
        let py_n = ux;
        let tip = [
            xs[last] + 0.35 * head_len * ux,
            ys[last] + 0.35 * head_len * uy,
        ];
        let base = [tip[0] - head_len * ux, tip[1] - head_len * uy];
        let p1 = [base[0] + head_half_w * px_n, base[1] + head_half_w * py_n];
        let p2 = [base[0] - head_half_w * px_n, base[1] - head_half_w * py_n];

        trajectories.push(CurvedQuiverTrajectory {
            x: xs,
            y: ys,
            end_tangent: [ux, uy],
            seed_speed: sp0,
            arrowhead: [tip, p1, p2],
        });
    }

    Ok(CurvedQuiverResult {
        trajectories,
        cell_len,
        xmin,
        xmax,
        ymin,
        ymax,
    })
}

/// Integrate a curved quiver vector field and emit streamline [`SeriesSpec::Line`] paths
/// plus optional [`PatchSpec::Polygon`] arrowheads natively into `ax`.
pub fn apply_curved_quiver(
    ax: &mut AxesSpec,
    xg: &[f64],
    yg: &[f64],
    u: &[f64],
    v: &[f64],
    cfg: &CurvedQuiverConfig,
    theme: &Theme,
) -> Result<CurvedQuiverResult, CoreError> {
    let result = compute_curved_quiver(xg, yg, u, v, cfg)?;
    if result.trajectories.is_empty() {
        return Ok(result);
    }

    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.6
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);

    let colors: Vec<Color> = if let Some(ref cmap_name) = cfg.colormap {
        let cm = Colormap::by_name(cmap_name)?;
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        for traj in &result.trajectories {
            if traj.seed_speed < s_min {
                s_min = traj.seed_speed;
            }
            if traj.seed_speed > s_max {
                s_max = traj.seed_speed;
            }
        }
        let span = s_max - s_min;
        result
            .trajectories
            .iter()
            .map(|traj| {
                let t = if span > 1e-12 {
                    ((traj.seed_speed - s_min) / span).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                cm.sample(t)
            })
            .collect()
    } else {
        let fixed = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
        vec![fixed; result.trajectories.len()]
    };

    let base_zorder = ax.series.len() as i32;
    for (idx, (traj, &col)) in result.trajectories.iter().zip(&colors).enumerate() {
        ax.series.push(SeriesSpec::Line {
            x: traj.x.clone(),
            y: traj.y.clone(),
            label: if idx == 0 { cfg.label.clone() } else { None },
            color: col,
            linewidth: lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha,
            step: StepMode::None,
            zorder: base_zorder + (idx as i32),
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        if cfg.arrow_at_end {
            ax.patches.push(PatchSpec::Polygon {
                points: traj.arrowhead.to_vec(),
                facecolor: col,
                edgecolor: Some(col),
                edgewidth: 0.0,
                alpha,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });
        }
    }

    if ax.config.xlim.is_none() && result.xmax > result.xmin {
        ax.config.xlim = Some((result.xmin, result.xmax));
    }
    if ax.config.ylim.is_none() && result.ymax > result.ymin {
        ax.config.ylim = Some((result.ymin, result.ymax));
    }

    Ok(result)
}
