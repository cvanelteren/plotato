//! Flow cytometry: logicle transform, polygon gates, and gate plots.

use super::*;

// ===========================================================================
// 6. Logicle Biexponential Transform & Cytometry Polygon Gates
// ===========================================================================

/// Parameters for the Parks / Moore / Roederer Logicle biexponential transform.
///
/// The standard defaults (`T = 262144`, `M = 4.5`, `W = 0.5`, `A = 0.0`) match
/// an 18-bit flow cytometer with `4.5` asymptotic decades and `0.5` decade of
/// near-zero linearization width.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogicleParams {
    /// Top-of-scale data intensity $T > 0$ (maps to display coordinate `1.0`).
    pub t: f64,
    /// Full display width in asymptotic decades $M > 0$ (default `4.5`).
    pub m: f64,
    /// Linearization half-width in asymptotic decades $W \ge 0$ (default `0.5`).
    pub w: f64,
    /// Additional negative display decades $A$ (default `0.0`, satisfies $-W \le A$ and $W + A < M$).
    pub a: f64,
}

impl Default for LogicleParams {
    fn default() -> Self {
        Self {
            t: 262_144.0,
            m: 4.5,
            w: 0.5,
            a: 0.0,
        }
    }
}

impl LogicleParams {
    /// Create explicit Logicle parameters `(T, M, W, A)`.
    pub const fn new(t: f64, m: f64, w: f64, a: f64) -> Self {
        Self { t, m, w, a }
    }
}

/// Precomputed Parks / Moore / Roederer Logicle biexponential engine.
///
/// Uses the cancellation-free zero-centered form around $x_1 = (W + A)/(M + A)$:
/// $$B(y) = A_0\,\operatorname{expm1}\!\big(b(y - x_1)\big) - C_0\,\operatorname{expm1}\!\big(-d(y - x_1)\big)$$
/// where $B(x_1) = 0$, $B''(x_1) = 0$, $B(1) = T$, and $B'(y) > 0$ strictly for all $y \in \mathbb{R}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogicleTransform {
    params: LogicleParams,
    coeffs: crate::scale::LogicleCoeffs,
}

impl LogicleTransform {
    /// Validate parameters and precompute biexponential coefficients.
    pub fn new(params: &LogicleParams) -> Result<Self, CoreError> {
        let coeffs = crate::scale::LogicleCoeffs::try_new(params.t, params.w, params.m, params.a)
            .map_err(CoreError::InvalidSpec)?;
        Ok(Self {
            params: *params,
            coeffs,
        })
    }

    /// Return the validated parameter struct.
    #[inline]
    pub const fn params(&self) -> LogicleParams {
        self.params
    }

    /// Display coordinate corresponding to raw data value `0.0`.
    #[inline]
    pub const fn zero_position(&self) -> f64 {
        self.coeffs.x1()
    }

    /// Inverse Logicle transform: map Logicle display coordinate `y` to raw fluorescence intensity.
    pub fn inverse(&self, y: f64) -> f64 {
        self.coeffs.inverse(y)
    }

    /// Forward Logicle transform: map raw fluorescence intensity `x` to Logicle display coordinate `y`
    /// using safeguarded Newton-Raphson inversion (accuracy `< 1e-12`, well below `1e-9`).
    pub fn forward(&self, x: f64) -> f64 {
        self.coeffs.forward(x)
    }
}

/// Forward Parks/Moore/Roederer Logicle transform (raw intensity -> display coordinate).
///
/// Returns `f64::NAN` if `x` is `NaN` or `params` are invalid.
pub fn logicle_forward(x: f64, params: &LogicleParams) -> f64 {
    match crate::scale::logicle_coeffs_cached(params.t, params.w, params.m, params.a) {
        Some(coeffs) => coeffs.forward(x),
        None => f64::NAN,
    }
}

/// Inverse Parks/Moore/Roederer Logicle transform (display coordinate -> raw intensity).
///
/// Returns `f64::NAN` if `y` is `NaN` or `params` are invalid.
pub fn logicle_inverse(y: f64, params: &LogicleParams) -> f64 {
    match crate::scale::logicle_coeffs_cached(params.t, params.w, params.m, params.a) {
        Some(coeffs) => coeffs.inverse(y),
        None => f64::NAN,
    }
}

/// Scale-aware, overflow-safe distance-to-segment check used to classify boundary points as inside.
fn point_on_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    const SEG_REL_TOL: f64 = 1e-12;
    let edge_scale = a[0].abs().max(a[1].abs()).max(b[0].abs()).max(b[1].abs());
    let norm = edge_scale.max(p[0].abs()).max(p[1].abs());
    if norm == 0.0 {
        return true;
    }

    let [ax, ay, bx, by, px, py] = [a[0], a[1], b[0], b[1], p[0], p[1]].map(|v| v / norm);
    let (abx, aby, apx, apy) = (bx - ax, by - ay, px - ax, py - ay);
    let ab_len = abx.hypot(aby);
    let eps = SEG_REL_TOL * (edge_scale / norm);
    if ab_len <= eps {
        return apx.hypot(apy) <= eps;
    }
    let (ux, uy) = (abx / ab_len, aby / ab_len);
    let proj = (apx * ux + apy * uy).clamp(0.0, ab_len);
    ((ax + proj * ux) - px).hypot((ay + proj * uy) - py) <= eps
}

/// Ray-casting point-in-polygon test with inclusive vertex/edge boundary handling.
///
/// Returns `false` for non-finite coordinates, polygons with fewer than 3
/// vertices, or polygons containing non-finite vertices.
pub fn point_in_polygon(point: [f64; 2], polygon: &[[f64; 2]]) -> bool {
    if !point[0].is_finite() || !point[1].is_finite() || polygon.len() < 3 {
        return false;
    }
    if polygon
        .iter()
        .any(|v| !v[0].is_finite() || !v[1].is_finite())
    {
        return false;
    }

    let [px, py] = point;
    let n = polygon.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let vi = polygon[i];
        let vj = polygon[j];
        if point_on_segment(point, vj, vi) {
            return true;
        }
        if (vi[1] > py) != (vj[1] > py) {
            let dy = vj[1] - vi[1];
            let t = if dy.is_finite() {
                (py - vi[1]) / dy
            } else {
                let half_vi_y = 0.5 * vi[1];
                let half_vj_y = 0.5 * vj[1];
                (0.5 * py - half_vi_y) / (half_vj_y - half_vi_y)
            };
            let dx = vj[0] - vi[0];
            let x_int = if dx.is_finite() {
                vi[0] + dx * t
            } else {
                let half_vi_x = 0.5 * vi[0];
                let half_vj_x = 0.5 * vj[0];
                2.0 * (half_vi_x + (half_vj_x - half_vi_x) * t)
            };
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Compute the shoelace area centroid of a simple polygon, falling back to the
/// arithmetic mean of finite vertices for degenerate zero-area polygons.
pub fn polygon_centroid(polygon: &[[f64; 2]]) -> Option<[f64; 2]> {
    let mut finite: Vec<[f64; 2]> = polygon
        .iter()
        .copied()
        .filter(|v| v[0].is_finite() && v[1].is_finite())
        .collect();
    if finite.is_empty() {
        return None;
    }
    // Strip trailing duplicate closing vertices so degenerate fallbacks do not double-count.
    while finite.len() > 1 && finite.last() == finite.first() {
        finite.pop();
    }
    let n = finite.len();
    if n == 1 {
        return Some(finite[0]);
    }
    if n == 2 {
        return Some([
            0.5 * finite[0][0] + 0.5 * finite[1][0],
            0.5 * finite[0][1] + 0.5 * finite[1][1],
        ]);
    }

    let [ox, oy] = finite[0];
    let max_abs = finite.iter().fold(0.0_f64, |acc, p| {
        acc.max((p[0] - ox).abs()).max((p[1] - oy).abs())
    });
    if max_abs == 0.0 {
        return Some([ox, oy]);
    }
    if !max_abs.is_finite() {
        let inv_n = 1.0 / (n as f64);
        let sx: f64 = finite.iter().map(|v| v[0] * inv_n).sum();
        let sy: f64 = finite.iter().map(|v| v[1] * inv_n).sum();
        return Some([sx, sy]);
    }

    let (mut area2, mut cx, mut cy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut min_u, mut max_u, mut min_v, mut max_v) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let j = (i + 1) % n;
        let (u0, v0) = ((finite[i][0] - ox) / max_abs, (finite[i][1] - oy) / max_abs);
        let (u1, v1) = ((finite[j][0] - ox) / max_abs, (finite[j][1] - oy) / max_abs);
        min_u = min_u.min(u0);
        max_u = max_u.max(u0);
        min_v = min_v.min(v0);
        max_v = max_v.max(v0);
        let cross = u0 * v1 - u1 * v0;
        area2 += cross;
        cx += (u0 + u1) * cross;
        cy += (v0 + v1) * cross;
    }

    let bbox_area = (max_u - min_u) * (max_v - min_v);
    let area_thresh = 1e-12 * bbox_area.max(f64::MIN_POSITIVE);
    if area2.abs() > area_thresh {
        Some([
            ox + (cx / (3.0 * area2)) * max_abs,
            oy + (cy / (3.0 * area2)) * max_abs,
        ])
    } else {
        let inv_n = 1.0 / (n as f64);
        let su: f64 = finite.iter().map(|v| ((v[0] - ox) / max_abs) * inv_n).sum();
        let sv: f64 = finite.iter().map(|v| ((v[1] - oy) / max_abs) * inv_n).sum();
        Some([ox + su * max_abs, oy + sv * max_abs])
    }
}

/// Event rendering mode for [`apply_cytometry_gate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CytometryPlotMode {
    /// Emit scatter points partitioned into gated (accent) and ungated (muted) series.
    #[default]
    Scatter,
    /// Emit a density hexbin background behind the polygon gate overlay.
    HexBin,
    /// Do not emit event points; overlay only the polygon gate and `% gated` annotation.
    OverlayOnly,
}

/// Configuration for [`apply_cytometry_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytometryGateConfig {
    /// Optional human-readable gate name (e.g. `"CD4+ T cells"`).
    pub gate_name: Option<String>,
    /// How to render the underlying flow cytometry events (default `Scatter`).
    pub plot_mode: CytometryPlotMode,
    /// Optional Logicle transform applied to X event coordinates.
    pub x_logicle: Option<LogicleParams>,
    /// Optional Logicle transform applied to Y event coordinates.
    pub y_logicle: Option<LogicleParams>,
    /// When `true`, also transform `gate_polygon` vertices through `x_logicle`/`y_logicle` (default `false`).
    pub transform_gate_vertices: bool,
    /// Gate boundary stroke color (default crimson/coral `#d62728`).
    pub gate_edgecolor: Option<Color>,
    /// Gate interior fill color (defaults to `gate_edgecolor`).
    pub gate_facecolor: Option<Color>,
    /// Gate interior fill opacity (default `0.14`).
    pub gate_fill_alpha: f32,
    /// Gate outline stroke width in pt (default `1.7`).
    pub gate_linewidth: f64,
    /// Gate outline line style (default `LineStyle::Solid`).
    pub gate_linestyle: LineStyle,
    /// Scatter color for events inside the gate (default `#1f77b4`).
    pub gated_color: Option<Color>,
    /// Scatter color for events outside the gate (default muted slate `#94a3b8`).
    pub ungated_color: Option<Color>,
    /// Scatter marker size in pt^2 (default `8.0`).
    pub marker_size: f64,
    /// Scatter opacity (default `0.62`).
    pub point_alpha: f32,
    /// Hexbin grid resolution when `plot_mode == CytometryPlotMode::HexBin` (default `40`).
    pub hexbin_gridsize: usize,
    /// Hexbin colormap name when `plot_mode == CytometryPlotMode::HexBin` (default `"viridis"`).
    pub hexbin_colormap: String,
    /// Include `(gated/total)` count alongside `% gated` in the centroid annotation (default `false`).
    pub show_counts: bool,
    /// Annotation font size in pt (default `8.8`).
    pub label_fontsize: f64,
    /// Attach legend entries (default `true`).
    pub show_legend: bool,
    /// Base z-order (default `5`).
    pub zorder: Option<i32>,
}

impl Default for CytometryGateConfig {
    fn default() -> Self {
        Self {
            gate_name: None,
            plot_mode: CytometryPlotMode::Scatter,
            x_logicle: None,
            y_logicle: None,
            transform_gate_vertices: false,
            gate_edgecolor: None,
            gate_facecolor: None,
            gate_fill_alpha: 0.14,
            gate_linewidth: 1.7,
            gate_linestyle: LineStyle::Solid,
            gated_color: None,
            ungated_color: None,
            marker_size: 8.0,
            point_alpha: 0.62,
            hexbin_gridsize: 40,
            hexbin_colormap: "viridis".to_string(),
            show_counts: false,
            label_fontsize: 8.8,
            show_legend: true,
            zorder: None,
        }
    }
}

/// Summary statistics returned by [`apply_cytometry_gate`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CytometryGateResult {
    /// Total number of finite `(x, y)` events evaluated.
    pub total_events: usize,
    /// Number of events inside or on the boundary of the polygon gate.
    pub gated_events: usize,
    /// Percentage of finite events inside the gate (`0.0` when `total_events == 0`).
    pub gated_pct: f64,
    /// Computed centroid `[x, y]` of the plotted gate polygon.
    pub centroid: [f64; 2],
    /// Per-input boolean mask (`false` for non-finite coordinates).
    pub inside_mask: Vec<bool>,
}

fn logicle_decade_ticks(tr: &LogicleTransform) -> (Vec<f64>, Vec<String>) {
    let candidates: &[(f64, &str)] = &[
        (-1_000.0, r"$-10^3$"),
        (0.0, "0"),
        (100.0, r"$10^2$"),
        (1_000.0, r"$10^3$"),
        (10_000.0, r"$10^4$"),
        (100_000.0, r"$10^5$"),
    ];
    let mut ticks: Vec<f64> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    for &(raw, lbl) in candidates {
        if raw > tr.params().t * 1.05 {
            continue;
        }
        let pos = tr.forward(raw);
        if pos.is_finite() && (-0.05..=1.05).contains(&pos) {
            // Avoid crowding adjacent ticks near zero.
            if let Some(&prev) = ticks.last()
                && (pos - prev).abs() < 0.065
            {
                continue;
            }
            ticks.push(pos);
            labels.push(lbl.to_string());
        }
    }
    (ticks, labels)
}

/// Overlay a cytometry polygon gate onto scatter or density axes with automatic
/// `% gated` count annotation at the gate centroid.
pub fn apply_cytometry_gate(
    ax: &mut AxesSpec,
    x: &[f64],
    y: &[f64],
    gate_polygon: &[[f64; 2]],
    cfg: &CytometryGateConfig,
    theme: &Theme,
) -> Result<CytometryGateResult, CoreError> {
    if x.len() != y.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "cytometry gate x length ({}) != y length ({})",
            x.len(),
            y.len()
        )));
    }
    if gate_polygon.len() < 3 {
        return Err(CoreError::InvalidSpec(format!(
            "cytometry gate polygon requires at least 3 vertices, got {}",
            gate_polygon.len()
        )));
    }
    if gate_polygon
        .iter()
        .any(|v| !v[0].is_finite() || !v[1].is_finite())
    {
        return Err(CoreError::InvalidSpec(
            "cytometry gate polygon vertices must be finite".to_string(),
        ));
    }

    let x_tr = cfg
        .x_logicle
        .as_ref()
        .map(LogicleTransform::new)
        .transpose()?;
    let y_tr = cfg
        .y_logicle
        .as_ref()
        .map(LogicleTransform::new)
        .transpose()?;

    let map_pt = |xv: f64, yv: f64| {
        [
            x_tr.as_ref().map_or(xv, |tr| tr.forward(xv)),
            y_tr.as_ref().map_or(yv, |tr| tr.forward(yv)),
        ]
    };

    // Transform gate vertices if requested.
    let poly: Vec<[f64; 2]> = if cfg.transform_gate_vertices {
        gate_polygon
            .iter()
            .map(|&[gx, gy]| map_pt(gx, gy))
            .collect()
    } else {
        gate_polygon.to_vec()
    };

    if poly.iter().any(|v| !v[0].is_finite() || !v[1].is_finite()) {
        return Err(CoreError::InvalidSpec(
            "transformed cytometry gate polygon contains non-finite coordinates".to_string(),
        ));
    }

    let mut inside_mask = Vec::with_capacity(x.len());
    let (mut all_tx, mut all_ty) = (Vec::with_capacity(x.len()), Vec::with_capacity(y.len()));
    let (mut in_x, mut in_y, mut out_x, mut out_y) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for (&xv, &yv) in x.iter().zip(y.iter()) {
        if !xv.is_finite() || !yv.is_finite() {
            inside_mask.push(false);
            continue;
        }
        let [tx, ty] = map_pt(xv, yv);
        if !tx.is_finite() || !ty.is_finite() {
            inside_mask.push(false);
            continue;
        }
        all_tx.push(tx);
        all_ty.push(ty);
        let is_in = point_in_polygon([tx, ty], &poly);
        inside_mask.push(is_in);
        if is_in {
            in_x.push(tx);
            in_y.push(ty);
        } else {
            out_x.push(tx);
            out_y.push(ty);
        }
    }

    let total_events = all_tx.len();
    let gated_events = in_x.len();
    let gated_pct = if total_events > 0 {
        100.0 * (gated_events as f64) / (total_events as f64)
    } else {
        0.0
    };

    let z = cfg.zorder.unwrap_or(5);
    let gated_col = cfg
        .gated_color
        .unwrap_or_else(|| Color::from_srgb_u8(0x1f, 0x77, 0xb4));
    let ungated_col = cfg.ungated_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x64, 0x74, 0x8b),
            Color::from_srgb_u8(0x94, 0xa3, 0xb8),
        )
    });
    let gate_edge = cfg
        .gate_edgecolor
        .unwrap_or_else(|| Color::from_srgb_u8(0xd6, 0x27, 0x28));
    let gate_face = cfg.gate_facecolor.unwrap_or(gate_edge);
    let fmt_gate_label = |fallback: &str| {
        cfg.gate_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("{s} ({gated_pct:.1}%)"))
            .unwrap_or_else(|| format!("{fallback} ({gated_pct:.1}%)"))
    };

    // 1. Optional event layer (Scatter or HexBin).
    match cfg.plot_mode {
        CytometryPlotMode::Scatter => {
            let ms = bio_clean_pos(cfg.marker_size, 8.0);
            let alpha = cfg.point_alpha.clamp(0.0, 1.0);
            if !out_x.is_empty() {
                bio_push_scatter(
                    ax,
                    out_x,
                    out_y,
                    ms,
                    ungated_col,
                    MarkerShape::Circle,
                    None,
                    0.0,
                    (alpha * 0.75).clamp(0.0, 1.0),
                    cfg.show_legend.then(|| "Ungated".to_string()),
                    z,
                );
            }
            if !in_x.is_empty() {
                bio_push_scatter(
                    ax,
                    in_x,
                    in_y,
                    ms,
                    gated_col,
                    MarkerShape::Circle,
                    None,
                    0.0,
                    alpha,
                    cfg.show_legend.then(|| fmt_gate_label("Gated")),
                    z + 1,
                );
            }
        }
        CytometryPlotMode::HexBin => {
            if !all_tx.is_empty() {
                ax.series.push(SeriesSpec::HexBin {
                    x: all_tx,
                    y: all_ty,
                    gridsize: cfg.hexbin_gridsize.max(8),
                    colormap: cfg.hexbin_colormap.clone(),
                    vmin: None,
                    vmax: None,
                    norm: crate::norm::ColorNorm::Linear,
                    alpha: 0.92,
                    label: None,
                    zorder: z,
                });
            }
        }
        CytometryPlotMode::OverlayOnly => {}
    }

    // 2. Translucent gate polygon fill + crisp closed outline polyline.
    let gate_lw = cfg.gate_linewidth.max(0.5);
    push_polygon(
        ax,
        poly.clone(),
        gate_face,
        Some(gate_edge),
        gate_lw,
        cfg.gate_fill_alpha.clamp(0.0, 1.0),
    );

    let mut ring_x: Vec<f64> = poly.iter().map(|v| v[0]).collect();
    let mut ring_y: Vec<f64> = poly.iter().map(|v| v[1]).collect();
    ring_x.push(poly[0][0]);
    ring_y.push(poly[0][1]);

    let gate_line_label = (cfg.show_legend && cfg.plot_mode != CytometryPlotMode::Scatter)
        .then(|| fmt_gate_label("Gate"));
    bio_push_line(
        ax,
        ring_x,
        ring_y,
        gate_edge,
        gate_lw,
        cfg.gate_linestyle,
        0.98,
        gate_line_label,
        StepMode::None,
        z + 4,
    );

    // 3. Automatic % gated annotation centered inside the polygon centroid.
    let centroid = polygon_centroid(&poly).unwrap_or(poly[0]);
    let pct_line = if cfg.show_counts {
        format!("{gated_pct:.1}% ({gated_events}/{total_events})")
    } else {
        format!("{gated_pct:.1}%")
    };
    let ann_text = match cfg.gate_name.as_deref().map(str::trim) {
        Some(name) if !name.is_empty() => format!("{name}\n{pct_line}"),
        _ => pct_line,
    };
    let pill_bg = theme_pick(
        theme,
        Color::rgba(0.10, 0.12, 0.16, 0.80),
        Color::rgba(1.0, 1.0, 1.0, 0.84),
    );
    ax.annotations.push(AnnotationSpec {
        text: ann_text,
        x: centroid[0],
        y: centroid[1],
        color: Some(theme_text_color(theme)),
        font_size: Some(bio_clean_pos(cfg.label_fontsize, 8.8)),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Bold,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(pill_bg),
        bbox_edgecolor: Some(gate_edge.with_alpha(0.65)),
        bbox_pad: 3.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    });

    // 4. Optional Logicle decade ticks when Logicle transforms are active.
    for (tr, ticks_slot, labels_slot) in [
        (&x_tr, &mut ax.config.xticks, &mut ax.config.xticklabels),
        (&y_tr, &mut ax.config.yticks, &mut ax.config.yticklabels),
    ] {
        if let Some(tr) = tr
            && ticks_slot.is_none()
        {
            let (ticks, labels) = logicle_decade_ticks(tr);
            *ticks_slot = Some(ticks);
            *labels_slot = Some(labels);
        }
    }

    Ok(CytometryGateResult {
        total_events,
        gated_events,
        gated_pct,
        centroid,
        inside_mask,
    })
}
