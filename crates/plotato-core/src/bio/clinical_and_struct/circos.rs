//! Circos ideogram tracks, cytobands, and synteny ribbons.

use super::*;

// ===========================================================================
// 5. Circos Ideogram Tracks & Synteny Ribbons
// ===========================================================================

/// Optional cytogenetic band rendered inside a chromosome ideogram arc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cytoband {
    pub start: f64,
    pub end: f64,
    pub name: Option<String>,
    pub color: Option<Color>,
}

/// Chromosome specification for [`apply_circos_ideogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromosomeSpec {
    pub name: String,
    pub length: f64,
    pub color: Option<Color>,
    pub bands: Vec<Cytoband>,
}

impl ChromosomeSpec {
    /// Construct a chromosome ideogram sector with positive genomic length.
    pub fn new(name: impl Into<String>, length: f64) -> Self {
        Self {
            name: name.into(),
            length,
            color: None,
            bands: Vec::new(),
        }
    }

    /// Assign an explicit sector color.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Attach cytogenetic sub-bands rendered inside the ideogram arc.
    pub fn with_bands(mut self, bands: Vec<Cytoband>) -> Self {
        self.bands = bands;
        self
    }
}

/// Visual representation for a concentric Circos data track ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircosTrackKind {
    /// Radial scatter points mapped into `[r_inner, r_outer]`.
    Scatter,
    /// Radial bar wedges extending from `baseline` (default `vmin`) to value.
    Bar,
    /// Continuous radial polyline per chromosome.
    Line,
}

/// Single genomic measurement placed on a [`CircosTrackSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosTrackPoint {
    pub chrom_idx: usize,
    pub pos: f64,
    pub value: f64,
    pub color: Option<Color>,
}

impl CircosTrackPoint {
    /// Create a data point at `(chrom_idx, pos)` with numeric `value`.
    pub fn new(chrom_idx: usize, pos: f64, value: f64) -> Self {
        Self {
            chrom_idx,
            pos,
            value,
            color: None,
        }
    }
}

/// Concentric radial scatter, bar, or line track specification for Circos.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosTrackSpec {
    pub kind: CircosTrackKind,
    pub points: Vec<CircosTrackPoint>,
    /// Inner track radius (must satisfy `0 < r_inner < r_outer`).
    pub r_inner: f64,
    /// Outer track radius.
    pub r_outer: f64,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub baseline: Option<f64>,
    pub color: Option<Color>,
    pub marker_size: f64,
    /// Angular width of each radial bar as a fraction of the local point spacing (default `0.72`).
    pub bar_width_frac: f64,
    pub alpha: f32,
    pub show_ring_guides: bool,
    pub label: Option<String>,
}

impl CircosTrackSpec {
    /// Create a radial track spanning `[r_inner, r_outer]`.
    pub fn new(
        kind: CircosTrackKind,
        r_inner: f64,
        r_outer: f64,
        points: Vec<CircosTrackPoint>,
    ) -> Self {
        Self {
            kind,
            points,
            r_inner,
            r_outer,
            vmin: None,
            vmax: None,
            baseline: None,
            color: None,
            marker_size: 16.0,
            bar_width_frac: 0.72,
            alpha: 0.85,
            show_ring_guides: true,
            label: None,
        }
    }
}

/// Interior cubic-Bezier synteny ribbon connecting two genomic intervals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntenyRibbon {
    pub src_chrom: usize,
    pub src_start: f64,
    pub src_end: f64,
    pub dst_chrom: usize,
    pub dst_start: f64,
    pub dst_end: f64,
    pub color: Option<Color>,
    pub alpha: Option<f32>,
    /// When `true`, twists the ribbon to denote an inverted synteny block.
    pub inverted: bool,
}

impl SyntenyRibbon {
    /// Create a direct synteny ribbon between two chromosome intervals.
    pub fn new(
        src_chrom: usize,
        src_start: f64,
        src_end: f64,
        dst_chrom: usize,
        dst_start: f64,
        dst_end: f64,
    ) -> Self {
        Self {
            src_chrom,
            src_start,
            src_end,
            dst_chrom,
            dst_start,
            dst_end,
            color: None,
            alpha: None,
            inverted: false,
        }
    }
}

/// Configuration for [`apply_circos_ideogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosConfig {
    /// Inner radius of outer chromosome ideogram ring (default `0.90`).
    pub ideogram_r_inner: f64,
    /// Outer radius of chromosome ideogram ring (default `1.00`).
    pub ideogram_r_outer: f64,
    /// Angular gap padding in degrees between adjacent chromosomes (default `2.5`).
    pub gap_deg: f64,
    /// Starting angle in degrees for the first chromosome (default `90.0`, 12 o'clock clockwise).
    pub start_angle_deg: f64,
    /// Attachment radius for interior synteny ribbons (`None` places just inside innermost track).
    pub ribbon_radius: Option<f64>,
    /// Cubic-Bezier radial pull factor in `[0.0, 0.85]` controlling interior curvature (default `0.18`).
    pub bezier_tension: f64,
    /// Default opacity of synteny ribbons (default `0.45`).
    pub ribbon_alpha: f32,
    /// Number of sample points along each cubic-Bezier ribbon edge (default `28`).
    pub bezier_steps: usize,
    /// Optional explicit genomic tick spacing (`None` chooses a clean automatic step).
    pub tick_step: Option<f64>,
    /// Draw outward chromosome genomic tick marks and numeric tick labels (default `true`).
    pub show_ticks: bool,
    /// Draw chromosome name labels around the outer perimeter (default `true`).
    pub show_labels: bool,
    /// Font size in pt for chromosome labels (default `8.5`).
    pub label_fontsize: f64,
    /// Font size in pt for genomic tick labels (default `6.2`).
    pub tick_fontsize: f64,
}

impl Default for CircosConfig {
    fn default() -> Self {
        Self {
            ideogram_r_inner: 0.90,
            ideogram_r_outer: 1.00,
            gap_deg: 2.5,
            start_angle_deg: 90.0,
            ribbon_radius: None,
            bezier_tension: 0.18,
            ribbon_alpha: 0.45,
            bezier_steps: 28,
            tick_step: None,
            show_ticks: true,
            show_labels: true,
            label_fontsize: 8.5,
            tick_fontsize: 6.2,
        }
    }
}

/// Computed angular span for a single chromosome arc in [`CircosLayout`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosArcLayout {
    pub chrom_idx: usize,
    pub name: String,
    pub length: f64,
    /// Start angle in radians (clockwise convention: `theta_start >= theta_end`).
    pub theta_start: f64,
    /// End angle in radians.
    pub theta_end: f64,
}

/// Summary layout returned by [`apply_circos_ideogram`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CircosLayout {
    pub arcs: Vec<CircosArcLayout>,
    pub ribbon_count: usize,
    pub track_point_count: usize,
}

fn configure_circos_axes(ax: &mut AxesSpec, pad: f64) {
    ax.config.xlim = Some((-pad, pad));
    ax.config.ylim = Some((-pad, pad));
    ax.config.aspect = Some(1.0);
    ax.config.spines = Some(bio_no_spines());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
}

/// Emit a Circos ideogram figure with chromosome arcs, band ticks/labels,
/// concentric scatter/bar/line tracks, and interior cubic-Bezier synteny ribbons.
pub fn apply_circos_ideogram(
    ax: &mut AxesSpec,
    chromosomes: &[ChromosomeSpec],
    tracks: &[CircosTrackSpec],
    ribbons: &[SyntenyRibbon],
    cfg: &CircosConfig,
    theme: &Theme,
) -> Result<CircosLayout, CoreError> {
    if !cfg.ideogram_r_inner.is_finite()
        || !cfg.ideogram_r_outer.is_finite()
        || cfg.ideogram_r_inner <= 0.0
        || cfg.ideogram_r_inner >= cfg.ideogram_r_outer
    {
        return Err(CoreError::InvalidSpec(format!(
            "circos requires 0 < ideogram_r_inner ({}) < ideogram_r_outer ({})",
            cfg.ideogram_r_inner, cfg.ideogram_r_outer
        )));
    }
    if !cfg.gap_deg.is_finite() || cfg.gap_deg < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "circos gap_deg must be finite and >= 0, got {}",
            cfg.gap_deg
        )));
    }

    let r_out = cfg.ideogram_r_outer;
    let r_in = cfg.ideogram_r_inner;
    let pad = if cfg.show_labels {
        1.20 * r_out
    } else if cfg.show_ticks {
        1.12 * r_out
    } else {
        1.06 * r_out
    };

    let valid_chroms: Vec<(usize, &ChromosomeSpec)> = chromosomes
        .iter()
        .enumerate()
        .filter(|(_, c)| c.length.is_finite() && c.length > 0.0)
        .collect();

    if valid_chroms.is_empty() {
        configure_circos_axes(ax, pad);
        return Ok(CircosLayout::default());
    }

    let n_chrom = valid_chroms.len();
    let total_len: f64 = valid_chroms.iter().map(|(_, c)| c.length).sum();
    let total_gap_rad = ((cfg.gap_deg * (n_chrom as f64)).min(180.0)).to_radians();
    let gap_rad = total_gap_rad / (n_chrom as f64);
    let avail_rad = (2.0 * PI - total_gap_rad).max(1e-6);

    // Map original chrom_idx -> computed CircosArcLayout.
    let mut arcs = Vec::with_capacity(n_chrom);
    let mut arc_by_orig: Vec<Option<usize>> = vec![None; chromosomes.len()];
    let mut cursor = cfg.start_angle_deg.to_radians();

    for (slot, &(orig_idx, ch)) in valid_chroms.iter().enumerate() {
        let span = avail_rad * (ch.length / total_len);
        let theta_start = cursor;
        let theta_end = cursor - span;
        arc_by_orig[orig_idx] = Some(slot);
        arcs.push(CircosArcLayout {
            chrom_idx: orig_idx,
            name: ch.name.clone(),
            length: ch.length,
            theta_start,
            theta_end,
        });
        cursor = theta_end - gap_rad;
    }

    let pos_to_theta = |chrom_idx: usize, pos: f64| -> Option<f64> {
        let slot = *arc_by_orig.get(chrom_idx)?.as_ref()?;
        let arc = &arcs[slot];
        if !pos.is_finite() {
            return None;
        }
        let frac = (pos / arc.length).clamp(0.0, 1.0);
        Some(arc.theta_start + frac * (arc.theta_end - arc.theta_start))
    };

    let text_col = theme_text_color(theme);
    let muted_col = theme_muted_color(theme);
    let edge_col = theme_pick(
        theme,
        Color::rgba(0.92, 0.95, 1.0, 0.45),
        Color::rgba(0.15, 0.18, 0.22, 0.55),
    );

    // 1. Interior cubic-Bezier synteny ribbons (drawn first so ideograms & tracks frame them cleanly).
    let innermost_track_r = tracks
        .iter()
        .filter(|t| t.r_inner.is_finite() && t.r_inner > 0.0)
        .map(|t| t.r_inner)
        .fold(r_in, f64::min);
    let r_rib = cfg
        .ribbon_radius
        .filter(|r| r.is_finite() && *r > 0.0)
        .unwrap_or_else(|| (innermost_track_r - 0.035 * r_out).max(0.15 * r_out));
    let tension = cfg.bezier_tension.clamp(0.0, 0.85);
    let bez_steps = cfg.bezier_steps.clamp(8, 96);

    let mut ribbon_count = 0_usize;
    for (r_idx, rib) in ribbons.iter().enumerate() {
        let (Some(sa), Some(sb), Some(da), Some(db)) = (
            pos_to_theta(rib.src_chrom, rib.src_start.min(rib.src_end)),
            pos_to_theta(rib.src_chrom, rib.src_start.max(rib.src_end)),
            pos_to_theta(rib.dst_chrom, rib.dst_start.min(rib.dst_end)),
            pos_to_theta(rib.dst_chrom, rib.dst_start.max(rib.dst_end)),
        ) else {
            continue;
        };

        let (dst0, dst1) = if rib.inverted { (db, da) } else { (da, db) };
        let polar = |th: f64| [r_rib * th.cos(), r_rib * th.sin()];
        let (p_src0, p_src1, p_dst0, p_dst1) = (polar(sa), polar(sb), polar(dst0), polar(dst1));
        let ctrl = |p: [f64; 2]| [tension * p[0], tension * p[1]];

        let mut poly = arc_points(r_rib, sa, sb, 6);
        let curve1 = cubic_bezier_points(p_src1, ctrl(p_src1), ctrl(p_dst0), p_dst0, bez_steps);
        poly.extend_from_slice(&curve1[1..]);
        let dst_arc = arc_points(r_rib, dst0, dst1, 6);
        poly.extend_from_slice(&dst_arc[1..]);
        let curve2 = cubic_bezier_points(p_dst1, ctrl(p_dst1), ctrl(p_src0), p_src0, bez_steps);
        poly.extend_from_slice(&curve2[1..curve2.len() - 1]);

        let src_slot = arc_by_orig[rib.src_chrom].unwrap_or(r_idx);
        let rib_col = rib.color.unwrap_or_else(|| {
            chromosomes[rib.src_chrom]
                .color
                .unwrap_or_else(|| resolve_palette_color(None, ax, theme, src_slot))
        });

        push_polygon(
            ax,
            poly,
            rib_col,
            Some(rib_col.with_alpha(0.65)),
            0.3,
            rib.alpha.unwrap_or(cfg.ribbon_alpha).clamp(0.0, 1.0),
        );
        ribbon_count += 1;
    }

    // 2. Outer chromosome ideogram arcs, cytobands, outward ticks, and labels.
    let tick_step = cfg
        .tick_step
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or_else(|| nice_tick_step(total_len, 24));
    let (mut tick_xs, mut tick_ys) = (Vec::new(), Vec::new());
    let tick_len = 0.028 * r_out;

    for (slot, arc) in arcs.iter().enumerate() {
        let ch = &chromosomes[arc.chrom_idx];
        let base_col = ch
            .color
            .unwrap_or_else(|| resolve_palette_color(None, ax, theme, slot));

        let sector_poly = annular_sector_polygon(r_in, r_out, arc.theta_start, arc.theta_end, 12);
        push_polygon(ax, sector_poly, base_col, Some(edge_col), 0.7, 0.94);

        // Optional cytoband sub-sectors inside the ideogram ring.
        for (b_idx, band) in ch.bands.iter().enumerate() {
            if !band.start.is_finite() || !band.end.is_finite() || band.end <= band.start {
                continue;
            }
            let (Some(tb0), Some(tb1)) = (
                pos_to_theta(arc.chrom_idx, band.start),
                pos_to_theta(arc.chrom_idx, band.end),
            ) else {
                continue;
            };
            let b_col = band.color.unwrap_or_else(|| {
                if b_idx % 2 == 0 {
                    Color::rgba(0.12, 0.14, 0.18, 0.30)
                } else {
                    Color::rgba(0.95, 0.97, 1.0, 0.25)
                }
            });
            let band_poly =
                annular_sector_polygon(r_in + 0.004 * r_out, r_out - 0.004 * r_out, tb0, tb1, 6);
            push_polygon(ax, band_poly, b_col, None, 0.0, b_col.a);
        }

        // Outward genomic band ticks.
        if cfg.show_ticks && tick_step > 0.0 {
            let max_ticks_this_chrom = ((arc.length / tick_step).floor() as usize).min(64);
            for k in 0..=max_ticks_this_chrom {
                let pos = (k as f64) * tick_step;
                if pos > arc.length * (1.0 + 1e-9) {
                    break;
                }
                let Some(th) = pos_to_theta(arc.chrom_idx, pos) else {
                    continue;
                };
                let (ct, st) = (th.cos(), th.sin());
                tick_xs.extend_from_slice(&[r_out * ct, (r_out + tick_len) * ct, f64::NAN]);
                tick_ys.extend_from_slice(&[r_out * st, (r_out + tick_len) * st, f64::NAN]);

                if k % 2 == 0 {
                    let r_tl = r_out + tick_len * 2.1;
                    bio_push_text(
                        ax,
                        format_genomic_tick(pos),
                        r_tl * ct,
                        r_tl * st,
                        muted_col,
                        cfg.tick_fontsize.max(4.5),
                        radial_align(ct),
                        TextVAlign::Center,
                        FontWeight::Normal,
                        0.0,
                    );
                }
            }
        }

        // Outer chromosome name label.
        if cfg.show_labels && !arc.name.trim().is_empty() {
            let mid_th = 0.5 * (arc.theta_start + arc.theta_end);
            let r_lbl = r_out * if cfg.show_ticks { 1.17 } else { 1.09 };
            let (ct, st) = (mid_th.cos(), mid_th.sin());
            bio_push_text(
                ax,
                arc.name.clone(),
                r_lbl * ct,
                r_lbl * st,
                text_col,
                cfg.label_fontsize.max(5.0),
                radial_align(ct),
                TextVAlign::Center,
                FontWeight::Bold,
                0.0,
            );
        }
    }

    if !tick_xs.is_empty() {
        bio_push_line(
            ax,
            tick_xs,
            tick_ys,
            muted_col,
            0.7,
            LineStyle::Solid,
            0.85,
            None,
            StepMode::None,
            5,
        );
    }

    // 3. Concentric radial data tracks (Scatter, Bar, Line).
    let mut track_point_count = 0_usize;
    for (t_idx, track) in tracks.iter().enumerate() {
        if !track.r_inner.is_finite()
            || !track.r_outer.is_finite()
            || track.r_inner <= 0.0
            || track.r_inner >= track.r_outer
        {
            return Err(CoreError::InvalidSpec(format!(
                "circos track {t_idx} requires 0 < r_inner ({}) < r_outer ({})",
                track.r_inner, track.r_outer
            )));
        }

        if track.show_ring_guides {
            let (mut gx, mut gy) = (Vec::new(), Vec::new());
            for &r_guide in &[track.r_inner, track.r_outer] {
                for arc in &arcs {
                    for pt in arc_points(r_guide, arc.theta_start, arc.theta_end, 10) {
                        gx.push(pt[0]);
                        gy.push(pt[1]);
                    }
                    gx.push(f64::NAN);
                    gy.push(f64::NAN);
                }
            }
            bio_push_line(
                ax,
                gx,
                gy,
                muted_col,
                0.5,
                LineStyle::Dotted,
                0.45,
                None,
                StepMode::None,
                2,
            );
        }

        let finite_vals: Vec<f64> = track
            .points
            .iter()
            .filter(|p| {
                p.pos.is_finite()
                    && p.value.is_finite()
                    && pos_to_theta(p.chrom_idx, p.pos).is_some()
            })
            .map(|p| p.value)
            .collect();
        if finite_vals.is_empty() {
            continue;
        }

        let (data_min, data_max) = finite_vals
            .iter()
            .copied()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        let vmin = track.vmin.filter(|v| v.is_finite()).unwrap_or(data_min);
        let vmax = track.vmax.filter(|v| v.is_finite()).unwrap_or(data_max);
        let vspan = if (vmax - vmin).abs() > 1e-12 {
            vmax - vmin
        } else {
            1.0
        };
        let val_to_r = |v: f64| -> f64 {
            track.r_inner + ((v - vmin) / vspan).clamp(0.0, 1.0) * (track.r_outer - track.r_inner)
        };

        let track_col = track
            .color
            .unwrap_or_else(|| resolve_palette_color(None, ax, theme, t_idx));
        let alpha = track.alpha.clamp(0.0, 1.0);
        let z_track = 6 + (t_idx as i32);

        match track.kind {
            CircosTrackKind::Scatter => {
                let (mut sx, mut sy) = (Vec::new(), Vec::new());
                for pt in &track.points {
                    if !pt.value.is_finite() {
                        continue;
                    }
                    if let Some(th) = pos_to_theta(pt.chrom_idx, pt.pos) {
                        let r = val_to_r(pt.value);
                        sx.push(r * th.cos());
                        sy.push(r * th.sin());
                    }
                }
                track_point_count += sx.len();
                if !sx.is_empty() {
                    bio_push_scatter(
                        ax,
                        sx,
                        sy,
                        track.marker_size.max(2.0),
                        track_col,
                        MarkerShape::Circle,
                        None,
                        0.0,
                        alpha,
                        track.label.clone(),
                        z_track,
                    );
                }
            }
            CircosTrackKind::Bar => {
                let r_base = val_to_r(track.baseline.filter(|b| b.is_finite()).unwrap_or(vmin));
                let default_dtheta = (avail_rad / (finite_vals.len().max(12) as f64))
                    * track.bar_width_frac.clamp(0.15, 0.98)
                    * 0.5;
                let mut emitted_any = false;
                for pt in &track.points {
                    if !pt.value.is_finite() {
                        continue;
                    }
                    let Some(th) = pos_to_theta(pt.chrom_idx, pt.pos) else {
                        continue;
                    };
                    let arc = &arcs[arc_by_orig[pt.chrom_idx].unwrap_or(0)];
                    let half_w = default_dtheta.min(0.45 * (arc.theta_start - arc.theta_end).abs());
                    let r_val = val_to_r(pt.value);
                    let (ra, rb) = (r_val.min(r_base), r_val.max(r_base));
                    if (rb - ra).abs() < 1e-6 {
                        continue;
                    }
                    let bar_poly = annular_sector_polygon(ra, rb, th + half_w, th - half_w, 3);
                    push_polygon(
                        ax,
                        bar_poly,
                        pt.color.unwrap_or(track_col),
                        None,
                        0.0,
                        alpha,
                    );
                    track_point_count += 1;
                    emitted_any = true;
                }
                if emitted_any && let Some(ref lbl) = track.label {
                    push_patch_legend_proxy(ax, lbl.clone(), track_col, None, alpha, z_track);
                }
            }
            CircosTrackKind::Line => {
                let mut per_chrom: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
                for pt in &track.points {
                    if pt.pos.is_finite()
                        && pt.value.is_finite()
                        && pos_to_theta(pt.chrom_idx, pt.pos).is_some()
                    {
                        per_chrom
                            .entry(pt.chrom_idx)
                            .or_default()
                            .push((pt.pos, pt.value));
                    }
                }
                let (mut lx, mut ly) = (Vec::new(), Vec::new());
                for (c_idx, mut pts) in per_chrom {
                    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for (pos, val) in pts {
                        if let Some(th) = pos_to_theta(c_idx, pos) {
                            let r = val_to_r(val);
                            lx.push(r * th.cos());
                            ly.push(r * th.sin());
                            track_point_count += 1;
                        }
                    }
                    lx.push(f64::NAN);
                    ly.push(f64::NAN);
                }
                if !lx.is_empty() {
                    bio_push_line(
                        ax,
                        lx,
                        ly,
                        track_col,
                        1.25,
                        LineStyle::Solid,
                        alpha,
                        track.label.clone(),
                        StepMode::None,
                        z_track,
                    );
                }
            }
        }
    }

    configure_circos_axes(ax, pad);

    Ok(CircosLayout {
        arcs,
        ribbon_count,
        track_point_count,
    })
}
