use super::*;

/// Determine the inward normal sign (`+1.0` for `+(nx, ny)`, `-1.0` for `-(nx, ny)`) of the
/// shortest ring (3..=32 vertices) containing bond `(u, v)`, used to place inner double/aromatic
/// lines strictly inside both convex and concave rings (including macrocycles).
///
/// Uses the detected cycle's signed shoelace area so CCW cycles orient inward to the left normal
/// `+(nx, ny)` and CW cycles orient inward to the right normal `-(nx, ny)`, falling back to the
/// vertex-mean centroid only for degenerate zero-area cycles.
fn find_ring_inward_side(
    u: usize,
    v: usize,
    adj: &[Vec<usize>],
    coords: &[(f64, f64)],
    nx: f64,
    ny: f64,
) -> Option<f64> {
    const MAX_RING_LEN: usize = 32;
    let n = adj.len();
    let mut parent = vec![usize::MAX; n];
    let mut dist = vec![usize::MAX; n];
    let mut q = VecDeque::new();
    dist[u] = 0;
    q.push_back(u);

    while let Some(cur) = q.pop_front() {
        let d = dist[cur];
        if d >= MAX_RING_LEN - 1 {
            continue;
        }
        for &nb in &adj[cur] {
            // Skip the direct edge (u, v) so we only find true ring cycles.
            if (cur == u && nb == v) || (cur == v && nb == u) {
                continue;
            }
            if dist[nb] == usize::MAX {
                dist[nb] = d + 1;
                parent[nb] = cur;
                if nb == v {
                    // Reconstruct cycle vertices [v, parent[v], ..., u], whose closing edge
                    // cycle[last] -> cycle[0] is the directed bond u -> v.
                    let mut cycle = Vec::with_capacity(d + 2);
                    let mut node = v;
                    while node != usize::MAX {
                        cycle.push(node);
                        if node == u {
                            break;
                        }
                        node = parent[node];
                    }
                    if cycle.len() < 3 {
                        return None;
                    }
                    let mut twice_area = 0.0;
                    for i in 0..cycle.len() {
                        let p = coords[cycle[i]];
                        let q_pt = coords[cycle[(i + 1) % cycle.len()]];
                        twice_area += p.0 * q_pt.1 - q_pt.0 * p.1;
                    }
                    if twice_area.abs() > 1e-12 {
                        return Some(if twice_area > 0.0 { 1.0 } else { -1.0 });
                    }
                    // Degenerate zero-area fallback: use vertex-mean centroid.
                    let inv_len = 1.0 / cycle.len() as f64;
                    let cx: f64 = cycle.iter().map(|&idx| coords[idx].0).sum::<f64>() * inv_len;
                    let cy: f64 = cycle.iter().map(|&idx| coords[idx].1).sum::<f64>() * inv_len;
                    let mx = 0.5 * (coords[u].0 + coords[v].0);
                    let my = 0.5 * (coords[u].1 + coords[v].1);
                    return Some(if (cx - mx) * nx + (cy - my) * ny >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    });
                }
                q.push_back(nb);
            }
        }
    }
    None
}

fn is_carbon(element: &str) -> bool {
    element.trim().eq_ignore_ascii_case("C")
}

fn should_show_atom_label(atom: &Atom2D, degree: usize, cfg: &Molecule2DConfig) -> bool {
    if let Some(explicit) = atom.show_label {
        return explicit;
    }
    if atom.label.is_some() || atom.charge != 0 {
        return true;
    }
    if !is_carbon(&atom.element) {
        return true;
    }
    if cfg.show_all_carbons || atom.explicit_hydrogens > 0 {
        return true;
    }
    cfg.show_terminal_carbons && degree <= 1
}

fn format_atom_label(atom: &Atom2D, neighbor_on_right: bool) -> String {
    if let Some(lbl) = atom
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return lbl.to_string();
    }
    let elem = atom.element.trim();
    let h_str = match atom.explicit_hydrogens {
        0 => String::new(),
        1 => "H".to_string(),
        n => format!("H$_{{{n}}}$"),
    };
    let charge_str = match atom.charge {
        0 => String::new(),
        1 => "$^+$".to_string(),
        -1 => "$^-$".to_string(),
        c if c > 1 => format!("$^{{{c}+}}$"),
        c => format!("$^{{{}-}}$", c.unsigned_abs()),
    };

    if h_str.is_empty() {
        format!("{elem}{charge_str}")
    } else if neighbor_on_right && charge_str.is_empty() {
        // Classic ChemDraw left-hanging substituent orientation (e.g. H3C- or HO-).
        format!("{h_str}{elem}")
    } else {
        format!("{elem}{h_str}{charge_str}")
    }
}

fn collect_used_axes_ids(ax: &AxesSpec, used: &mut HashSet<usize>) {
    used.insert(ax.id);
    if let Some(t) = &ax.twin_x {
        collect_used_axes_ids(t, used);
    }
    if let Some(t) = &ax.twin_y {
        collect_used_axes_ids(t, used);
    }
    for t in &ax.extra_twins {
        collect_used_axes_ids(t, used);
    }
    for p in &ax.panels {
        collect_used_axes_ids(&p.axes, used);
    }
    for inset in &ax.insets {
        collect_used_axes_ids(&inset.axes, used);
    }
}

fn next_mol_inset_id(ax: &AxesSpec) -> usize {
    let mut used = HashSet::new();
    collect_used_axes_ids(ax, &mut used);
    let mut candidate = 2_000_000usize
        .saturating_add(ax.id.saturating_mul(1024))
        .saturating_add(ax.insets.len());
    while used.contains(&candidate) {
        candidate = candidate.saturating_add(1);
    }
    candidate
}

fn make_molecule_inset_axes(host: &AxesSpec, cfg: &Molecule2DConfig) -> AxesSpec {
    let mut overlay = AxesSpec::new(next_mol_inset_id(host), host.cell);
    overlay.projection = AxesProjection::Cartesian2D;
    overlay.config.xlim = Some((0.0, 1.0));
    overlay.config.ylim = Some((0.0, 1.0));
    overlay.config.facecolor = Some(cfg.box_facecolor.unwrap_or(Color::TRANSPARENT));
    configure_blank_axes(&mut overlay);
    overlay
}

#[derive(Clone, Copy)]
struct BondStroke {
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    zorder: i32,
}

fn push_bond_segment(ax: &mut AxesSpec, p1: (f64, f64), p2: (f64, f64), stroke: BondStroke) {
    ax.series.push(make_line_series(
        vec![p1.0, p2.0],
        vec![p1.1, p2.1],
        stroke.color,
        stroke.linewidth,
        stroke.linestyle,
        stroke.alpha,
        None,
        stroke.zorder,
    ));
}

/// Emit a filled 2D triangle as `SeriesSpec::FillBetween` (or a vertical `Line` if degenerate)
/// so it obeys `zorder` identically across SVG, PDF, WGPU, CPU, Typst, and HTML backends.
fn push_filled_triangle(
    ax: &mut AxesSpec,
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    color: Color,
    alpha: f32,
    zorder: i32,
) {
    let mut verts = [p0, p1, p2];
    verts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [v0, v1, v2] = verts;
    let dx_total = v2.0 - v0.0;
    if dx_total <= 1e-12 {
        let y_min = v0.1.min(v1.1).min(v2.1);
        let y_max = v0.1.max(v1.1).max(v2.1);
        push_bond_segment(
            ax,
            (v0.0, y_min),
            (v0.0, y_max),
            BondStroke {
                color,
                linewidth: 1.0,
                linestyle: LineStyle::Solid,
                alpha,
                zorder,
            },
        );
        return;
    }

    let (x, y1, y2) = if (v1.0 - v0.0).abs() <= 1e-12 {
        (
            vec![v0.0, v2.0],
            vec![v0.1.min(v1.1), v2.1],
            vec![v0.1.max(v1.1), v2.1],
        )
    } else if (v2.0 - v1.0).abs() <= 1e-12 {
        (
            vec![v0.0, v2.0],
            vec![v0.1, v1.1.min(v2.1)],
            vec![v0.1, v1.1.max(v2.1)],
        )
    } else {
        let t = (v1.0 - v0.0) / dx_total;
        let y_mid = v0.1 + t * (v2.1 - v0.1);
        (
            vec![v0.0, v1.0, v2.0],
            vec![v0.1, v1.1.min(y_mid), v2.1],
            vec![v0.1, v1.1.max(y_mid), v2.1],
        )
    };

    ax.series
        .push(make_fill_between(x, y1, y2, color, alpha, zorder));
}

/// Compute endpoints for a parallel inner/flank bond line whose desired end inset is measured
/// from the original atom centers (`t1.max(target_inset)` / `t2.max(target_inset)`), avoiding
/// double-trimming endpoints that were already trimmed for visible atom labels.
#[allow(clippy::too_many_arguments)]
fn inset_parallel_endpoints(
    a: (f64, f64),
    b: (f64, f64),
    ux: f64,
    uy: f64,
    nx: f64,
    ny: f64,
    t1: f64,
    t2: f64,
    eff_len: f64,
    target_inset: f64,
    lateral_offset: f64,
) -> Option<((f64, f64), (f64, f64))> {
    let mut adv1 = (target_inset - t1).max(0.0);
    let mut adv2 = (target_inset - t2).max(0.0);
    let max_total = 0.70 * eff_len;
    let total = adv1 + adv2;
    if total > max_total && total > 1e-12 {
        let scale = max_total / total;
        adv1 *= scale;
        adv2 *= scale;
    }
    if eff_len - adv1 - adv2 <= 1e-9 {
        return None;
    }
    let a_off = (
        a.0 + ux * adv1 + nx * lateral_offset,
        a.1 + uy * adv1 + ny * lateral_offset,
    );
    let b_off = (
        b.0 - ux * adv2 + nx * lateral_offset,
        b.1 - uy * adv2 + ny * lateral_offset,
    );
    Some((a_off, b_off))
}

fn emit_molecule_into_axes(
    target: &mut AxesSpec,
    mol: &Molecule2D,
    coords: &[(f64, f64)],
    mean_bond_len: f64,
    cfg: &Molecule2DConfig,
    theme: &Theme,
    halo_bg: Color,
) {
    let n = mol.atoms.len();
    let bond_col = cfg.bond_color.unwrap_or(theme.label_color);
    let alpha = sanitize_alpha(cfg.alpha, 1.0);
    let z = cfg.zorder.unwrap_or(10);
    let font_size = sanitize_positive(cfg.font_size, 10.0);
    let halo_width = if cfg.halo_width.is_finite() && cfg.halo_width >= 0.0 {
        cfg.halo_width
    } else {
        2.8
    };

    // Build adjacency list for degree calculation, ring detection, and H-orientation.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in &mol.bonds {
        if b.from != b.to && b.from < n && b.to < n {
            adj[b.from].push(b.to);
            adj[b.to].push(b.from);
        }
    }

    let visible: Vec<bool> = (0..n)
        .map(|i| should_show_atom_label(&mol.atoms[i], adj[i].len(), cfg))
        .collect();

    let sep = (cfg.bond_offset.abs() * mean_bond_len).max(1e-6);
    let wedge_hw = (cfg.wedge_half_width.abs() * mean_bond_len).max(1e-6);
    let label_trim = if cfg.label_trim.is_finite() {
        cfg.label_trim.clamp(0.0, 0.45)
    } else {
        0.24
    };
    let trim_dist = label_trim * mean_bond_len;
    let dash_count = cfg.dash_count.clamp(3, 16);

    // Emit bonds.
    for bond in &mol.bonds {
        if bond.from == bond.to || bond.from >= n || bond.to >= n {
            continue;
        }
        let p1 = coords[bond.from];
        let p2 = coords[bond.to];
        let dx = p2.0 - p1.0;
        let dy = p2.1 - p1.1;
        let len = dx.hypot(dy);
        if !len.is_finite() || len <= 1e-12 {
            continue;
        }

        let ux = dx / len;
        let uy = dy / len;
        let nx = -uy;
        let ny = ux;

        // Trim ends near visible atom labels so bonds never stab through letters.
        let t1 = if visible[bond.from] {
            trim_dist.min(0.38 * len)
        } else {
            0.0
        };
        let t2 = if visible[bond.to] {
            trim_dist.min(0.38 * len)
        } else {
            0.0
        };
        let a = (p1.0 + ux * t1, p1.1 + uy * t1);
        let b = (p2.0 - ux * t2, p2.1 - uy * t2);
        let eff_len = (b.0 - a.0).hypot(b.1 - a.1);
        if eff_len <= 1e-9 {
            continue;
        }

        let base_stroke = BondStroke {
            color: bond_col,
            linewidth: cfg.bond_width,
            linestyle: LineStyle::Solid,
            alpha,
            zorder: z,
        };

        let push_inward = |target: &mut AxesSpec, side: f64, inset: f64, stroke: BondStroke| {
            if let Some((a_in, b_in)) =
                inset_parallel_endpoints(a, b, ux, uy, nx, ny, t1, t2, eff_len, inset, side * sep)
            {
                push_bond_segment(target, a_in, b_in, stroke);
            }
        };

        match bond.order {
            BondOrder::Single => {
                if cfg.color_bonds_by_atom && cfg.cpk_coloring {
                    let c1 = cpk_color(&mol.atoms[bond.from].element, bond_col);
                    let c2 = cpk_color(&mol.atoms[bond.to].element, bond_col);
                    if c1 != c2 {
                        let mid = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
                        push_bond_segment(
                            target,
                            a,
                            mid,
                            BondStroke {
                                color: c1,
                                ..base_stroke
                            },
                        );
                        push_bond_segment(
                            target,
                            mid,
                            b,
                            BondStroke {
                                color: c2,
                                ..base_stroke
                            },
                        );
                        continue;
                    }
                }
                push_bond_segment(target, a, b, base_stroke);
            }
            BondOrder::Double => {
                if let Some(side) = find_ring_inward_side(bond.from, bond.to, &adj, coords, nx, ny)
                {
                    push_bond_segment(target, a, b, base_stroke);
                    push_inward(
                        target,
                        side,
                        0.14 * len,
                        BondStroke {
                            linewidth: (cfg.bond_width * 0.92).max(0.8),
                            ..base_stroke
                        },
                    );
                } else {
                    for off in [0.5 * sep, -0.5 * sep] {
                        push_bond_segment(
                            target,
                            (a.0 + nx * off, a.1 + ny * off),
                            (b.0 + nx * off, b.1 + ny * off),
                            base_stroke,
                        );
                    }
                }
            }
            BondOrder::Triple => {
                let flank_stroke = BondStroke {
                    linewidth: (cfg.bond_width * 0.88).max(0.8),
                    ..base_stroke
                };
                push_bond_segment(target, a, b, base_stroke);
                for side in [-1.0_f64, 1.0_f64] {
                    push_inward(target, side, 0.06 * len, flank_stroke);
                }
            }
            BondOrder::Aromatic => {
                let side =
                    find_ring_inward_side(bond.from, bond.to, &adj, coords, nx, ny).unwrap_or(1.0);
                push_bond_segment(target, a, b, base_stroke);
                push_inward(
                    target,
                    side,
                    0.14 * len,
                    BondStroke {
                        linewidth: (cfg.bond_width * 0.85).max(0.8),
                        linestyle: LineStyle::Dashed,
                        ..base_stroke
                    },
                );
            }
            BondOrder::Wedge => {
                // Filled stereochemical wedge triangle flaring from `a` to `b`, emitted as
                // `SeriesSpec::FillBetween` so it strictly respects `cfg.zorder` across all backends.
                let base_pos = (b.0 + nx * wedge_hw, b.1 + ny * wedge_hw);
                let base_neg = (b.0 - nx * wedge_hw, b.1 - ny * wedge_hw);
                push_filled_triangle(target, a, base_pos, base_neg, bond_col, alpha, z);
            }
            BondOrder::Dash => {
                // Hashed stereochemical dash: transverse bars widening from `a` toward `b`.
                let hash_stroke = BondStroke {
                    linewidth: (cfg.bond_width * 0.85).max(0.8),
                    ..base_stroke
                };
                for k in 0..dash_count {
                    let frac = (k as f64 + 0.5) / (dash_count as f64);
                    let cx = a.0 + frac * (b.0 - a.0);
                    let cy = a.1 + frac * (b.1 - a.1);
                    let hw = wedge_hw * (0.22 + 0.78 * frac);
                    let left = (cx - nx * hw, cy - ny * hw);
                    let right = (cx + nx * hw, cy + ny * hw);
                    push_bond_segment(target, left, right, hash_stroke);
                }
            }
        }
    }

    // Emit crisp element labels with white/canvas halo.
    for (i, atom) in mol.atoms.iter().enumerate() {
        if !visible[i] {
            continue;
        }
        let neighbor_on_right = if adj[i].len() == 1 {
            let nb = adj[i][0];
            coords[nb].0 > coords[i].0 + 0.15 * mean_bond_len
        } else {
            false
        };
        let text = format_atom_label(atom, neighbor_on_right);
        if text.is_empty() {
            continue;
        }
        let col = if cfg.cpk_coloring {
            cpk_color(&atom.element, bond_col)
        } else {
            bond_col
        };
        target.annotations.push(with_halo(
            make_annotation(
                text,
                coords[i],
                col,
                font_size,
                TextAlign::Center,
                TextVAlign::Center,
                FontWeight::Medium,
                false,
            ),
            halo_bg,
            halo_width,
        ));
    }
}

/// Isotropically fit `mol` inside a rectangle `(x, y, width, height)` with optional bottom
/// title reserve, returning transformed atom coordinates and the isotropic scale factor.
fn fit_molecule_in_box(
    mol: &Molecule2D,
    (xmin, xmax, ymin, ymax): (f64, f64, f64, f64),
    raw_mean_bond: f64,
    (x, y, width, height): (f64, f64, f64, f64),
    pad: f64,
    title_reserve_frac: f64,
) -> (Vec<(f64, f64)>, f64) {
    let mol_w = (xmax - xmin).max(raw_mean_bond);
    let mol_h = (ymax - ymin).max(raw_mean_bond);
    let title_reserve = title_reserve_frac * height;
    let avail_w = width * (1.0 - 2.0 * pad);
    let avail_h = (height - title_reserve) * (1.0 - 2.0 * pad);
    let s = (avail_w / mol_w).min(avail_h / mol_h);

    let (cx_mol, cy_mol) = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax));
    let cx_box = x + 0.5 * width;
    let cy_box = y + title_reserve + 0.5 * (height - title_reserve);
    let coords = mol
        .atoms
        .iter()
        .map(|a| (cx_box + (a.x - cx_mol) * s, cy_box + (a.y - cy_mol) * s))
        .collect();
    (coords, s)
}

/// Render a pure-Rust 2D skeletal chemical structure ([`Molecule2D`]) into `ax`,
/// either directly in data coordinates, fitted isotropically into a data-coordinate box
/// (1:1 visual aspect on equal-aspect host axes), or as a distortion-free 1:1 axes-fraction
/// [`InsetSpec`].
pub fn apply_molecule2d(
    ax: &mut AxesSpec,
    mol: &Molecule2D,
    cfg: &Molecule2DConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    validate_non_negative_finite("molecule2d bond_width", cfg.bond_width)?;
    validate_finite("molecule2d bond_offset", cfg.bond_offset)?;
    validate_finite("molecule2d wedge_half_width", cfg.wedge_half_width)?;
    validate_positive_finite("molecule2d scale", cfg.scale)?;
    validate_finite("molecule2d offset.0", cfg.offset.0)?;
    validate_finite("molecule2d offset.1", cfg.offset.1)?;

    if mol.atoms.is_empty() {
        return Ok(());
    }

    let n = mol.atoms.len();
    for (i, atom) in mol.atoms.iter().enumerate() {
        if !atom.x.is_finite() || !atom.y.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "molecule2d atom {i} ({}) has non-finite coordinates ({}, {})",
                atom.element, atom.x, atom.y
            )));
        }
    }
    for (i, bond) in mol.bonds.iter().enumerate() {
        if bond.from >= n || bond.to >= n {
            return Err(CoreError::InvalidSpec(format!(
                "molecule2d bond {i} references out-of-range atom ({} -> {}, atom count {n})",
                bond.from, bond.to
            )));
        }
    }

    let bounds @ (xmin, xmax, ymin, ymax) = mol
        .bounds()
        .ok_or_else(|| CoreError::InvalidSpec("molecule2d has no finite atoms".to_string()))?;

    // Compute raw mean bond length for consistent relative spacing/trimming.
    let (mut bond_sum, mut bond_cnt) = (0.0, 0usize);
    for b in &mol.bonds {
        if b.from != b.to {
            let d = (mol.atoms[b.to].x - mol.atoms[b.from].x)
                .hypot(mol.atoms[b.to].y - mol.atoms[b.from].y);
            if d.is_finite() && d > 1e-9 {
                bond_sum += d;
                bond_cnt += 1;
            }
        }
    }
    let raw_mean_bond = if bond_cnt > 0 {
        bond_sum / bond_cnt as f64
    } else {
        1.40
    };

    let pad = if cfg.padding.is_finite() {
        cfg.padding.clamp(0.02, 0.42)
    } else {
        0.16
    };
    let alpha = sanitize_alpha(cfg.alpha, 1.0);
    let font_size = sanitize_positive(cfg.font_size, 10.0);
    let box_edgewidth = if cfg.box_edgewidth.is_finite() {
        cfg.box_edgewidth.max(0.0)
    } else {
        0.9
    };
    let title_opt = cfg
        .show_title
        .then(|| trimmed_non_empty(mol.name.as_deref()))
        .flatten();
    let title_col = cfg.bond_color.unwrap_or(theme.label_color);
    let halo_bg = cfg
        .halo_color
        .unwrap_or_else(|| halo_color_for_axes(ax, theme));
    let framed_halo = cfg
        .halo_color
        .unwrap_or_else(|| cfg.box_facecolor.filter(|c| c.a >= 0.05).unwrap_or(halo_bg));

    match cfg.placement {
        MoleculePlacement::Direct => {
            let coords: Vec<(f64, f64)> = mol
                .atoms
                .iter()
                .map(|a| {
                    (
                        a.x * cfg.scale + cfg.offset.0,
                        a.y * cfg.scale + cfg.offset.1,
                    )
                })
                .collect();
            let mean_bond = raw_mean_bond * cfg.scale;

            let was_empty = ax.series.is_empty()
                && ax.patches.is_empty()
                && ax.annotations.is_empty()
                && ax.config.xlim.is_none()
                && ax.config.ylim.is_none();

            emit_molecule_into_axes(ax, mol, &coords, mean_bond, cfg, theme, halo_bg);

            let (t_xmin, t_xmax) = (
                xmin * cfg.scale + cfg.offset.0,
                xmax * cfg.scale + cfg.offset.0,
            );
            let (t_ymin, t_ymax) = (
                ymin * cfg.scale + cfg.offset.1,
                ymax * cfg.scale + cfg.offset.1,
            );
            let span = (t_xmax - t_xmin).max(t_ymax - t_ymin).max(mean_bond);
            let margin = (span * pad).max(0.55 * mean_bond);

            if let Some(title) = title_opt {
                ax.annotations.push(with_halo(
                    make_annotation(
                        title.to_string(),
                        (0.5 * (t_xmin + t_xmax), t_ymin - 0.65 * margin),
                        title_col,
                        (font_size * 0.95).max(7.5),
                        TextAlign::Center,
                        TextVAlign::Top,
                        FontWeight::Medium,
                        false,
                    ),
                    halo_bg,
                    2.0,
                ));
            }

            if cfg.auto_configure_axes && was_empty {
                let extra_bottom = if title_opt.is_some() {
                    0.85 * margin
                } else {
                    0.0
                };
                ax.config.xlim = Some((t_xmin - margin, t_xmax + margin));
                ax.config.ylim = Some((t_ymin - margin - extra_bottom, t_ymax + margin));
                configure_blank_axes(ax);
            }
        }
        MoleculePlacement::DataBox {
            x,
            y,
            width,
            height,
        } => {
            if !x.is_finite()
                || !y.is_finite()
                || !width.is_finite()
                || !height.is_finite()
                || width <= 0.0
                || height <= 0.0
            {
                return Err(CoreError::InvalidSpec(format!(
                    "molecule2d DataBox requires finite x/y and positive width/height, got ({x}, {y}, {width}, {height})"
                )));
            }

            let bg_zorder = cfg.zorder.unwrap_or(10).saturating_sub(1);
            if let Some(fc) = cfg.box_facecolor
                && fc.a > 0.0
            {
                ax.series.push(make_fill_between(
                    vec![x, x + width],
                    vec![y, y],
                    vec![y + height, y + height],
                    fc,
                    alpha,
                    bg_zorder,
                ));
            }
            if let Some(ec) = cfg.box_edgecolor
                && box_edgewidth > 0.0
            {
                ax.series.push(make_line_series(
                    vec![x, x + width, x + width, x, x],
                    vec![y, y, y + height, y + height, y],
                    ec,
                    box_edgewidth,
                    LineStyle::Solid,
                    alpha,
                    None,
                    bg_zorder,
                ));
            }

            let title_reserve_frac = if title_opt.is_some() { 0.14 } else { 0.0 };
            let (coords, s) = fit_molecule_in_box(
                mol,
                bounds,
                raw_mean_bond,
                (x, y, width, height),
                pad,
                title_reserve_frac,
            );
            emit_molecule_into_axes(ax, mol, &coords, raw_mean_bond * s, cfg, theme, framed_halo);

            if let Some(title) = title_opt {
                ax.annotations.push(with_halo(
                    make_annotation(
                        title.to_string(),
                        (x + 0.5 * width, y + 0.06 * height),
                        title_col,
                        (font_size * 0.90).max(7.0),
                        TextAlign::Center,
                        TextVAlign::Bottom,
                        FontWeight::Medium,
                        false,
                    ),
                    framed_halo,
                    2.0,
                ));
            }
        }
        MoleculePlacement::AxesInset { bounds_frac } => {
            if bounds_frac.iter().any(|&v| !v.is_finite())
                || bounds_frac[2] <= 0.0
                || bounds_frac[3] <= 0.0
            {
                return Err(CoreError::InvalidSpec(format!(
                    "molecule2d AxesInset bounds_frac {:?} must be finite with positive width and height",
                    bounds_frac
                )));
            }

            let mut overlay = make_molecule_inset_axes(ax, cfg);
            if cfg.box_edgecolor.is_some() && box_edgewidth > 0.0 {
                overlay.patches.push(PatchSpec::Rect {
                    x: 0.01,
                    y: 0.01,
                    width: 0.98,
                    height: 0.98,
                    facecolor: Color::TRANSPARENT,
                    edgecolor: cfg.box_edgecolor,
                    edgewidth: box_edgewidth,
                    alpha,
                    hatch: HatchPattern::None,
                    zorder: None,
                });
            }

            let title_reserve_frac = if title_opt.is_some() { 0.15 } else { 0.0 };
            let (coords, s) = fit_molecule_in_box(
                mol,
                bounds,
                raw_mean_bond,
                (0.0, 0.0, 1.0, 1.0),
                pad,
                title_reserve_frac,
            );
            emit_molecule_into_axes(
                &mut overlay,
                mol,
                &coords,
                raw_mean_bond * s,
                cfg,
                theme,
                framed_halo,
            );

            if let Some(title) = title_opt {
                overlay.annotations.push(with_halo(
                    make_annotation(
                        title.to_string(),
                        (0.5, 0.05),
                        title_col,
                        (font_size * 0.90).max(7.0),
                        TextAlign::Center,
                        TextVAlign::Bottom,
                        FontWeight::Medium,
                        true,
                    ),
                    framed_halo,
                    2.0,
                ));
            }

            ax.insets.push(InsetSpec {
                bounds_frac,
                bounds_in_figure: false,
                is_figure_artist_overlay: false,
                is_positioned_axes: false,
                indicate_zoom: false,
                indicator_color: Color::TRANSPARENT,
                indicator_linewidth: None,
                indicator_facecolor: None,
                indicator_dashed: false,
                axes: Box::new(overlay),
            });
        }
    }

    Ok(())
}
