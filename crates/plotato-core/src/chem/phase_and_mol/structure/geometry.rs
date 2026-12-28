use super::super::*;

/// Determine the inward normal sign (`+1.0` for `+(nx, ny)`, `-1.0` for `-(nx, ny)`) of the
/// shortest ring (3..=32 vertices) containing bond `(u, v)`, used to place inner double/aromatic
/// lines strictly inside both convex and concave rings (including macrocycles).
///
/// Uses the detected cycle's signed shoelace area so CCW cycles orient inward to the left normal
/// `+(nx, ny)` and CW cycles orient inward to the right normal `-(nx, ny)`, falling back to the
/// vertex-mean centroid only for degenerate zero-area cycles.
pub(super) fn find_ring_inward_side(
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

pub(super) fn is_carbon(element: &str) -> bool {
    element.trim().eq_ignore_ascii_case("C")
}

pub(super) fn should_show_atom_label(atom: &Atom2D, degree: usize, cfg: &Molecule2DConfig) -> bool {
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

pub(super) fn format_atom_label(atom: &Atom2D, neighbor_on_right: bool) -> String {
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

pub(super) fn collect_used_axes_ids(ax: &AxesSpec, used: &mut HashSet<usize>) {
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

pub(super) fn next_mol_inset_id(ax: &AxesSpec) -> usize {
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

pub(super) fn make_molecule_inset_axes(host: &AxesSpec, cfg: &Molecule2DConfig) -> AxesSpec {
    let mut overlay = AxesSpec::new(next_mol_inset_id(host), host.cell);
    overlay.projection = AxesProjection::Cartesian2D;
    overlay.config.xlim = Some((0.0, 1.0));
    overlay.config.ylim = Some((0.0, 1.0));
    overlay.config.facecolor = Some(cfg.box_facecolor.unwrap_or(Color::TRANSPARENT));
    configure_blank_axes(&mut overlay);
    overlay
}

#[derive(Clone, Copy)]
pub(super) struct BondStroke {
    pub(super) color: Color,
    pub(super) linewidth: f64,
    pub(super) linestyle: LineStyle,
    pub(super) alpha: f32,
    pub(super) zorder: i32,
}

pub(super) fn push_bond_segment(
    ax: &mut AxesSpec,
    p1: (f64, f64),
    p2: (f64, f64),
    stroke: BondStroke,
) {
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
pub(super) fn push_filled_triangle(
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
pub(super) fn inset_parallel_endpoints(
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
