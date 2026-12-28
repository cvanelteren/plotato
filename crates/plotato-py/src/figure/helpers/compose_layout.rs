//! Sankey, treemap, curved-quiver, and figure composition extractors.

use super::prelude::*;
use crate::figure::FigureHandle;

pub(in crate::figure) fn parse_sankey_align(s: &str) -> PyResult<SankeyAlign> {
    match s.trim().to_ascii_lowercase().as_str() {
        "center" | "middle" => Ok(SankeyAlign::Center),
        "top" => Ok(SankeyAlign::Top),
        "bottom" => Ok(SankeyAlign::Bottom),
        other => Err(PyValueError::new_err(format!(
            "unknown sankey align `{other}`; expected 'center', 'top', or 'bottom'"
        ))),
    }
}

pub(in crate::figure) fn parse_integrator_kind(s: &str) -> PyResult<IntegratorKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "rk2" | "midpoint" => Ok(IntegratorKind::Rk2),
        "rk4" => Ok(IntegratorKind::Rk4),
        other => Err(PyValueError::new_err(format!(
            "unknown curved_quiver integrator `{other}`; expected 'rk2' or 'rk4'"
        ))),
    }
}

/// Compute squarified treemap rectangles `(index, x, y, width, height)` via `plotato-core`.
#[allow(clippy::type_complexity)]
pub fn py_squarify_treemap(
    values: &Bound<'_, PyAny>,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) -> PyResult<Vec<(usize, f64, f64, f64, f64)>> {
    let vals = extract_1d_f64(values)?;
    let rects = core_squarify_treemap(&vals, x, y, w, h);
    Ok(rects
        .into_iter()
        .map(|r| (r.index, r.x, r.y, r.width, r.height))
        .collect())
}

/// Compute layered Sankey layout (node boxes and cubic-Bezier ribbon polygons) via `plotato-core`.
#[allow(clippy::too_many_arguments)]
pub fn py_compute_sankey_layout(
    py: Python<'_>,
    sources: Vec<String>,
    targets: Vec<String>,
    values: &Bound<'_, PyAny>,
    node_width: f64,
    node_pad: f64,
    margin: f64,
    align: &str,
    flow_curvature: f64,
    smooth_steps: usize,
    explicit_nodes: Option<Vec<String>>,
    explicit_layers: Option<HashMap<String, usize>>,
) -> PyResult<Py<PyAny>> {
    let vals = extract_1d_f64(values)?;
    if sources.len() != targets.len() || sources.len() != vals.len() {
        return Err(PyValueError::new_err(format!(
            "compute_sankey_layout length mismatch: sources={}, targets={}, values={}",
            sources.len(),
            targets.len(),
            vals.len()
        )));
    }
    let flows: Vec<SankeyFlow> = sources
        .into_iter()
        .zip(targets)
        .zip(vals)
        .map(|((s, t), v)| SankeyFlow::new(s, t, v))
        .collect();
    let cfg = SankeyConfig {
        node_width,
        node_pad,
        margin,
        align: parse_sankey_align(align)?,
        flow_curvature,
        smooth_steps,
        ..SankeyConfig::default()
    };
    let layout = py
        .detach(|| {
            let explicit_node_refs: Option<Vec<&str>> = explicit_nodes
                .as_ref()
                .map(|v| v.iter().map(String::as_str).collect());
            core_compute_sankey_layout(
                &flows,
                &cfg,
                explicit_node_refs.as_deref(),
                explicit_layers.as_ref(),
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    let py_nodes = PyList::empty(py);
    for n in layout.nodes {
        py_nodes.append((n.id, n.layer, n.x, n.y, n.width, n.height, n.value))?;
    }
    let py_ribbons = PyList::empty(py);
    for r in layout.ribbons {
        py_ribbons.append((
            r.flow_index,
            r.source,
            r.target,
            r.value,
            r.polygon,
            (r.label_pos[0], r.label_pos[1]),
        ))?;
    }
    out.set_item("nodes", py_nodes)?;
    out.set_item("ribbons", py_ribbons)?;
    out.set_item("scale", layout.scale)?;
    out.set_item("num_layers", layout.num_layers)?;
    Ok(out.into_any().unbind())
}

/// Integrate curved quiver streamlines and arrowheads via `plotato-core`.
#[allow(clippy::too_many_arguments)]
pub fn py_compute_curved_quiver(
    py: Python<'_>,
    xg: &Bound<'_, PyAny>,
    yg: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    density: f64,
    grains: Option<(usize, usize)>,
    start_points: Option<&Bound<'_, PyAny>>,
    scale: f64,
    uniform_length: bool,
    n_steps: usize,
    integrator: &str,
    arrow_size: f64,
) -> PyResult<Py<PyAny>> {
    let x_vec = extract_1d_f64(xg)?;
    let y_vec = extract_1d_f64(yg)?;
    let (u_vec, u_rows, u_cols) = extract_2d_f64(u)?;
    let (v_vec, v_rows, v_cols) = extract_2d_f64(v)?;
    if (u_rows, u_cols) != (v_rows, v_cols) || u_rows != y_vec.len() || u_cols != x_vec.len() {
        return Err(PyValueError::new_err(format!(
            "compute_curved_quiver shape mismatch: xg={}, yg={}, u=({u_rows},{u_cols}), v=({v_rows},{v_cols})",
            x_vec.len(),
            y_vec.len()
        )));
    }
    let seeds = match start_points {
        Some(obj) => Some(extract_points_2d(obj)?),
        None => None,
    };
    let cfg = CurvedQuiverConfig {
        density,
        grains,
        start_points: seeds,
        scale,
        uniform_length,
        n_steps,
        integrator: parse_integrator_kind(integrator)?,
        arrow_size,
        ..CurvedQuiverConfig::default()
    };
    let result = py
        .detach(|| core_compute_curved_quiver(&x_vec, &y_vec, &u_vec, &v_vec, &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    let py_trajs = PyList::empty(py);
    for traj in result.trajectories {
        let x_arr = PyArray1::from_vec(py, traj.x).into_any().unbind();
        let y_arr = PyArray1::from_vec(py, traj.y).into_any().unbind();
        let head = vec![traj.arrowhead[0], traj.arrowhead[1], traj.arrowhead[2]];
        py_trajs.append((
            x_arr,
            y_arr,
            (traj.end_tangent[0], traj.end_tangent[1]),
            traj.seed_speed,
            head,
        ))?;
    }
    out.set_item("trajectories", py_trajs)?;
    out.set_item("cell_len", result.cell_len)?;
    out.set_item("xmin", result.xmin)?;
    out.set_item("xmax", result.xmax)?;
    out.set_item("ymin", result.ymin)?;
    out.set_item("ymax", result.ymax)?;
    Ok(out.into_any().unbind())
}

pub(in crate::figure) fn extract_compose_node(obj: &Bound<'_, PyAny>) -> PyResult<ComposeNode> {
    if obj.is_none() {
        return Ok(ComposeNode::Empty);
    }
    if let Ok(handle) = obj.extract::<PyRef<'_, FigureHandle>>() {
        return Ok(ComposeNode::Figure(Box::new(handle.spec.clone())));
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyValueError::new_err(
            "compose tree nodes must be FigureHandle, None, or (kind, children, ratios)",
        )
    })?;
    let len = seq.len()?;
    if len != 3 {
        return Err(PyValueError::new_err(format!(
            "compose group tuple must have 3 elements (kind, children, ratios), got {len}"
        )));
    }
    let kind: String = seq.get_item(0)?.extract()?;
    let children_any = seq.get_item(1)?;
    let children_seq = children_any
        .cast::<PySequence>()
        .map_err(|_| PyValueError::new_err("compose group children must be a sequence"))?;
    let n_children = children_seq.len()?;
    let mut children = Vec::with_capacity(n_children);
    for i in 0..n_children {
        children.push(extract_compose_node(&children_seq.get_item(i)?)?);
    }
    let ratios_any = seq.get_item(2)?;
    let ratios: Option<Vec<f64>> = if ratios_any.is_none() {
        None
    } else {
        Some(ratios_any.extract::<Vec<f64>>()?)
    };
    match kind.trim().to_ascii_lowercase().as_str() {
        "h" | "hstack" | "row" | "horizontal" => Ok(ComposeNode::HStack { children, ratios }),
        "v" | "vstack" | "col" | "vertical" => Ok(ComposeNode::VStack { children, ratios }),
        other => Err(PyValueError::new_err(format!(
            "unknown compose group kind {other:?}; expected 'h' or 'v'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::figure) fn build_compose_options(
    abc: Option<String>,
    abc_loc: Option<String>,
    suptitle: Option<String>,
    collect_legends: Option<String>,
    wspace_pt: Option<f64>,
    hspace_pt: Option<f64>,
    size_in: Option<(f64, f64)>,
    theme: Option<String>,
    align_labels: Option<bool>,
    align_row_titles: Option<bool>,
    share_x: Option<&Bound<'_, PyAny>>,
    share_y: Option<&Bound<'_, PyAny>>,
) -> PyResult<ComposeOptions> {
    let abc_cfg = match abc {
        Some(style) if !style.is_empty() => {
            let loc = match abc_loc {
                Some(ref l) if !l.trim().is_empty() => parse_abc_location(l)?,
                _ => AbcLocation::UpperLeftOuter,
            };
            Some(AbcConfig { style, loc })
        }
        _ => None,
    };
    let collect_side = match collect_legends {
        Some(ref s) if !s.trim().is_empty() => Some(parse_side(s)?),
        _ => None,
    };
    let parsed_theme = match theme {
        Some(ref name) if !name.trim().is_empty() => Some(
            Theme::by_name(name)
                .ok_or_else(|| PyValueError::new_err(format!("unknown theme {name:?}")))?,
        ),
        _ => None,
    };
    let sx = match share_x {
        Some(obj) if !obj.is_none() => Some(parse_share_mode(obj)?),
        _ => None,
    };
    let sy = match share_y {
        Some(obj) if !obj.is_none() => Some(parse_share_mode(obj)?),
        _ => None,
    };
    Ok(ComposeOptions {
        abc: abc_cfg,
        suptitle,
        collect_legends: collect_side,
        wspace_pt,
        hspace_pt,
        size_in,
        theme: parsed_theme,
        align_labels,
        align_row_titles,
        share_x: sx,
        share_y: sy,
    })
}
