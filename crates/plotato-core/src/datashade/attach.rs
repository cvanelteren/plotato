//! Figure integration: colormap registration and datashade series attachment.

use super::*;

fn resolve_effective_config(
    spec: &FigureSpec,
    axes_id: usize,
    cfg: &DatashadeConfig,
) -> Result<DatashadeConfig, CoreError> {
    let ax = spec
        .axes_ref(axes_id)
        .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes_id {axes_id}")))?;
    let mut eff = cfg.clone();
    if matches!(eff.xscale, ScaleKind::Linear) && !matches!(ax.config.xscale, ScaleKind::Linear) {
        eff.xscale = ax.config.xscale.clone();
    }
    if matches!(eff.yscale, ScaleKind::Linear) && !matches!(ax.config.yscale, ScaleKind::Linear) {
        eff.yscale = ax.config.yscale.clone();
    }
    if eff.x_range.is_none()
        && let Some((lo, hi)) = ax.config.xlim
        && lo.is_finite()
        && hi.is_finite()
        && lo < hi
        && in_scale_domain(lo, &eff.xscale)
        && in_scale_domain(hi, &eff.xscale)
    {
        eff.x_range = Some((lo, hi));
    }
    if eff.y_range.is_none()
        && let Some((lo, hi)) = ax.config.ylim
        && lo.is_finite()
        && hi.is_finite()
        && lo < hi
        && in_scale_domain(lo, &eff.yscale)
        && in_scale_domain(hi, &eff.yscale)
    {
        eff.y_range = Some((lo, hi));
    }
    Ok(eff)
}

fn register_datashade_colorbar_lut(
    spec: &mut FigureSpec,
    axes_id: usize,
    prefix: &str,
    lut: Vec<[u8; 4]>,
) -> String {
    let mut idx = 0usize;
    loop {
        let candidate = format!("__datashade_{prefix}_{axes_id}_{idx}");
        if !spec.custom_colormaps.contains_key(&candidate) {
            spec.custom_colormaps.insert(candidate.clone(), lut);
            return candidate;
        }
        idx += 1;
    }
}

/// Resolve a colormap reference (`name`, supporting exact-key precedence, case-insensitive
/// lookup, and `_r` / `_s` suffix combinations matching `FigureSpec::resolve_colormap`) to its
/// canonical key inside `spec.custom_colormaps`, if any.
fn resolve_custom_cmap_key<'a>(spec: &'a FigureSpec, name: &str) -> Option<&'a str> {
    let trimmed = name.trim();
    let lookup_key = |key: &str| -> Option<&'a str> {
        spec.custom_colormaps
            .get_key_value(key)
            .map(|(k, _)| k.as_str())
            .or_else(|| {
                spec.custom_colormaps
                    .keys()
                    .find(|k| k.eq_ignore_ascii_case(key))
                    .map(String::as_str)
            })
    };

    if let Some(exact) = lookup_key(trimmed) {
        return Some(exact);
    }
    let mut base = trimmed;
    let mut rev = false;
    let mut shift = false;
    loop {
        if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
            rev = !rev;
            base = b;
        } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
            shift = !shift;
            base = b;
        } else {
            break;
        }
    }
    if rev || shift {
        return lookup_key(base);
    }
    None
}

fn series_colormap_name(s: &SeriesSpec) -> Option<&str> {
    match s {
        SeriesSpec::GeoRaster { colormap, .. }
        | SeriesSpec::Image { colormap, .. }
        | SeriesSpec::QuadMesh { colormap, .. }
        | SeriesSpec::GeoMesh { colormap, .. }
        | SeriesSpec::Contour { colormap, .. }
        | SeriesSpec::Surface3D { colormap, .. }
        | SeriesSpec::HexBin { colormap, .. }
        | SeriesSpec::TriColor { colormap, .. }
        | SeriesSpec::TriContour { colormap, .. } => Some(colormap.as_str()),
        SeriesSpec::Scatter { colormap, .. }
        | SeriesSpec::Scatter3D { colormap, .. }
        | SeriesSpec::StreamPlot { colormap, .. }
        | SeriesSpec::Barbs { colormap, .. } => colormap.as_deref(),
        SeriesSpec::Layer(l) => l.colormap_name(),
        _ => None,
    }
}

fn collect_axes_custom_cmaps(
    spec: &FigureSpec,
    ax: &crate::spec::AxesSpec,
    skip_series: Option<(usize, usize)>,
    out: &mut std::collections::HashSet<String>,
) {
    for (s_idx, s) in ax.series.iter().enumerate() {
        if skip_series == Some((ax.id, s_idx)) {
            continue;
        }
        if let Some(cmap_ref) = series_colormap_name(s)
            && let Some(resolved) = resolve_custom_cmap_key(spec, cmap_ref)
        {
            out.insert(resolved.to_string());
        }
    }
    if let Some(tx) = &ax.twin_x {
        collect_axes_custom_cmaps(spec, tx, skip_series, out);
    }
    if let Some(ty) = &ax.twin_y {
        collect_axes_custom_cmaps(spec, ty, skip_series, out);
    }
    for twin in &ax.extra_twins {
        collect_axes_custom_cmaps(spec, twin, skip_series, out);
    }
    for panel in &ax.panels {
        collect_axes_custom_cmaps(spec, &panel.axes, skip_series, out);
    }
    for inset in &ax.insets {
        collect_axes_custom_cmaps(spec, &inset.axes, skip_series, out);
    }
}

fn collect_referenced_custom_cmaps(
    spec: &FigureSpec,
    skip_series: Option<(usize, usize)>,
    extra_refs: &[&str],
) -> std::collections::HashSet<String> {
    let mut live = std::collections::HashSet::new();
    for ax in &spec.axes {
        collect_axes_custom_cmaps(spec, ax, skip_series, &mut live);
    }
    for g in &spec.guides {
        if let crate::spec::GuideSpec::Colorbar { colormap, .. } = g
            && let Some(resolved) = resolve_custom_cmap_key(spec, colormap)
        {
            live.insert(resolved.to_string());
        }
    }
    for extra in extra_refs {
        if let Some(resolved) = resolve_custom_cmap_key(spec, extra) {
            live.insert(resolved.to_string());
        }
    }
    live
}

/// Remove any `__datashade_*` custom colormaps not referenced by any remaining series,
/// nested axes (twins/panels/insets), materialized guides, or `protected` external keys
/// (resolving `_r` / `_s` suffixes and case-insensitive aliases).
pub fn prune_unused_datashade_colormaps_with_protected(
    spec: &mut FigureSpec,
    protected: &[String],
) {
    let extra_refs: Vec<&str> = protected.iter().map(String::as_str).collect();
    let live = collect_referenced_custom_cmaps(spec, None, &extra_refs);
    let candidates: Vec<String> = spec
        .custom_colormaps
        .keys()
        .filter(|k| k.starts_with("__datashade_"))
        .cloned()
        .collect();
    for key in candidates {
        if !live.contains(&key) {
            spec.custom_colormaps.remove(&key);
        }
    }
}

/// Remove any `__datashade_*` custom colormaps not referenced by any remaining series or guide.
pub fn prune_unused_datashade_colormaps(spec: &mut FigureSpec) {
    prune_unused_datashade_colormaps_with_protected(spec, &[]);
}

fn attach_shaded_series(
    spec: &mut FigureSpec,
    axes_id: usize,
    shaded: DatashadeRgba,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    cbar_prefix: &str,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    // Validate axes_id and replace_idx BEFORE mutating spec.custom_colormaps so a
    // rejected replacement leaves FigureSpec completely unchanged. Resolve any aliased
    // prior colormap name (`_r`/`_s`/uppercase) to its canonical stored key.
    let prev_custom_cmap: Option<String> = {
        let ax = spec
            .axes_ref(axes_id)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes_id {axes_id}")))?;
        if let Some(idx) = replace_idx {
            if idx >= ax.series.len() {
                return Err(CoreError::InvalidSpec(format!(
                    "datashade replace_idx {idx} out of bounds for {} series",
                    ax.series.len()
                )));
            }
            series_colormap_name(&ax.series[idx])
                .and_then(|raw| resolve_custom_cmap_key(spec, raw))
                .filter(|k| k.starts_with("__datashade_"))
                .map(str::to_string)
        } else {
            None
        }
    };

    let expected_prefix = format!("__datashade_{cbar_prefix}_");
    let effective_cmap = if let Some(lut) = shaded.colorbar_lut {
        let referenced_elsewhere = prev_custom_cmap.as_ref().map(|_| {
            let extra_refs: Vec<&str> = protected_cmaps.iter().map(String::as_str).collect();
            collect_referenced_custom_cmaps(spec, replace_idx.map(|i| (axes_id, i)), &extra_refs)
        });
        let can_reuse_inplace = prev_custom_cmap.as_deref().is_some_and(|k| {
            k.starts_with(&expected_prefix)
                && referenced_elsewhere
                    .as_ref()
                    .is_none_or(|live| !live.contains(k))
        });
        if can_reuse_inplace && let Some(reuse_key) = prev_custom_cmap {
            // Overwrite the exclusively owned compatible LUT slot in place so repeated
            // set_xlim/set_ylim refreshes never accumulate unbounded custom_colormaps entries.
            spec.custom_colormaps.insert(reuse_key.clone(), lut);
            reuse_key
        } else {
            if let Some(old_key) = prev_custom_cmap
                && referenced_elsewhere
                    .as_ref()
                    .is_none_or(|live| !live.contains(&old_key))
            {
                spec.custom_colormaps.remove(&old_key);
            }
            register_datashade_colorbar_lut(spec, axes_id, cbar_prefix, lut)
        }
    } else {
        if let Some(old_key) = prev_custom_cmap {
            let mut extra_refs: Vec<&str> = protected_cmaps.iter().map(String::as_str).collect();
            extra_refs.push(shaded.cmap.as_str());
            let live = collect_referenced_custom_cmaps(
                spec,
                replace_idx.map(|i| (axes_id, i)),
                &extra_refs,
            );
            if !live.contains(&old_key) {
                spec.custom_colormaps.remove(&old_key);
            }
        }
        shaded.cmap.clone()
    };

    let series = SeriesSpec::GeoRaster {
        values: Vec::new(),
        rgba: Some(shaded.rgba),
        nrows: shaded.ny,
        ncols: shaded.nx,
        x_bounds: shaded.x_bounds,
        y_bounds: shaded.y_bounds,
        colormap: effective_cmap.clone(),
        vmin: Some(shaded.vmin),
        vmax: Some(shaded.vmax),
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: cfg.label.clone(),
        zorder: cfg.zorder.unwrap_or(1),
        source_crs: None,
        affine: None,
    };

    let ax = spec
        .axes_mut(axes_id)
        .ok_or_else(|| CoreError::InvalidSpec(format!("unknown axes_id {axes_id}")))?;
    let series_index = if let Some(idx) = replace_idx {
        if idx >= ax.series.len() {
            return Err(CoreError::InvalidSpec(format!(
                "datashade replace_idx {idx} out of bounds for {} series",
                ax.series.len()
            )));
        }
        ax.series[idx] = series;
        idx
    } else {
        let idx = ax.series.len();
        ax.add_series(series);
        idx
    };

    Ok(DatashadeResult {
        vmin: shaded.vmin,
        vmax: shaded.vmax,
        total_binned: shaded.total_binned,
        extent: (
            shaded.x_bounds.0,
            shaded.x_bounds.1,
            shaded.y_bounds.0,
            shaded.y_bounds.1,
        ),
        nx: shaded.nx,
        ny: shaded.ny,
        cmap: effective_cmap,
        series_index,
        colorbar_log_scale: shaded.colorbar_log_scale,
    })
}

/// Aggregate, shade, and attach a datashaded point cloud onto subplot `axes_id` of `spec`.
pub fn apply_datashade_points(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_points_at(spec, axes_id, x, y, values, cfg, None)
}

/// Aggregate, shade, and attach (or replace at `replace_idx`) a datashaded point cloud.
pub fn apply_datashade_points_at(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_points_at_protected(spec, axes_id, x, y, values, cfg, replace_idx, &[])
}

/// Like [`apply_datashade_points_at`], preserving any custom colormap key listed in `protected_cmaps`.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_points_at_protected(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    let eff = resolve_effective_config(spec, axes_id, cfg)?;
    let cmap = spec.resolve_colormap(&eff.cmap)?;
    let grid = aggregate_points(x, y, values, &eff)?;
    let shaded = shade_grid_with_options(&grid, &cmap, &eff);
    attach_shaded_series(
        spec,
        axes_id,
        shaded,
        &eff,
        replace_idx,
        "cbar",
        protected_cmaps,
    )
}

/// Aggregate, shade, and attach datashaded polylines onto subplot `axes_id` of `spec`.
pub fn apply_datashade_lines(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_lines_at(spec, axes_id, x, y, values, cfg, None)
}

/// Aggregate, shade, and attach (or replace at `replace_idx`) datashaded polylines.
pub fn apply_datashade_lines_at(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_lines_at_protected(spec, axes_id, x, y, values, cfg, replace_idx, &[])
}

/// Like [`apply_datashade_lines_at`], preserving any custom colormap key listed in `protected_cmaps`.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_lines_at_protected(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    let eff = resolve_effective_config(spec, axes_id, cfg)?;
    let cmap = spec.resolve_colormap(&eff.cmap)?;
    let grid = aggregate_lines(x, y, values, &eff)?;
    let shaded = shade_grid_with_options(&grid, &cmap, &eff);
    attach_shaded_series(
        spec,
        axes_id,
        shaded,
        &eff,
        replace_idx,
        "cbar",
        protected_cmaps,
    )
}

/// Aggregate, shade, and attach a categorical datashaded point cloud onto subplot `axes_id`.
pub fn apply_datashade_categorical(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_categorical_at(spec, axes_id, x, y, categories, colors, cfg, None)
}

/// Aggregate, shade, and attach (or replace at `replace_idx`) a categorical datashaded layer.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_categorical_at(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
) -> Result<DatashadeResult, CoreError> {
    apply_datashade_categorical_at_protected(
        spec,
        axes_id,
        x,
        y,
        categories,
        colors,
        cfg,
        replace_idx,
        &[],
    )
}

/// Like [`apply_datashade_categorical_at`], preserving any custom colormap key listed in `protected_cmaps`.
#[allow(clippy::too_many_arguments)]
pub fn apply_datashade_categorical_at_protected(
    spec: &mut FigureSpec,
    axes_id: usize,
    x: &[f64],
    y: &[f64],
    categories: &[u32],
    colors: &[[u8; 4]],
    cfg: &DatashadeConfig,
    replace_idx: Option<usize>,
    protected_cmaps: &[String],
) -> Result<DatashadeResult, CoreError> {
    let eff = resolve_effective_config(spec, axes_id, cfg)?;
    let shaded = aggregate_categorical_points(x, y, categories, colors, &eff)?;
    attach_shaded_series(
        spec,
        axes_id,
        shaded,
        &eff,
        replace_idx,
        "cat",
        protected_cmaps,
    )
}
