use super::*;

/// Add a shaded fill-between band between `y1` and `y2` along `x` to subplot `ax_idx`.
///
/// `y2` may be `NULL` to fill against `0.0`. Pass `alpha <= 0.0` or `NaN` for default (`0.35`).
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y1`, `y2`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_fill_between(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y1: *const f64,
    y2: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let resolved_alpha = parse_opt_alpha(alpha, 0.35)?;
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let y1s = unsafe { copy_f64_slice(y1, n, "y1") }?;
        let y2s = if y2.is_null() {
            vec![0.0; n]
        } else {
            unsafe { copy_f64_slice(y2, n, "y2") }?
        };
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::FillBetween {
            x: xs,
            y1: y1s,
            y2: y2s,
            color: resolved_color,
            alpha: resolved_alpha,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            label: lbl,
            hatch: HatchPattern::None,
            zorder,
        });
        Ok(())
    })
}

/// Add line (`filled == 0`) or filled (`filled != 0`) contours to subplot `ax_idx`.
///
/// `x` has length `ncols`, `y` has length `nrows`, and row-major `z` has length `nrows * ncols`.
/// If `levels` is `NULL`, `n_levels` auto-levels are computed (`n_levels == 0` defaults to 8).
/// `extend` accepts `NULL`/`""`/`"neither"`, `"min"`, `"max"`, or `"both"`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`extend`, `cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `z`, `levels`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_contour(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    z: *const f64,
    nrows: usize,
    ncols: usize,
    levels: *const f64,
    n_levels: usize,
    filled: i32,
    extend: *const c_char,
    cmap: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "contour nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let resolved_alpha = parse_opt_alpha(alpha, 1.0)?;
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("contour dimensions overflow: {nrows}x{ncols}"))?;
        let xs = unsafe { copy_f64_slice(x, ncols, "x") }?;
        let ys = unsafe { copy_f64_slice(y, nrows, "y") }?;
        let zs = unsafe { copy_f64_slice(z, total, "z") }?;
        let levels_vec = if levels.is_null() {
            auto_contour_levels(&zs, if n_levels > 0 { n_levels } else { 8 })
        } else if n_levels == 0 {
            auto_contour_levels(&zs, 8)
        } else {
            unsafe { copy_f64_slice(levels, n_levels, "levels") }?
        };
        let parsed_extend = match unsafe { cstr_nonempty_ref(extend, "extend") }? {
            Some(s) => parse_contour_extend(s)?,
            None => ColorbarExtend::Neither,
        };
        let cmap_name = match unsafe { cstr_nonempty_ref(cmap, "cmap") }? {
            Some(name) => {
                fig.spec
                    .validate_colormap(name)
                    .map_err(|e| e.to_string())?;
                name.to_owned()
            }
            None => {
                let name = fig.spec.effective_theme_cow().cmap_sequential.clone();
                fig.spec
                    .validate_colormap(&name)
                    .map_err(|e| e.to_string())?;
                name
            }
        };

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Contour {
            x: xs,
            y: ys,
            z: zs,
            nrows,
            ncols,
            levels: levels_vec,
            filled: filled != 0,
            extend: parsed_extend,
            colormap: cmap_name,
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: resolved_alpha,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Configure subplot `axes_id` as a native ternary simplex diagram.
///
/// Pass `scale <= 0.0` for default (`1.0`), `nticks == 0` for default (`5`).
/// `tlabel`, `llabel`, and `rlabel` may be `NULL` or empty to omit vertex labels.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`tlabel`, `llabel`, `rlabel`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_ternary(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    scale: f64,
    nticks: u32,
    tlabel: *const c_char,
    llabel: *const c_char,
    rlabel: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !scale.is_finite() {
            return Err(format!("ternary scale must be finite, got {scale}"));
        }
        let tl = unsafe { cstr_nonempty(tlabel, "tlabel") }?;
        let ll = unsafe { cstr_nonempty(llabel, "llabel") }?;
        let rl = unsafe { cstr_nonempty(rlabel, "rlabel") }?;

        let dark = is_dark_theme(&fig.spec.effective_theme());
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = TernaryConfig {
            scale: if scale > 0.0 { scale } else { 1.0 },
            nticks: if nticks > 0 { nticks as usize } else { 5 },
            tlabel: tl,
            llabel: ll,
            rlabel: rl,
            ..TernaryConfig::default()
        };
        apply_ternary_frame(ax, &cfg, dark);
        Ok(())
    })
}

/// Project barycentric `(t, l, r)` points of length `len` onto the equilateral ternary
/// simplex and add them as a scatter series on subplot `axes_id`.
///
/// `color` may be `NULL` or empty to use the next cycle color. Pass `size <= 0.0` for
/// the theme default marker area (`pt^2`). Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`t`, `l`, `r`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ternary_scatter(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    t: *const f64,
    l: *const f64,
    r: *const f64,
    len: usize,
    color: *const c_char,
    size: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !size.is_finite() {
            return Err(format!("ternary scatter size must be finite, got {size}"));
        }
        let ts = unsafe { borrow_f64_slice(t, len, "t") }?;
        let ls = unsafe { borrow_f64_slice(l, len, "l") }?;
        let rs = unsafe { borrow_f64_slice(r, len, "r") }?;
        let col_str = unsafe { cstr_nonempty_ref(color, "color") }?;

        let (xs, ys) = barycentric_to_cartesian_slice(&ts, &ls, &rs, None);

        let (area, edgewidth, resolved_color) = {
            let theme = fig.spec.effective_theme_cow();
            let ax = fig
                .spec
                .axes_ref(axes_id as usize)
                .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
            let resolved_color = match col_str {
                Some(c) => {
                    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                    parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
                }
                None => ax.next_cycle_color(&theme),
            };
            let area = if size > 0.0 {
                size
            } else {
                theme.marker_size * theme.marker_size
            };
            (area, theme.patch_linewidth, resolved_color)
        };
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![area],
            color: resolved_color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth,
            alpha: 1.0,
            label: None,
            zorder,
            source_len: None,
            source_indices: None,
        });
        Ok(())
    })
}

/// Add a rounded callout card with optional `title`, `body`, and `accent` color at
/// `(x, y, w, h)` on subplot `axes_id`.
///
/// `title`, `body`, and `accent` may be `NULL` or empty. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`title`, `body`, `accent`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_card(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    title: *const c_char,
    body: *const c_char,
    accent: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
            return Err("card coordinates and dimensions must be finite".to_string());
        }
        let title_str = unsafe { cstr_nonempty(title, "title") }?;
        let body_str = unsafe { cstr_nonempty(body, "body") }?;
        let accent_str = unsafe { cstr_nonempty(accent, "accent") }?;

        let theme = fig.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let accent_color = match accent_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                Some(parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?)
            }
            None => None,
        };
        let mut card = CardSpec::new(x, y, w, h);
        card.title = title_str;
        card.body = body_str;
        card.accent = accent_color;
        apply_card(ax, &card, dark);
        Ok(())
    })
}

/// Add a deterministic collision-avoiding beeswarm plot to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `max_width <= 0.0` for default (`0.72`), `marker_size <= 0.0` for default (`22.0`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`group_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`group_values`, `group_lens`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_beeswarm(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    max_width: f64,
    marker_size: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !max_width.is_finite() {
            return Err(format!("invalid max_width: {max_width}"));
        }
        if !marker_size.is_finite() {
            return Err(format!("invalid marker_size: {marker_size}"));
        }
        let lens = unsafe {
            borrow_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens")
        }?;
        let mut total_len = 0usize;
        for &len in lens.iter() {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total beeswarm sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { borrow_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = BeeswarmConfig {
            horizontal: horizontal != 0,
            ..BeeswarmConfig::default()
        };
        if max_width > 0.0 {
            cfg.max_width = max_width;
        }
        if marker_size > 0.0 {
            cfg.marker_size = marker_size;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_beeswarm_with_theme(ax, &groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a dodged grouped boxplot to subplot `axes_id`.
///
/// `cell_lens` has length `n_hues * n_categories` in hue-major order and `cell_values`
/// concatenates all samples in that order.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`category_labels`, `hue_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`cell_values`, `cell_lens`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_grouped_boxplot(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    category_labels: *const *const c_char,
    n_categories: usize,
    hue_labels: *const *const c_char,
    n_hues: usize,
    cell_values: *const f64,
    cell_lens: *const usize,
    group_width: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !group_width.is_finite() {
            return Err(format!("invalid group_width: {group_width}"));
        }
        let n_cells = n_hues
            .checked_mul(n_categories)
            .ok_or_else(|| "grouped boxplot cell count overflowed usize".to_string())?;
        let lens =
            unsafe { borrow_usize_slice(cell_lens, n_cells, MAX_CATEGORICAL_CELLS, "cell_lens") }?;
        let mut total_len = 0usize;
        for &len in lens.iter() {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total grouped boxplot sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { borrow_f64_slice(cell_values, total_len, "cell_values") }?;
        let cat_owned =
            unsafe { copy_cstr_array(category_labels, n_categories, "category_labels") }?;
        let hue_owned = unsafe { copy_cstr_array(hue_labels, n_hues, "hue_labels") }?;

        let cat_refs: Vec<&str> = cat_owned.iter().map(String::as_str).collect();
        let mut per_hue_slices: Vec<Vec<&[f64]>> = Vec::with_capacity(n_hues);
        let mut offset = 0usize;
        for h in 0..n_hues {
            let mut row = Vec::with_capacity(n_categories);
            for c in 0..n_categories {
                let len = lens[h * n_categories + c];
                row.push(&flat_vals[offset..offset + len]);
                offset += len;
            }
            per_hue_slices.push(row);
        }
        let hue_groups: Vec<(&str, &[&[f64]])> = hue_owned
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let mut cfg = GroupedBoxConfig {
            horizontal: horizontal != 0,
            ..GroupedBoxConfig::default()
        };
        if group_width > 0.0 {
            cfg.group_width = group_width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_grouped_boxplot(ax, &cat_refs, &hue_groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a dodged grouped violin plot to subplot `axes_id`.
///
/// `cell_lens` has length `n_hues * n_categories` in hue-major order and `cell_values`
/// concatenates all samples in that order.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`category_labels`, `hue_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`cell_values`, `cell_lens`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_grouped_violin(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    category_labels: *const *const c_char,
    n_categories: usize,
    hue_labels: *const *const c_char,
    n_hues: usize,
    cell_values: *const f64,
    cell_lens: *const usize,
    group_width: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !group_width.is_finite() {
            return Err(format!("invalid group_width: {group_width}"));
        }
        let n_cells = n_hues
            .checked_mul(n_categories)
            .ok_or_else(|| "grouped violin cell count overflowed usize".to_string())?;
        let lens =
            unsafe { borrow_usize_slice(cell_lens, n_cells, MAX_CATEGORICAL_CELLS, "cell_lens") }?;
        let mut total_len = 0usize;
        for &len in lens.iter() {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total grouped violin sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { borrow_f64_slice(cell_values, total_len, "cell_values") }?;
        let cat_owned =
            unsafe { copy_cstr_array(category_labels, n_categories, "category_labels") }?;
        let hue_owned = unsafe { copy_cstr_array(hue_labels, n_hues, "hue_labels") }?;

        let cat_refs: Vec<&str> = cat_owned.iter().map(String::as_str).collect();
        let mut per_hue_slices: Vec<Vec<&[f64]>> = Vec::with_capacity(n_hues);
        let mut offset = 0usize;
        for h in 0..n_hues {
            let mut row = Vec::with_capacity(n_categories);
            for c in 0..n_categories {
                let len = lens[h * n_categories + c];
                row.push(&flat_vals[offset..offset + len]);
                offset += len;
            }
            per_hue_slices.push(row);
        }
        let hue_groups: Vec<(&str, &[&[f64]])> = hue_owned
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let mut cfg = GroupedViolinConfig {
            horizontal: horizontal != 0,
            ..GroupedViolinConfig::default()
        };
        if group_width > 0.0 {
            cfg.group_width = group_width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_grouped_violin(ax, &cat_refs, &hue_groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a publication-grade raincloud plot (half-KDE cloud + compact quartile box
/// + deterministic beeswarm rain) to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `width <= 0.0` for default (`0.38`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`group_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`group_values`, `group_lens`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_raincloud(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    horizontal: i32,
    width: f64,
    show_box: i32,
    show_means: i32,
    show_rain: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !width.is_finite() {
            return Err(format!("invalid raincloud width: {width}"));
        }
        let lens = unsafe {
            borrow_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens")
        }?;
        let mut total_len = 0usize;
        for &len in lens.iter() {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total raincloud sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { borrow_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = RaincloudConfig {
            horizontal: horizontal != 0,
            show_box: show_box != 0,
            show_means: show_means != 0,
            show_rain: show_rain != 0,
            ..RaincloudConfig::default()
        };
        if width > 0.0 {
            cfg.width = width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_raincloud(ax, &groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a stacked overlapping KDE ridgeline (joy) plot to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `overlap <= 0.0` for default (`1.5`), `bandwidth <= 0.0` for automatic Silverman
/// bandwidth, and `cmap == NULL`/empty for the active theme color cycle.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`group_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`group_values`, `group_lens`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ridgeline(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    overlap: f64,
    bandwidth: f64,
    show_medians: i32,
    cmap: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !overlap.is_finite() {
            return Err(format!("invalid ridgeline overlap: {overlap}"));
        }
        if !bandwidth.is_finite() {
            return Err(format!("invalid ridgeline bandwidth: {bandwidth}"));
        }
        let lens = unsafe {
            borrow_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens")
        }?;
        let mut total_len = 0usize;
        for &len in lens.iter() {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total ridgeline sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { borrow_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;
        let cmap_opt = unsafe { cstr_nonempty(cmap, "cmap") }?;

        let resolved_colors = if let Some(ref cmap_name) = cmap_opt {
            let cm = fig
                .spec
                .resolve_colormap(cmap_name)
                .map_err(|e| e.to_string())?;
            if n_groups > 0 {
                Some(
                    (0..n_groups)
                        .map(|i| {
                            let t = if n_groups == 1 {
                                0.5
                            } else {
                                0.08 + 0.84 * (i as f64 / (n_groups - 1) as f64)
                            };
                            cm.sample(t)
                        })
                        .collect(),
                )
            } else {
                None
            }
        } else {
            None
        };

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = RidgelineConfig {
            bandwidth: (bandwidth > 0.0).then_some(bandwidth),
            show_medians: show_medians != 0,
            colormap: cmap_opt,
            colors: resolved_colors,
            ..RidgelineConfig::default()
        };
        if overlap > 0.0 {
            cfg.overlap = overlap;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_ridgeline(ax, &groups, &cfg, &theme);
        Ok(())
    })
}
