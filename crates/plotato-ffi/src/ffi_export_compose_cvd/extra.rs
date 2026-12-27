use super::*;

/// Compose `n` figures horizontally (`figs[0] | figs[1] | ...`), non-destructively.
///
/// Any `NULL` entry in `figs` acts as an empty spacer cell.
/// Pass `width_ratios = NULL` for default proportional widths, or a pointer to `n`
/// finite positive `double`s.
///
/// # Safety
/// - `figs` must point to `n` readable `const PlotatoFigure *` elements (`n >= 1`).
/// - Each non-null element must point to a valid live [`PlotatoFigure`].
/// - If `width_ratios` is non-null, it must point to `n` readable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_compose_h(
    figs: *const *const PlotatoFigure,
    n: usize,
    width_ratios: *const f64,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if n == 0 {
            return Err("plotato_compose_h requires n >= 1".to_string());
        }
        if n > MAX_SUBPLOTS {
            return Err(format!(
                "plotato_compose_h count {n} exceeds maximum ({MAX_SUBPLOTS})"
            ));
        }
        if figs.is_null() {
            return Err("null pointer for `figs` in plotato_compose_h".to_string());
        }
        let ratios = if width_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(width_ratios, n, "width_ratios") }?)
        };
        let mut children = Vec::with_capacity(n);
        for i in 0..n {
            let elem = unsafe { figs.add(i).read_unaligned() };
            if elem.is_null() {
                children.push(ComposeNode::Empty);
            } else {
                let fig_ref = unsafe { &*elem };
                children.push(ComposeNode::Figure(Box::new(fig_ref.spec.clone())));
            }
        }
        let root = ComposeNode::HStack { children, ratios };
        let spec = compose_specs(&root, &ComposeOptions::default()).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure::from_spec(spec))))
    })
}

/// Compose `n` figures vertically (`figs[0] / figs[1] / ...`), non-destructively.
///
/// Any `NULL` entry in `figs` acts as an empty spacer cell.
/// Pass `height_ratios = NULL` for default proportional heights, or a pointer to `n`
/// finite positive `double`s.
///
/// # Safety
/// - `figs` must point to `n` readable `const PlotatoFigure *` elements (`n >= 1`).
/// - Each non-null element must point to a valid live [`PlotatoFigure`].
/// - If `height_ratios` is non-null, it must point to `n` readable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_compose_v(
    figs: *const *const PlotatoFigure,
    n: usize,
    height_ratios: *const f64,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if n == 0 {
            return Err("plotato_compose_v requires n >= 1".to_string());
        }
        if n > MAX_SUBPLOTS {
            return Err(format!(
                "plotato_compose_v count {n} exceeds maximum ({MAX_SUBPLOTS})"
            ));
        }
        if figs.is_null() {
            return Err("null pointer for `figs` in plotato_compose_v".to_string());
        }
        let ratios = if height_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(height_ratios, n, "height_ratios") }?)
        };
        let mut children = Vec::with_capacity(n);
        for i in 0..n {
            let elem = unsafe { figs.add(i).read_unaligned() };
            if elem.is_null() {
                children.push(ComposeNode::Empty);
            } else {
                let fig_ref = unsafe { &*elem };
                children.push(ComposeNode::Figure(Box::new(fig_ref.spec.clone())));
            }
        }
        let root = ComposeNode::VStack { children, ratios };
        let spec = compose_specs(&root, &ComposeOptions::default()).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure::from_spec(spec))))
    })
}

/// Compose an `nrows x ncols` row-major grid of figures non-destructively with optional
/// ratios, automatic panel lettering, super-title, and collected figure-level legend.
///
/// Any `NULL` entry in `figs` acts as an empty spacer cell.
/// Optional string arguments (`abc_style`, `suptitle`, `collect_legends_side`) may be
/// `NULL` or `""` to omit.
///
/// # Safety
/// - `figs` must point to `nrows * ncols` readable `const PlotatoFigure *` elements.
/// - Each non-null element must point to a valid live [`PlotatoFigure`].
/// - If `width_ratios` is non-null, it must point to `ncols` readable `f64` values.
/// - If `height_ratios` is non-null, it must point to `nrows` readable `f64` values.
/// - Optional C string pointers must be `NULL` or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_compose_grid(
    figs: *const *const PlotatoFigure,
    nrows: usize,
    ncols: usize,
    width_ratios: *const f64,
    height_ratios: *const f64,
    abc_style: *const c_char,
    suptitle: *const c_char,
    collect_legends_side: *const c_char,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "plotato_compose_grid requires nrows >= 1 and ncols >= 1, got {nrows}x{ncols}"
            ));
        }
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("grid size overflow: {nrows}x{ncols}"))?;
        if total > MAX_SUBPLOTS {
            return Err(format!(
                "plotato_compose_grid cell count {total} exceeds maximum ({MAX_SUBPLOTS})"
            ));
        }
        if figs.is_null() {
            return Err("null pointer for `figs` in plotato_compose_grid".to_string());
        }
        let wr = if width_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(width_ratios, ncols, "width_ratios") }?)
        };
        let hr = if height_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(height_ratios, nrows, "height_ratios") }?)
        };
        let abc = unsafe { cstr_nonempty(abc_style, "abc_style") }?.map(|style| AbcConfig {
            style,
            ..AbcConfig::default()
        });
        let title = unsafe { cstr_nonempty(suptitle, "suptitle") }?;
        let collect_side =
            match unsafe { cstr_nonempty(collect_legends_side, "collect_legends_side") }? {
                Some(s) => Some(parse_side(&s)?),
                None => None,
            };

        let mut rows: Vec<Vec<Option<&FigureSpec>>> = Vec::with_capacity(nrows);
        for r in 0..nrows {
            let mut row = Vec::with_capacity(ncols);
            for c in 0..ncols {
                let elem = unsafe { figs.add(r * ncols + c).read_unaligned() };
                if elem.is_null() {
                    row.push(None);
                } else {
                    let fig_ref = unsafe { &*elem };
                    row.push(Some(&fig_ref.spec));
                }
            }
            rows.push(row);
        }

        let opts = ComposeOptions {
            abc,
            suptitle: title,
            collect_legends: collect_side,
            ..ComposeOptions::default()
        };
        let spec =
            compose_grid(&rows, wr.as_deref(), hr.as_deref(), &opts).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure::from_spec(spec))))
    })
}

/// Return the 0-based axes ID covering 0-based grid cell `(row, col)` (including
/// spanning cells), or `-1` if `fig` is `NULL`, `(row, col)` is out of bounds, or
/// the cell is an empty spacer.
///
/// # Safety
/// `fig` must be `NULL` or a valid pointer to a live [`PlotatoFigure`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_axes_at_cell(
    fig: *const PlotatoFigure,
    row: u32,
    col: u32,
) -> i32 {
    run_count(|| {
        let fig = unsafe { with_fig(fig) }?;
        let r = row as usize;
        let c = col as usize;
        if r >= fig.spec.grid.nrows || c >= fig.spec.grid.ncols {
            return Err(format!(
                "grid cell ({r}, {c}) is out of bounds for {}x{} grid",
                fig.spec.grid.nrows, fig.spec.grid.ncols
            ));
        }
        for ax in &fig.spec.axes {
            let r_end = ax.cell.row.saturating_add(ax.cell.rowspan);
            let c_end = ax.cell.col.saturating_add(ax.cell.colspan);
            if r >= ax.cell.row && r < r_end && c >= ax.cell.col && c < c_end {
                return i32::try_from(ax.id)
                    .map_err(|_| format!("axes id {} overflows i32", ax.id));
            }
        }
        Err(format!("grid cell ({r}, {c}) is an empty spacer cell"))
    })
}

/// Lint `fig` with Plotato's pure-Rust publication & accessibility linter and return a
/// newly allocated NUL-terminated UTF-8 JSON `CheckReport` string, or `NULL` on error.
///
/// Pass `journal = NULL` for general publication checks, or a journal name (e.g. `"nature"`,
/// `"science"`, `"pnas"`, `"cell"`, `"ieee"`, `"aps"`, `"elsevier"`, `"agu"`).
/// Pass `min_font_pt == 0.0` or `NaN` to use the journal/default minimum font threshold.
/// Free the returned string with [`plotato_string_free`].
///
/// # Safety
/// `fig` and `journal` (when non-null) must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_check_json(
    fig: *const PlotatoFigure,
    journal: *const c_char,
    check_cvd: bool,
    min_font_pt: f64,
) -> *mut c_char {
    run_ptr(|| {
        let fig = unsafe { with_fig(fig) }?;
        let journal_opt = if journal.is_null() {
            None
        } else {
            let s = unsafe { CStr::from_ptr(journal) }
                .to_str()
                .map_err(|_| "journal string is not valid UTF-8".to_string())?
                .trim();
            if s.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        };
        let min_font_opt = if min_font_pt.is_nan() || min_font_pt == 0.0 {
            None
        } else if min_font_pt.is_finite() && min_font_pt > 0.0 {
            Some(min_font_pt)
        } else {
            return Err(format!(
                "min_font_pt must be > 0.0, 0.0, or NaN, got {min_font_pt}"
            ));
        };
        let opts = CheckOptions {
            journal: journal_opt,
            cvd: check_cvd,
            min_font_pt: min_font_opt,
            ..CheckOptions::default()
        };
        let report = check_figure_with(&fig.spec, &opts).map_err(|e| e.to_string())?;
        let json = report.to_json().map_err(|e| e.to_string())?;
        let cstr = CString::new(json).map_err(|e| e.to_string())?;
        Ok(cstr.into_raw())
    })
}

/// Free a NUL-terminated UTF-8 string returned by [`plotato_figure_check_json`].
///
/// Safe no-op on `NULL`.
///
/// # Safety
/// `s` must be `NULL` or a pointer previously returned by [`plotato_figure_check_json`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_string_free(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return;
        }
        unsafe {
            let _ = CString::from_raw(s);
        }
    }));
}

/// Render `fig` at `dpi` (or `fig.spec.dpi` when `dpi == 0.0`) via the pure-Rust CPU
/// rasterizer and apply physiologically accurate CVD simulation (`cvd_type`:
/// `0=protanopia`, `1=deuteranopia`, `2=tritanopia`, `3=achromatopsia`; `severity` in `[0, 1]`).
///
/// Writes the PNG byte length to `*out_len` and returns a heap pointer freed with
/// [`plotato_bytes_free`], or `NULL` on error (`*out_len = 0`).
///
/// # Safety
/// `fig` and `out_len` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_to_cvd_png(
    fig: *const PlotatoFigure,
    cvd_type: i32,
    severity: f64,
    dpi: f64,
    out_len: *mut usize,
) -> *mut u8 {
    if !out_len.is_null() {
        unsafe {
            *out_len = 0;
        }
    }
    run_ptr(|| {
        let fig = unsafe { with_fig(fig) }?;
        if out_len.is_null() {
            return Err("out_len pointer is null".to_string());
        }
        let cvd = CvdType::from_c_int(cvd_type).ok_or_else(|| {
            format!("invalid cvd_type {cvd_type}; expected 0..=3 (protanopia, deuteranopia, tritanopia, achromatopsia)")
        })?;
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(format!(
                "CVD severity must be finite and in [0.0, 1.0], got {severity}"
            ));
        }
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let mut img = plotato_render_wgpu::render_rgba_cpu(&fig.spec, effective_dpi)
            .map_err(|e| e.to_string())?;
        simulate_cvd_rgba_buffer(&mut img.pixels, cvd, severity);
        let png = plotato_render_wgpu::encode_png(&img).map_err(|e| e.to_string())?;
        let boxed = png.into_boxed_slice();
        let len = boxed.len();
        let ptr = Box::into_raw(boxed) as *mut u8;
        unsafe {
            *out_len = len;
        }
        Ok(ptr)
    })
}

/// Free a byte buffer previously returned by [`plotato_figure_to_cvd_png`].
///
/// Safe no-op on `NULL` or `len == 0`.
///
/// # Safety
/// `(ptr, len)` must be `(NULL, _)` or an exact `(ptr, out_len)` pair returned by
/// [`plotato_figure_to_cvd_png`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_bytes_free(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || len == 0 {
            return;
        }
        unsafe {
            let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
            let _ = Box::from_raw(slice_ptr);
        }
    }));
}

/// Simulate Color Vision Deficiency on a single sRGB `(r, g, b)` color.
///
/// `cvd_type`: `0=protanopia`, `1=deuteranopia`, `2=tritanopia`, `3=achromatopsia`.
/// `severity`: finite value in `[0.0, 1.0]`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `out_r`, `out_g`, and `out_b` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_simulate_cvd_rgb(
    r: u8,
    g: u8,
    b: u8,
    cvd_type: i32,
    severity: f64,
    out_r: *mut u8,
    out_g: *mut u8,
    out_b: *mut u8,
) -> i32 {
    run_status(|| {
        if out_r.is_null() || out_g.is_null() || out_b.is_null() {
            return Err("output channel pointer is null".to_string());
        }
        let cvd = CvdType::from_c_int(cvd_type).ok_or_else(|| {
            format!("invalid cvd_type {cvd_type}; expected 0..=3 (protanopia, deuteranopia, tritanopia, achromatopsia)")
        })?;
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(format!(
                "CVD severity must be finite and in [0.0, 1.0], got {severity}"
            ));
        }
        let [sr, sg, sb] = simulate_cvd_rgb([r, g, b], cvd, severity);
        unsafe {
            *out_r = sr;
            *out_g = sg;
            *out_b = sb;
        }
        Ok(())
    })
}

/// Shared helper to parse C99 datashade options and run point or line aggregation.
#[allow(clippy::too_many_arguments)]
unsafe fn add_datashade_common(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    values: *const f64,
    n: usize,
    nx: usize,
    ny: usize,
    agg: *const c_char,
    how: *const c_char,
    cmap: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
    lines: bool,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !alpha.is_finite() {
            return Err(format!("datashade alpha must be finite, got {alpha}"));
        }
        let x_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if x.is_null() {
                return Err("datashade x pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(x, n) }
        };
        let y_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if y.is_null() {
                return Err("datashade y pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(y, n) }
        };
        let values_opt: Option<&[f64]> = if values.is_null() {
            None
        } else if n == 0 {
            Some(&[])
        } else {
            Some(unsafe { slice::from_raw_parts(values, n) })
        };

        let agg_parsed = match unsafe { cstr_nonempty(agg, "agg") }? {
            Some(s) => s.parse::<DatashadeAgg>().map_err(|e| e.to_string())?,
            None => DatashadeAgg::Count,
        };
        let how_parsed = match unsafe { cstr_nonempty(how, "how") }? {
            Some(s) => s.parse::<DatashadeHow>().map_err(|e| e.to_string())?,
            None => DatashadeHow::EqHist,
        };
        let cmap_name =
            unsafe { cstr_nonempty(cmap, "cmap") }?.unwrap_or_else(|| "viridis".to_string());

        let cfg = DatashadeConfig {
            nx: if nx == 0 { 600 } else { nx },
            ny: if ny == 0 { 400 } else { ny },
            agg: agg_parsed,
            how: how_parsed,
            cmap: cmap_name,
            spread_px,
            dynspread,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            ..DatashadeConfig::default()
        };

        if lines {
            apply_datashade_lines(&mut fig.spec, axes_id, x_slice, y_slice, values_opt, &cfg)
                .map_err(|e| e.to_string())?;
        } else {
            apply_datashade_points(&mut fig.spec, axes_id, x_slice, y_slice, values_opt, &cfg)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })
}

/// Aggregate and shade a 2D point cloud `(x, y)` (with optional `values`) onto subplot `axes_id`.
///
/// Pass `NULL` for `values`, `agg`, `how`, or `cmap` to use defaults (`count`, `eq_hist`, `viridis`).
/// Pass `0` for `nx` or `ny` to use default resolution (`600 x 400`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`agg`, `how`, `cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `values`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_datashade_points(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    values: *const f64,
    n: usize,
    nx: usize,
    ny: usize,
    agg: *const c_char,
    how: *const c_char,
    cmap: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
) -> i32 {
    unsafe {
        add_datashade_common(
            fig, axes_id, x, y, values, n, nx, ny, agg, how, cmap, spread_px, dynspread, alpha,
            false,
        )
    }
}

/// Aggregate and shade 2D polylines `(x, y)` (splitting on `NaN`/`Inf`) onto subplot `axes_id`.
///
/// Pass `NULL` for `values`, `agg`, `how`, or `cmap` to use defaults (`count`, `eq_hist`, `viridis`).
/// Pass `0` for `nx` or `ny` to use default resolution (`600 x 400`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`agg`, `how`, `cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `values`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_datashade_lines(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    values: *const f64,
    n: usize,
    nx: usize,
    ny: usize,
    agg: *const c_char,
    how: *const c_char,
    cmap: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
) -> i32 {
    unsafe {
        add_datashade_common(
            fig, axes_id, x, y, values, n, nx, ny, agg, how, cmap, spread_px, dynspread, alpha,
            true,
        )
    }
}

/// Aggregate and shade a categorical 2D point cloud `(x, y, categories)` with per-category
/// color strings (`colors[0..n_colors]`, e.g. `"red"`, `"#0082c8"`, `"C0"`) onto subplot `axes_id`.
///
/// Pass `NULL` for `how` to use default `"eq_hist"`. Pass `0` for `nx` or `ny` to use `600 x 400`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`how`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`colors`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`x`, `y`, `categories`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_datashade_categorical(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    categories: *const u32,
    n: usize,
    colors: *const *const c_char,
    n_colors: usize,
    nx: usize,
    ny: usize,
    how: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !alpha.is_finite() {
            return Err(format!("datashade alpha must be finite, got {alpha}"));
        }
        let x_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if x.is_null() {
                return Err("datashade x pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(x, n) }
        };
        let y_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if y.is_null() {
                return Err("datashade y pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(y, n) }
        };
        let cat_slice: &[u32] = if n == 0 {
            &[]
        } else {
            if categories.is_null() {
                return Err("datashade categories pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(categories, n) }
        };

        let theme = fig.spec.effective_theme();
        let cycle = fig
            .spec
            .axes_ref(axes_id)
            .and_then(|ax| ax.config.cycle.as_ref())
            .unwrap_or(&theme.cycle);

        let mut palette: Vec<[u8; 4]> = Vec::with_capacity(n_colors);
        if n_colors > 0 {
            if colors.is_null() {
                return Err("datashade colors pointer is null".to_string());
            }
            let ptrs = unsafe { slice::from_raw_parts(colors, n_colors) };
            for (idx, &cptr) in ptrs.iter().enumerate() {
                let s = unsafe { cstr_nonempty(cptr, "color") }?
                    .ok_or_else(|| format!("datashade colors[{idx}] is null or empty"))?;
                let col = parse_color_with_cycle(&s, cycle)
                    .map_err(|e| format!("invalid datashade color '{s}': {e}"))?;
                palette.push(col.to_rgba8());
            }
        } else if n > 0 {
            let max_cat = cat_slice.iter().copied().max().unwrap_or(0) as usize;
            if max_cat >= 4096 {
                return Err(format!(
                    "datashade category index {max_cat} requires an explicit colors palette"
                ));
            }
            for idx in 0..=max_cat {
                palette.push(cycle.color_at(idx).to_rgba8());
            }
        }

        let how_parsed = match unsafe { cstr_nonempty(how, "how") }? {
            Some(s) => s.parse::<DatashadeHow>().map_err(|e| e.to_string())?,
            None => DatashadeHow::EqHist,
        };

        let cfg = DatashadeConfig {
            nx: if nx == 0 { 600 } else { nx },
            ny: if ny == 0 { 400 } else { ny },
            how: how_parsed,
            spread_px,
            dynspread,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            ..DatashadeConfig::default()
        };

        apply_datashade_categorical(
            &mut fig.spec,
            axes_id,
            x_slice,
            y_slice,
            cat_slice,
            &palette,
            &cfg,
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    })
}
