//! FFI rendering/export, journal presets, smart labels, composition, CVD/linting, and datashade.

use crate::ffi_sci_chem::parse_opt_cycle_color;
use crate::prelude::*;
use crate::*;

/// Render `fig` to publication vector SVG (UTF-8 bytes).
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_svg(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        let layout = fig.layout_cached(true)?;
        let svg = plotato_export_svg::render_svg_with_layout(&fig.spec, &layout)
            .map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(svg))
    })
}

/// Render `fig` to RGBA8 PNG bytes at `dpi` via the `wgpu` GPU renderer.
///
/// Pass `dpi == 0.0` to use `fig`'s configured DPI. Free the returned buffer with
/// Render `fig` to RGBA8 PNG bytes via `wgpu` at `dpi` (or `fig.spec.dpi` when `dpi == 0.0`).
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_png(fig: *const PlotatoFigure, dpi: f64) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let layout = fig.layout_cached(true)?;
        #[cfg(feature = "wgpu")]
        let png =
            match plotato_render_wgpu::render_png_with_layout(&fig.spec, &layout, effective_dpi) {
                Ok(bytes) => bytes,
                Err(
                    plotato_render_wgpu::WgpuError::NoAdapter
                    | plotato_render_wgpu::WgpuError::Device(_),
                ) => plotato_render_wgpu::render_png_cpu_with_layout(
                    &fig.spec,
                    &layout,
                    effective_dpi,
                )
                .map_err(|e| e.to_string())?,
                Err(e) => return Err(e.to_string()),
            };
        #[cfg(not(feature = "wgpu"))]
        let png =
            plotato_render_wgpu::render_png_cpu_with_layout(&fig.spec, &layout, effective_dpi)
                .map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_vec(png))
    })
}

/// Render `fig` to RGBA8 PNG bytes via the pure-Rust CPU rasterizer at `dpi`
/// (or `fig.spec.dpi` when `dpi == 0.0`), without initializing a GPU context.
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_png_cpu(
    fig: *const PlotatoFigure,
    dpi: f64,
) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let layout = fig.layout_cached(true)?;
        let png =
            plotato_render_wgpu::render_png_cpu_with_layout(&fig.spec, &layout, effective_dpi)
                .map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_vec(png))
    })
}

fn parse_ffi_tiff_compression(
    compression: *const c_char,
) -> Result<plotato_geo::TiffCompression, String> {
    let raw = unsafe { cstr_nonempty_ref(compression, "compression") }?;
    match raw {
        None => Ok(plotato_geo::TiffCompression::Lzw),
        Some(s) => match s.trim().to_ascii_lowercase().as_str() {
            "lzw" => Ok(plotato_geo::TiffCompression::Lzw),
            "deflate" | "zlib" => Ok(plotato_geo::TiffCompression::Deflate),
            "none" | "uncompressed" => Ok(plotato_geo::TiffCompression::None),
            other => Err(format!(
                "unsupported TIFF compression '{other}'; expected 'lzw', 'deflate', or 'none'"
            )),
        },
    }
}

/// Render `fig` to publication lossless TIFF bytes at `dpi` (or `fig.spec.dpi` when `dpi == 0.0`)
/// using `wgpu` with automatic fallback to the pure-Rust CPU rasterizer.
///
/// Pass `compression == NULL` for `"lzw"` (default), or `"deflate"` / `"none"`.
/// Set `include_alpha` to `false` for 3-channel RGB8 journal submission TIFFs or `true` for RGBA8.
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`compression`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_tiff(
    fig: *const PlotatoFigure,
    dpi: f64,
    compression: *const c_char,
    include_alpha: bool,
) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let comp = parse_ffi_tiff_compression(compression)?;
        let layout = fig.layout_cached(true)?;
        #[cfg(feature = "wgpu")]
        let img = {
            let render_opts = plotato_core::RenderOptions::quality(effective_dpi);
            match plotato_render_wgpu::GpuContext::shared().and_then(|_| {
                plotato_render_wgpu::render_rgba_with_layout_and_options(
                    &fig.spec,
                    &layout,
                    &render_opts,
                )
            }) {
                Ok(img) => img,
                Err(ref e) if plotato_render_wgpu::is_gpu_unavailable_error(e) => {
                    plotato_render_wgpu::render_rgba_cpu_with_layout(
                        &fig.spec,
                        &layout,
                        effective_dpi,
                    )
                    .map_err(|err| err.to_string())?
                }
                Err(e) => return Err(e.to_string()),
            }
        };
        #[cfg(not(feature = "wgpu"))]
        let img =
            plotato_render_wgpu::render_rgba_cpu_with_layout(&fig.spec, &layout, effective_dpi)
                .map_err(|e| e.to_string())?;
        let tiff_opts = plotato_geo::TiffEncodeOptions {
            dpi: effective_dpi,
            compression: comp,
            include_alpha,
        };
        let tiff = plotato_geo::encode_rgba_tiff_bytes(
            &img.pixels,
            img.width as usize,
            img.height as usize,
            tiff_opts,
        )?;
        Ok(PlotatoBuffer::from_vec(tiff))
    })
}

/// Render `fig` to publication lossless TIFF bytes via the pure-Rust CPU rasterizer at `dpi`
/// (or `fig.spec.dpi` when `dpi == 0.0`), without initializing a GPU context.
///
/// Pass `compression == NULL` for `"lzw"` (default), or `"deflate"` / `"none"`.
/// Set `include_alpha` to `false` for 3-channel RGB8 journal submission TIFFs or `true` for RGBA8.
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`compression`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_tiff_cpu(
    fig: *const PlotatoFigure,
    dpi: f64,
    compression: *const c_char,
    include_alpha: bool,
) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let comp = parse_ffi_tiff_compression(compression)?;
        let layout = fig.layout_cached(true)?;
        let img =
            plotato_render_wgpu::render_rgba_cpu_with_layout(&fig.spec, &layout, effective_dpi)
                .map_err(|e| e.to_string())?;
        let tiff_opts = plotato_geo::TiffEncodeOptions {
            dpi: effective_dpi,
            compression: comp,
            include_alpha,
        };
        let tiff = plotato_geo::encode_rgba_tiff_bytes(
            &img.pixels,
            img.width as usize,
            img.height as usize,
            tiff_opts,
        )?;
        Ok(PlotatoBuffer::from_vec(tiff))
    })
}

/// Render `fig` to publication vector PDF bytes via `krilla`.
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_pdf(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        let layout = fig.layout_cached(true)?;
        let pdf = plotato_export_pdf::render_pdf_with_layout(&fig.spec, &layout)
            .map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_vec(pdf))
    })
}

/// Render `fig` to a standalone interactive HTML5 document (UTF-8 bytes).
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_html(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        let layout = fig.layout_cached(false)?;
        let html = plotato_wasm::render_interactive_html_with_layout(&fig.spec, &layout)
            .map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(html))
    })
}

/// Render `fig` to a self-contained, collision-free embeddable HTML fragment (UTF-8 bytes,
/// with no `<!doctype html>`/`<html>`/`<body>` wrapper).
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_embed_html(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        let layout = fig.layout_cached(false)?;
        let html = plotato_wasm::render_embed_html_with_layout(&fig.spec, &layout)
            .map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(html))
    })
}

/// Release a [`PlotatoBuffer`] previously returned by a Plotato FFI function.
///
/// Passing an empty/null buffer is a safe no-op.
///
/// # Safety
/// - `buf` must be a buffer previously returned by a Plotato FFI export function (or have a null pointer) and must not be freed more than once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_free_buffer(buf: PlotatoBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.ptr.is_null() || buf.cap == 0 {
            return;
        }
        unsafe {
            // Reclaim capacity with len = 0 so `Vec::drop` frees the allocation without
            // assuming any bytes in the buffer remain initialized.
            let _ = Vec::from_raw_parts(buf.ptr, 0, buf.cap);
        }
    }));
}

type AxesLayoutGeom = (Rect, (f64, f64), (f64, f64));

fn find_axes_layout_geom_ffi(axes: &[AxesLayout], target_id: usize) -> Option<AxesLayoutGeom> {
    for al in axes {
        if al.axes_id == target_id {
            return Some((al.plot_box, al.x_bounds, al.y_bounds));
        }
        if let Some(tx) = al.twin_x.as_deref()
            && tx.axes_id == target_id
        {
            return Some((al.plot_box, al.x_bounds, tx.bounds));
        }
        if let Some(ty) = al.twin_y.as_deref()
            && ty.axes_id == target_id
        {
            return Some((al.plot_box, ty.bounds, al.y_bounds));
        }
        for twin in &al.extra_twins {
            if twin.axes_id == target_id {
                return match twin.kind.unwrap_or(plotato_core::TwinKind::TwinX) {
                    plotato_core::TwinKind::TwinX => Some((al.plot_box, al.x_bounds, twin.bounds)),
                    plotato_core::TwinKind::TwinY => Some((al.plot_box, twin.bounds, al.y_bounds)),
                };
            }
        }
        for panel in &al.panels {
            if let Some(found) =
                find_axes_layout_geom_ffi(std::slice::from_ref(panel.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
        for inset in &al.insets {
            if let Some(found) =
                find_axes_layout_geom_ffi(std::slice::from_ref(inset.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
    }
    None
}

/// Apply a curated publication journal layout preset (`"nature"`, `"science"`, `"pnas"`,
/// `"ieee"`, `"aps"`, `"cell"`, `"lancet"`, `"nejm"`) to `fig`.
///
/// Pass `aspect == 0.0` or `NaN` to use the preset's default aspect scaled to the grid.
/// Returns `0` on success, `-1` on error (leaving `fig` unmodified on error).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`name`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_apply_journal_preset(
    fig: *mut PlotatoFigure,
    name: *const c_char,
    columns: f64,
    aspect: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let name_str = unsafe { cstr_nonempty(name, "name") }?
            .ok_or_else(|| "journal preset name must be non-empty".to_string())?;
        let preset = JournalPreset::from_name(&name_str).ok_or_else(|| {
            format!(
                "unknown journal preset `{name_str}`; available: {}",
                JournalPreset::available_names().join(", ")
            )
        })?;
        let opt_aspect = if aspect.is_nan() || aspect == 0.0 {
            None
        } else {
            Some(aspect)
        };
        let sum_wr: f64 = if fig.spec.grid.width_ratios.is_empty() {
            fig.spec.grid.ncols.max(1) as f64
        } else {
            fig.spec
                .grid
                .width_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let sum_hr: f64 = if fig.spec.grid.height_ratios.is_empty() {
            fig.spec.grid.nrows.max(1) as f64
        } else {
            fig.spec
                .grid
                .height_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let (_, width_in, height_in) =
            preset.validate_dimensions(columns, opt_aspect, sum_hr / sum_wr)?;
        let theme = preset.to_theme();
        fig.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        fig.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        fig.spec.theme = theme;
        fig.spec.dpi = preset.dpi;
        fig.spec.size_in = Some((width_in, height_in));
        Ok(())
    })
}

/// Place non-overlapping point labels on subplot `ax_idx` with deterministic AABB
/// collision avoidance and optional leader/callout arrows.
///
/// Pass `obstacle_x = NULL, obstacle_y = NULL, n_obstacles = 0` to automatically
/// collect obstacle points from existing series on `ax_idx`.
/// Pass negative or `NaN` numeric options (or `max_iter == 0`) to use defaults.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`arrow_color`, `text_color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`x`, `y`, `obstacle_x`, `obstacle_y`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_adjusted_labels(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    labels: *const *const c_char,
    n: usize,
    obstacle_x: *const f64,
    obstacle_y: *const f64,
    n_obstacles: usize,
    pad_pt: f64,
    point_pad_pt: f64,
    max_iter: usize,
    draw_arrows: i32,
    arrow_color: *const c_char,
    arrow_width: f64,
    min_arrow_len_pt: f64,
    font_size: f64,
    text_color: *const c_char,
    bold: i32,
    clamp_to_box: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if n == 0 {
            return Ok(());
        }
        if labels.is_null() {
            return Err("labels pointer is null with non-zero length".to_string());
        }
        let vx = unsafe { borrow_f64_slice(x, n, "x") }?;
        let vy = unsafe { borrow_f64_slice(y, n, "y") }?;
        let lbls = unsafe { copy_cstr_array(labels, n, "labels") }?;

        let obstacles: Vec<(f64, f64)> = if n_obstacles > 0 {
            let ox = unsafe { borrow_f64_slice(obstacle_x, n_obstacles, "obstacle_x") }?;
            let oy = unsafe { borrow_f64_slice(obstacle_y, n_obstacles, "obstacle_y") }?;
            ox.iter().copied().zip(oy.iter().copied()).collect()
        } else {
            Vec::new()
        };

        let arrow_col_str = unsafe { cstr_nonempty(arrow_color, "arrow_color") }?;
        let text_col_str = unsafe { cstr_nonempty(text_color, "text_color") }?;

        let theme = fig.spec.effective_theme();
        let axes_id = ax_idx as usize;
        if fig.spec.axes_ref(axes_id).is_none() {
            return Err(format!("unknown axes index {ax_idx}"));
        }

        let layout_geom = solve_layout(&fig.spec)
            .ok()
            .and_then(|layout| find_axes_layout_geom_ffi(&layout.axes, axes_id));
        let fallback_size = fig
            .spec
            .size_in
            .map(|(w, h)| ((w * 72.0 * 0.78).max(72.0), (h * 72.0 * 0.75).max(72.0)))
            .unwrap_or((240.0, 180.0));

        let ax = fig
            .spec
            .axes_mut(axes_id)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_arrow_col = parse_opt_cycle_color(arrow_col_str, ax, &theme)?;
        let parsed_text_col = parse_opt_cycle_color(text_col_str, ax, &theme)?;

        let eff_fs = if font_size.is_finite() && font_size > 0.0 {
            font_size
        } else {
            theme.font_size
        };
        let defaults = LabelPlacementConfig::default();
        let cfg = LabelPlacementConfig {
            pad_pt: if pad_pt.is_finite() && pad_pt >= 0.0 {
                pad_pt
            } else {
                defaults.pad_pt
            },
            point_pad_pt: if point_pad_pt.is_finite() && point_pad_pt >= 0.0 {
                point_pad_pt
            } else {
                defaults.point_pad_pt
            },
            max_iter: if max_iter > 0 {
                max_iter
            } else {
                defaults.max_iter
            },
            min_arrow_len_pt: if min_arrow_len_pt.is_finite() && min_arrow_len_pt >= 0.0 {
                min_arrow_len_pt
            } else {
                defaults.min_arrow_len_pt
            },
            draw_arrows: draw_arrows != 0,
            arrow_color: parsed_arrow_col,
            arrow_width: if arrow_width.is_finite() && arrow_width > 0.0 {
                arrow_width
            } else {
                defaults.arrow_width
            },
            text_color: parsed_text_col,
            font_size: eff_fs,
            bold: bold != 0,
            clamp_to_box: clamp_to_box != 0,
            ..defaults
        };

        let inputs: Vec<LabelPlacementInput> = vx
            .iter()
            .copied()
            .zip(vy.iter().copied())
            .zip(lbls)
            .map(|((xv, yv), txt)| LabelPlacementInput {
                x: xv,
                y: yv,
                text: txt,
                font_size: Some(eff_fs),
            })
            .collect();

        if let Some((pb, xb, yb)) = layout_geom
            && pb.width > 1.0
            && pb.height > 1.0
        {
            apply_adjust_text_with_bounds(
                ax, &inputs, &obstacles, xb, yb, pb.width, pb.height, &cfg,
            );
        } else {
            apply_adjust_text(
                ax,
                &inputs,
                &obstacles,
                fallback_size.0,
                fallback_size.1,
                &cfg,
            );
        }
        Ok(())
    })
}

mod extra;
pub use extra::*;
