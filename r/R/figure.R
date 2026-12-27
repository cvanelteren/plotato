# Internal helper: assert object is a plotato_figure
assert_figure <- function(fig) {
  if (!inherits(fig, "plotato_figure") || is.null(fig$ptr)) {
    stop("`fig` must be a `plotato_figure` created with `plotato_figure()`.", call. = FALSE)
  }
  fig$ptr
}

# Internal helper: convert 1-based R axis index to 0-based C index
resolve_ax <- function(ax) {
  if (!is.numeric(ax) || length(ax) != 1L || is.na(ax) || ax < 1) {
    stop("`ax` must be a positive 1-based integer axis index.", call. = FALSE)
  }
  as.integer(ax) - 1L
}

new_plotato_figure_obj <- function(ptr, nrows = NA_integer_, ncols = NA_integer_, dpi = NA_real_) {
  structure(
    list(
      ptr = ptr,
      nrows = as.integer(nrows),
      ncols = as.integer(ncols),
      dpi = as.numeric(dpi)
    ),
    class = "plotato_figure"
  )
}

#' Create a New Plotato Figure
#'
#' Allocates a Plotato figure with an `nrows x ncols` subplot grid backed by
#' `libplotato_ffi`. Figures are pipe-friendly with base R's `|>` operator and
#' are automatically freed when garbage-collected.
#'
#' @param nrows Positive integer number of subplot rows (default `1L`).
#' @param ncols Positive integer number of subplot columns (default `1L`).
#' @param width Optional figure width in inches (`0` or `NULL` for automatic sizing).
#' @param height Optional figure height in inches (`0` or `NULL` for automatic sizing).
#' @param dpi Dots per inch for raster exports (default `150`).
#'
#' @return An S3 object of class `"plotato_figure"`.
#' @examples
#' t_sec <- seq(0, 10, length.out = 120)
#' voltage <- exp(-0.25 * t_sec) * sin(2.5 * t_sec)
#' fig <- plotato_figure(1L, 2L, width = 7.4, height = 3.2, dpi = 200) |>
#'   plt_plot(t_sec, voltage, ax = 1L, color = "#1b6ca8", label = "Damped signal") |>
#'   plt_format(ax = 1L, title = "RC Transient", xlabel = "Time (s)", ylabel = "Voltage (mV)") |>
#'   plt_hist(voltage, ax = 2L, bins = 20L, density = TRUE, color = "#2b5b84") |>
#'   plt_format(ax = 2L, title = "Amplitude Distribution", xlabel = "Voltage (mV)", ylabel = "Density")
plotato_figure <- function(nrows = 1L, ncols = 1L, width = NULL, height = NULL, dpi = 150) {
  nrows <- as.integer(nrows)
  ncols <- as.integer(ncols)
  w <- if (is.null(width)) 0.0 else as.numeric(width)
  h <- if (is.null(height)) 0.0 else as.numeric(height)
  d <- if (is.null(dpi)) 0.0 else as.numeric(dpi)
  ptr <- .Call(C_plotato_figure_new, nrows, ncols, w, h, d)
  new_plotato_figure_obj(ptr, nrows = nrows, ncols = ncols, dpi = if (d > 0) d else 150)
}

#' Deserialize a Plotato Figure from JSON
#'
#' Reconstructs a live `plotato_figure` handle from a portable `FigureSpec`
#' JSON string produced by `plt_to_json()` or another Plotato language binding.
#'
#' @param json Character scalar containing a serialized Plotato `FigureSpec` JSON string.
#'
#' @return An S3 object of class `"plotato_figure"`.
#' @examples
#' wl <- seq(400, 700, length.out = 100)
#' flux <- exp(-((wl - 550) / 38)^2)
#' fig <- plotato_figure(width = 5.4, height = 3.4) |>
#'   plt_plot(wl, flux, color = "#1b9e77", label = "Bandpass") |>
#'   plt_format(title = "Optical Filter", xlabel = "Wavelength (nm)", ylabel = "Transmission")
#' spec_json <- plt_to_json(fig)
#' restored <- plotato_from_json(spec_json)
plotato_from_json <- function(json) {
  ptr <- .Call(C_plotato_figure_from_json, as.character(json))
  new_plotato_figure_obj(ptr)
}

#' Serialize a Plotato Figure to JSON
#'
#' Exports the complete figure specification as a pretty-printed UTF-8 JSON
#' string suitable for archival, diffing, or cross-language exchange.
#'
#' @param fig A `plotato_figure` object.
#'
#' @return A UTF-8 JSON character scalar.
#' @examples
#' temp_k <- seq(280, 360, length.out = 60)
#' rate_k <- 1.4e4 * exp(-2600 / temp_k)
#' fig <- plotato_figure(width = 5.2, height = 3.4) |>
#'   plt_plot(temp_k, rate_k, color = "#c0392b", label = "Rate constant") |>
#'   plt_format(title = "Thermal Kinetics", xlabel = "Temperature (K)", ylabel = "k (1/s)")
#' spec_json <- plt_to_json(fig)
plt_to_json <- function(fig) {
  .Call(C_plotato_figure_to_json, assert_figure(fig))
}

#' Apply an RFC 6902 JSON Patch to a Plotato Figure
#'
#' Atomically mutates a `plotato_figure` in place using a JSON Patch document.
#' If any operation or schema validation fails, the figure remains unchanged.
#'
#' @param fig A `plotato_figure` object.
#' @param patch_json Character scalar containing an RFC 6902 JSON Patch array.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' x <- seq(0, 6, length.out = 80)
#' fig <- plotato_figure(width = 5.4, height = 3.4) |>
#'   plt_plot(x, cos(x), color = "#1b6ca8", label = "Cosine") |>
#'   plt_format(title = "Draft Title", xlabel = "Phase (rad)", ylabel = "Amplitude")
#' patch <- '[{"op":"replace","path":"/axes/0/title","value":"Verified Phase Curve"}]'
#' fig <- plt_apply_patch(fig, patch)
plt_apply_patch <- function(fig, patch_json) {
  .Call(C_plotato_figure_apply_patch, assert_figure(fig), as.character(patch_json))
  invisible(fig)
}

#' Set the Active Theme on a Plotato Figure
#'
#' Applies a curated built-in visual theme controlling palette, typography,
#' spine weights, and gridline styling across every subplot.
#'
#' @param fig A `plotato_figure` object.
#' @param theme Theme name (for example `"light"`, `"dark"`, `"publication"`,
#'   `"nature"`, `"ultraplot"`, `"paper"`, or `"presentation"`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t <- seq(0, 12, length.out = 120)
#' fig <- plotato_figure(width = 5.6, height = 3.5) |>
#'   plt_theme("publication") |>
#'   plt_plot(t, exp(-0.18 * t) * cos(2 * t), color = "#1b6ca8", label = "Mode 1") |>
#'   plt_format(title = "Damped Oscillator", xlabel = "Time (s)", ylabel = "Displacement (mm)") |>
#'   plt_legend(loc = "upper right")
plt_theme <- function(fig, theme) {
  .Call(C_plotato_set_theme, assert_figure(fig), as.character(theme))
  invisible(fig)
}

#' Set or Clear the Figure-Level Super-Title
#'
#' Centers a figure-wide title above all subplot panels, or removes it when
#' `suptitle` is `NULL` or `""`.
#'
#' @param fig A `plotato_figure` object.
#' @param suptitle Character scalar title, or `NULL` / `""` to clear.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' depth <- seq(0, 500, length.out = 80)
#' temp_c <- 18 * exp(-depth / 180) + 4
#' sal_psu <- 34.2 + 0.8 * (1 - exp(-depth / 140))
#' fig <- plotato_figure(1L, 2L, width = 7.4, height = 3.4) |>
#'   plt_plot(temp_c, depth, ax = 1L, color = "#d95f02") |>
#'   plt_plot(sal_psu, depth, ax = 2L, color = "#1b9e77") |>
#'   plt_format(ax = 1L, xlabel = "Temperature (deg C)", ylabel = "Depth (m)") |>
#'   plt_format(ax = 2L, xlabel = "Salinity (PSU)", ylabel = "Depth (m)") |>
#'   plt_suptitle("North Atlantic CTD Hydrographic Cast")
plt_suptitle <- function(fig, suptitle = NULL) {
  .Call(C_plotato_figure_set_suptitle, assert_figure(fig), suptitle)
  invisible(fig)
}

#' Set Subplot Horizontal and Vertical Spacing
#'
#' Adjusts horizontal (`wspace`) and vertical (`hspace`) gutters between subplot
#' panels in typographic points.
#'
#' @param fig A `plotato_figure` object.
#' @param wspace Horizontal spacing between subplot columns in points (`NaN` leaves unchanged).
#' @param hspace Vertical spacing between subplot rows in points (`NaN` leaves unchanged).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' phase <- seq(0, 2 * pi, length.out = 90)
#' fig <- plotato_figure(2L, 2L, width = 6.8, height = 5.0)
#' for (k in 1:4) {
#'   fig <- plt_plot(fig, phase, sin(k * phase), ax = k, color = "#2b5b84") |>
#'     plt_format(ax = k, title = paste("Harmonic", k), xlabel = "Phase (rad)", ylabel = "Signal")
#' }
#' fig <- plt_spacing(fig, wspace = 18, hspace = 22)
plt_spacing <- function(fig, wspace = NaN, hspace = NaN) {
  .Call(C_plotato_figure_set_spacing, assert_figure(fig), as.numeric(wspace), as.numeric(hspace))
  invisible(fig)
}

#' Apply a Publication Journal Layout Preset
#'
#' Configures exact print dimensions, 300 DPI raster defaults, and journal
#' typography for major scientific publishers.
#'
#' @param fig A `plotato_figure` object.
#' @param name Journal preset name (`"nature"`, `"science"`, `"pnas"`, `"ieee"`,
#'   `"aps"`, `"cell"`, `"lancet"`, `"nejm"`).
#' @param columns Column width multiplier (for example `1`, `1.5`, or `2`).
#' @param aspect Optional aspect ratio (`0` or `NaN` for preset default).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t_ms <- seq(0, 40, length.out = 120)
#' vm <- -70 + 95 * exp(-((t_ms - 10) / 2.2)^2) - 12 * exp(-((t_ms - 15) / 4.0)^2)
#' fig <- plotato_figure() |>
#'   plt_journal_preset("nature", columns = 1.0, aspect = 0.72) |>
#'   plt_plot(t_ms, vm, color = "#1b6ca8", linewidth = 1.2) |>
#'   plt_format(title = "Action Potential", xlabel = "Time (ms)", ylabel = "Vm (mV)")
plt_journal_preset <- function(fig, name, columns = 1.0, aspect = NaN) {
  .Call(
    C_plotato_apply_journal_preset,
    assert_figure(fig),
    as.character(name),
    as.numeric(columns),
    as.numeric(aspect)
  )
  invisible(fig)
}

#' Register a Single Font File at Runtime
#'
#' Loads a `.ttf`, `.otf`, or `.ttc` font file into Plotato's font registry so
#' all SVG, PDF, PNG, and TIFF backends can render custom typography.
#'
#' @param path Path to a `.ttf`, `.otf`, or `.ttc` font file.
#'
#' @return Integer count of newly registered fonts (`1L` if added, `0L` if already loaded).
#' @examples
#' font_file <- "assets/fonts/Inter-Regular.ttf"
#' if (file.exists(font_file)) {
#'   n_added <- plt_register_font(font_file)
#'   message("Registered font faces: ", n_added)
#' }
#' t <- seq(0, 6, length.out = 60)
#' fig <- plotato_figure(width = 5.2, height = 3.2) |>
#'   plt_plot(t, sin(t), color = "#1b6ca8")
plt_register_font <- function(path) {
  .Call(C_plotato_register_font_file, as.character(path))
}

#' Register All Font Files in a Directory Recursively
#'
#' Scans `dir` recursively and registers every `.ttf`, `.otf`, and `.ttc` file
#' for all Plotato rendering backends.
#'
#' @param dir Path to a directory scanned recursively for font files.
#'
#' @return Integer count of newly registered font files.
#' @examples
#' font_dir <- "assets/fonts"
#' if (dir.exists(font_dir)) {
#'   n_loaded <- plt_register_font_dir(font_dir)
#'   message("Loaded font files: ", n_loaded)
#' }
#' x <- seq(0, 8, length.out = 80)
#' fig <- plotato_figure(width = 5.2, height = 3.2) |>
#'   plt_plot(x, exp(-0.3 * x), color = "#2b5b84")
plt_register_font_dir <- function(dir) {
  .Call(C_plotato_register_font_dir, as.character(dir))
}

#' Compose Figures Horizontally Side-by-Side
#'
#' Non-destructively arranges two or more `plotato_figure` objects (or `NULL`
#' spacers) left-to-right into a single multi-panel `plotato_figure`.
#'
#' @param ... Two or more `plotato_figure` objects (or `NULL` for empty spacer cells).
#' @param width_ratios Optional positive numeric vector of column width ratios.
#'
#' @return A new composed `plotato_figure`.
#' @examples
#' t <- seq(0, 8, length.out = 80)
#' f_left <- plotato_figure(width = 3.6, height = 3.0) |>
#'   plt_plot(t, sin(t), color = "#1b6ca8", label = "Sine") |>
#'   plt_format(title = "Panel A", xlabel = "Time (s)", ylabel = "Signal")
#' f_right <- plotato_figure(width = 3.6, height = 3.0) |>
#'   plt_plot(t, exp(-0.3 * t), color = "#d95f02", label = "Decay") |>
#'   plt_format(title = "Panel B", xlabel = "Time (s)", ylabel = "Amplitude")
#' combined <- plt_compose_h(f_left, f_right, width_ratios = c(1.3, 1.0))
plt_compose_h <- function(..., width_ratios = NULL) {
  figs <- list(...)
  ptrs <- lapply(figs, function(x) if (is.null(x)) NULL else assert_figure(x))
  ptr <- .Call(C_plotato_compose_h, ptrs, width_ratios)
  new_plotato_figure_obj(ptr)
}

#' Compose Figures Vertically Top-to-Bottom
#'
#' Non-destructively stacks two or more `plotato_figure` objects (or `NULL`
#' spacers) vertically into a unified `plotato_figure`.
#'
#' @param ... Two or more `plotato_figure` objects (or `NULL` for empty spacer cells).
#' @param height_ratios Optional positive numeric vector of row height ratios.
#'
#' @return A new composed `plotato_figure`.
#' @examples
#' t <- seq(0, 10, length.out = 100)
#' f_top <- plotato_figure(width = 5.4, height = 2.6) |>
#'   plt_plot(t, sin(t), color = "#1b6ca8") |>
#'   plt_format(title = "Observed Signal", ylabel = "Voltage (mV)")
#' f_bot <- plotato_figure(width = 5.4, height = 1.8) |>
#'   plt_plot(t, 0.15 * cos(3 * t), color = "#c0392b") |>
#'   plt_format(xlabel = "Time (s)", ylabel = "Residual")
#' stacked <- plt_compose_v(f_top, f_bot, height_ratios = c(2.0, 1.0))
plt_compose_v <- function(..., height_ratios = NULL) {
  figs <- list(...)
  ptrs <- lapply(figs, function(x) if (is.null(x)) NULL else assert_figure(x))
  ptr <- .Call(C_plotato_compose_v, ptrs, height_ratios)
  new_plotato_figure_obj(ptr)
}

#' Compose a Row-Major Grid of Figures with Panel Labels
#'
#' Combines a flat list of `nrows * ncols` figures (or `NULL` spacers) into a
#' publication grid with optional relative sizing, panel lettering, super-title,
#' and collected legend placement.
#'
#' @param figs List of `plotato_figure` objects (or `NULL` spacers) in row-major order.
#' @param nrows Positive integer number of composition grid rows.
#' @param ncols Positive integer number of composition grid columns.
#' @param width_ratios Optional positive numeric vector of column width ratios.
#' @param height_ratios Optional positive numeric vector of row height ratios.
#' @param abc Optional panel label style (e.g. `"(a)"`, `"A"`), or `TRUE` for `"a"`.
#' @param suptitle Optional figure-level super-title for the composed layout.
#' @param collect_legends Optional legend collection side (`"top"`, `"bottom"`,
#'   `"left"`, `"right"`), or `TRUE` for `"bottom"`.
#'
#' @return A new composed `plotato_figure`.
#' @examples
#' x <- seq(0, 6, length.out = 80)
#' p1 <- plotato_figure() |> plt_plot(x, exp(-0.3 * x), color = "#1b6ca8", label = "Control")
#' p2 <- plotato_figure() |> plt_plot(x, exp(-0.6 * x), color = "#d95f02", label = "Treated")
#' p3 <- plotato_figure() |> plt_plot(x, sin(x), color = "#1b9e77", label = "Oscillation")
#' p4 <- plotato_figure() |> plt_plot(x, cos(x), color = "#7570b3", label = "Quadrature")
#' plate <- plt_compose_grid(
#'   list(p1, p2, p3, p4),
#'   nrows = 2L, ncols = 2L, abc = "A",
#'   suptitle = "Kinetic Assay Plate", collect_legends = "bottom"
#' )
plt_compose_grid <- function(
  figs,
  nrows,
  ncols,
  width_ratios = NULL,
  height_ratios = NULL,
  abc = NULL,
  suptitle = NULL,
  collect_legends = NULL
) {
  if (!is.list(figs)) {
    stop("`figs` must be a list of `plotato_figure` objects or `NULL` spacers.", call. = FALSE)
  }
  ptrs <- lapply(figs, function(x) if (is.null(x)) NULL else assert_figure(x))
  abc_str <- if (is.null(abc) || isFALSE(abc)) NULL else if (isTRUE(abc)) "a" else as.character(abc)
  leg_str <- if (is.null(collect_legends) || isFALSE(collect_legends)) {
    NULL
  } else if (isTRUE(collect_legends)) {
    "bottom"
  } else {
    as.character(collect_legends)
  }
  ptr <- .Call(
    C_plotato_compose_grid,
    ptrs,
    as.integer(nrows),
    as.integer(ncols),
    if (is.null(width_ratios)) NULL else as.numeric(width_ratios),
    if (is.null(height_ratios)) NULL else as.numeric(height_ratios),
    abc_str,
    if (is.null(suptitle)) NULL else as.character(suptitle),
    leg_str
  )
  new_plotato_figure_obj(ptr, nrows = nrows, ncols = ncols)
}

#' Compose Regular or Jagged Multi-Panel Publication Plates
#'
#' High-level figure compositor accepting either a flat list of figures with
#' optional `nrows`/`ncols`, or a nested list of rows (including jagged row
#' lengths) to build asymmetric journal plates.
#'
#' @param figs Flat list of `plotato_figure` objects (or `NULL` spacers), or a list of row lists.
#' @param nrows Optional positive integer number of rows (inferred when `NULL`).
#' @param ncols Optional positive integer number of columns (inferred when `NULL`).
#' @param width_ratios Optional positive numeric vector of column width ratios.
#' @param height_ratios Optional positive numeric vector of row height ratios.
#' @param abc Optional panel label style (e.g. `"(a)"`, `"A"`), or `TRUE` for `"a"`.
#' @param suptitle Optional figure-level super-title for the composed layout.
#' @param collect_legends Optional legend collection side (`"top"`, `"bottom"`,
#'   `"left"`, `"right"`), or `TRUE` for `"bottom"`.
#'
#' @return A new composed `plotato_figure`.
#' @examples
#' x <- seq(0, 10, length.out = 100)
#' top_a <- plotato_figure() |> plt_plot(x, sin(x), color = "#1b6ca8", label = "Wave")
#' top_b <- plotato_figure() |> plt_plot(x, cos(x), color = "#d95f02", label = "Cosine")
#' wide_bot <- plotato_figure() |> plt_plot(x, exp(-0.2 * x), color = "#1b9e77", label = "Envelope")
#' plate <- plt_compose(
#'   list(list(top_a, top_b), list(wide_bot)),
#'   height_ratios = c(1.0, 1.2), abc = "(a)", suptitle = "Asymmetric Plate"
#' )
plt_compose <- function(
  figs,
  nrows = NULL,
  ncols = NULL,
  width_ratios = NULL,
  height_ratios = NULL,
  abc = NULL,
  suptitle = NULL,
  collect_legends = NULL
) {
  if (!is.list(figs) || length(figs) == 0L) {
    stop("`figs` must be a non-empty list of figures or rows of figures.", call. = FALSE)
  }
  is_row_list <- all(vapply(
    figs,
    function(el) is.list(el) && !inherits(el, "plotato_figure"),
    logical(1L)
  ))
  if (is_row_list) {
    nr <- length(figs)
    row_lens <- vapply(figs, length, integer(1L))
    if (any(row_lens == 0L)) {
      stop("Each row in `figs` must be non-empty.", call. = FALSE)
    }
    if (length(unique(row_lens)) == 1L) {
      nc <- row_lens[[1L]]
      flat <- unlist(figs, recursive = FALSE)
      return(plt_compose_grid(
        flat,
        nrows = nr,
        ncols = nc,
        width_ratios = width_ratios,
        height_ratios = height_ratios,
        abc = abc,
        suptitle = suptitle,
        collect_legends = collect_legends
      ))
    }
    row_figs <- lapply(figs, function(row) {
      if (length(row) == 1L) {
        row[[1L]]
      } else {
        do.call(plt_compose_h, row)
      }
    })
    return(plt_compose_grid(
      row_figs,
      nrows = nr,
      ncols = 1L,
      height_ratios = height_ratios,
      abc = abc,
      suptitle = suptitle,
      collect_legends = collect_legends
    ))
  }

  nr <- if (is.null(nrows)) 1L else as.integer(nrows)
  nc <- if (is.null(ncols)) as.integer(ceiling(length(figs) / nr)) else as.integer(ncols)
  total <- nr * nc
  if (length(figs) < total) {
    figs <- c(figs, vector("list", total - length(figs)))
  }
  plt_compose_grid(
    figs,
    nrows = nr,
    ncols = nc,
    width_ratios = width_ratios,
    height_ratios = height_ratios,
    abc = abc,
    suptitle = suptitle,
    collect_legends = collect_legends
  )
}

#' Query the Subplot Index Occupying a Grid Cell
#'
#' Looks up the 1-based subplot index occupying `(row, col)` inside a
#' grid-based or composed `plotato_figure`.
#'
#' @param fig A `plotato_figure` object.
#' @param row 1-based grid row index.
#' @param col 1-based grid column index.
#'
#' @return A 1-based integer axis index, or `NA_integer_` if the cell is empty.
#' @examples
#' fig <- plotato_figure(2L, 3L, width = 8.0, height = 4.6)
#' ax_idx <- plt_axes_at_cell(fig, row = 2L, col = 3L)
#' x <- seq(0, 6, length.out = 60)
#' fig <- plt_plot(fig, x, sin(x), ax = ax_idx, color = "#1b6ca8") |>
#'   plt_format(ax = ax_idx, title = "Bottom-Right Cell", xlabel = "x", ylabel = "sin(x)")
plt_axes_at_cell <- function(fig, row, col) {
  r <- as.integer(row) - 1L
  c <- as.integer(col) - 1L
  if (is.na(r) || r < 0L || is.na(c) || c < 0L) {
    stop("`row` and `col` must be positive 1-based integers.", call. = FALSE)
  }
  .Call(C_plotato_figure_axes_at_cell, assert_figure(fig), r, c)
}

#' Configure Broken / Split-Scale Subplots
#'
#' Links adjacent subplot panels into a continuous broken X or Y axis spanning
#' disjoint intervals with diagonal break slash marks and proportional sizing.
#'
#' @param fig A `plotato_figure` object.
#' @param axes Integer vector of 1-based subplot indices forming the broken axis.
#' @param seg_lo Numeric vector of lower bounds for each segment.
#' @param seg_hi Numeric vector of upper bounds for each segment.
#' @param axis Broken axis direction: `"x"` or `"y"`.
#' @param slash_size Diagonal break slash size in points (`0` for default).
#' @param apply_ratios Logical; scale subplot ratios to segment widths.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t_early <- seq(0, 2, length.out = 50)
#' t_late <- seq(48, 52, length.out = 50)
#' x_all <- c(t_early, t_late)
#' y_all <- c(exp(-t_early), 0.14 + 0.04 * sin(t_late))
#' fig <- plotato_figure(1L, 2L, width = 7.2, height = 3.2) |>
#'   plt_plot(x_all, y_all, ax = 1L, color = "#1b6ca8") |>
#'   plt_plot(x_all, y_all, ax = 2L, color = "#1b6ca8") |>
#'   plt_broken_axes(axes = c(1L, 2L), seg_lo = c(0, 48), seg_hi = c(2, 52), axis = "x")
plt_broken_axes <- function(
  fig,
  axes,
  seg_lo,
  seg_hi,
  axis = c("x", "y"),
  slash_size = 0.0,
  apply_ratios = TRUE
) {
  axis <- match.arg(axis)
  ax0 <- as.integer(axes) - 1L
  if (any(is.na(ax0) | ax0 < 0L)) {
    stop("`axes` must contain positive 1-based integer indices.", call. = FALSE)
  }
  .Call(
    C_plotato_configure_broken_axes,
    assert_figure(fig),
    ax0,
    as.numeric(seg_lo),
    as.numeric(seg_hi),
    identical(axis, "y"),
    as.numeric(slash_size),
    isTRUE(apply_ratios)
  )
  invisible(fig)
}

#' Simulate Color Vision Deficiency on an sRGB Color
#'
#' Transforms an 8-bit sRGB color triplet `(r, g, b)` under physiologically
#' calibrated Machado/Brettel dichromacy or anomalous trichromacy models.
#'
#' @param r Integer red channel intensity in `0..255`.
#' @param g Integer green channel intensity in `0..255`.
#' @param b Integer blue channel intensity in `0..255`.
#' @param cvd CVD type: `"deuteranopia"`, `"protanopia"`, `"tritanopia"`, or `"achromatopsia"`.
#' @param severity Numeric severity in `[0, 1]`.
#'
#' @return Named integer vector `c(r = ..., g = ..., b = ...)`.
#' @examples
#' red_sim <- plt_simulate_cvd_rgb(214L, 39L, 40L, cvd = "deuteranopia", severity = 1.0)
#' green_sim <- plt_simulate_cvd_rgb(44L, 160L, 44L, cvd = "deuteranopia", severity = 1.0)
#' blue_sim <- plt_simulate_cvd_rgb(0L, 114L, 178L, cvd = "deuteranopia", severity = 1.0)
#' orange_sim <- plt_simulate_cvd_rgb(213L, 94L, 0L, cvd = "deuteranopia", severity = 1.0)
#' print(rbind(red_sim, green_sim, blue_sim, orange_sim))
plt_simulate_cvd_rgb <- function(
  r,
  g,
  b,
  cvd = c("deuteranopia", "protanopia", "tritanopia", "achromatopsia"),
  severity = 1.0
) {
  cvd <- match.arg(cvd)
  code <- switch(
    cvd,
    protanopia = 0L,
    deuteranopia = 1L,
    tritanopia = 2L,
    achromatopsia = 3L
  )
  .Call(
    C_plotato_simulate_cvd_rgb,
    as.integer(r),
    as.integer(g),
    as.integer(b),
    code,
    as.numeric(severity)
  )
}

#' Patchwork Operators for `plotato_figure`
#'
#' Enables `fig1 | fig2` (horizontal composition) and `fig1 / fig2` (vertical composition).
#'
#' @param e1 A `plotato_figure` object.
#' @param e2 A `plotato_figure` object.
#'
#' @return A new composed `plotato_figure`.
#' @examples
#' x <- seq(0, 2 * pi, length.out = 90)
#' f1 <- plotato_figure() |> plt_plot(x, sin(x), color = "#1b6ca8") |> plt_format(title = "Sine")
#' f2 <- plotato_figure() |> plt_plot(x, cos(x), color = "#d95f02") |> plt_format(title = "Cosine")
#' f3 <- plotato_figure() |> plt_plot(x, sin(2 * x), color = "#1b9e77") |> plt_format(title = "2nd Harmonic")
#' plate <- (f1 | f2) / f3
Ops.plotato_figure <- function(e1, e2) {
  op <- .Generic
  if (identical(op, "|")) {
    return(plt_compose_h(e1, e2))
  }
  if (identical(op, "/")) {
    return(plt_compose_v(e1, e2))
  }
  stop(
    sprintf("Operator `%s` is not supported for `plotato_figure` (use `|` or `/`).", op),
    call. = FALSE
  )
}

#' Run Plotato's Publication and Accessibility Linter
#'
#' Audits typography sizes, label collisions, contrast, and CVD palette
#' discriminability across all panels in `fig`.
#'
#' @param fig A `plotato_figure` object.
#' @param journal Optional journal preset name for publication rules.
#' @param check_cvd Logical; check palette discriminability under color vision deficiency.
#' @param min_font_pt Minimum allowed font size in points (`0` for default).
#'
#' @return A UTF-8 JSON character scalar describing the `CheckReport`.
#' @examples
#' x <- seq(0, 10, length.out = 80)
#' fig <- plotato_figure(width = 3.5, height = 2.6, dpi = 300) |>
#'   plt_plot(x, sin(x), color = "#0072B2", label = "Series A") |>
#'   plt_plot(x, cos(x), color = "#D55E00", label = "Series B") |>
#'   plt_format(title = "QA Verified Plot", xlabel = "Time (s)", ylabel = "Signal") |>
#'   plt_legend(loc = "upper right")
#' report_json <- plt_check(fig, journal = "nature", check_cvd = TRUE, min_font_pt = 6.0)
plt_check <- function(fig, journal = NULL, check_cvd = TRUE, min_font_pt = 0.0) {
  .Call(
    C_plotato_figure_check_json,
    assert_figure(fig),
    journal,
    isTRUE(check_cvd),
    as.numeric(min_font_pt)
  )
}

#' Query Built-in Geographic Projection Names
#'
#' Returns all 51 canonical geographic map projection identifiers supported by
#' `plt_geo_axes()`.
#'
#' @return Character vector of supported geographic projection names.
#' @examples
#' projs <- plt_geo_projections()
#' cat("Supported geographic projections:", length(projs), "\n")
#' fig <- plotato_figure(width = 6.4, height = 3.6) |>
#'   plt_geo_axes(projection = projs[1L]) |>
#'   plt_basemap("minimal")
plt_geo_projections <- function() {
  raw <- .Call(C_plotato_geo_projection_names)
  parts <- strsplit(raw, "\n", fixed = TRUE)[[1L]]
  parts[nzchar(parts)]
}

#' Format a Chemical Formula String
#'
#' Converts an mhchem-like chemical formula or reaction string (such as
#' `"H2SO4"`, `"Fe^3+"`, or `"2 H2 + O2 -> 2 H2O"`) into clean Unicode
#' subscript/superscript typography.
#'
#' @param expr Chemical formula expression (for example `"H2SO4"` or `"Fe2+"`).
#'
#' @return Formatted UTF-8 chemical formula string.
#' @examples
#' rxn <- plt_format_chem("2 H2 + O2 -> 2 H2O")
#' t_min <- seq(0, 15, length.out = 60)
#' fig <- plotato_figure(width = 5.4, height = 3.4) |>
#'   plt_plot(t_min, 1 - exp(-0.25 * t_min), color = "#1b6ca8", label = plt_format_chem("H2O")) |>
#'   plt_format(title = rxn, xlabel = "Time (min)", ylabel = "Conversion fraction") |>
#'   plt_legend(loc = "lower right")
plt_format_chem <- function(expr) {
  .Call(C_plotato_format_chem_formula, as.character(expr))
}

#' Format a Compact Summary of a Plotato Figure
#'
#' Produces a single-line textual summary showing grid dimensions and raster DPI.
#'
#' @param x A `plotato_figure` object.
#' @param ... Unused additional arguments.
#'
#' @return A length-1 character summary string.
#' @examples
#' t <- seq(0, 8, length.out = 80)
#' fig <- plotato_figure(1L, 2L, width = 7.2, height = 3.2, dpi = 200) |>
#'   plt_plot(t, sin(t), ax = 1L, color = "#1b6ca8") |>
#'   plt_plot(t, cos(t), ax = 2L, color = "#d95f02")
#' cat(format(fig), "\n")
format.plotato_figure <- function(x, ...) {
  dims <- if (!is.na(x$nrows) && !is.na(x$ncols)) {
    sprintf("%dx%d grid", x$nrows, x$ncols)
  } else {
    "composed/loaded"
  }
  dpi_str <- if (!is.na(x$dpi)) sprintf(", dpi=%.0f", x$dpi) else ""
  sprintf("<plotato_figure: %s%s>", dims, dpi_str)
}

#' Print a Plotato Figure Summary to the Console
#'
#' Prints the compact `format()` summary of a `plotato_figure` and returns the
#' object invisibly for piping.
#'
#' @param x A `plotato_figure` object.
#' @param ... Unused additional arguments.
#'
#' @return `x`, invisibly.
#' @examples
#' t <- seq(0, 6, length.out = 70)
#' fig <- plotato_figure(width = 5.4, height = 3.4, dpi = 150) |>
#'   plt_plot(t, exp(-0.3 * t), color = "#2b5b84") |>
#'   plt_format(title = "Decay Profile", xlabel = "Time (s)", ylabel = "Amplitude")
#' print(fig)
print.plotato_figure <- function(x, ...) {
  cat(format(x, ...), "\n", sep = "")
  invisible(x)
}

#' Convert a Plotato Figure to an SVG Character String
#'
#' Coerces a `plotato_figure` to its rendered UTF-8 SVG XML markup string via
#' `plt_to_svg()`.
#'
#' @param x A `plotato_figure` object.
#' @param ... Unused additional arguments.
#'
#' @return A UTF-8 character scalar containing the SVG document.
#' @examples
#' wl <- seq(400, 700, length.out = 100)
#' fig <- plotato_figure(width = 5.4, height = 3.2) |>
#'   plt_plot(wl, exp(-((wl - 520) / 30)^2), color = "#1b9e77") |>
#'   plt_format(title = "Green Filter", xlabel = "Wavelength (nm)", ylabel = "Transmission")
#' svg_markup <- as.character(fig)
as.character.plotato_figure <- function(x, ...) {
  plt_to_svg(x)
}
