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
#' @param json Character scalar containing a serialized Plotato `FigureSpec` JSON string.
#'
#' @return An S3 object of class `"plotato_figure"`.
plotato_from_json <- function(json) {
  ptr <- .Call(C_plotato_figure_from_json, as.character(json))
  new_plotato_figure_obj(ptr)
}

#' Serialize a Plotato Figure to JSON
#'
#' @param fig A `plotato_figure` object.
#'
#' @return A UTF-8 JSON character scalar.
plt_to_json <- function(fig) {
  .Call(C_plotato_figure_to_json, assert_figure(fig))
}

#' Apply an RFC 6902 JSON Patch to a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param patch_json Character scalar containing an RFC 6902 JSON Patch array.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_apply_patch <- function(fig, patch_json) {
  .Call(C_plotato_figure_apply_patch, assert_figure(fig), as.character(patch_json))
  invisible(fig)
}

#' Set the Active Theme on a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param theme Theme name (for example `"light"`, `"dark"`, `"publication"`,
#'   `"nature"`, `"ultraplot"`, `"paper"`, or `"presentation"`).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_theme <- function(fig, theme) {
  .Call(C_plotato_set_theme, assert_figure(fig), as.character(theme))
  invisible(fig)
}

#' Set or Clear the Figure-Level Super-Title
#'
#' @param fig A `plotato_figure` object.
#' @param suptitle Character scalar title, or `NULL` / `""` to clear.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_suptitle <- function(fig, suptitle = NULL) {
  .Call(C_plotato_figure_set_suptitle, assert_figure(fig), suptitle)
  invisible(fig)
}

#' Set Subplot Horizontal and Vertical Spacing
#'
#' @param fig A `plotato_figure` object.
#' @param wspace Horizontal spacing between subplot columns in points (`NaN` leaves unchanged).
#' @param hspace Vertical spacing between subplot rows in points (`NaN` leaves unchanged).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_spacing <- function(fig, wspace = NaN, hspace = NaN) {
  .Call(C_plotato_figure_set_spacing, assert_figure(fig), as.numeric(wspace), as.numeric(hspace))
  invisible(fig)
}

#' Apply a Publication Journal Layout Preset
#'
#' @param fig A `plotato_figure` object.
#' @param name Journal preset name (`"nature"`, `"science"`, `"pnas"`, `"ieee"`,
#'   `"aps"`, `"cell"`, `"lancet"`, `"nejm"`).
#' @param columns Column width multiplier (for example `1`, `1.5`, or `2`).
#' @param aspect Optional aspect ratio (`0` or `NaN` for preset default).
#'
#' @return The modified `plotato_figure`, invisibly.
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

#' Register a Font File or Directory at Runtime
#'
#' @param path Path to a `.ttf`, `.otf`, or `.ttc` font file.
#'
#' @return Integer count of newly registered fonts.
plt_register_font <- function(path) {
  .Call(C_plotato_register_font_file, as.character(path))
}

#' @rdname plt_register_font
#' @param dir Path to a directory scanned recursively for font files.
plt_register_font_dir <- function(dir) {
  .Call(C_plotato_register_font_dir, as.character(dir))
}

#' Compose Figures Horizontally or Vertically
#'
#' Non-destructively combines two or more `plotato_figure` objects (or `NULL`
#' spacers) into a new composed `plotato_figure`.
#'
#' @param ... Two or more `plotato_figure` objects (or `NULL` for empty spacer cells).
#' @param width_ratios Optional positive numeric vector of column width ratios.
#'
#' @return A new `plotato_figure`.
plt_compose_h <- function(..., width_ratios = NULL) {
  figs <- list(...)
  ptrs <- lapply(figs, function(x) if (is.null(x)) NULL else assert_figure(x))
  ptr <- .Call(C_plotato_compose_h, ptrs, width_ratios)
  new_plotato_figure_obj(ptr)
}

#' @rdname plt_compose_h
#' @param height_ratios Optional positive numeric vector of row height ratios.
plt_compose_v <- function(..., height_ratios = NULL) {
  figs <- list(...)
  ptrs <- lapply(figs, function(x) if (is.null(x)) NULL else assert_figure(x))
  ptr <- .Call(C_plotato_compose_v, ptrs, height_ratios)
  new_plotato_figure_obj(ptr)
}

#' @rdname plt_compose_h
#' @param figs List of `plotato_figure` objects (or `NULL` spacers) in row-major order,
#'   or a list of row lists for `plt_compose()`.
#' @param nrows Positive integer number of composition grid rows.
#' @param ncols Positive integer number of composition grid columns.
#' @param abc Optional panel label style (e.g. `"(a)"`, `"A"`), or `TRUE` for `"a"`.
#' @param suptitle Optional figure-level super-title for the composed layout.
#' @param collect_legends Optional legend collection side (`"top"`, `"bottom"`,
#'   `"left"`, `"right"`), or `TRUE` for `"bottom"`.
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

#' @rdname plt_compose_h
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

#' @rdname plt_compose_h
#' @param row 1-based grid row index.
#' @param col 1-based grid column index.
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
#' @param fig A `plotato_figure` object.
#' @param axes Integer vector of 1-based subplot indices forming the broken axis.
#' @param seg_lo Numeric vector of lower bounds for each segment.
#' @param seg_hi Numeric vector of upper bounds for each segment.
#' @param axis Broken axis direction: `"x"` or `"y"`.
#' @param slash_size Diagonal break slash size in points (`0` for default).
#' @param apply_ratios Logical; scale subplot ratios to segment widths.
#'
#' @return The modified `plotato_figure`, invisibly.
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
#' @param r,g,b Integer sRGB channels in `0..255`.
#' @param cvd CVD type: `"deuteranopia"`, `"protanopia"`, `"tritanopia"`, or `"achromatopsia"`.
#' @param severity Numeric severity in `[0, 1]`.
#'
#' @return Named integer vector `c(r = ..., g = ..., b = ...)`.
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
#' @param fig A `plotato_figure` object.
#' @param journal Optional journal preset name for publication rules.
#' @param check_cvd Logical; check palette discriminability under color vision deficiency.
#' @param min_font_pt Minimum allowed font size in points (`0` for default).
#'
#' @return A UTF-8 JSON character scalar describing the `CheckReport`.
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
#' @return Character vector of supported geographic projection names.
plt_geo_projections <- function() {
  raw <- .Call(C_plotato_geo_projection_names)
  parts <- strsplit(raw, "\n", fixed = TRUE)[[1L]]
  parts[nzchar(parts)]
}

#' Format a Chemical Formula String
#'
#' @param expr Chemical formula expression (for example `"H2SO4"` or `"Fe2+"`).
#'
#' @return Formatted UTF-8 chemical formula string.
plt_format_chem <- function(expr) {
  .Call(C_plotato_format_chem_formula, as.character(expr))
}

#' S3 Methods for `plotato_figure`
#'
#' @param x A `plotato_figure` object.
#' @param ... Unused additional arguments.
#'
#' @return `format()` and `as.character()` return character scalars; `print()` returns `x` invisibly.
format.plotato_figure <- function(x, ...) {
  dims <- if (!is.na(x$nrows) && !is.na(x$ncols)) {
    sprintf("%dx%d grid", x$nrows, x$ncols)
  } else {
    "composed/loaded"
  }
  dpi_str <- if (!is.na(x$dpi)) sprintf(", dpi=%.0f", x$dpi) else ""
  sprintf("<plotato_figure: %s%s>", dims, dpi_str)
}

#' @rdname format.plotato_figure
print.plotato_figure <- function(x, ...) {
  cat(format(x, ...), "\n", sep = "")
  invisible(x)
}

#' @rdname format.plotato_figure
as.character.plotato_figure <- function(x, ...) {
  plt_to_svg(x)
}
