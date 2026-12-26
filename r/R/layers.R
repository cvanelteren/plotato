#' Add a 2D Line Series to a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x coordinates.
#' @param y Numeric vector of y coordinates (same length as `x`).
#' @param ax 1-based subplot index (default `1L`).
#' @param label Optional legend label.
#' @param color Optional color string (hex, CSS name, or cycle token like `"C0"`).
#' @param linewidth Optional line width in points (`0` for theme default).
#' @param linestyle Optional line style (`"-"`, `"--"`, `"-."`, `":"`).
#' @param marker Optional marker symbol (`"o"`, `"s"`, `"^"`, etc.).
#' @param alpha Optional opacity in `(0, 1]`.
#' @param step Optional step mode (`"pre"`, `"post"`, `"mid"`).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_plot <- function(
  fig,
  x,
  y,
  ax = 1L,
  label = NULL,
  color = NULL,
  linewidth = 0.0,
  linestyle = NULL,
  marker = NULL,
  alpha = 0.0,
  step = NULL
) {
  .Call(
    C_plotato_add_line_styled,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    label,
    color,
    as.numeric(linewidth),
    linestyle,
    marker,
    as.numeric(alpha),
    step
  )
  invisible(fig)
}

#' Add a 2D Scatter Series to a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x coordinates.
#' @param y Numeric vector of y coordinates (same length as `x`).
#' @param ax 1-based subplot index (default `1L`).
#' @param size Marker area in `pt^2` (`0` for theme default).
#' @param label Optional legend label.
#' @param color Optional color string.
#' @param marker Optional marker symbol.
#' @param alpha Optional opacity in `(0, 1]`.
#' @param c Optional numeric vector of scalar values mapped through `cmap`.
#' @param cmap Optional colormap name when `c` is provided.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_scatter <- function(
  fig,
  x,
  y,
  ax = 1L,
  size = 0.0,
  label = NULL,
  color = NULL,
  marker = NULL,
  alpha = 0.0,
  c = NULL,
  cmap = NULL
) {
  .Call(
    C_plotato_add_scatter_styled,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.numeric(size),
    label,
    color,
    marker,
    as.numeric(alpha),
    if (is.null(c)) NULL else as.numeric(c),
    cmap
  )
  invisible(fig)
}

#' Add a Bar Chart Series to a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of bar positions (or character vector of category labels).
#' @param height Numeric vector of bar heights (same length as `x`).
#' @param ax 1-based subplot index (default `1L`).
#' @param width Bar width in data units (`0` for default `0.8`).
#' @param label Optional legend label.
#' @param color Optional fill color string.
#' @param horizontal Logical; draw horizontal bars if `TRUE`.
#' @param bottoms Optional numeric vector of baseline offsets.
#' @param hatch Optional hatch pattern name.
#' @param category_labels Optional character vector of category tick labels.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_bar <- function(
  fig,
  x,
  height,
  ax = 1L,
  width = 0.0,
  label = NULL,
  color = NULL,
  horizontal = FALSE,
  bottoms = NULL,
  hatch = NULL,
  category_labels = NULL
) {
  if (is.character(x) || is.factor(x)) {
    if (is.null(category_labels)) {
      category_labels <- as.character(x)
    }
    x <- seq_along(x)
  }
  .Call(
    C_plotato_add_bar_styled,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(height),
    as.numeric(width),
    label,
    color,
    isTRUE(horizontal),
    if (is.null(bottoms)) NULL else as.numeric(bottoms),
    hatch,
    if (is.null(category_labels)) NULL else as.character(category_labels)
  )
  invisible(fig)
}

#' Add a 1D Histogram Series to a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param values Numeric vector of sample observations.
#' @param ax 1-based subplot index (default `1L`).
#' @param bins Integer bin count (`0L` for automatic binning).
#' @param density Logical; normalize bars to probability density if `TRUE`.
#' @param label Optional legend label.
#' @param color Optional bar color string.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_hist <- function(
  fig,
  values,
  ax = 1L,
  bins = 0L,
  density = FALSE,
  label = NULL,
  color = NULL
) {
  .Call(
    C_plotato_add_hist,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(values),
    as.integer(bins),
    isTRUE(density),
    label,
    color
  )
  invisible(fig)
}

#' Add a 2D Heatmap Series to a Plotato Figure
#'
#' Accepts a standard R numeric matrix and converts from R's column-major
#' storage order to Plotato's row-major layout automatically.
#'
#' @param fig A `plotato_figure` object.
#' @param z Numeric 2D matrix (`nrow(z) x ncol(z)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param cmap Optional colormap name (for example `"Viridis"`, `"Plasma"`, `"Fire"`).
#' @param vmin Optional lower color scale limit (`NaN` for auto).
#' @param vmax Optional upper color scale limit (`NaN` for auto).
#' @param extent Optional numeric vector `c(xmin, xmax, ymin, ymax)`.
#' @param origin_lower Logical; place row 1 at the bottom if `TRUE`.
#' @param interpolation Optional interpolation mode (`"nearest"` or `"bilinear"`).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_heatmap <- function(
  fig,
  z,
  ax = 1L,
  cmap = NULL,
  vmin = NaN,
  vmax = NaN,
  extent = NULL,
  origin_lower = FALSE,
  interpolation = NULL
) {
  if (!is.matrix(z)) {
    z <- as.matrix(z)
  }
  nr <- nrow(z)
  nc <- ncol(z)
  # R matrices are column-major; transpose to row-major for C ABI
  z_rowmajor <- as.numeric(t(z))
  .Call(
    C_plotato_add_heatmap_styled,
    assert_figure(fig),
    resolve_ax(ax),
    z_rowmajor,
    as.integer(nr),
    as.integer(nc),
    cmap,
    as.numeric(vmin),
    as.numeric(vmax),
    if (is.null(extent)) NULL else as.numeric(extent),
    isTRUE(origin_lower),
    interpolation
  )
  invisible(fig)
}

#' Add an Error-Bar Series to a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x coordinates.
#' @param y Numeric vector of y coordinates.
#' @param yerr Optional numeric vector of symmetric y error half-widths.
#' @param ax 1-based subplot index (default `1L`).
#' @param label Optional legend label.
#' @param color Optional color string.
#' @param linewidth Optional line width in points (`0` for default).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_errorbar <- function(
  fig,
  x,
  y,
  yerr = NULL,
  ax = 1L,
  label = NULL,
  color = NULL,
  linewidth = 0.0
) {
  .Call(
    C_plotato_add_errorbar,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    if (is.null(yerr)) NULL else as.numeric(yerr),
    label,
    color,
    as.numeric(linewidth)
  )
  invisible(fig)
}

#' Add a Shaded Ribbon (Fill-Between) Series
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x coordinates.
#' @param y1 Numeric vector of upper/first curve values.
#' @param y2 Optional numeric vector of lower/second curve values (`NULL` fills to `0`).
#' @param ax 1-based subplot index (default `1L`).
#' @param label Optional legend label.
#' @param color Optional fill color string.
#' @param alpha Opacity in `(0, 1]` (`0` for default `0.35`).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_fill_between <- function(
  fig,
  x,
  y1,
  y2 = NULL,
  ax = 1L,
  label = NULL,
  color = NULL,
  alpha = 0.0
) {
  .Call(
    C_plotato_add_fill_between,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y1),
    if (is.null(y2)) NULL else as.numeric(y2),
    label,
    color,
    as.numeric(alpha)
  )
  invisible(fig)
}

#' Add Line or Filled Contours to a Plotato Figure
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x grid coordinates (length `ncol(z)`).
#' @param y Numeric vector of y grid coordinates (length `nrow(z)`).
#' @param z Numeric 2D matrix (`length(y) x length(x)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param levels Optional numeric vector of explicit contour levels.
#' @param n_levels Number of automatic contour levels when `levels` is `NULL`.
#' @param filled Logical; draw filled contours if `TRUE`, contour lines if `FALSE`.
#' @param extend Out-of-range extension mode (`"neither"`, `"min"`, `"max"`, `"both"`).
#' @param cmap Optional colormap name.
#' @param alpha Optional opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_contour <- function(
  fig,
  x,
  y,
  z,
  ax = 1L,
  levels = NULL,
  n_levels = 8L,
  filled = TRUE,
  extend = NULL,
  cmap = NULL,
  alpha = 0.0
) {
  if (!is.matrix(z)) {
    z <- as.matrix(z)
  }
  nr <- nrow(z)
  nc <- ncol(z)
  z_rowmajor <- as.numeric(t(z))
  .Call(
    C_plotato_add_contour,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    z_rowmajor,
    as.integer(nr),
    as.integer(nc),
    if (is.null(levels)) NULL else as.numeric(levels),
    as.integer(n_levels),
    isTRUE(filled),
    extend,
    cmap,
    as.numeric(alpha)
  )
  invisible(fig)
}

#' Add a Text Annotation at Data Coordinates
#'
#' @param fig A `plotato_figure` object.
#' @param text Annotation string.
#' @param x Data x coordinate.
#' @param y Data y coordinate.
#' @param ax 1-based subplot index (default `1L`).
#' @param fontsize Font size in points (`0` for theme default).
#' @param color Optional text color string.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_annotate <- function(fig, text, x, y, ax = 1L, fontsize = 0.0, color = NULL) {
  .Call(
    C_plotato_add_annotation,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(text),
    as.numeric(x),
    as.numeric(y),
    as.numeric(fontsize),
    color
  )
  invisible(fig)
}

#' Format Subplot Titles, Labels, Limits, Scales, and Gridlines
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param title Optional subplot title (`NULL` leaves unchanged, `""` clears).
#' @param xlabel Optional x-axis label.
#' @param ylabel Optional y-axis label.
#' @param xlim Optional length-2 numeric vector `c(xmin, xmax)`.
#' @param ylim Optional length-2 numeric vector `c(ymin, ymax)`.
#' @param xscale Optional x-axis scale (`"linear"`, `"log"`, `"symlog"`, `"logit"`, `"asinh"`).
#' @param yscale Optional y-axis scale.
#' @param grid Optional logical toggle for major gridlines.
#' @param inbounds Optional logical toggle for in-bounds auto-scaling.
#' @param xbounds Optional length-2 numeric vector for Tufte x-spine bounds.
#' @param ybounds Optional length-2 numeric vector for Tufte y-spine bounds.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_format <- function(
  fig,
  ax = 1L,
  title = NULL,
  xlabel = NULL,
  ylabel = NULL,
  xlim = NULL,
  ylim = NULL,
  xscale = NULL,
  yscale = NULL,
  grid = NULL,
  inbounds = NULL,
  xbounds = NULL,
  ybounds = NULL
) {
  ptr <- assert_figure(fig)
  ax0 <- resolve_ax(ax)

  if (!is.null(title) || !is.null(xlabel) || !is.null(ylabel)) {
    .Call(C_plotato_format_axes, ptr, ax0, title, xlabel, ylabel)
  }

  if (!is.null(xlim) || !is.null(ylim)) {
    if (!is.null(xlim) && length(xlim) != 2L) {
      stop("`xlim` must be a numeric vector of length 2.", call. = FALSE)
    }
    if (!is.null(ylim) && length(ylim) != 2L) {
      stop("`ylim` must be a numeric vector of length 2.", call. = FALSE)
    }
    xmin <- if (is.null(xlim)) NaN else as.numeric(xlim[[1L]])
    xmax <- if (is.null(xlim)) NaN else as.numeric(xlim[[2L]])
    ymin <- if (is.null(ylim)) NaN else as.numeric(ylim[[1L]])
    ymax <- if (is.null(ylim)) NaN else as.numeric(ylim[[2L]])
    .Call(C_plotato_set_axes_limits, ptr, ax0, xmin, xmax, ymin, ymax)
  }

  if (!is.null(xbounds) || !is.null(ybounds)) {
    if (!is.null(xbounds) && length(xbounds) != 2L) {
      stop("`xbounds` must be a numeric vector of length 2.", call. = FALSE)
    }
    if (!is.null(ybounds) && length(ybounds) != 2L) {
      stop("`ybounds` must be a numeric vector of length 2.", call. = FALSE)
    }
    xlo <- if (is.null(xbounds)) NaN else as.numeric(xbounds[[1L]])
    xhi <- if (is.null(xbounds)) NaN else as.numeric(xbounds[[2L]])
    ylo <- if (is.null(ybounds)) NaN else as.numeric(ybounds[[1L]])
    yhi <- if (is.null(ybounds)) NaN else as.numeric(ybounds[[2L]])
    .Call(C_plotato_set_axes_spine_bounds, ptr, ax0, xlo, xhi, ylo, yhi)
  }

  if (!is.null(xscale) || !is.null(yscale)) {
    .Call(C_plotato_set_axes_scale, ptr, ax0, xscale, yscale)
  }

  if (!is.null(grid)) {
    .Call(C_plotato_set_axes_grid, ptr, ax0, isTRUE(grid))
  }

  if (!is.null(inbounds)) {
    .Call(C_plotato_set_axes_inbounds, ptr, ax0, isTRUE(inbounds))
  }

  invisible(fig)
}

#' Add a Legend to a Subplot
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param loc Legend placement string (for example `"upper right"`, `"ur"`,
#'   `"lower left"`, `"outer top"`, `"outer bottom"`).
#'
#' @return The modified `plotato_figure`, invisibly.
plt_legend <- function(fig, ax = 1L, loc = "upper right") {
  .Call(C_plotato_add_legend, assert_figure(fig), resolve_ax(ax), loc)
  invisible(fig)
}

#' Add a Colorbar Attached to a Subplot
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param side Placement side (`"right"`, `"left"`, `"top"`, or `"bottom"`).
#' @param cmap Optional colormap name.
#' @param vmin Lower color scale bound.
#' @param vmax Upper color scale bound.
#' @param label Optional colorbar axis label.
#'
#' @return The modified `plotato_figure`, invisibly.
plt_colorbar <- function(
  fig,
  ax = 1L,
  side = "right",
  cmap = "Viridis",
  vmin = 0.0,
  vmax = 1.0,
  label = NULL
) {
  .Call(
    C_plotato_add_colorbar,
    assert_figure(fig),
    resolve_ax(ax),
    side,
    cmap,
    as.numeric(vmin),
    as.numeric(vmax),
    label
  )
  invisible(fig)
}
