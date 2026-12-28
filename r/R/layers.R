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
#' @examples
#' t_ms <- seq(0, 12, length.out = 120)
#' signal <- exp(-0.22 * t_ms) * sin(2.4 * t_ms)
#' envelope <- exp(-0.22 * t_ms)
#' fig <- plotato_figure(width = 5.8, height = 3.5) |>
#'   plt_plot(t_ms, signal, color = "#1b6ca8", linewidth = 1.6, label = "Underdamped") |>
#'   plt_plot(t_ms, envelope, color = "#c0392b", linestyle = "--", alpha = 0.8, label = "Envelope") |>
#'   plt_format(title = "RLC Circuit Transient", xlabel = "Time (ms)", ylabel = "Current (mA)") |>
#'   plt_legend(loc = "upper right")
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
#' @examples
#' temp_k <- c(3200, 4100, 5200, 5778, 6800, 8400, 11200, 18500)
#' lum_log <- c(-1.8, -0.9, -0.2, 0.0, 0.7, 1.4, 2.3, 3.6)
#' fig <- plotato_figure(width = 5.8, height = 3.8) |>
#'   plt_scatter(temp_k, lum_log, size = 44, c = temp_k, cmap = "Plasma", alpha = 0.9, label = "Stars") |>
#'   plt_series_colorbar(label = "Effective T (K)") |>
#'   plt_format(title = "Main Sequence Sample", xlabel = "Temperature (K)", ylabel = "log10(L / L_sun)")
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
#' @examples
#' solvents <- c("Hexane", "Toluene", "THF", "EtOH", "DMSO")
#' yields <- c(68.4, 74.2, 81.9, 88.5, 92.1)
#' fig <- plotato_figure(width = 5.8, height = 3.5) |>
#'   plt_bar(solvents, yields, width = 0.65, color = "#2b5b84", label = "Isolated yield") |>
#'   plt_format(title = "Solvent Screening", xlabel = "Solvent", ylabel = "Yield (%)")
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
#' @examples
#' idx <- seq_len(240)
#' energies <- 511.0 + 12.0 * sin(0.7 * idx) + 4.5 * cos(1.9 * idx)
#' fig <- plotato_figure(width = 5.6, height = 3.4) |>
#'   plt_hist(energies, bins = 24L, density = TRUE, color = "#1b9e77", label = "511 keV") |>
#'   plt_format(title = "Positron Annihilation Line", xlabel = "Energy (keV)", ylabel = "Density") |>
#'   plt_legend(loc = "upper right")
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
#' @examples
#' xs <- seq(-3, 3, length.out = 40)
#' ys <- seq(-2.5, 2.5, length.out = 36)
#' field <- outer(ys, xs, function(y, x) exp(-(x^2 + y^2)) * cos(2 * x))
#' fig <- plotato_figure(width = 5.8, height = 4.2) |>
#'   plt_heatmap(field, cmap = "RdBu_r", vmin = -1, vmax = 1, extent = c(-3, 3, -2.5, 2.5), origin_lower = TRUE) |>
#'   plt_series_colorbar(label = "Amplitude (AU)") |>
#'   plt_format(title = "Gabor Wave Packet", xlabel = "x (mm)", ylabel = "y (mm)")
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
#' @examples
#' conc <- c(0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
#' rate <- c(0.18, 0.31, 0.52, 0.71, 0.85, 0.93)
#' sem <- c(0.02, 0.03, 0.04, 0.04, 0.03, 0.02)
#' fig <- plotato_figure(width = 5.6, height = 3.5) |>
#'   plt_errorbar(conc, rate, yerr = sem, color = "#2b5b84", linewidth = 1.4, label = "Velocity") |>
#'   plt_format(title = "Michaelis-Menten Kinetics", xlabel = "Substrate [S] (mM)", ylabel = "Rate (umol/min)") |>
#'   plt_legend(loc = "lower right")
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
#' @examples
#' day <- seq(0, 12, length.out = 100)
#' mean_bio <- 2.0 * (1 - exp(-0.3 * day))
#' ci <- 0.12 + 0.02 * day
#' fig <- plotato_figure(width = 5.8, height = 3.5) |>
#'   plt_fill_between(day, mean_bio - ci, mean_bio + ci, color = "#1b6ca8", alpha = 0.25, label = "95% CI") |>
#'   plt_plot(day, mean_bio, color = "#1b6ca8", linewidth = 1.8, label = "Posterior mean") |>
#'   plt_format(title = "Biomass Growth Envelope", xlabel = "Day", ylabel = "Biomass (g/L)") |>
#'   plt_legend(loc = "lower right")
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
#' @examples
#' xs <- seq(-2.5, 2.5, length.out = 48)
#' ys <- seq(-2.0, 2.0, length.out = 42)
#' psi <- outer(ys, xs, function(y, x) x^2 - y^2 + 0.3 * sin(3 * x))
#' fig <- plotato_figure(width = 5.6, height = 4.2) |>
#'   plt_contour(xs, ys, psi, n_levels = 12L, filled = FALSE, cmap = "Viridis") |>
#'   plt_format(title = "Streamfunction Isolines", xlabel = "x (m)", ylabel = "y (m)")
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
#' @examples
#' wl <- seq(400, 700, length.out = 180)
#' spec <- exp(-((wl - 532) / 14)^2)
#' fig <- plotato_figure(width = 5.6, height = 3.4) |>
#'   plt_plot(wl, spec, color = "#1b9e77", label = "Emission") |>
#'   plt_annotate("532 nm Nd:YAG peak", x = 545, y = 0.92, fontsize = 9.5, color = "#1b9e77") |>
#'   plt_format(title = "Laser Fluorescence Spectrum", xlabel = "Wavelength (nm)", ylabel = "Intensity (AU)")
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
#' @examples
#' freq <- 10^seq(0, 4, length.out = 120)
#' gain_db <- -10 * log10(1 + (freq / 120)^2)
#' fig <- plotato_figure(width = 5.6, height = 3.4) |>
#'   plt_plot(freq, gain_db, color = "#2b5b84", label = "RC filter") |>
#'   plt_format(
#'     title = "Low-Pass Bode Magnitude",
#'     xlabel = "Frequency (Hz)",
#'     ylabel = "Gain (dB)",
#'     xscale = "log",
#'     ylim = c(-40, 2),
#'     grid = TRUE
#'   )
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
#' @examples
#' t_min <- seq(0, 10, length.out = 90)
#' fig <- plotato_figure(width = 5.8, height = 3.5) |>
#'   plt_plot(t_min, exp(-0.25 * t_min), color = "#1b6ca8", label = "Catalyst A") |>
#'   plt_plot(t_min, exp(-0.55 * t_min), color = "#d95f02", label = "Catalyst B") |>
#'   plt_format(title = "First-Order Kinetics", xlabel = "Time (min)", ylabel = "Remaining fraction") |>
#'   plt_legend(loc = "upper right")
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
#' @examples
#' xs <- seq(-2, 2, length.out = 30)
#' grid <- outer(xs, xs, function(y, x) sin(1.5 * x) * cos(1.5 * y))
#' fig <- plotato_figure(width = 5.6, height = 4.0) |>
#'   plt_heatmap(grid, cmap = "RdBu_r", vmin = -1, vmax = 1) |>
#'   plt_colorbar(side = "right", cmap = "RdBu_r", vmin = -1, vmax = 1, label = "Vorticity (1/s)") |>
#'   plt_format(title = "2D Shear Field", xlabel = "Grid X", ylabel = "Grid Y")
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

#' Add Filled Contour Bands to a Plotato Figure
#'
#' Convenience wrapper around `plt_contour(..., filled = TRUE)` rendering
#' shaded iso-value bands for a 2D scalar field `z` defined on `(x, y)`.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x grid coordinates (length `ncol(z)`).
#' @param y Numeric vector of y grid coordinates (length `nrow(z)`).
#' @param z Numeric 2D matrix (`length(y) x length(x)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param levels Optional numeric vector of explicit contour levels.
#' @param n_levels Number of automatic contour levels when `levels` is `NULL`.
#' @param extend Out-of-range extension mode (`"neither"`, `"min"`, `"max"`, `"both"`).
#' @param cmap Optional colormap name.
#' @param alpha Optional opacity in `(0, 1]`.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' xs <- seq(-3, 3, length.out = 55)
#' ys <- seq(-2.5, 2.5, length.out = 45)
#' pot <- outer(ys, xs, function(y, x) exp(-0.5 * ((x - 0.8)^2 + y^2)) - 0.8 * exp(-0.6 * ((x + 0.9)^2 + y^2)))
#' fig <- plotato_figure(width = 5.8, height = 4.2) |>
#'   plt_contourf(xs, ys, pot, n_levels = 14L, extend = "both", cmap = "RdBu_r") |>
#'   plt_series_colorbar(label = "Potential (V)") |>
#'   plt_format(title = "Electric Dipole Potential", xlabel = "x (cm)", ylabel = "y (cm)")
plt_contourf <- function(
  fig,
  x,
  y,
  z,
  ax = 1L,
  levels = NULL,
  n_levels = 8L,
  extend = NULL,
  cmap = NULL,
  alpha = 0.0
) {
  plt_contour(
    fig,
    x = x,
    y = y,
    z = z,
    ax = ax,
    levels = levels,
    n_levels = n_levels,
    filled = TRUE,
    extend = extend,
    cmap = cmap,
    alpha = alpha
  )
}

#' Display a 2D Raster Image Matrix on a Plotato Figure
#'
#' Renders a 2D matrix `z` as an uninterpolated or bilinearly interpolated
#' image heatmap, defaulting to top-down image orientation (`origin_lower = FALSE`).
#'
#' @param fig A `plotato_figure` object.
#' @param z Numeric 2D matrix (`nrow(z) x ncol(z)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param cmap Optional colormap name.
#' @param vmin Optional lower color scale limit (`NaN` for auto).
#' @param vmax Optional upper color scale limit (`NaN` for auto).
#' @param extent Optional length-4 numeric vector `c(xmin, xmax, ymin, ymax)`.
#' @param origin_lower Logical; place row 1 at the bottom if `TRUE`.
#' @param interpolation Optional interpolation mode (`"nearest"` or `"bilinear"`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' coords <- seq(-2, 2, length.out = 36)
#' psf <- outer(coords, coords, function(y, x) exp(-1.8 * (x^2 + y^2)))
#' fig <- plotato_figure(width = 5.2, height = 4.2) |>
#'   plt_imshow(psf, cmap = "Inferno", interpolation = "bilinear") |>
#'   plt_series_colorbar(label = "Photon count") |>
#'   plt_format(title = "Microscope Point-Spread Function", xlabel = "Pixel X", ylabel = "Pixel Y")
plt_imshow <- function(
  fig,
  z,
  ax = 1L,
  cmap = NULL,
  vmin = NaN,
  vmax = NaN,
  extent = NULL,
  origin_lower = FALSE,
  interpolation = "nearest"
) {
  plt_heatmap(
    fig,
    z = z,
    ax = ax,
    cmap = cmap,
    vmin = vmin,
    vmax = vmax,
    extent = extent,
    origin_lower = origin_lower,
    interpolation = interpolation
  )
}

#' Add a Pseudocolor Grid Mesh to a Plotato Figure
#'
#' Maps a 2D scalar array `z` over coordinate vectors `(x, y)` (or a matrix
#' alone as `x`) with bottom-up origin (`origin_lower = TRUE`).
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of x coordinates, or a 2D matrix when `y` and `z` are omitted.
#' @param y Optional numeric vector of y coordinates.
#' @param z Optional numeric 2D scalar matrix (`length(y) x length(x)`).
#' @param ax 1-based subplot index (default `1L`).
#' @param cmap Optional colormap name.
#' @param vmin Optional lower color scale limit (`NaN` for auto).
#' @param vmax Optional upper color scale limit (`NaN` for auto).
#' @param interpolation Optional interpolation mode (`"nearest"` or `"bilinear"`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' freq <- seq(0, 50, length.out = 32)
#' time_s <- seq(0, 4, length.out = 40)
#' spec <- outer(freq, time_s, function(f, t) exp(-((f - 18 - 6 * sin(t)) / 5)^2))
#' fig <- plotato_figure(width = 6.0, height = 3.8) |>
#'   plt_pcolormesh(time_s, freq, spec, cmap = "Magma") |>
#'   plt_series_colorbar(label = "Power (dB)") |>
#'   plt_format(title = "Chirp Spectrogram", xlabel = "Time (s)", ylabel = "Frequency (Hz)")
plt_pcolormesh <- function(
  fig,
  x,
  y = NULL,
  z = NULL,
  ax = 1L,
  cmap = NULL,
  vmin = NaN,
  vmax = NaN,
  interpolation = "nearest"
) {
  if (is.null(z) && is.null(y)) {
    z <- x
    x <- NULL
  }
  if (!is.matrix(z)) {
    z <- as.matrix(z)
  }
  ext <- NULL
  if (!is.null(x) && !is.null(y)) {
    xr <- range(as.numeric(x), na.rm = TRUE)
    yr <- range(as.numeric(y), na.rm = TRUE)
    ext <- c(xr[[1L]], xr[[2L]], yr[[1L]], yr[[2L]])
  }
  plt_heatmap(
    fig,
    z = z,
    ax = ax,
    cmap = cmap,
    vmin = vmin,
    vmax = vmax,
    extent = ext,
    origin_lower = TRUE,
    interpolation = interpolation
  )
}

# Internal helper: convert R color name/hex into Plotato RGBA list
plotato_parse_color_rgba <- function(color, alpha = 1.0) {
  rgb_mat <- grDevices::col2rgb(color, alpha = TRUE)
  a <- as.numeric(rgb_mat[4L, 1L]) / 255.0
  if (!is.null(alpha) && is.finite(alpha) && alpha > 0 && alpha < 1) {
    a <- a * as.numeric(alpha)
  }
  list(
    r = as.numeric(rgb_mat[1L, 1L]) / 255.0,
    g = as.numeric(rgb_mat[2L, 1L]) / 255.0,
    b = as.numeric(rgb_mat[3L, 1L]) / 255.0,
    a = a
  )
}

plotato_parse_linestyle <- function(linestyle) {
  if (is.null(linestyle)) return("Solid")
  ls <- tolower(trimws(as.character(linestyle)))
  switch(
    ls,
    "-" = "Solid",
    "solid" = "Solid",
    "--" = "Dashed",
    "dashed" = "Dashed",
    ":" = "Dotted",
    "dotted" = "Dotted",
    "-." = "DashDot",
    "dashdot" = "DashDot",
    "none" = "None",
    "Solid"
  )
}

#' Add a Horizontal Reference Line Across a Subplot
#'
#' Draws a horizontal guide line at data coordinate `y` spanning axes-fraction
#' interval `[xmin, xmax]`.
#'
#' @param fig A `plotato_figure` object.
#' @param y Data y-coordinate for the horizontal reference line.
#' @param ax 1-based subplot index (default `1L`).
#' @param xmin Lower axes-fraction x bound in `[0, 1]`.
#' @param xmax Upper axes-fraction x bound in `[0, 1]`.
#' @param color Line color string (hex or R color name).
#' @param linewidth Line width in points.
#' @param linestyle Line style (`"-"`, `"--"`, `":"`, `"-."`).
#' @param alpha Line opacity in `(0, 1]`.
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' days <- seq(1, 30)
#' temp <- 19.5 + 3.2 * sin(days / 5)
#' fig <- plotato_figure(width = 5.8, height = 3.4) |>
#'   plt_plot(days, temp, color = "#1b6ca8", label = "Daily mean") |>
#'   plt_axhline(20.0, color = "#c0392b", linestyle = "--", linewidth = 1.2, label = "Target 20 C") |>
#'   plt_format(title = "Greenhouse Climate Control", xlabel = "Day", ylabel = "Temperature (deg C)") |>
#'   plt_legend(loc = "upper right")
plt_axhline <- function(
  fig,
  y,
  ax = 1L,
  xmin = 0.0,
  xmax = 1.0,
  color = "#666666",
  linewidth = 1.0,
  linestyle = "--",
  alpha = 1.0,
  label = NULL
) {
  ax0 <- resolve_ax(ax)
  patch_obj <- list(
    list(
      op = "add",
      path = sprintf("/axes/%d/patches/-", ax0),
      value = list(
        HLine = list(
          y = as.numeric(y),
          xmin_frac = as.numeric(xmin),
          xmax_frac = as.numeric(xmax),
          color = plotato_parse_color_rgba(color, 1.0),
          linewidth = as.numeric(linewidth),
          linestyle = plotato_parse_linestyle(linestyle),
          alpha = as.numeric(alpha),
          label = if (is.null(label)) NULL else as.character(label)
        )
      )
    )
  )
  plt_apply_patch(fig, plotato_to_json(patch_obj, auto_unbox = TRUE))
}

#' Add a Vertical Reference Line Across a Subplot
#'
#' Draws a vertical guide line at data coordinate `x` spanning axes-fraction
#' interval `[ymin, ymax]`.
#'
#' @param fig A `plotato_figure` object.
#' @param x Data x-coordinate for the vertical reference line.
#' @param ax 1-based subplot index (default `1L`).
#' @param ymin Lower axes-fraction y bound in `[0, 1]`.
#' @param ymax Upper axes-fraction y bound in `[0, 1]`.
#' @param color Line color string (hex or R color name).
#' @param linewidth Line width in points.
#' @param linestyle Line style (`"-"`, `"--"`, `":"`, `"-."`).
#' @param alpha Line opacity in `(0, 1]`.
#' @param label Optional legend label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' t_sec <- seq(-2, 10, length.out = 100)
#' resp <- ifelse(t_sec < 0, 0.05, 1.0 - exp(-0.5 * t_sec))
#' fig <- plotato_figure(width = 5.8, height = 3.4) |>
#'   plt_plot(t_sec, resp, color = "#2b5b84", label = "Step response") |>
#'   plt_axvline(0.0, color = "#d95f02", linestyle = "--", linewidth = 1.2, label = "Stimulus onset") |>
#'   plt_format(title = "Evoked Response", xlabel = "Time (s)", ylabel = "Normalized signal") |>
#'   plt_legend(loc = "lower right")
plt_axvline <- function(
  fig,
  x,
  ax = 1L,
  ymin = 0.0,
  ymax = 1.0,
  color = "#666666",
  linewidth = 1.0,
  linestyle = "--",
  alpha = 1.0,
  label = NULL
) {
  ax0 <- resolve_ax(ax)
  patch_obj <- list(
    list(
      op = "add",
      path = sprintf("/axes/%d/patches/-", ax0),
      value = list(
        VLine = list(
          x = as.numeric(x),
          ymin_frac = as.numeric(ymin),
          ymax_frac = as.numeric(ymax),
          color = plotato_parse_color_rgba(color, 1.0),
          linewidth = as.numeric(linewidth),
          linestyle = plotato_parse_linestyle(linestyle),
          alpha = as.numeric(alpha),
          label = if (is.null(label)) NULL else as.character(label)
        )
      )
    )
  )
  plt_apply_patch(fig, plotato_to_json(patch_obj, auto_unbox = TRUE))
}

#' Configure Date/Time Axis Tick Formatting
#'
#' Applies a strftime-style date/time tick formatter and optional UTC timezone
#' offset to the X or Y axis of a subplot holding Unix-second timestamps.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param axis Axis to format: `"x"` or `"y"`.
#' @param fmt Optional strftime format string (`NULL` for adaptive concise format).
#' @param tz_offset_secs UTC offset in seconds (default `0L`).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' dates <- seq(as.POSIXct("2025-01-01", tz = "UTC"), by = "1 week", length.out = 40)
#' anomaly <- 0.7 * sin(seq_along(dates) * 2 * pi / 52)
#' fig <- plotato_figure(width = 6.2, height = 3.4) |>
#'   plt_plot(as.numeric(dates), anomaly, color = "#1b6ca8") |>
#'   plt_format(title = "Weekly SST Anomaly", xlabel = "Date", ylabel = "Anomaly (deg C)", xscale = "datetime") |>
#'   plt_date_format(axis = "x", fmt = "%b %Y")
plt_date_format <- function(fig, ax = 1L, axis = c("x", "y"), fmt = NULL, tz_offset_secs = 0L) {
  axis <- match.arg(axis)
  axis_code <- if (identical(axis, "x")) 0L else 1L
  .Call(
    C_plotato_set_axes_date_format,
    assert_figure(fig),
    resolve_ax(ax),
    axis_code,
    fmt,
    as.integer(tz_offset_secs)
  )
  invisible(fig)
}

#' Attach a Mappable-Synced Series Colorbar
#'
#' Automatically derives colormap, `vmin`, `vmax`, and contour extension arrows
#' from a colormapped series already plotted on subplot `ax`.
#'
#' @param fig A `plotato_figure` object.
#' @param ax 1-based subplot index (default `1L`).
#' @param series_idx 1-based series index, or `NULL` / `-1L` for the most recent colormapped series.
#' @param side Colorbar placement side (`"right"`, `"left"`, `"top"`, `"bottom"`).
#' @param label Optional colorbar label.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' xs <- seq(-2, 2, length.out = 36)
#' z <- outer(xs, xs, function(y, x) exp(-(x^2 + y^2)))
#' fig <- plotato_figure(width = 5.6, height = 4.0) |>
#'   plt_contourf(xs, xs, z, n_levels = 12L, cmap = "Inferno") |>
#'   plt_series_colorbar(side = "right", label = "Intensity (W/m^2)") |>
#'   plt_format(title = "Gaussian Beam Profile", xlabel = "x (mm)", ylabel = "y (mm)")
plt_series_colorbar <- function(fig, ax = 1L, series_idx = NULL, side = "right", label = NULL) {
  sidx <- if (is.null(series_idx)) {
    -1L
  } else {
    s <- as.integer(series_idx)
    if (is.na(s) || s < 0L) -1L else s - 1L
  }
  .Call(
    C_plotato_add_series_colorbar,
    assert_figure(fig),
    resolve_ax(ax),
    sidx,
    side,
    label
  )
  invisible(fig)
}

#' Add a Rounded Editorial Callout Card to a Subplot
#'
#' Places a styled callout annotation card with optional title, body text, and
#' accent bar at data coordinates `(x, y)` with dimensions `(width, height)`.
#'
#' @param fig A `plotato_figure` object.
#' @param x Card lower-left anchor x coordinate in data units.
#' @param y Card lower-left anchor y coordinate in data units.
#' @param width Card width in data units.
#' @param height Card height in data units.
#' @param ax 1-based subplot index (default `1L`).
#' @param title Optional bold card title.
#' @param body Optional body text displayed inside the card.
#' @param accent Optional accent bar color string.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' years <- 2015:2025
#' cap_gw <- c(42, 51, 64, 79, 96, 118, 148, 185, 232, 286, 348)
#' fig <- plotato_figure(width = 6.0, height = 3.6) |>
#'   plt_plot(years, cap_gw, color = "#1b9e77", linewidth = 2.0) |>
#'   plt_card(2016, 210, 4.2, 95, title = "Grid Milestone", body = "8.3x solar growth", accent = "#1b9e77") |>
#'   plt_format(title = "Installed Solar Capacity", xlabel = "Year", ylabel = "Capacity (GW)")
plt_card <- function(
  fig,
  x,
  y,
  width,
  height,
  ax = 1L,
  title = NULL,
  body = NULL,
  accent = NULL
) {
  .Call(
    C_plotato_add_card,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.numeric(width),
    as.numeric(height),
    title,
    body,
    accent
  )
  invisible(fig)
}

#' Place Non-Overlapping Point Labels with Collision Avoidance
#'
#' Runs Plotato's deterministic pure-Rust bounding-box relaxation solver to
#' reposition dense point labels cleanly with optional leader arrows.
#'
#' @param fig A `plotato_figure` object.
#' @param x Numeric vector of label anchor x coordinates.
#' @param y Numeric vector of label anchor y coordinates.
#' @param labels Character vector of point labels to place without collisions.
#' @param ax 1-based subplot index (default `1L`).
#' @param obstacle_x Optional numeric vector of unlabeled obstacle x coordinates.
#' @param obstacle_y Optional numeric vector of unlabeled obstacle y coordinates.
#' @param pad_pt Label-to-label padding in points (`NaN` for default).
#' @param point_pad_pt Label-to-point padding in points (`NaN` for default).
#' @param max_iter Maximum solver iterations (`0L` for default).
#' @param draw_arrows Logical; draw leader arrows for displaced labels.
#' @param arrow_color Optional leader arrow color.
#' @param arrow_width Optional leader arrow line width in points.
#' @param min_arrow_len_pt Minimum displacement in points before drawing an arrow.
#' @param font_size Optional font size in points.
#' @param text_color Optional text color string.
#' @param bold Logical; render labels in bold.
#' @param clamp_to_box Logical; keep labels within the axes box.
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' lfc <- c(-2.8, -2.4, -2.1, 1.9, 2.3, 2.5, 3.1)
#' neglogp <- c(6.2, 5.9, 5.7, 4.8, 5.2, 5.4, 7.8)
#' genes <- c("BRCA1", "TP53", "RB1", "MYC", "EGFR", "KRAS", "CDK2")
#' fig <- plotato_figure(width = 5.8, height = 4.0) |>
#'   plt_scatter(lfc, neglogp, size = 34, color = "#c0392b") |>
#'   plt_adjust_text(lfc, neglogp, genes, pad_pt = 3.0, draw_arrows = TRUE, bold = TRUE) |>
#'   plt_format(title = "Top Significant Genes", xlabel = "log2(fold change)", ylabel = "-log10(p-value)")
plt_adjust_text <- function(
  fig,
  x,
  y,
  labels,
  ax = 1L,
  obstacle_x = NULL,
  obstacle_y = NULL,
  pad_pt = NaN,
  point_pad_pt = NaN,
  max_iter = 0L,
  draw_arrows = TRUE,
  arrow_color = NULL,
  arrow_width = NaN,
  min_arrow_len_pt = NaN,
  font_size = NaN,
  text_color = NULL,
  bold = FALSE,
  clamp_to_box = TRUE
) {
  .Call(
    C_plotato_add_adjusted_labels,
    assert_figure(fig),
    resolve_ax(ax),
    as.numeric(x),
    as.numeric(y),
    as.character(labels),
    if (is.null(obstacle_x)) NULL else as.numeric(obstacle_x),
    if (is.null(obstacle_y)) NULL else as.numeric(obstacle_y),
    as.numeric(pad_pt),
    as.numeric(point_pad_pt),
    as.integer(max_iter),
    isTRUE(draw_arrows),
    arrow_color,
    as.numeric(arrow_width),
    as.numeric(min_arrow_len_pt),
    as.numeric(font_size),
    text_color,
    isTRUE(bold),
    isTRUE(clamp_to_box)
  )
  invisible(fig)
}

#' Add a Custom DisplayList JSON Layer
#'
#' Attach a serialized `DisplayList` JSON payload to a subplot so custom
#' recipes render identically across SVG, PDF, Typst, CPU/WGPU raster, and HTML.
#'
#' @param fig A `plotato_figure` object.
#' @param display_list_json Length-1 character string containing a JSON
#'   `DisplayList` payload (for example `'{"commands":[...]}'`).
#' @param ax 1-based subplot index (default `1L`).
#' @param label Optional legend label string.
#' @param legend_color Optional hex or CSS legend swatch color string.
#' @param zorder Optional numeric/integer drawing z-order (`NULL` for insertion order).
#'
#' @return The modified `plotato_figure`, invisibly.
#' @examples
#' dl <- paste0(
#'   '{"commands":[{"Rect":{"rect":{"x":1.0,"y":1.0,"width":3.0,"height":2.0},',
#'   '"fill":{"color":{"r":0.15,"g":0.39,"b":0.92,"a":1.0},"alpha":0.85},',
#'   '"stroke":{"color":{"r":0.1,"g":0.1,"b":0.1,"a":1.0},"width_pt":1.0}}}]}'
#' )
#' fig <- plotato_figure(width = 5.5, height = 3.6) |>
#'   plt_plot(c(0, 5), c(0, 4), label = "Baseline") |>
#'   plt_display_list_json(dl, label = "Custom Recipe", legend_color = "#2563eb") |>
#'   plt_legend(loc = "upper right")
plt_display_list_json <- function(
  fig,
  display_list_json,
  ax = 1L,
  label = NULL,
  legend_color = NULL,
  zorder = NULL
) {
  .Call(
    C_plotato_add_display_list_json,
    assert_figure(fig),
    resolve_ax(ax),
    as.character(display_list_json)[1L],
    label,
    legend_color,
    if (is.null(zorder)) NULL else as.numeric(zorder)[1L]
  )
  invisible(fig)
}
