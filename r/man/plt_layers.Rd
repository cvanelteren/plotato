\name{plt_plot}
\alias{plt_plot}
\alias{plt_scatter}
\alias{plt_bar}
\alias{plt_hist}
\alias{plt_heatmap}
\alias{plt_imshow}
\alias{plt_pcolormesh}
\alias{plt_errorbar}
\alias{plt_fill_between}
\alias{plt_contour}
\alias{plt_contourf}
\alias{plt_axhline}
\alias{plt_axvline}
\alias{plt_annotate}
\title{Add Data Series, Reference Lines, and Annotations to a Plotato Figure}
\description{
Pipe-friendly functions for adding 1D and 2D scientific series, reference lines,
and text annotations onto a subplot (1-based \code{ax} indexing).
}
\usage{
plt_plot(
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
)

plt_scatter(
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
)

plt_bar(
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
)

plt_hist(
  fig,
  values,
  ax = 1L,
  bins = 0L,
  density = FALSE,
  label = NULL,
  color = NULL
)

plt_heatmap(
  fig,
  z,
  ax = 1L,
  cmap = NULL,
  vmin = NaN,
  vmax = NaN,
  extent = NULL,
  origin_lower = FALSE,
  interpolation = NULL
)

plt_imshow(
  fig,
  z,
  ax = 1L,
  cmap = NULL,
  vmin = NaN,
  vmax = NaN,
  extent = NULL,
  origin_lower = FALSE,
  interpolation = "nearest"
)

plt_pcolormesh(
  fig,
  x,
  y = NULL,
  z = NULL,
  ax = 1L,
  cmap = NULL,
  vmin = NaN,
  vmax = NaN,
  interpolation = "nearest"
)

plt_errorbar(
  fig,
  x,
  y,
  yerr = NULL,
  ax = 1L,
  label = NULL,
  color = NULL,
  linewidth = 0.0
)

plt_fill_between(
  fig,
  x,
  y1,
  y2 = NULL,
  ax = 1L,
  label = NULL,
  color = NULL,
  alpha = 0.0
)

plt_contour(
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
)

plt_contourf(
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
)

plt_axhline(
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
)

plt_axvline(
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
)

plt_annotate(fig, text, x, y, ax = 1L, fontsize = 0.0, color = NULL)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{x}{Numeric vector of x coordinates (or matrix for \code{plt_pcolormesh}, or scalar x intercept for \code{plt_axvline}).}
\item{y}{Numeric vector of y coordinates (or scalar y intercept for \code{plt_axhline}).}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{label}{Optional legend label.}
\item{color}{Optional color string (hex, CSS/R name, or cycle token like \code{"C0"}).}
\item{linewidth}{Optional line width in points (\code{0} for theme default).}
\item{linestyle}{Optional line style (\code{"-"}, \code{"--"}, \code{"-."}, \code{":"}).}
\item{marker}{Optional marker symbol.}
\item{alpha}{Optional opacity in \code{(0, 1]} (\code{0} for default).}
\item{step}{Optional step interpolation mode (\code{"pre"}, \code{"post"}, \code{"mid"}).}
\item{size}{Marker area in \code{pt^2} (\code{0} for theme default).}
\item{c}{Optional numeric scalar values mapped through \code{cmap}.}
\item{cmap}{Optional colormap name (for example \code{"Viridis"}, \code{"Plasma"}, \code{"Fire"}).}
\item{height}{Numeric vector of bar heights.}
\item{width}{Bar width in data units (\code{0} for default \code{0.8}).}
\item{horizontal}{Logical; draw horizontal bars if \code{TRUE}.}
\item{bottoms}{Optional numeric vector of bar baseline offsets.}
\item{hatch}{Optional hatch pattern name.}
\item{category_labels}{Optional character vector of category tick labels.}
\item{values}{Numeric vector of sample values for \code{plt_hist}.}
\item{bins}{Integer bin count (\code{0L} for automatic bin selection).}
\item{density}{Logical; normalize histogram to probability density if \code{TRUE}.}
\item{z}{Numeric 2D matrix (\code{nrow(z) x ncol(z)}).}
\item{vmin}{Lower colormap bound (\code{NaN} for automatic scaling).}
\item{vmax}{Upper colormap bound (\code{NaN} for automatic scaling).}
\item{extent}{Optional length-4 numeric vector \code{c(xmin, xmax, ymin, ymax)}.}
\item{origin_lower}{Logical; place row 1 at the bottom if \code{TRUE}.}
\item{interpolation}{Optional interpolation mode (\code{"nearest"} or \code{"bilinear"}).}
\item{yerr}{Optional numeric vector of symmetric y error half-widths.}
\item{y1}{Numeric vector of upper/first curve values.}
\item{y2}{Optional numeric vector of lower/second curve values (\code{NULL} fills to \code{0}).}
\item{levels}{Optional numeric vector of explicit contour levels.}
\item{n_levels}{Number of automatic contour levels when \code{levels} is \code{NULL}.}
\item{filled}{Logical; draw filled contours if \code{TRUE}, contour lines if \code{FALSE}.}
\item{extend}{Out-of-range extension mode (\code{"neither"}, \code{"min"}, \code{"max"}, \code{"both"}).}
\item{xmin, xmax}{Axes-fraction horizontal bounds in \code{[0, 1]} for \code{plt_axhline}.}
\item{ymin, ymax}{Axes-fraction vertical bounds in \code{[0, 1]} for \code{plt_axvline}.}
\item{text}{Annotation text string.}
\item{fontsize}{Font size in points (\code{0} for theme default).}
}
\value{
The modified \code{plotato_figure} object, invisibly.
}
\examples{
\dontrun{
x <- seq(0, 2 * pi, length.out = 50)
fig <- plotato_figure() |>
  plt_plot(x, sin(x), label = "sin", color = "#1d4e89", linewidth = 1.6) |>
  plt_axhline(0.0, linestyle = "--")
}
}
