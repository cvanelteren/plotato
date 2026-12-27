\name{plt_layers_2d}
\alias{plt_heatmap}
\alias{plt_imshow}
\alias{plt_pcolormesh}
\alias{plt_contour}
\alias{plt_contourf}
\title{2D Matrix and Scalar Field Layers (Heatmaps, Images, Pcolormesh, Contours)}
\description{
Visualize 2D gridded scientific fields on a \code{plotato_figure} using heatmaps, raster image displays, coordinate-mapped pseudocolor meshes, isoline contours, and filled contour bands with automatic column-major to row-major matrix transposition.
}
\usage{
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
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{z}{Numeric 2D matrix (\code{nrow(z) x ncol(z)}).}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{cmap}{Optional colormap name (for example \code{"Viridis"}, \code{"Plasma"}, \code{"Fire"}).}
\item{vmin}{Optional lower color scale limit (\code{NaN} for auto).}
\item{vmax}{Optional upper color scale limit (\code{NaN} for auto).}
\item{extent}{Optional numeric vector \code{c(xmin, xmax, ymin, ymax)}.}
\item{origin_lower}{Logical; place row 1 at the bottom if \code{TRUE}.}
\item{interpolation}{Optional interpolation mode (\code{"nearest"} or \code{"bilinear"}).}
\item{x}{Numeric vector of x coordinates, or a 2D matrix when \code{y} and \code{z} are omitted.}
\item{y}{Optional numeric vector of y coordinates.}
\item{levels}{Optional numeric vector of explicit contour levels.}
\item{n_levels}{Number of automatic contour levels when \code{levels} is \code{NULL}.}
\item{filled}{Logical; draw filled contours if \code{TRUE}, contour lines if \code{FALSE}.}
\item{extend}{Out-of-range extension mode (\code{"neither"}, \code{"min"}, \code{"max"}, \code{"both"}).}
\item{alpha}{Optional opacity in \code{(0, 1]}.}
}
\value{
Each 2D layer function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
xs <- seq(-3, 3, length.out = 48)
ys <- seq(-2.5, 2.5, length.out = 42)
gabor <- outer(ys, xs, function(y, x) exp(-0.45 * (x^2 + y^2)) * cos(2.0 * x))
dipole <- outer(ys, xs,
  function(y,
  x) exp(-0.5 * ((x - 0.9)^2 + y^2)) - 0.8 * exp(-0.5 * ((x + 0.9)^2 + y^2)))
fig <- plotato_figure(1L, 2L, width = 8.6, height = 3.8) |>
  plt_pcolormesh(xs, ys, gabor, ax = 1L, cmap = "RdBu_r", vmin = -1, vmax = 1) |>
  plt_series_colorbar(ax = 1L, label = "Amplitude (AU)") |>
  plt_format(ax = 1L, title = "Gabor Wave Packet", xlabel = "x (mm)",
    ylabel = "y (mm)") |>
  plt_contourf(xs, ys, dipole, ax = 2L, n_levels = 14L, extend = "both",
    cmap = "Inferno") |>
  plt_contour(xs, ys, dipole, ax = 2L, n_levels = 7L, filled = FALSE) |>
  plt_series_colorbar(ax = 2L, label = "Potential (V)") |>
  plt_format(ax = 2L, title = "Dipole Contours", xlabel = "x (cm)",
    ylabel = "y (cm)")
}
}
