\name{plt_datashade}
\alias{plt_datashade}
\alias{plt_datashade_lines}
\alias{plt_datashade_categorical}
\alias{plt_hexbin}
\title{Datashader High-Density Rasterization and Hexbin Aggregation}
\description{
Aggregate large 2D point clouds, polyline bundles, and multi-class datasets onto transparent-background RGBA rasters without overplotting using Plotato's pure-Rust Datashader engine, or bin onto 2D hexbin grids.
}
\usage{
plt_datashade(
  fig,
  x,
  y,
  ax = 1L,
  values = NULL,
  nx = 0L,
  ny = 0L,
  agg = NULL,
  how = NULL,
  cmap = NULL,
  spread_px = 0L,
  dynspread = FALSE,
  alpha = 1.0
)

plt_datashade_lines(
  fig,
  x,
  y,
  ax = 1L,
  values = NULL,
  nx = 0L,
  ny = 0L,
  agg = NULL,
  how = NULL,
  cmap = NULL,
  spread_px = 0L,
  dynspread = FALSE,
  alpha = 1.0
)

plt_datashade_categorical(
  fig,
  x,
  y,
  categories,
  colors,
  ax = 1L,
  nx = 0L,
  ny = 0L,
  how = NULL,
  spread_px = 0L,
  dynspread = FALSE,
  alpha = 1.0
)

plt_hexbin(
  fig,
  x,
  y,
  ax = 1L,
  gridsize = 30L,
  values = NULL,
  agg = "count",
  how = "linear",
  cmap = "Viridis",
  alpha = 1.0
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{x}{Numeric vector of horizontal coordinates.}
\item{y}{Numeric vector of vertical coordinates matching \code{length(x)}.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{values}{Optional numeric value vector for reduction (\code{mean}, \code{sum}, \code{min}, \code{max}).}
\item{nx}{Raster grid width in pixels (\code{0L} for default \code{600L}).}
\item{ny}{Raster grid height in pixels (\code{0L} for default \code{400L}).}
\item{agg}{Aggregation reducer (\code{"count"}, \code{"sum"}, \code{"mean"}, \code{"min"}, \code{"max"}, \code{"any"}).}
\item{how}{Transfer function (\code{"eq_hist"}, \code{"log"}, \code{"cbrt"}, \code{"linear"}).}
\item{cmap}{Optional colormap name (default \code{"Viridis"}).}
\item{spread_px}{Pixel spreading radius (\code{0L} for none).}
\item{dynspread}{Logical; enable adaptive dynamic spreading.}
\item{alpha}{Layer opacity in \code{(0, 1]}.}
\item{categories}{1-based integer category vector (or factor/character vector).}
\item{colors}{Character vector of hex/CSS colors, one per category.}
\item{gridsize}{Integer bin count along each axis (default \code{30L}).}
}
\value{
Each function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
n <- 12000L
theta <- seq(0, 24 * pi, length.out = n)
rad <- sqrt(seq(0.05, 1.0, length.out = n))
x <- rad * cos(theta) + 0.04 * sin(13 * theta)
y <- rad * sin(theta) + 0.04 * cos(17 * theta)
cats <- ifelse(rad < 0.65, "Core", "Halo")
fig <- plotato_figure(1L, 2L, width = 8.6, height = 3.8) |>
  plt_datashade(x, y, ax = 1L, nx = 360L, ny = 280L, how = "eq_hist",
    cmap = "Inferno") |>
  plt_format(ax = 1L, title = "Phase-Space Density", xlabel = "q (rad)",
    ylabel = "p (rad/s)") |>
  plt_datashade_categorical(x, y, cats, colors = c("#1b6ca8", "#d95f02"), ax = 2L,
    nx = 360L, ny = 280L, how = "log") |>
  plt_format(ax = 2L, title = "Categorical Population Density",
    xlabel = "q (rad)", ylabel = "p (rad/s)")
}
}
