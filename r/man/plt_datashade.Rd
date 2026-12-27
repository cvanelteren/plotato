\name{plt_datashade}
\alias{plt_datashade}
\alias{plt_datashade_lines}
\alias{plt_datashade_categorical}
\alias{plt_hexbin}
\title{Datashader Out-of-Core Rasterization and Hexbin Aggregation}
\description{
Aggregate and shade large 2D point clouds, polylines, categorical point clouds,
and binned density plots directly in Rust.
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
\item{x, y}{Numeric coordinate vectors.}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{values}{Optional numeric value vector for reduction.}
\item{nx, ny}{Raster resolution (\code{0L} for default \code{600 x 400}).}
\item{agg}{Aggregation reducer (\code{"count"}, \code{"sum"}, \code{"mean"}, \code{"min"}, \code{"max"}, \code{"any"}).}
\item{how}{Transfer function (\code{"eq_hist"}, \code{"log"}, \code{"cbrt"}, \code{"linear"}).}
\item{cmap}{Optional colormap name.}
\item{spread_px}{Pixel spreading radius (\code{0L} for none).}
\item{dynspread}{Logical; enable adaptive dynamic spreading.}
\item{alpha}{Layer opacity in \code{(0, 1]}.}
\item{categories}{1-based integer, character, or factor category vector.}
\item{colors}{Character vector of category color strings.}
\item{gridsize}{Integer bin count along each axis (default \code{30L}).}
}
\value{
The modified \code{plotato_figure} object, invisibly.
}
\examples{
\dontrun{
fig <- plotato_figure() |>
  plt_datashade(rnorm(10000), rnorm(10000), nx = 200, ny = 200, cmap = "Fire")
}
}
