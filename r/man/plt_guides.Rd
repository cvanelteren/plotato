\name{plt_format}
\alias{plt_format}
\alias{plt_legend}
\alias{plt_colorbar}
\title{Format Axes, Legends, and Colorbars}
\description{
Configure subplot titles, axis labels, limits, scales, gridlines, Tufte spine
bounds, legends, and colorbars on a \code{plotato_figure}.
}
\usage{
plt_format(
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
)

plt_legend(fig, ax = 1L, loc = "upper right")

plt_colorbar(
  fig,
  ax = 1L,
  side = "right",
  cmap = "Viridis",
  vmin = 0.0,
  vmax = 1.0,
  label = NULL
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{title}{Optional subplot title (\code{NULL} leaves unchanged, \code{""} clears).}
\item{xlabel}{Optional x-axis label.}
\item{ylabel}{Optional y-axis label.}
\item{xlim}{Optional length-2 numeric vector \code{c(xmin, xmax)}.}
\item{ylim}{Optional length-2 numeric vector \code{c(ymin, ymax)}.}
\item{xscale}{Optional x-axis scale (\code{"linear"}, \code{"log"}, \code{"symlog"}, \code{"logit"}, \code{"asinh"}).}
\item{yscale}{Optional y-axis scale.}
\item{grid}{Optional logical toggle for major gridlines.}
\item{inbounds}{Optional logical toggle for in-bounds auto-scaling.}
\item{xbounds}{Optional length-2 numeric vector for Tufte x-spine bounds.}
\item{ybounds}{Optional length-2 numeric vector for Tufte y-spine bounds.}
\item{loc}{Legend placement string (for example \code{"upper right"}, \code{"lower left"}, \code{"outer top"}).}
\item{side}{Colorbar side (\code{"right"}, \code{"left"}, \code{"top"}, or \code{"bottom"}).}
\item{cmap}{Optional colormap name.}
\item{vmin}{Lower color scale bound.}
\item{vmax}{Upper color scale bound.}
\item{label}{Optional colorbar label.}
}
\value{
The modified \code{plotato_figure} object, invisibly.
}
\examples{
\dontrun{
fig <- plotato_figure() |>
  plt_plot(1:5, (1:5)^2, label = "quad") |>
  plt_format(title = "Quadratic", xlabel = "x", ylabel = "y", grid = TRUE) |>
  plt_legend(loc = "upper left")
}
}
