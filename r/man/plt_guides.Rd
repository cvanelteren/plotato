\name{plt_guides}
\alias{plt_format}
\alias{plt_legend}
\alias{plt_colorbar}
\alias{plt_series_colorbar}
\title{Axes Formatting, Legends, and Colorbars}
\description{
Configure subplot titles, axis labels, limits, scales, Tufte spine bounds, and gridlines, attach automatic legends, and add standalone or mappable-synced colorbars.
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

plt_series_colorbar(fig, ax = 1L, series_idx = NULL, side = "right", label = NULL)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based subplot index (default \code{1L}).}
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
\item{loc}{Legend placement string (for example \code{"upper right"}, \code{"ur"}, \code{"lower left"}, \code{"outer top"}, \code{"outer bottom"}).}
\item{side}{Placement side (\code{"right"}, \code{"left"}, \code{"top"}, or \code{"bottom"}).}
\item{cmap}{Optional colormap name.}
\item{vmin}{Lower color scale bound.}
\item{vmax}{Upper color scale bound.}
\item{label}{Optional colorbar axis label.}
\item{series_idx}{1-based series index, or \code{NULL} / \code{-1L} for the most recent colormapped series.}
}
\value{
Each function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
xs <- seq(-3, 3, length.out = 48)
ys <- seq(-2.5, 2.5, length.out = 42)
pot <- outer(ys, xs,
  function(y,
  x) exp(-0.5 * ((x - 0.8)^2 + y^2)) - 0.8 * exp(-0.6 * ((x + 0.9)^2 + y^2)))
freq <- 10^seq(0, 4, length.out = 100)
gain_db <- -10 * log10(1 + (freq / 120)^2)
fig <- plotato_figure(1L, 2L, width = 8.4, height = 3.6) |>
  plt_plot(freq, gain_db, ax = 1L, color = "#1b6ca8", label = "RC filter") |>
  plt_format(ax = 1L, title = "Low-Pass Gain", xlabel = "Frequency (Hz)",
    ylabel = "dB", xscale = "log", grid = TRUE) |>
  plt_legend(ax = 1L, loc = "lower left") |>
  plt_contourf(xs, ys, pot, ax = 2L, n_levels = 12L, cmap = "RdBu_r") |>
  plt_series_colorbar(ax = 2L, side = "right", label = "Potential (V)") |>
  plt_format(ax = 2L, title = "Dipole Field", xlabel = "x (cm)",
    ylabel = "y (cm)")
}
}
