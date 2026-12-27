\name{plt_format}
\alias{plt_format}
\alias{plt_legend}
\alias{plt_colorbar}
\alias{plt_series_colorbar}
\alias{plt_date_format}
\alias{plt_card}
\alias{plt_adjust_text}
\title{Format Axes, Date Ticks, Legends, Colorbars, Cards, and Smart Labels}
\description{
Configure subplot titles, axis labels, limits, scales, gridlines, Tufte spine
bounds, date/time tick formatters, legends, explicit or mappable-synced
colorbars, rounded callout cards, and collision-avoiding point labels on a
\code{plotato_figure}.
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

plt_series_colorbar(
  fig,
  ax = 1L,
  series_idx = NULL,
  side = "right",
  label = NULL
)

plt_date_format(
  fig,
  ax = 1L,
  axis = c("x", "y"),
  fmt = NULL,
  tz_offset_secs = 0L
)

plt_card(
  fig,
  x,
  y,
  width,
  height,
  ax = 1L,
  title = NULL,
  body = NULL,
  accent = NULL
)

plt_adjust_text(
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
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{title}{Optional subplot or card title (\code{NULL} leaves unchanged, \code{""} clears).}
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
\item{series_idx}{Optional 1-based series index, or \code{NULL} for the most recent colormapped series.}
\item{axis}{Axis to format: \code{"x"} or \code{"y"}.}
\item{fmt}{Optional strftime format string (\code{NULL} selects adaptive formatting).}
\item{tz_offset_secs}{UTC offset in seconds (default \code{0L}).}
\item{x, y}{Card anchor coordinates or label anchor coordinate vectors.}
\item{width, height}{Card width and height.}
\item{body}{Optional card body text.}
\item{accent}{Optional card accent color string.}
\item{labels}{Character vector of point labels.}
\item{obstacle_x, obstacle_y}{Optional numeric obstacle point coordinate vectors.}
\item{pad_pt}{Label-to-label padding in points (\code{NaN} for default).}
\item{point_pad_pt}{Label-to-point padding in points (\code{NaN} for default).}
\item{max_iter}{Maximum solver iterations (\code{0L} for default).}
\item{draw_arrows}{Logical; draw leader arrows for displaced labels.}
\item{arrow_color}{Optional leader arrow color.}
\item{arrow_width}{Optional leader arrow line width in points.}
\item{min_arrow_len_pt}{Minimum displacement in points before drawing a leader arrow.}
\item{font_size}{Optional font size in points.}
\item{text_color}{Optional label text color.}
\item{bold}{Logical; render labels in bold.}
\item{clamp_to_box}{Logical; keep labels inside the axes box.}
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
