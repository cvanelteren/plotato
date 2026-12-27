\name{plt_annotations}
\alias{plt_date_format}
\alias{plt_card}
\alias{plt_adjust_text}
\title{Date/Time Formatters, Callout Cards, and Collision-Free Text Labels}
\description{
Format Unix-second datetime axis ticks with strftime patterns, place rounded editorial callout cards, and position dense point labels without overlaps using Plotato's pure-Rust label relaxation solver.
}
\usage{
plt_date_format(fig, ax = 1L, axis = c("x", "y"), fmt = NULL, tz_offset_secs = 0L)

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
\item{ax}{1-based subplot index (default \code{1L}).}
\item{axis}{Axis to format: \code{"x"} or \code{"y"}.}
\item{fmt}{Optional strftime format string (\code{NULL} for adaptive concise format).}
\item{tz_offset_secs}{UTC offset in seconds (default \code{0L}).}
\item{x}{Card lower-left anchor x coordinate in data units.}
\item{y}{Card lower-left anchor y coordinate in data units.}
\item{width}{Card width in data units.}
\item{height}{Card height in data units.}
\item{title}{Optional bold card title.}
\item{body}{Optional body text displayed inside the card.}
\item{accent}{Optional accent bar color string.}
\item{labels}{Character vector of point labels to place without collisions.}
\item{obstacle_x}{Optional numeric vector of unlabeled obstacle x coordinates.}
\item{obstacle_y}{Optional numeric vector of unlabeled obstacle y coordinates.}
\item{pad_pt}{Label-to-label padding in points (\code{NaN} for default).}
\item{point_pad_pt}{Label-to-point padding in points (\code{NaN} for default).}
\item{max_iter}{Maximum solver iterations (\code{0L} for default).}
\item{draw_arrows}{Logical; draw leader arrows for displaced labels.}
\item{arrow_color}{Optional leader arrow color.}
\item{arrow_width}{Optional leader arrow line width in points.}
\item{min_arrow_len_pt}{Minimum displacement in points before drawing an arrow.}
\item{font_size}{Optional font size in points.}
\item{text_color}{Optional text color string.}
\item{bold}{Logical; render labels in bold.}
\item{clamp_to_box}{Logical; keep labels within the axes box.}
}
\value{
Each function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
dates <- seq(as.POSIXct("2025-01-01", tz = "UTC"), by = "1 week", length.out = 40)
sst_anom <- 0.75 * sin(seq_along(dates) * 2 * pi / 52) +
  0.15 * cos(seq_along(dates) * 4 * pi / 52)
lfc <- c(-2.8, -2.4, -2.1, 1.9, 2.3, 2.5, 3.1)
neglogp <- c(6.2, 5.9, 5.7, 4.8, 5.2, 5.4, 7.8)
genes <- c("BRCA1", "TP53", "RB1", "MYC", "EGFR", "KRAS", "CDK2")
fig <- plotato_figure(1L, 2L, width = 8.6, height = 3.6) |>
  plt_plot(as.numeric(dates), sst_anom, ax = 1L, color = "#1b6ca8") |>
  plt_format(ax = 1L, title = "Weekly SST Anomaly", xlabel = "Date",
    ylabel = "deg C", xscale = "datetime") |>
  plt_date_format(ax = 1L, axis = "x", fmt = "\%b \%Y") |>
  plt_scatter(lfc, neglogp, ax = 2L, size = 34, color = "#c0392b") |>
  plt_adjust_text(lfc, neglogp, genes, ax = 2L, pad_pt = 3.0, draw_arrows = TRUE,
    bold = TRUE) |>
  plt_card(0.2, 6.4, 2.6, 1.3, ax = 2L, title = "FDR < 0.01", body = "7 top hits",
    accent = "#c0392b") |>
  plt_format(ax = 2L, title = "Gene Highlights", xlabel = "log2FC",
    ylabel = "-log10(p)")
}
}
