\name{plt_compose}
\alias{plt_compose_h}
\alias{plt_compose_v}
\alias{plt_compose_grid}
\alias{plt_compose}
\alias{plt_axes_at_cell}
\alias{Ops.plotato_figure}
\title{Patchwork Figure Composition and Grid Cell Addressing}
\description{
Non-destructively combine multiple \code{plotato_figure} objects (and \code{NULL} spacers) into horizontal, vertical, regular, or jagged publication plates using function calls or \code{|} and \code{/} operators, and query subplot indices by grid cell.
}
\usage{
plt_compose_h(..., width_ratios = NULL)

plt_compose_v(..., height_ratios = NULL)

plt_compose_grid(
  figs,
  nrows,
  ncols,
  width_ratios = NULL,
  height_ratios = NULL,
  abc = NULL,
  suptitle = NULL,
  collect_legends = NULL
)

plt_compose(
  figs,
  nrows = NULL,
  ncols = NULL,
  width_ratios = NULL,
  height_ratios = NULL,
  abc = NULL,
  suptitle = NULL,
  collect_legends = NULL
)

plt_axes_at_cell(fig, row, col)

\method{Ops}{plotato_figure}(e1, e2)
}
\arguments{
\item{...}{Two or more \code{plotato_figure} objects (or \code{NULL} for empty spacer cells).}
\item{width_ratios}{Optional positive numeric vector of column width ratios.}
\item{height_ratios}{Optional positive numeric vector of row height ratios.}
\item{figs}{List of \code{plotato_figure} objects (or \code{NULL} spacers) in row-major order.}
\item{nrows}{Positive integer number of composition grid rows.}
\item{ncols}{Positive integer number of composition grid columns.}
\item{abc}{Optional panel label style (e.g. \code{"(a)"}, \code{"A"}), or \code{TRUE} for \code{"a"}.}
\item{suptitle}{Optional figure-level super-title for the composed layout.}
\item{collect_legends}{Optional legend collection side (\code{"top"}, \code{"bottom"}, \code{"left"}, \code{"right"}), or \code{TRUE} for \code{"bottom"}.}
\item{fig}{A \code{plotato_figure} object.}
\item{row}{1-based grid row index.}
\item{col}{1-based grid column index.}
\item{e1}{A \code{plotato_figure} object.}
\item{e2}{A \code{plotato_figure} object.}
}
\value{
Composition functions and \code{|}/\code{/} return a new composed \code{plotato_figure}. \code{plt_axes_at_cell()} returns a 1-based integer subplot index or \code{NA_integer_}.
}
\examples{
\dontrun{
t_s <- seq(0, 10, length.out = 100)
p_decay <- plotato_figure(width = 3.6, height = 2.8) |>
  plt_plot(t_s, exp(-0.25 * t_s), color = "#1b6ca8", label = "Control") |>
  plt_format(title = "Decay", xlabel = "Time (s)", ylabel = "Signal")
p_osc <- plotato_figure(width = 3.6, height = 2.8) |>
  plt_plot(t_s, sin(1.5 * t_s) * exp(-0.12 * t_s), color = "#d95f02",
    label = "Mode") |>
  plt_format(title = "Oscillation", xlabel = "Time (s)", ylabel = "Amplitude")
p_spec <- plotato_figure(width = 7.2, height = 2.6) |>
  plt_plot(t_s, cos(2.2 * t_s), color = "#1b9e77", label = "Reference") |>
  plt_format(title = "Full-Width Trace", xlabel = "Time (s)", ylabel = "Response")
plate <- plt_compose(
  list(list(p_decay, p_osc), list(p_spec)),
  height_ratios = c(1.0, 1.1), abc = "(a)",
  suptitle = "Asymmetric Experimental Plate", collect_legends = "bottom"
)
quick_pair <- p_decay | p_osc
}
}
