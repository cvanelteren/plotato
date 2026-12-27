\name{plt_compose_h}
\alias{plt_compose_h}
\alias{plt_compose_v}
\alias{plt_compose_grid}
\alias{plt_compose}
\alias{plt_axes_at_cell}
\alias{plt_broken_axes}
\alias{plt_simulate_cvd_rgb}
\alias{Ops.plotato_figure}
\alias{plt_check}
\alias{plt_geo_projections}
\alias{plt_format_chem}
\title{Compose Figures, Broken Axes, Accessibility QA, and Scientific Helpers}
\description{
Combine multiple \code{plotato_figure} objects into horizontal, vertical, or grid
patchwork layouts (including \code{|} and \code{/} S3 operators), configure
split-scale broken axes, run Plotato's publication and accessibility linter,
simulate color vision deficiency on sRGB colors, list supported geographic
projections, and format chemical formulas.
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

plt_broken_axes(
  fig,
  axes,
  seg_lo,
  seg_hi,
  axis = c("x", "y"),
  slash_size = 0.0,
  apply_ratios = TRUE
)

plt_simulate_cvd_rgb(
  r,
  g,
  b,
  cvd = c("deuteranopia", "protanopia", "tritanopia", "achromatopsia"),
  severity = 1.0
)

\method{Ops}{plotato_figure}(e1, e2)

plt_check(fig, journal = NULL, check_cvd = TRUE, min_font_pt = 0.0)

plt_geo_projections()

plt_format_chem(expr)
}
\arguments{
\item{...}{Two or more \code{plotato_figure} objects (or \code{NULL} for empty spacer cells).}
\item{width_ratios}{Optional positive numeric vector of column width ratios.}
\item{height_ratios}{Optional positive numeric vector of row height ratios.}
\item{figs}{List of \code{plotato_figure} objects (or \code{NULL} spacers), or a list of row lists for \code{plt_compose()}.}
\item{nrows}{Positive integer number of composition grid rows.}
\item{ncols}{Positive integer number of composition grid columns.}
\item{abc}{Optional panel label style (for example \code{"(a)"} or \code{"A"}), or \code{TRUE} for \code{"a"}.}
\item{suptitle}{Optional figure-level super-title for the composed layout.}
\item{collect_legends}{Optional legend collection side (\code{"top"}, \code{"bottom"}, \code{"left"}, \code{"right"}), or \code{TRUE}.}
\item{fig}{A \code{plotato_figure} object.}
\item{row}{1-based integer grid row index.}
\item{col}{1-based integer grid column index.}
\item{axes}{Integer vector of 1-based subplot indices forming the broken axis.}
\item{seg_lo}{Numeric vector of lower bounds for each broken-axis segment.}
\item{seg_hi}{Numeric vector of upper bounds for each broken-axis segment.}
\item{axis}{Broken axis direction: \code{"x"} or \code{"y"}.}
\item{slash_size}{Diagonal break slash size in points (\code{0} for default).}
\item{apply_ratios}{Logical; scale subplot ratios to segment widths.}
\item{r, g, b}{Integer sRGB color channels in \code{0..255}.}
\item{cvd}{CVD type: \code{"deuteranopia"}, \code{"protanopia"}, \code{"tritanopia"}, or \code{"achromatopsia"}.}
\item{severity}{Numeric severity in \code{[0, 1]}.}
\item{e1, e2}{\code{plotato_figure} objects combined with \code{|} or \code{/}.}
\item{journal}{Optional journal preset name for publication checks.}
\item{check_cvd}{Logical; check palette discriminability under color vision deficiency.}
\item{min_font_pt}{Minimum allowed font size in points (\code{0} for default).}
\item{expr}{Chemical formula expression string (for example \code{"H2SO4"}).}
}
\value{
Composition functions and \code{|}/\code{/} return a new \code{plotato_figure}.
\code{plt_axes_at_cell()} returns a 1-based integer index or \code{NA_integer_}.
\code{plt_broken_axes()} returns \code{fig} invisibly.
\code{plt_simulate_cvd_rgb()} returns a named integer vector \code{c(r, g, b)}.
\code{plt_check()} and \code{plt_format_chem()} return UTF-8 character scalars.
\code{plt_geo_projections()} returns a character vector of projection names.
}
\examples{
\dontrun{
a <- plotato_figure() |> plt_plot(1:5, 1:5)
b <- plotato_figure() |> plt_plot(1:5, 5:1)
ab <- a | b
report_json <- plt_check(ab, journal = "nature")
}
}
