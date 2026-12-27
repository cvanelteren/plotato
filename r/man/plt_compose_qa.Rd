\name{plt_compose_h}
\alias{plt_compose_h}
\alias{plt_compose_v}
\alias{plt_check}
\alias{plt_geo_projections}
\alias{plt_format_chem}
\title{Compose Figures, Lint Accessibility, and Query Scientific Helpers}
\description{
Combine multiple \code{plotato_figure} objects into horizontal or vertical
patchwork layouts, run Plotato's publication and accessibility linter, list
supported geographic projections, and format chemical formulas.
}
\usage{
plt_compose_h(..., width_ratios = NULL)

plt_compose_v(..., height_ratios = NULL)

plt_check(fig, journal = NULL, check_cvd = TRUE, min_font_pt = 0.0)

plt_geo_projections()

plt_format_chem(expr)
}
\arguments{
\item{...}{Two or more \code{plotato_figure} objects (or \code{NULL} for empty spacer cells).}
\item{width_ratios}{Optional positive numeric vector of column width ratios.}
\item{height_ratios}{Optional positive numeric vector of row height ratios.}
\item{fig}{A \code{plotato_figure} object.}
\item{journal}{Optional journal preset name for publication checks.}
\item{check_cvd}{Logical; check palette discriminability under color vision deficiency.}
\item{min_font_pt}{Minimum allowed font size in points (\code{0} for default).}
\item{expr}{Chemical formula expression string (for example \code{"H2SO4"}).}
}
\value{
\code{plt_compose_h()} and \code{plt_compose_v()} return a new \code{plotato_figure}.
\code{plt_check()} and \code{plt_format_chem()} return UTF-8 character scalars.
\code{plt_geo_projections()} returns a character vector of projection names.
}
\examples{
\dontrun{
a <- plotato_figure() |> plt_plot(1:5, 1:5)
b <- plotato_figure() |> plt_plot(1:5, 5:1)
ab <- plt_compose_h(a, b)
report_json <- plt_check(ab, journal = "nature")
}
}
