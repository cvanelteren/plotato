\name{plt_qa_utils}
\alias{plt_broken_axes}
\alias{plt_simulate_cvd_rgb}
\alias{plt_check}
\alias{plt_geo_projections}
\alias{plt_format_chem}
\title{Broken Axes, Publication QA Linter, CVD Simulation, and Format Helpers}
\description{
Configure split-scale broken axes across adjacent panels, audit figures with Plotato's publication and accessibility linter, simulate color vision deficiency on sRGB colors, list all 51 geographic projections, and format chemical formulas into Unicode typography.
}
\usage{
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

plt_check(fig, journal = NULL, check_cvd = TRUE, min_font_pt = 0.0)

plt_geo_projections()

plt_format_chem(expr)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{axes}{Integer vector of 1-based subplot indices forming the broken axis.}
\item{seg_lo}{Numeric vector of lower bounds for each segment.}
\item{seg_hi}{Numeric vector of upper bounds for each segment.}
\item{axis}{Broken axis direction: \code{"x"} or \code{"y"}.}
\item{slash_size}{Diagonal break slash size in points (\code{0} for default).}
\item{apply_ratios}{Logical; scale subplot ratios to segment widths.}
\item{r}{Integer red channel intensity in \code{0..255}.}
\item{g}{Integer green channel intensity in \code{0..255}.}
\item{b}{Integer blue channel intensity in \code{0..255}.}
\item{cvd}{CVD type: \code{"deuteranopia"}, \code{"protanopia"}, \code{"tritanopia"}, or \code{"achromatopsia"}.}
\item{severity}{Numeric severity in \code{[0, 1]}.}
\item{journal}{Optional journal preset name for publication rules.}
\item{check_cvd}{Logical; check palette discriminability under color vision deficiency.}
\item{min_font_pt}{Minimum allowed font size in points (\code{0} for default).}
\item{expr}{Chemical formula expression (for example \code{"H2SO4"} or \code{"Fe2+"}).}
}
\value{
\code{plt_broken_axes()} returns \code{fig} invisibly. \code{plt_simulate_cvd_rgb()} returns a named integer vector \code{c(r, g, b)}. \code{plt_check()} and \code{plt_format_chem()} return UTF-8 character scalars. \code{plt_geo_projections()} returns a character vector of projection names.
}
\examples{
\dontrun{
t_early <- seq(0, 2, length.out = 50)
t_late <- seq(48, 52, length.out = 50)
x_all <- c(t_early, t_late)
y_all <- c(exp(-t_early), 0.14 + 0.04 * sin(t_late))
title_chem <- plt_format_chem("2 H2O2 -> 2 H2O + O2")
fig <- plotato_figure(1L, 2L, width = 7.2, height = 3.3, dpi = 300) |>
  plt_plot(x_all, y_all, ax = 1L, color = "#0072B2", label = "Early phase") |>
  plt_plot(x_all, y_all, ax = 2L, color = "#0072B2", label = "Plateau") |>
  plt_broken_axes(axes = c(1L, 2L), seg_lo = c(0, 48), seg_hi = c(2, 52),
    axis = "x") |>
  plt_suptitle(title_chem)
qa_json <- plt_check(fig, journal = "nature", check_cvd = TRUE, min_font_pt = 6.0)
sim_rgb <- plt_simulate_cvd_rgb(0L, 114L, 178L, cvd = "deuteranopia")
projs <- plt_geo_projections()
}
}
