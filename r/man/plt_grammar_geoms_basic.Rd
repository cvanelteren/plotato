\name{plt_grammar_geoms_basic}
\alias{plt_geom_point}
\alias{plt_geom_line}
\alias{plt_geom_bar}
\alias{plt_geom_area}
\alias{plt_geom_ribbon}
\alias{plt_geom_hist}
\title{Grammar Basic Geometries (Point, Line, Bar, Area, Ribbon, Histogram)}
\description{
Append core geometric layers (scatter points, connected lines, dodged or stacked bars, filled areas, confidence ribbons, and 1D histograms) to a \code{plotato_grammar} specification.
}
\usage{
plt_geom_point(
  g,
  size = NULL,
  marker = NULL,
  alpha = NULL,
  color = NULL,
  label = NULL
)

plt_geom_line(
  g,
  linewidth = NULL,
  linestyle = NULL,
  marker = NULL,
  alpha = NULL,
  color = NULL,
  sort_x = FALSE,
  label = NULL
)

plt_geom_bar(
  g,
  width = NULL,
  position = "identity",
  horizontal = FALSE,
  alpha = NULL,
  color = NULL,
  label = NULL
)

plt_geom_area(
  g,
  position = "identity",
  alpha = NULL,
  color = NULL,
  outline = TRUE,
  label = NULL
)

plt_geom_ribbon(g, alpha = NULL, color = NULL, edgecolor = NULL, label = NULL)

plt_geom_hist(
  g,
  bins = 0L,
  density = FALSE,
  cumulative = FALSE,
  alpha = NULL,
  color = NULL,
  label = NULL
)
}
\arguments{
\item{g}{A \code{plotato_grammar} object.}
\item{size}{Optional fixed marker area in \code{pt^2}.}
\item{marker}{Optional marker symbol (\code{"o"}, \code{"s"}, \code{"^"}, \code{"d"}).}
\item{alpha}{Optional opacity in \code{(0, 1]}.}
\item{color}{Optional fixed hex/CSS color overriding palette cycling.}
\item{label}{Optional explicit legend label.}
\item{linewidth}{Optional line width in points.}
\item{linestyle}{Optional line style (\code{"solid"}, \code{"dashed"}, \code{"dotted"}).}
\item{sort_x}{Logical; sort points by ascending x before connecting.}
\item{width}{Optional bar width in category units.}
\item{position}{Position adjustment (\code{"identity"}, \code{"dodge"}, or \code{"stack"}).}
\item{horizontal}{Logical; draw horizontal bars when \code{TRUE}.}
\item{outline}{Logical; draw upper boundary outline stroke when \code{TRUE}.}
\item{edgecolor}{Optional boundary stroke color string.}
\item{bins}{Integer bin count (\code{0L} for automatic binning).}
\item{density}{Logical; normalize histogram to probability density.}
\item{cumulative}{Logical; plot cumulative bin totals.}
}
\value{
Each geometry transform returns the updated \code{plotato_grammar} object.
}
\examples{
\dontrun{
t_day <- seq(0, 10, length.out = 45)
mu <- 2.2 * (1.0 - exp(-0.3 * t_day))
df <- data.frame(t = t_day, y = mu, lo = mu - 0.16, hi = mu + 0.16)
fig <- plt_grammar(df, x = "t", y = "y", ymin = "lo", ymax = "hi") |>
  plt_geom_ribbon(alpha = 0.25, color = "#1b6ca8") |>
  plt_geom_line(linewidth = 1.8, color = "#1b6ca8", sort_x = TRUE) |>
  plt_geom_point(size = 24, color = "#c0392b") |>
  plt_grammar_labs(title = "Growth Envelope", xlabel = "Day",
    ylabel = "Biomass (g/L)") |>
  plt_grammar_build()
}
}
