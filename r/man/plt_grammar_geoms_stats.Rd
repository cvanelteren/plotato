\name{plt_grammar_geoms_stats}
\alias{plt_geom_box}
\alias{plt_geom_violin}
\alias{plt_geom_smooth}
\alias{plt_geom_hline}
\alias{plt_geom_vline}
\title{Grammar Statistical Geometries and Guides (Box, Violin, Smooth, HLine, VLine)}
\description{
Append statistical summary layers (boxplots, kernel-density violins, and OLS/LOESS/rolling smoothers with confidence bands) and horizontal/vertical reference guide lines to a \code{plotato_grammar} specification.
}
\usage{
plt_geom_box(
  g,
  width = NULL,
  show_fliers = TRUE,
  show_means = FALSE,
  alpha = NULL,
  color = NULL,
  label = NULL
)

plt_geom_violin(
  g,
  width = NULL,
  show_box = TRUE,
  show_median = TRUE,
  alpha = NULL,
  color = NULL,
  label = NULL
)

plt_geom_smooth(
  g,
  method = "ols",
  span = 0.75,
  window = 5L,
  se = TRUE,
  linewidth = NULL,
  alpha = NULL,
  color = NULL,
  label = NULL
)

plt_geom_hline(
  g,
  yintercept,
  color = NULL,
  linewidth = NULL,
  linestyle = NULL,
  alpha = NULL,
  label = NULL
)

plt_geom_vline(
  g,
  xintercept,
  color = NULL,
  linewidth = NULL,
  linestyle = NULL,
  alpha = NULL,
  label = NULL
)
}
\arguments{
\item{g}{A \code{plotato_grammar} object.}
\item{width}{Optional box width in category units.}
\item{show_fliers}{Logical; show outlier flier points beyond 1.5x IQR.}
\item{show_means}{Logical; overlay sample mean markers inside each box.}
\item{alpha}{Optional fill opacity in \code{(0, 1]}.}
\item{color}{Optional fixed box color string.}
\item{label}{Optional explicit legend label.}
\item{show_box}{Logical; draw an inner quartile box inside each violin.}
\item{show_median}{Logical; draw a median marker inside each violin.}
\item{method}{Smoother method (\code{"ols"}, \code{"loess"}, or \code{"rolling"}).}
\item{span}{LOESS neighborhood smoothing span in \code{(0, 1]}.}
\item{window}{Rolling average window length in samples.}
\item{se}{Logical; shade the 95\% confidence interval band when \code{TRUE}.}
\item{linewidth}{Optional fitted curve width in points.}
\item{yintercept}{Horizontal reference line y-intercept.}
\item{linestyle}{Optional dash style (\code{"solid"}, \code{"dashed"}, \code{"dotted"}).}
\item{xintercept}{Vertical reference line x-intercept.}
}
\value{
Each statistical geometry transform returns the updated \code{plotato_grammar} object.
}
\examples{
\dontrun{
fig_dist <- plt_grammar(iris, x = "Species", y = "Petal.Length") |>
  plt_geom_violin(show_box = TRUE, show_median = TRUE, alpha = 0.65) |>
  plt_geom_hline(3.75, color = "#c0392b", linestyle = "dashed", label = "Mean") |>
  plt_grammar_labs(title = "Iris Petal Distribution", xlabel = "Species",
    ylabel = "Length (cm)") |>
  plt_grammar_build()
fig_reg <- plt_grammar(mtcars, x = "wt", y = "mpg") |>
  plt_geom_point(size = 30, color = "#1b6ca8") |>
  plt_geom_smooth(method = "loess", span = 0.75, se = TRUE, color = "#d95f02") |>
  plt_geom_vline(3.2, color = "#64748b", linestyle = "dotted") |>
  plt_grammar_build()
}
}
