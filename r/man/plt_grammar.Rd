\name{plt_grammar}
\alias{plt_grammar}
\alias{plt_geom_point}
\alias{plt_geom_line}
\alias{plt_geom_bar}
\alias{plt_geom_area}
\alias{plt_geom_ribbon}
\alias{plt_geom_hist}
\alias{plt_geom_box}
\alias{plt_geom_violin}
\alias{plt_geom_smooth}
\alias{plt_geom_hline}
\alias{plt_geom_vline}
\alias{plt_facet_grid}
\alias{plt_facet_wrap}
\alias{plt_grammar_labs}
\alias{plt_grammar_theme}
\alias{plt_grammar_build}
\alias{plt_render_grammar}
\alias{print.plotato_grammar}
\title{Declarative Grammar of Graphics and FacetGrid}
\description{
Construct and render declarative grammar specifications over R \code{data.frame}s
or named lists using Plotato's shared Rust \code{plotato-grammar} engine.
}
\usage{
plt_grammar(
  data,
  x = NULL,
  y = NULL,
  color = NULL,
  hue = NULL,
  size = NULL,
  shape = NULL,
  group = NULL,
  ymin = NULL,
  ymax = NULL,
  label = NULL
)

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

plt_geom_ribbon(
  g,
  alpha = NULL,
  color = NULL,
  edgecolor = NULL,
  label = NULL
)

plt_geom_hist(
  g,
  bins = 0L,
  density = FALSE,
  cumulative = FALSE,
  alpha = NULL,
  color = NULL,
  label = NULL
)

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

plt_facet_grid(
  g,
  rows = NULL,
  cols = NULL,
  share_x = TRUE,
  share_y = TRUE,
  row_order = NULL,
  col_order = NULL,
  margin_titles = NULL
)

plt_facet_wrap(
  g,
  by,
  ncol = NULL,
  scales = "fixed",
  order = NULL
)

plt_grammar_labs(
  g,
  title = NULL,
  xlabel = NULL,
  ylabel = NULL,
  color = NULL,
  shape = NULL
)

plt_grammar_theme(
  g,
  name = NULL,
  grid = NULL,
  dpi = NULL,
  legend_loc = NULL,
  show_legend = NULL,
  abc = NULL
)

plt_grammar_build(g)

plt_render_grammar(spec, data = NULL, format = "svg", dpi = 0.0)

\method{print}{plotato_grammar}(x, ...)
}
\arguments{
\item{data}{An R \code{data.frame}, named list of column vectors, or \code{NULL}.}
\item{x, y, color, hue, size, shape, group, ymin, ymax, label}{Aesthetic column names (or \code{plotato_grammar} object for \code{print()}).}
\item{g}{A \code{plotato_grammar} object.}
\item{marker, alpha, linewidth, linestyle, sort_x, width, position, horizontal, outline, edgecolor, bins, density, cumulative, show_fliers, show_means, show_box, show_median}{Geom-specific styling and statistical parameters.}
\item{method, span, window, se}{Smoother method (\code{"ols"}, \code{"loess"}, \code{"rolling"}) and confidence band options.}
\item{yintercept, xintercept}{Reference line intercepts.}
\item{rows, cols, share_x, share_y, row_order, col_order, margin_titles}{2D \code{FacetGrid} options.}
\item{by, ncol, scales, order}{1D wrapped facet options.}
\item{title, xlabel, ylabel}{Figure and axis labels.}
\item{name, grid, dpi, legend_loc, show_legend, abc}{Theme and layout options.}
\item{spec}{A \code{plotato_grammar} object or raw JSON grammar specification string.}
\item{format}{Output format (\code{"svg"}, \code{"pdf"}, \code{"png"}, \code{"png_cpu"}, \code{"html"}, \code{"embed_html"}, \code{"json"}).}
\item{...}{Unused additional arguments.}
}
\value{
Builder functions return a \code{plotato_grammar} S3 object.
\code{plt_grammar_build()} returns a \code{plotato_figure}.
\code{plt_render_grammar()} returns a UTF-8 character scalar for text formats or a raw vector for binary formats.
}
\examples{
\dontrun{
fig <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length", color = "Species") |>
  plt_geom_point() |>
  plt_geom_smooth(method = "ols") |>
  plt_facet_wrap("Species", ncol = 3) |>
  plt_grammar_build()
}
}
