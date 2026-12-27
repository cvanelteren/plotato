\name{plt_grammar_core}
\alias{plt_grammar}
\alias{plt_grammar_labs}
\alias{plt_grammar_theme}
\alias{plt_grammar_build}
\alias{plt_render_grammar}
\title{Declarative Grammar Core: Specification, Labels, Theme, Build, and Render}
\description{
Initialize a declarative \code{plotato_grammar} over an R \code{data.frame} or named list, configure titles and visual themes, and compile through Plotato's shared Rust \code{plotato-grammar} engine into a \code{plotato_figure} or direct output bytes.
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
}
\arguments{
\item{data}{A \code{data.frame}, named list of equal-length column vectors, or \code{NULL} when passing an inline JSON spec directly to \code{plt_render_grammar()}.}
\item{x}{Optional column name mapped to horizontal position.}
\item{y}{Optional column name mapped to vertical position.}
\item{color}{Optional column name mapped to stroke/fill color grouping.}
\item{hue}{Alias for \code{color} when \code{color} is \code{NULL}.}
\item{size}{Optional column name mapped to marker size.}
\item{shape}{Optional column name mapped to marker glyph shape.}
\item{group}{Optional column name defining discrete line/ribbon groups.}
\item{ymin}{Optional lower bound column name for \code{plt_geom_ribbon()}.}
\item{ymax}{Optional upper bound column name for \code{plt_geom_ribbon()}.}
\item{label}{Optional column name providing text annotation labels.}
\item{g}{A \code{plotato_grammar} object.}
\item{title}{Optional figure or panel title.}
\item{xlabel}{Optional horizontal axis label.}
\item{ylabel}{Optional vertical axis label.}
\item{name}{Built-in theme name (e.g. \code{"publication"}, \code{"nature"}, \code{"dark"}).}
\item{grid}{Optional logical gridline toggle.}
\item{dpi}{Optional raster DPI override.}
\item{legend_loc}{Optional legend placement string (e.g. \code{"upper right"}, \code{"outer right"}).}
\item{show_legend}{Optional logical legend visibility toggle.}
\item{abc}{Optional panel label style for faceted plots (e.g. \code{"(a)"}, \code{"A"}).}
\item{spec}{Either a \code{plotato_grammar} object or a raw JSON grammar specification string.}
\item{format}{Output format (\code{"svg"}, \code{"pdf"}, \code{"png"}, \code{"png_cpu"}, \code{"html"}, \code{"embed_html"}, \code{"json"}).}
}
\value{
\code{plt_grammar()}, \code{plt_grammar_labs()}, and \code{plt_grammar_theme()} return a \code{plotato_grammar} S3 object. \code{plt_grammar_build()} returns a \code{plotato_figure}. \code{plt_render_grammar()} returns a UTF-8 character scalar or raw vector.
}
\examples{
\dontrun{
g <- plt_grammar(iris, x = "Sepal.Length", y = "Petal.Length",
  color = "Species") |>
  plt_geom_point(size = 32, alpha = 0.85) |>
  plt_geom_smooth(method = "ols", se = TRUE) |>
  plt_grammar_labs(
    title = "Iris Floral Scaling",
    xlabel = "Sepal length (cm)",
    ylabel = "Petal length (cm)",
    color = "Species"
  ) |>
  plt_grammar_theme(name = "publication", grid = TRUE, dpi = 200)
fig <- plt_grammar_build(g)
svg_out <- plt_render_grammar(g, format = "svg")
}
}
