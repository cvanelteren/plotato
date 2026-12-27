\name{plt_grammar_facets}
\alias{plt_facet_grid}
\alias{plt_facet_wrap}
\alias{print.plotato_grammar}
\title{Grammar Small-Multiple Faceting (FacetGrid, FacetWrap) and S3 Print}
\description{
Partition tabular data into synchronized 2D matrix facets (\code{plt_facet_grid()}) or compact 1D wrapped panels (\code{plt_facet_wrap()}), and inspect grammar summaries with \code{print()}.
}
\usage{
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

plt_facet_wrap(g, by, ncol = NULL, scales = "fixed", order = NULL)

\method{print}{plotato_grammar}(x, ...)
}
\arguments{
\item{g}{A \code{plotato_grammar} object.}
\item{rows}{Optional column name defining facet grid rows.}
\item{cols}{Optional column name defining facet grid columns.}
\item{share_x}{Logical; share x-axis scales across columns.}
\item{share_y}{Logical; share y-axis scales across rows.}
\item{row_order}{Optional explicit character ordering of row levels.}
\item{col_order}{Optional explicit character ordering of column levels.}
\item{margin_titles}{Optional logical toggle for outer margin strip titles.}
\item{by}{Column name partitioning observations into facet panels.}
\item{ncol}{Optional maximum number of wrap columns.}
\item{scales}{Axis scale sharing mode (\code{"fixed"}, \code{"free"}, \code{"free_x"}, \code{"free_y"}).}
\item{order}{Optional explicit character ordering of facet levels.}
\item{x}{A \code{plotato_grammar} object.}
\item{...}{Unused additional arguments.}
}
\value{
\code{plt_facet_grid()} and \code{plt_facet_wrap()} return the updated \code{plotato_grammar} object. \code{print.plotato_grammar()} returns \code{x} invisibly.
}
\examples{
\dontrun{
df <- data.frame(
  wt = mtcars$wt,
  mpg = mtcars$mpg,
  cyl = paste0(mtcars$cyl, " cyl"),
  trans = ifelse(mtcars$am == 1, "Manual", "Auto")
)
g <- plt_grammar(df, x = "wt", y = "mpg", color = "trans") |>
  plt_geom_point(size = 30) |>
  plt_geom_smooth(method = "ols", se = TRUE) |>
  plt_facet_grid(rows = "trans", cols = "cyl", share_x = TRUE, share_y = TRUE) |>
  plt_grammar_labs(title = "Fuel Economy by Transmission & Cylinders",
    xlabel = "Weight (klb)", ylabel = "MPG")
print(g)
fig <- plt_grammar_build(g)
}
}
