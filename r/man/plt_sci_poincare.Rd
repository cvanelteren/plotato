\name{plt_sci_poincare}
\alias{plt_poincare_grid}
\alias{plt_poincare_geodesics}
\alias{plt_poincare_nodes}
\title{Poincare Hyperbolic Disk Grids, Geodesics, and Conformal Nodes}
\description{
Visualize hierarchical embeddings and hyperbolic geometry inside the Poincare unit disk with concentric distance rings, regular \code{\{p, q\}} tessellations, exact orthogonal geodesic arcs, and conformally scaled nodes.
}
\usage{
plt_poincare_grid(fig, ax = 1L, show_rings = TRUE, tiling_p = 0L, tiling_q = 0L)

plt_poincare_geodesics(
  fig,
  edges,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  alpha = 0.0,
  label = NULL
)

plt_poincare_nodes(
  fig,
  x,
  y,
  ax = 1L,
  labels = NULL,
  color = NULL,
  marker_size = 0.0,
  scale_by_conformal = TRUE,
  label = NULL
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{show_rings}{Logical; draw concentric hyperbolic distance rings.}
\item{tiling_p}{Polygon vertex count \code{p} for \code{\{p, q\}} tiling (\code{0L} disables).}
\item{tiling_q}{Vertex degree \code{q} for \code{\{p, q\}} tiling (\code{0L} disables).}
\item{edges}{Numeric \code{n_edges x 4} matrix \code{[x0, y0, x1, y1]} inside the unit disk.}
\item{color}{Optional arc stroke color string.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{alpha}{Opacity in \code{(0, 1]}.}
\item{label}{Optional legend label.}
\item{x}{Numeric vector of horizontal coordinates inside the unit disk.}
\item{y}{Numeric vector of vertical coordinates inside the unit disk.}
\item{labels}{Optional character vector of node labels.}
\item{marker_size}{Base marker area in \code{pt^2} (\code{0} for default).}
\item{scale_by_conformal}{Logical; scale marker areas by the conformal factor \code{(1 - r^2)}.}
}
\value{
Each Poincare disk builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
xs <- c(0.0, 0.42, -0.42, 0.68, -0.68)
ys <- c(0.0, 0.24, 0.24, -0.35, -0.35)
edges <- matrix(c(
  0.0, 0.0, 0.42, 0.24,
  0.0, 0.0, -0.42, 0.24,
  0.42, 0.24, 0.68, -0.35,
  -0.42, 0.24, -0.68, -0.35
), ncol = 4L, byrow = TRUE)
fig <- plotato_figure(width = 5.4, height = 5.4) |>
  plt_poincare_grid(show_rings = TRUE, tiling_p = 7L, tiling_q = 3L) |>
  plt_poincare_geodesics(edges, color = "#2b5b84", linewidth = 1.5,
    label = "Tree edges") |>
  plt_poincare_nodes(xs, ys,
    labels = c("Root", "Clade 1", "Clade 2", "Leaf A", "Leaf B"),
    scale_by_conformal = TRUE) |>
  plt_format(title = "Hyperbolic {7, 3} Tree Embedding")
}
}
