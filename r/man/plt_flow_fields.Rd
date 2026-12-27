\name{plt_flow_fields}
\alias{plt_treemap}
\alias{plt_sankey}
\alias{plt_quiver}
\alias{plt_streamplot}
\title{Hierarchical Area, Flow Diagrams, and 2D Vector Field Streamlines}
\description{
Visualize proportional compositions with squarified treemaps, directed conservation flows with Sankey diagrams, and 2D continuous vector fields with RK4 curved quiver arrows and streamlines.
}
\usage{
plt_treemap(fig, values, labels = NULL, ax = 1L, pad = -1.0, show_values = TRUE)

plt_sankey(
  fig,
  sources,
  targets,
  values,
  ax = 1L,
  node_width = 0.0,
  node_pad = -1.0,
  flow_alpha = 0.0,
  show_values = TRUE
)

plt_quiver(fig, x, y, u, v, ax = 1L, density = 0.0, cmap = NULL)

plt_streamplot(fig, x, y, u, v, ax = 1L, density = 1.5, cmap = NULL)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{values}{Positive numeric vector of tile weights (named vector supplies default labels).}
\item{labels}{Optional character vector of tile labels.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{pad}{Inter-tile padding (\code{-1} for default \code{0.015}).}
\item{show_values}{Logical; display numeric values on tiles.}
\item{sources}{Character vector of edge source node names.}
\item{targets}{Character vector of edge target node names.}
\item{node_width}{Node rectangle width (\code{0} for default \code{0.035}).}
\item{node_pad}{Vertical padding between nodes (\code{-1} for default \code{0.04}).}
\item{flow_alpha}{Flow ribbon opacity (\code{0} for default \code{0.72}).}
\item{x}{Numeric vector of x grid coordinates (length \code{ncol(u)}).}
\item{y}{Numeric vector of y grid coordinates (length \code{nrow(u)}).}
\item{u}{Numeric 2D matrix (\code{length(y) x length(x)}) of horizontal field components.}
\item{v}{Numeric 2D matrix (\code{length(y) x length(x)}) of vertical field components.}
\item{density}{Streamline seed density (\code{0} for default \code{1.2}).}
\item{cmap}{Optional colormap name coloring arrows by vector magnitude.}
}
\value{
Each function returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
src <- c("Solar", "Wind", "Gas", "Grid", "Grid", "Grid")
dst <- c("Grid", "Grid", "Grid", "Industry", "Buildings", "Transport")
vals <- c(42, 58, 65, 72, 61, 32)
xs <- seq(-2, 2, length.out = 20)
ys <- seq(-2, 2, length.out = 20)
u <- outer(ys, xs, function(y, x) -y - 0.25 * x)
v <- outer(ys, xs, function(y, x) x - 0.25 * y)
fig <- plotato_figure(1L, 2L, width = 8.8, height = 3.8) |>
  plt_sankey(src, dst, vals, ax = 1L, flow_alpha = 0.68, show_values = TRUE) |>
  plt_format(ax = 1L, title = "Regional Energy Balance (TWh)") |>
  plt_streamplot(xs, ys, u, v, ax = 2L, density = 1.4, cmap = "Viridis") |>
  plt_format(ax = 2L, title = "Damped Vortex Streamlines", xlabel = "x (m)",
    ylabel = "y (m)")
}
}
