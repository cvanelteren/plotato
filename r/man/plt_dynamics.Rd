\name{plt_fixed_points}
\alias{plt_fixed_points}
\alias{plt_bifurcation}
\alias{plt_trajectory}
\title{Dynamical Systems and Phase-Space Plots}
\description{
Add Strogatz-style equilibrium/bifurcation markers, stability-partitioned
bifurcation branches, and directed phase-space trajectories to a
\code{plotato_figure}.
}
\usage{
plt_fixed_points(
  fig,
  x,
  y,
  stability,
  ax = 1L,
  labels = NULL,
  color = NULL,
  marker_size = 0.0
)

plt_bifurcation(
  fig,
  x,
  y,
  stable,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  mark_bifurcations = TRUE
)

plt_trajectory(
  fig,
  x,
  y,
  ax = 1L,
  color = NULL,
  linewidth = 0.0,
  n_arrows = 3L,
  label = NULL
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{x, y}{Numeric coordinate vectors.}
\item{stability}{Integer stability codes (\code{1} stable, \code{-1} unstable, \code{0} saddle, \code{2} bifurcation).}
\item{ax}{1-based integer subplot index (default \code{1L}).}
\item{labels}{Optional character vector of point labels.}
\item{color}{Optional color string.}
\item{marker_size}{Marker area in \code{pt^2} (\code{0} for default).}
\item{stable}{Logical or integer vector marking stable (\code{TRUE}/\code{1}) vs unstable (\code{FALSE}/\code{0}) points.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{mark_bifurcations}{Logical; mark stability transitions with bifurcation diamonds.}
\item{n_arrows}{Number of directional arrowheads along the trajectory.}
\item{label}{Optional legend label.}
}
\value{
The modified \code{plotato_figure} object, invisibly.
}
\examples{
\dontrun{
t <- seq(0, 2 * pi, length.out = 100)
fig <- plotato_figure() |>
  plt_trajectory(cos(t), sin(t), n_arrows = 4) |>
  plt_fixed_points(0, 0, stability = -1L)
}
}
