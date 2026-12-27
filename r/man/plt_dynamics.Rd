\name{plt_dynamics}
\alias{plt_fixed_points}
\alias{plt_bifurcation}
\alias{plt_trajectory}
\title{Dynamical Systems: Fixed Points, Bifurcation Diagrams, and Phase Trajectories}
\description{
Render Strogatz-style equilibrium and bifurcation markers, stability-split bifurcation branches, and directional phase-space trajectories with arc-length-spaced flow arrowheads.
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
\item{x}{Numeric vector of equilibrium x coordinates.}
\item{y}{Numeric vector of equilibrium y coordinates.}
\item{stability}{Integer stability codes (\code{1} stable, \code{-1} unstable, \code{0} saddle, \code{2} bifurcation).}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{labels}{Optional character vector of equilibrium labels.}
\item{color}{Optional marker color string.}
\item{marker_size}{Marker area in \code{pt^2} (\code{0} for default \code{48}).}
\item{stable}{Logical or integer vector marking stable (\code{TRUE}/\code{1}) vs unstable (\code{FALSE}/\code{0}) points.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{mark_bifurcations}{Logical; draw bifurcation diamond markers at stability transitions.}
\item{n_arrows}{Number of directional arrowheads along the trajectory.}
\item{label}{Optional legend label.}
}
\value{
Each dynamical-systems builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
r_param <- seq(-1, 2, length.out = 90)
r_pos <- seq(0, 2, length.out = 60)
t_orb <- seq(0, 4 * pi, length.out = 180)
rad <- 1.0 + 0.7 * exp(-0.25 * t_orb)
fig <- plotato_figure(1L, 2L, width = 8.6, height = 3.8) |>
  plt_bifurcation(r_param, rep(0, length(r_param)), r_param < 0, ax = 1L,
    color = "#1b6ca8") |>
  plt_bifurcation(r_pos, sqrt(r_pos), rep(TRUE, length(r_pos)), ax = 1L,
    color = "#1b6ca8") |>
  plt_bifurcation(r_pos, -sqrt(r_pos), rep(TRUE, length(r_pos)), ax = 1L,
    color = "#1b6ca8") |>
  plt_fixed_points(c(0), c(0), c(2L), ax = 1L, labels = c("Pitchfork")) |>
  plt_format(ax = 1L, title = "Pitchfork Bifurcation", xlabel = "Parameter r",
    ylabel = "x*") |>
  plt_trajectory(rad * cos(t_orb), rad * sin(t_orb), ax = 2L, color = "#d95f02",
    n_arrows = 4L) |>
  plt_format(ax = 2L, title = "Hopf Limit Cycle", xlabel = "x(t)",
    ylabel = "y(t)")
}
}
