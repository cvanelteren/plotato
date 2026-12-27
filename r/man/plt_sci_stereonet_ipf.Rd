\name{plt_sci_stereonet_ipf}
\alias{plt_stereonet_grid}
\alias{plt_stereonet_planes}
\alias{plt_stereonet_poles}
\alias{plt_stereonet_small_circle}
\alias{plt_ipf_triangle}
\title{Structural Geology Stereonets and EBSD Inverse Pole Figure Triangles}
\description{
Project planar fabrics, linear poles, and small-circle confidence cones onto Schmidt equal-area or Wulff equal-angle stereonets, and plot cubic crystal orientations in standard EBSD Inverse Pole Figure (IPF) triangles.
}
\usage{
plt_stereonet_grid(
  fig,
  ax = 1L,
  kind = "schmidt",
  grid_spacing_deg = 10.0,
  show_cardinals = TRUE
)

plt_stereonet_planes(
  fig,
  strikes_deg,
  dips_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  linewidth = 0.0
)

plt_stereonet_poles(
  fig,
  trends_deg,
  plunges_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  marker_size = 0.0
)

plt_stereonet_small_circle(
  fig,
  trend_deg,
  plunge_deg,
  half_angle_deg,
  ax = 1L,
  kind = "schmidt",
  color = NULL,
  linewidth = 0.0
)

plt_ipf_triangle(
  fig,
  dirs,
  ax = 1L,
  kind = "equal_area",
  show_grid = TRUE,
  color_by_ipf = TRUE,
  color = NULL,
  marker_size = 0.0,
  labels = NULL
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{kind}{Projection kind (\code{"schmidt"} equal-area or \code{"wulff"} equal-angle).}
\item{grid_spacing_deg}{Stereonet grid spacing in degrees (default \code{10}).}
\item{show_cardinals}{Logical; show N/E/S/W cardinal labels.}
\item{strikes_deg}{Numeric vector of plane strike azimuths in degrees (\code{0..360}).}
\item{dips_deg}{Numeric vector of plane dip angles in degrees (\code{0..90}).}
\item{color}{Optional arc stroke color string.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{trends_deg}{Numeric vector of lineation trend azimuths in degrees.}
\item{plunges_deg}{Numeric vector of lineation plunge angles in degrees (\code{0..90}).}
\item{marker_size}{Marker area in \code{pt^2} (\code{0} for default).}
\item{trend_deg}{Small-circle center trend azimuth in degrees.}
\item{plunge_deg}{Small-circle center plunge angle in degrees.}
\item{half_angle_deg}{Small-circle cone half-angle in degrees.}
\item{dirs}{Numeric \code{n x 3} matrix of crystal direction vectors \code{[h, k, l]}.}
\item{show_grid}{Logical; draw IPF angular reference gridlines.}
\item{color_by_ipf}{Logical; color points by cubic IPF RGB key.}
\item{labels}{Optional character vector of per-grain labels.}
}
\value{
Each structural/crystallographic builder returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
strikes <- c(25, 32, 41, 145, 152)
dips <- c(48, 54, 51, 62, 58)
trends <- c(118, 124, 131, 295, 304)
plunges <- c(38, 42, 35, 28, 33)
dirs <- matrix(c(0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 2, 3, 2, 1, 4), ncol = 3L,
  byrow = TRUE)
fig <- plotato_figure(1L, 2L, width = 8.6, height = 4.2) |>
  plt_stereonet_grid(ax = 1L, kind = "schmidt", grid_spacing_deg = 15) |>
  plt_stereonet_planes(strikes, dips, ax = 1L, color = "#c0392b",
    linewidth = 1.4) |>
  plt_stereonet_poles(trends, plunges, ax = 1L, color = "#1b6ca8",
    marker_size = 40) |>
  plt_stereonet_small_circle(124, 38, 12, ax = 1L, color = "#1b9e77",
    linewidth = 1.3) |>
  plt_format(ax = 1L, title = "Fault Planes & Poles") |>
  plt_ipf_triangle(dirs, ax = 2L, kind = "wulff", color_by_ipf = TRUE,
    marker_size = 50) |>
  plt_format(ax = 2L, title = "FCC Rolled Texture (IPF)")
}
}
