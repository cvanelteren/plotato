\name{plt_geo_overlays}
\alias{plt_great_circle}
\alias{plt_tissot}
\alias{plt_north_arrow}
\alias{plt_geo_scalebar}
\title{Cartographic Overlays: Great Circles, Tissot Indicatrices, North Arrow, Scalebar}
\description{
Enhance geographic map panels with antimeridian-safe spherical great-circle geodesics, Tissot projection-distortion circles, two-tone North arrows, and latitude-aware geodesic scalebars.
}
\usage{
plt_great_circle(
  fig,
  lon0,
  lat0,
  lon1,
  lat1,
  ax = 1L,
  color = NULL,
  linewidth = 1.8,
  n_arrows = 1L,
  label = NULL
)

plt_tissot(fig, lons, lats, ax = 1L, radius_km = 500.0, color = NULL, alpha = 0.35)

plt_north_arrow(fig, ax = 1L, x = 0.92, y = 0.86, size = 0.10, label = "N")

plt_geo_scalebar(fig, ax = 1L, x = 0.08, y = 0.08, length_km = 0.0, units = "km")
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{lon0}{Origin longitude in degrees.}
\item{lat0}{Origin latitude in degrees.}
\item{lon1}{Destination longitude in degrees.}
\item{lat1}{Destination latitude in degrees.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{color}{Optional line color string.}
\item{linewidth}{Line width in points (\code{0} for default).}
\item{n_arrows}{Number of directional arrowheads along the great circle.}
\item{label}{Optional legend label.}
\item{lons}{Numeric vector of center longitudes in degrees.}
\item{lats}{Numeric vector of center latitudes in degrees.}
\item{radius_km}{Spherical circle ground radius in kilometers.}
\item{alpha}{Fill opacity in \code{(0, 1]}.}
\item{x}{Horizontal axes-fraction anchor in \code{[0, 1]}.}
\item{y}{Vertical axes-fraction anchor in \code{[0, 1]}.}
\item{size}{Arrow height fraction (\code{0} for default \code{0.11}).}
\item{length_km}{Explicit scalebar distance in km (\code{0} for auto-selection).}
\item{units}{Distance units (\code{"km"} or \code{"mi"}).}
}
\value{
Each cartographic overlay returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
lons <- rep(c(-120, -60, 0, 60, 120), 2L)
lats <- c(rep(0, 5L), rep(55, 5L))
fig <- plotato_figure(width = 7.0, height = 4.0) |>
  plt_geo_axes("robinson") |>
  plt_basemap("minimal") |>
  plt_tissot(lons, lats, radius_km = 500, color = "#c0392b", alpha = 0.28) |>
  plt_great_circle(-74.0, 40.7, 139.7, 35.7, color = "#1b6ca8", linewidth = 1.8,
    n_arrows = 2L, label = "NYC-Tokyo") |>
  plt_north_arrow(x = 0.93, y = 0.85, size = 0.10, label = "N") |>
  plt_geo_scalebar(x = 0.08, y = 0.09, length_km = 2000, units = "km") |>
  plt_format(title = "Geodesic Route and Projection Indicatrices") |>
  plt_legend(loc = "lower left")
}
}
