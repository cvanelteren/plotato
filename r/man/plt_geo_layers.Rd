\name{plt_geo_layers}
\alias{plt_geo_scatter}
\alias{plt_geo_line}
\alias{plt_geo_contourf}
\alias{plt_geo_barbs}
\alias{plt_hillshade}
\title{Projected Geophysical Data Layers (Scatter, Lines, Contours, Barbs, Hillshade)}
\description{
Plot geophysical observations onto geographic or Cartesian axes: projected station scatter clouds, storm tracks, filled atmospheric contours, WMO wind barbs, and Lambertian terrain hillshade relief.
}
\usage{
plt_geo_scatter(
  fig,
  lon,
  lat,
  ax = 1L,
  size = 24.0,
  label = NULL,
  color = NULL,
  marker = NULL,
  alpha = 0.0,
  c = NULL,
  cmap = NULL
)

plt_geo_line(
  fig,
  lon,
  lat,
  ax = 1L,
  label = NULL,
  color = NULL,
  linewidth = 1.5,
  linestyle = NULL,
  marker = NULL,
  alpha = 0.0
)

plt_geo_contourf(
  fig,
  lon,
  lat,
  z,
  ax = 1L,
  levels = NULL,
  n_levels = 8L,
  extend = NULL,
  cmap = "Viridis",
  alpha = 0.85
)

plt_geo_barbs(
  fig,
  lon,
  lat,
  u,
  v,
  ax = 1L,
  color = "#1f2937",
  length_pt = 7.0,
  linewidth = 0.9,
  alpha = 1.0,
  label = NULL
)

plt_hillshade(
  fig,
  elevation,
  ax = 1L,
  azimuth_deg = 315.0,
  altitude_deg = 45.0,
  vert_exag = 1.0,
  extent = NULL,
  cmap = "Greys",
  alpha = 1.0,
  geo = FALSE
)
}
\arguments{
\item{fig}{A \code{plotato_figure} object.}
\item{lon}{Numeric vector of longitudes in degrees.}
\item{lat}{Numeric vector of latitudes in degrees.}
\item{ax}{1-based subplot index (default \code{1L}).}
\item{size}{Marker area in \code{pt^2} (default \code{24.0}).}
\item{label}{Optional legend label.}
\item{color}{Optional uniform marker color string.}
\item{marker}{Optional marker symbol.}
\item{alpha}{Optional opacity in \code{(0, 1]}.}
\item{c}{Optional scalar values mapped through \code{cmap}.}
\item{cmap}{Optional colormap name when \code{c} is provided.}
\item{linewidth}{Line width in points (default \code{1.5}).}
\item{linestyle}{Optional line style (\code{"-"}, \code{"--"}, \code{"-."}, \code{":"}).}
\item{z}{Numeric 2D matrix (\code{length(lat) x length(lon)}).}
\item{levels}{Optional explicit contour levels.}
\item{n_levels}{Number of automatic contour levels.}
\item{extend}{Contour extension mode (\code{"neither"}, \code{"min"}, \code{"max"}, \code{"both"}).}
\item{u}{Zonal (eastward) wind component matching \code{length(lon)}.}
\item{v}{Meridional (northward) wind component matching \code{length(lon)}.}
\item{length_pt}{Wind barb shaft length in points (default \code{7.0}).}
\item{elevation}{Numeric 2D elevation matrix (\code{nrows x ncols}).}
\item{azimuth_deg}{Light source azimuth in degrees clockwise from north (default \code{315}).}
\item{altitude_deg}{Light source altitude angle in degrees above horizon (default \code{45}).}
\item{vert_exag}{Vertical exaggeration factor (default \code{1.0}).}
\item{extent}{Optional length-4 numeric vector \code{c(xmin, xmax, ymin, ymax)}.}
\item{geo}{Logical; reproject onto active geo axes via \code{plt_geo_raster()} when \code{TRUE}, otherwise render as a Cartesian heatmap.}
}
\value{
Each geophysical layer returns the modified \code{plotato_figure} invisibly.
}
\examples{
\dontrun{
lon_trk <- c(-42, -49, -56, -63, -70, -75, -72)
lat_trk <- c(14, 17, 21, 25, 30, 36, 43)
barbs <- expand.grid(lon = seq(-60, 0, by = 20), lat = seq(25, 55, by = 15))
xs <- seq(-3, 3, length.out = 40)
dem <- outer(xs, xs,
  function(y, x) 1200 * exp(-0.4 * (x^2 + y^2)) + 300 * sin(2 * x))
fig <- plotato_figure(1L, 2L, width = 9.0, height = 3.8) |>
  plt_geo_axes("robinson", ax = 1L, center_lon = -40) |>
  plt_basemap("ocean", ax = 1L) |>
  plt_geo_line(lon_trk, lat_trk, ax = 1L, color = "#c0392b", linewidth = 2.0,
    label = "Track") |>
  plt_geo_scatter(lon_trk, lat_trk, ax = 1L, size = 36, color = "#f59e0b") |>
  plt_geo_barbs(barbs$lon, barbs$lat, rep(25, nrow(barbs)), rep(10, nrow(barbs)),
    ax = 1L) |>
  plt_format(ax = 1L, title = "Cyclone Track & Winds") |>
  plt_hillshade(dem, ax = 2L, azimuth_deg = 315, altitude_deg = 40,
    vert_exag = 0.02, cmap = "Greys") |>
  plt_format(ax = 2L, title = "Caldera Hillshade Relief", xlabel = "Easting (km)",
    ylabel = "Northing (km)")
}
}
